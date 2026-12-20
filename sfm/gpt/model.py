"""SinhalaGPT: a decoder-only Transformer written from scratch in PyTorch.

Shapes use B = batch, T = sequence length, C = d_model, H = heads, D = head dim (C = H * D).

    tokens (B, T)
      -> token embedding                           (B, T, C)
      -> n_layer x Block:
           x = x + Attention(RMSNorm(x))           pre-norm residual
           x = x + SwiGLU(RMSNorm(x))
      -> RMSNorm -> LM head (tied to embedding)    (B, T, vocab)

Choices (all standard in current small LMs):
  * RMSNorm instead of LayerNorm: no mean subtraction or bias, cheaper, equally stable.
  * RoPE: positions are encoded by rotating query/key pairs, so attention scores depend on the
    *relative* distance between tokens; no learned position table.
  * SwiGLU feed-forward: silu(x W1) * (x W3) then W2, hidden = 8/3 * C (rounded to 64) so the
    parameter count matches a 4C GELU MLP.
  * Tied input/output embeddings: one (vocab, C) matrix; with a 16K vocab and C = 384 that saves
    6.1M parameters.
  * No biases anywhere.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 16000
    n_layer: int = 6
    n_head: int = 6
    d_model: int = 384
    ctx_len: int = 512
    ffn_mult: float = 8 / 3
    rope_theta: float = 10000.0
    dropout: float = 0.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = True
    use_sdpa: bool = True  # False = the hand-written attention path (identical maths, slower)

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head

    @property
    def ffn_hidden(self) -> int:
        return int(math.ceil(self.d_model * self.ffn_mult / 64) * 64)

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS = {
    "tiny": dict(n_layer=2, n_head=2, d_model=64, ctx_len=128),
    "small": dict(n_layer=6, n_head=6, d_model=384, ctx_len=512),  # ~17M params with a 16K vocab
    "base": dict(n_layer=12, n_head=12, d_model=768, ctx_len=1024),  # ~97M params with a 16K vocab
}


def preset(name: str, **overrides) -> GPTConfig:
    return GPTConfig(**{**PRESETS[name], **overrides})


class RMSNorm(nn.Module):
    """y = x / sqrt(mean(x^2) + eps) * g. Computed in float32 for fp16 safety."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).type_as(x)


def rope_cache(seq_len: int, head_dim: int, theta: float, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """cos/sin tables of shape (seq_len, head_dim) for rotary embeddings.

    Frequency for dimension pair i is theta^(-2i/D); position t rotates pair i by angle t * freq_i.
    """
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # (T, D/2)
    emb = torch.cat([freqs, freqs], dim=-1)  # (T, D): half-split layout
    return emb.cos(), emb.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, H, T, D); cos/sin: (T, D). Rotates each (x_i, x_{i+D/2}) pair by its angle."""
    return (x.float() * cos + rotate_half(x.float()) * sin).type_as(x)


def manual_attention(q, k, v, dropout_p: float = 0.0, training: bool = False) -> torch.Tensor:
    """softmax(q k^T / sqrt(D) + causal mask) v, written out. q, k, v: (B, H, T, D)."""
    T, D = q.size(-2), q.size(-1)
    scores = (q @ k.transpose(-2, -1)).float() / math.sqrt(D)  # (B, H, T, T)
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=q.device), diagonal=1)  # True above diagonal
    scores = scores.masked_fill(mask, float("-inf"))  # a token may not attend to later tokens
    probs = torch.softmax(scores, dim=-1).type_as(q)
    if dropout_p > 0 and training:
        probs = F.dropout(probs, p=dropout_p)
    return probs @ v  # (B, H, T, D)


class Attention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        H, D = self.cfg.n_head, self.cfg.head_dim
        q, k, v = self.qkv(x).split(C, dim=-1)  # each (B, T, C)
        q, k, v = (t.view(B, T, H, D).transpose(1, 2) for t in (q, k, v))  # (B, H, T, D)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        p = self.cfg.dropout if self.training else 0.0
        if self.cfg.use_sdpa:
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=p, is_causal=True)
        else:
            y = manual_attention(q, k, v, p, self.training)
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # merge heads
        return self.resid_drop(self.proj(y))


class SwiGLU(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        h = cfg.ffn_hidden
        self.w1 = nn.Linear(cfg.d_model, h, bias=False)  # gate
        self.w3 = nn.Linear(cfg.d_model, h, bias=False)  # value
        self.w2 = nn.Linear(h, cfg.d_model, bias=False)  # down projection
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = SwiGLU(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.mlp(self.norm2(x))


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.norm_f = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        cos, sin = rope_cache(cfg.ctx_len, cfg.head_dim, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)
        # GPT-2 style: scale residual output projections so the residual stream's variance
        # does not grow with depth (two residual branches per block).
        for name, p in self.named_parameters():
            if name.endswith("attn.proj.weight") or name.endswith("mlp.w2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())  # tied weights are counted once
        if non_embedding:
            n -= self.tok_emb.weight.numel()
        return n

    def forward(self, input_ids: torch.Tensor, attention_mask=None, targets: torch.Tensor | None = None):
        """Returns logits (B, T, vocab), or (logits, loss) when targets are given.

        `attention_mask` is accepted for API compatibility and ignored: attention is causal, so
        right-padding never influences earlier positions.
        """
        B, T = input_ids.shape
        if T > self.cfg.ctx_len:
            raise ValueError(f"sequence length {T} > ctx_len {self.cfg.ctx_len}")
        x = self.drop(self.tok_emb(input_ids))
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        for block in self.blocks:
            x = block(x, cos, sin)
        logits = self.lm_head(self.norm_f(x))
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
        return logits, loss

    def param_groups(self, weight_decay: float) -> list[dict]:
        """Weight decay on 2D weight matrices (incl. the tied embedding); none on norm gains."""
        decay, no_decay = [], []
        for _, p in self.named_parameters():
            if not p.requires_grad:
                continue
            (decay if p.dim() >= 2 else no_decay).append(p)
        return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def expected_params(cfg: GPTConfig) -> int:
    """Closed-form parameter count, used by a test to check the implementation."""
    C, h, L, V = cfg.d_model, cfg.ffn_hidden, cfg.n_layer, cfg.vocab_size
    per_block = 4 * C * C + 3 * C * h + 2 * C  # qkv + proj, SwiGLU, two RMSNorm gains
    emb = V * C * (1 if cfg.tie_embeddings else 2)
    return L * per_block + emb + C  # + final norm
