"""Text generation for SinhalaGPT: temperature, top-k and nucleus (top-p) sampling.

No KV cache: each step reruns the (cropped) context. For a 17M-parameter model with a
512-token context this is fast enough on CPU and keeps the code short.
"""

from __future__ import annotations

import torch


def filter_logits(logits: torch.Tensor, top_k: int = 0, top_p: float = 1.0) -> torch.Tensor:
    """Set logits outside the top-k / nucleus to -inf. logits: (B, V)."""
    logits = logits.clone()
    if top_k and top_k < logits.size(-1):
        kth = torch.topk(logits, top_k, dim=-1).values[..., -1, None]
        logits[logits < kth] = float("-inf")
    if top_p < 1.0:
        sorted_logits, idx = torch.sort(logits, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        # drop a token if the tokens ranked above it already reach top_p (the top token always stays)
        drop = probs.cumsum(dim=-1) - probs >= top_p
        sorted_logits[drop] = float("-inf")
        logits = torch.full_like(logits, float("-inf")).scatter(-1, idx, sorted_logits)
    return logits


@torch.no_grad()
def generate(
    model,
    ids: list[int],
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.95,
    eos_id: int | None = None,
    seed: int | None = None,
) -> list[int]:
    """Continue `ids`; temperature 0 means greedy. Returns only the new tokens."""
    model.eval()
    device = next(model.parameters()).device
    gen = torch.Generator(device=device)
    if seed is not None:
        gen.manual_seed(seed)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out: list[int] = []
    for _ in range(max_new_tokens):
        logits = model(x[:, -model.cfg.ctx_len :])[:, -1, :].float()
        if temperature <= 0:
            nxt = logits.argmax(dim=-1, keepdim=True)
        else:
            probs = torch.softmax(filter_logits(logits / temperature, top_k, top_p), dim=-1)
            nxt = torch.multinomial(probs, 1, generator=gen)
        t = int(nxt)
        if eos_id is not None and t == eos_id:
            break
        out.append(t)
        x = torch.cat([x, nxt], dim=1)
    return out


def complete(model, tok, prompt: str, **kw) -> str:
    """Prompt text -> continuation text. The prompt is prefixed with EOS, which marks a document start in training."""
    prefix = [tok.eos_id]  # documents are separated by EOS in training, so EOS marks a document start
    return tok.decode(generate(model, prefix + tok.encode(prompt), eos_id=tok.eos_id, **kw))
