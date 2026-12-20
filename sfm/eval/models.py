"""Load causal LMs described in configs/models.json.

Spec fields:
  name        short id used in results files
  repo_id     Hub model repo
  dtype       "float16" | "float32" | "4bit" (NF4 via bitsandbytes, fp16 compute)
  tokenizer   optional: tokenizer repo if different from repo_id
  adapter     optional: PEFT adapter repo applied on top (e.g. SinLlama)
  resize_vocab optional: resize embeddings before loading the adapter (vocab-extended adapters)
  max_texts   optional: cap texts per eval set for slow (8B) models
"""

from __future__ import annotations

from sfm.tokenizer import HFTok


def load_causal_lm(spec: dict, token: str | None = None, device: str | None = None):
    """Returns (model, HFTok, info). The model is on GPU if one is available."""
    import torch
    from transformers import AutoModelForCausalLM

    from sfm.env import device_report

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = spec.get("dtype", "float16")
    kwargs: dict = {"token": token}
    if dtype == "4bit":
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        kwargs["device_map"] = {"": 0}
        kwargs["dtype"] = torch.float16
    else:
        kwargs["dtype"] = torch.float16 if (dtype == "float16" and device == "cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(spec["repo_id"], **kwargs)
    if dtype != "4bit":
        model.to(device)
    tok = HFTok(spec.get("tokenizer") or spec["repo_id"], name=spec["name"], token=token)
    if spec.get("resize_vocab"):
        if len(tok.tok) != spec["resize_vocab"]:
            raise ValueError(f"{spec['name']}: tokenizer has {len(tok.tok)} tokens, expected {spec['resize_vocab']}")
        model.resize_token_embeddings(spec["resize_vocab"])
    if spec.get("adapter"):
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, spec["adapter"], token=token)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    info = {"dtype": dtype, "params": n_params, "vocab": len(tok.tok), "device": device, **device_report()}
    return model, tok, info
