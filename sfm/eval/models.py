"""Load causal LMs described in configs/models.json.

Spec fields:
  name        short id used in results files
  repo_id     Hub model repo
  dtype       "float16" | "float32" | "4bit" (NF4 via bitsandbytes, fp16 compute)
  tokenizer   optional: tokenizer repo if different from repo_id
  adapter     optional: PEFT adapter repo applied on top (e.g. SinLlama)
  resize_vocab optional: resize embeddings before loading the adapter (vocab-extended adapters)
  max_texts   optional: cap texts per eval set for slow (8B) models
  kind        optional: "sfm-gpt" for our from-scratch model. repo_id is then a local folder or a Hub
              model repo holding `final/` (config.json, model.safetensors, tokenizer.model)
"""

from __future__ import annotations

from sfm.tokenizer import HFTok


def load_sfm_gpt(spec: dict, token: str | None = None, device: str | None = None):
    """SinhalaGPT export folder -> (model, SPTok, info). Scored with EOS as prefix, as in training."""
    from pathlib import Path

    import torch

    from sfm.env import device_report
    from sfm.gpt.train import load_model
    from sfm.tokenizer import SPTok

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    folder = Path(spec["repo_id"])
    if not folder.is_dir():
        from huggingface_hub import snapshot_download

        folder = Path(snapshot_download(spec["repo_id"], allow_patterns=["final/*"], token=token)) / "final"
    model = load_model(folder, device)
    tok = SPTok(str(folder / "tokenizer.model"), name=spec["name"])
    info = {
        "dtype": "float32",
        "params": model.num_params(),
        "vocab": tok.vocab_size,
        "device": device,
        "ctx_len": model.cfg.ctx_len,
        "prefix_id": tok.eos_id,
        **device_report(),
    }
    return model, tok, info


def collapse_modules_to_save(model, dtype=None) -> int:
    """Replace each PEFT modules_to_save wrapper by its active adapter copy and drop the original module.

    An adapter that saves embed_tokens/lm_head (SinLlama) otherwise keeps two full copies of each,
    which for a 139K vocabulary is several GB. Outputs are unchanged: the wrapper already forwards to
    the active copy. Returns the number of wrappers replaced.
    """
    from peft.utils import ModulesToSaveWrapper

    targets = [(name, m) for name, m in model.named_modules() if isinstance(m, ModulesToSaveWrapper)]
    for name, wrapper in targets:
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        new = wrapper.modules_to_save[wrapper.active_adapters[0]]
        if dtype is not None:
            new = new.to(dtype)
        setattr(parent, child, new)
        del wrapper
    if targets:
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return len(targets)


def load_causal_lm(spec: dict, token: str | None = None, device: str | None = None):
    """Returns (model, tokenizer, info). The model is on GPU if one is available."""
    if spec.get("kind") == "sfm-gpt":
        return load_sfm_gpt(spec, token, device)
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
        model.resize_token_embeddings(spec["resize_vocab"], mean_resizing=False)  # rows are replaced by the adapter
    if spec.get("adapter"):
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, spec["adapter"], token=token)
        collapse_modules_to_save(model, torch.float16 if dtype in ("4bit", "float16") else None)
    model.eval()
    # bitsandbytes packs two 4-bit weights per byte, so numel() counts half of each quantized matrix
    n_params = sum(p.numel() * (2 if type(p).__name__ == "Params4bit" else 1) for p in model.parameters())
    info = {"dtype": dtype, "params": n_params, "vocab": len(tok.tok), "device": device, **device_report()}
    return model, tok, info
