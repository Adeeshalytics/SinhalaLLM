"""Load causal LMs described in configs/models.json.

Spec fields:
  name        short id used in results files
  repo_id     Hub model repo
  dtype       "float16" | "float32" | "4bit" (NF4 via bitsandbytes, fp16 compute)
  tokenizer   optional: tokenizer repo if different from repo_id
  adapter     optional: PEFT adapter repo (or local folder) applied on top (SinLlama, our CPT runs)
  low_memory_adapter optional: read the adapter file tensor by tensor on the CPU (SinLlama: its file
              holds 6.4 GB of embedding copies; see load_adapter_low_memory)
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


def load_adapter_low_memory(model, adapter: str, token: str | None = None) -> tuple:
    """Apply a PEFT LoRA adapter, reading its file one tensor at a time on the CPU.

    PeftModel.from_pretrained loads the whole adapter file onto the GPU. SinLlama's file holds six
    139,336 x 4,096 matrices (the trained, original and plain copies of embed_tokens and lm_head,
    6.4 GB), which with the 4-bit 8B base does not fit on a T4. Here the trained copy of each
    modules_to_save layer is copied into the base model's own layer (no second copy is kept), and
    only the LoRA tensors are loaded into a LoRA wrapper without modules_to_save. Returns
    (model, notes); outputs match PeftModel.from_pretrained (tested).
    """
    import os

    import torch
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors import safe_open

    if os.path.isdir(adapter):
        cfg_path, weights = (
            os.path.join(adapter, "adapter_config.json"),
            os.path.join(adapter, "adapter_model.safetensors"),
        )
    else:
        from huggingface_hub import hf_hub_download

        cfg_path = hf_hub_download(adapter, "adapter_config.json", token=token)
        weights = hf_hub_download(adapter, "adapter_model.safetensors", token=token)
    cfg = LoraConfig.from_pretrained(os.path.dirname(cfg_path))
    saved = list(cfg.modules_to_save or [])
    notes: dict = {"modules_to_save": saved, "copied": {}}
    prefix = "base_model.model."
    with safe_open(weights, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        for name in saved:
            # module paths in the base model whose saved weights are in the file
            paths = sorted(
                {k[len(prefix) :].split(".modules_to_save.")[0] for k in keys if f".{name}.modules_to_save." in "." + k}
            )
            if not paths:  # newer PEFT saves the trained copy under the plain name
                paths = sorted({k[len(prefix) : -len(".weight")] for k in keys if k.endswith(f"{name}.weight")})
            for path in paths:
                key = next(k for k in (f"{prefix}{path}.modules_to_save.weight", f"{prefix}{path}.weight") if k in keys)
                target = model.get_submodule(path).weight
                trained = f.get_tensor(key)
                if trained.shape != target.shape:
                    raise ValueError(
                        f"{adapter}: {key} has shape {tuple(trained.shape)}, model has {tuple(target.shape)}"
                    )
                with torch.no_grad():
                    target.copy_(trained.to(target.dtype))
                plain = f"{prefix}{path}.weight"
                same = bool(torch.equal(trained, f.get_tensor(plain))) if plain != key and plain in keys else None
                notes["copied"][path] = {"key": key, "plain_copy_identical": same}
                del trained
        lora = {k: f.get_tensor(k) for k in keys if "lora_" in k}
    cfg.modules_to_save = None
    cfg.inference_mode = True
    model = get_peft_model(model, cfg)
    result = set_peft_model_state_dict(model, lora)
    missing = [k for k in result.missing_keys if "lora_" in k]
    unexpected = [k for k in result.unexpected_keys if "lora_" in k]
    if missing or unexpected:
        raise ValueError(f"{adapter}: LoRA keys missing {missing[:3]} / unexpected {unexpected[:3]}")
    notes["lora_tensors"] = len(lora)
    del lora
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model, notes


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
    if spec.get("adapter") and spec.get("low_memory_adapter"):
        model, adapter_notes = load_adapter_low_memory(model, spec["adapter"], token)
    elif spec.get("adapter"):
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, spec["adapter"], token=token)
        adapter_notes = {"loader": "peft"}
    model.eval()
    # bitsandbytes packs two 4-bit weights per byte, so numel() counts half of each quantized matrix
    n_params = sum(p.numel() * (2 if type(p).__name__ == "Params4bit" else 1) for p in model.parameters())
    info = {"dtype": dtype, "params": n_params, "vocab": len(tok.tok), "device": device, **device_report()}
    if spec.get("adapter"):
        info["adapter"] = adapter_notes
    return model, tok, info
