"""Phase 4 orchestration for notebook 04: one call runs (or resumes) one CPT run end to end.

    from sfm.finetune.cpt_run import run
    run("main", HF_USER, HF_TOKEN, WORK, deadline)

Steps, each skipped when its output already exists (locally or on the Hub), so rerunning the
notebook continues where the last session stopped:
  1. Base-model decision (shared by all runs; DECISIONS.md #44, #52): the fp16 stability check on
     the base model; if it fails, again with the suggested blocks in fp32; if that fails, the same
     two steps for the pre-registered fallback model. Reports go to results/phase4/stability/.
  2. The run's training mix (sfm.finetune.cpt_data), cached on the Hub in
     `<user>/sfm-cpt-data/mix/<mix id>` so later sessions download it instead of rebuilding.
  3. Training (sfm.finetune.cpt.train_cpt), resumable, pushed to `<user>/sfm-cpt-<run>`.
  4. When training has finished: BPB on the frozen test eval sets and the comparison report
     (sfm.finetune.cpt_report), pushed to `<user>/sfm-results/phase4/`.

This lives in the repo, not the notebook, because Kaggle runs the notebook copy the owner
imported; code cloned from GitHub is always current.
"""

from __future__ import annotations

import copy
import gc
import hashlib
import json
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path

from sfm.env import use_one_gpu
from sfm.finetune.cpt import CPTConfig
from sfm.finetune.cpt_data import MixConfig

# Before the notebook first touches CUDA (its device_report() comes after this import): one GPU,
# because the Trainer would otherwise run both T4s under nn.DataParallel (DECISIONS.md #61).
use_one_gpu()

RUNS_FILE = "configs/cpt_runs.json"
FINEWEB_EDU = "hf://datasets/HuggingFaceFW/fineweb-edu/sample/10BT/"
ENGLISH_TRAIN_FILES = [f"{FINEWEB_EDU}{i:03d}_00000.parquet" for i in range(3)]
ENGLISH_VAL_FILE = f"{FINEWEB_EDU}013_00000.parquet"  # not read for training
CHECK_MIX_TOKENS = 3_000_000  # enough blocks for the stability check (80 steps x 32 blocks)


def load_runs(path: str | Path = RUNS_FILE) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def mix_config(run: dict, total_tokens: int | None = None) -> MixConfig:
    return MixConfig(
        total_tokens=total_tokens or run["max_tokens"],
        romanized_share=run["romanized_share"],
        english_share=run["english_share"],
    )


def cpt_config(run: dict, base_model: str, fp32_modules: list[str] | None = None) -> CPTConfig:
    """Training settings of a run. `seed` (LoRA init and data order) is optional; the mix does not
    depend on it, so runs that differ only in seed train on the same blocks (DECISIONS.md #64)."""
    return CPTConfig(
        base_model=base_model,
        max_tokens=run["max_tokens"],
        fp32_modules=list(fp32_modules or []),
        seed=run.get("seed", CPTConfig.seed),
    )


def _summary(rep: dict, base: str, mods: list[str]) -> dict:
    keys = ("passed", "failures", "tokens_per_second", "peak_gpu_gb", "max_activation", "skipped_steps")
    return {"base_model": base, "fp32_modules": mods, **{k: rep.get(k) for k in keys}}


def stability_ladder(check: Callable[[str, list[str]], dict], primary: str, fallback: str) -> dict:
    """Pre-registered order: base as is -> base with suggested fp32 blocks -> fallback (same two steps)."""
    attempts = []
    for base in (primary, fallback):
        rep = check(base, [])
        attempts.append(_summary(rep, base, []))
        if rep["passed"]:
            return {"base_model": base, "fp32_modules": [], "attempts": attempts}
        mods = rep.get("suggested_fp32_modules") or []
        if mods:
            rep = check(base, mods)
            attempts.append(_summary(rep, base, mods))
            if rep["passed"]:
                return {"base_model": base, "fp32_modules": mods, "attempts": attempts}
    return {"base_model": None, "fp32_modules": [], "attempts": attempts}


def tokenizer_name(base_model: str, new_tokens: list[str]) -> str:
    if not new_tokens:
        return base_model
    return f"{base_model}+{len(new_tokens)}:{hashlib.sha1(json.dumps(new_tokens).encode()).hexdigest()[:8]}"


def _english(files: list[str]) -> Iterator[tuple[str, str]]:
    from sfm.tokenizer import iter_parquet_texts

    for f in files:
        yield from iter_parquet_texts(f)


def _slug(s: str) -> str:
    """A safe single folder name for a model id or path (never absolute, no separators)."""
    import re

    s = s.replace("/", "__")
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("._") or "model"


def prepare_mix(
    run: dict,
    base_model: str,
    tokenizer,
    new_tokens: list[str],
    work: Path,
    corpus_dir: Path,
    evalsets_dir: Path,
    hf_user: str | None,
    token: str | None,
    check_only: bool = False,
    english_files: list[str] | None = None,
) -> tuple[Path, dict]:
    """Local folder with the run's packed blocks: from disk, else the Hub cache, else built (and cached)."""
    from sfm.decontam import Decontaminator
    from sfm.eval.sets import load_sets
    from sfm.finetune.cpt_data import build_mix, keep_probability
    from sfm.hub import pull_folder, push_folder
    from sfm.romanize import make_romanized
    from sfm.tokenizer import iter_parquet_texts

    cfg = mix_config(run, CHECK_MIX_TOKENS if check_only else None)
    mid = cfg.mix_id(tokenizer_name(base_model, new_tokens)) + ("-check" if check_only else "")
    local = work / "mix" / mid
    if (local / "meta.json").exists():
        return local, json.loads((local / "meta.json").read_text(encoding="utf-8"))
    cache_repo = f"{hf_user}/sfm-cpt-data" if hf_user else None
    if cache_repo:
        try:
            got = pull_folder(cache_repo, f"mix/{mid}", work / "mixcache", token=token)
        except Exception as e:  # noqa: BLE001  (no cache repo yet)
            print(f"[cpt-run] no cached mix: {type(e).__name__}")
            got = None
        if got is not None and (got / "meta.json").exists():
            local.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(got), local)
            print(f"[cpt-run] mix {mid} downloaded from {cache_repo}")
            return local, json.loads((local / "meta.json").read_text(encoding="utf-8"))

    enc_tok = tokenizer
    if new_tokens:
        enc_tok = copy.deepcopy(tokenizer)
        enc_tok.add_tokens(new_tokens)

    def encode(t: str) -> list[int]:
        return enc_tok.encode(t, add_special_tokens=False)

    train_glob = str(corpus_dir / "data" / "train" / "*.parquet")
    keep = 1.0  # the check mix takes the first documents; a run samples the whole corpus evenly
    if not check_only:
        sample = [t for _, t in iter_parquet_texts(str(corpus_dir / "data" / "validation" / "*.parquet"), max_docs=300)]
        targets = cfg.targets()
        si_bpt = sum(len(t.encode()) for t in sample) / max(1, sum(len(encode(t)) for t in sample))
        ro_bpt = sum(len(t.encode()) for t in sample) / max(1, sum(len(encode(make_romanized(t, 0))) for t in sample))
        needed = targets["sinhala"] * si_bpt + (targets["romanized"] + targets["mixed"]) * ro_bpt
        stats = json.loads((corpus_dir / "stats.json").read_text(encoding="utf-8"))
        keep = keep_probability(round(needed), stats["by_split"]["train"]["bytes"], 1.0)
        print(f"[cpt-run] keeping {keep:.3f} of corpus documents ({si_bpt:.2f} bytes per Sinhala token)")
    evalsets = load_sets(evalsets_dir)
    dc = Decontaminator([x["text"] for rows in evalsets.values() for x in rows])
    meta = build_mix(
        iter_parquet_texts(train_glob),
        _english(english_files or ENGLISH_TRAIN_FILES),
        encode,
        enc_tok.bos_token_id,
        enc_tok.eos_token_id,
        cfg,
        local,
        keep_prob=keep,
        decontam=dc,
    )
    meta["tokenizer"] = tokenizer_name(base_model, new_tokens)
    (local / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    if meta["short"]:
        print(f"[cpt-run] WARNING: mix is short of its targets: {meta['short']}")
    if cache_repo:
        push_folder(local, cache_repo, f"mix/{mid}", token=token, message=f"CPT mix {mid}")
    return local, meta


def validation_texts(corpus_dir: Path) -> dict[str, list[dict]]:
    from sfm.finetune.cpt_data import take, validation_sets
    from sfm.tokenizer import iter_parquet_texts

    si = list(iter_parquet_texts(str(corpus_dir / "data" / "validation" / "*.parquet"), max_docs=3000))
    en = list(take(_english([ENGLISH_VAL_FILE]), 1000))
    return validation_sets(si, en, n=100)


def _free_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def scratch_dir(work: Path) -> Path:
    """Large files (corpus, mixes, checkpoints) go to /tmp on Kaggle: /kaggle/working is saved as output."""
    import os

    return Path("/tmp/sfm") if os.path.isdir("/kaggle") else work


def _setup(hf_user: str, token: str | None, work: str | Path) -> dict:
    """Pull results, eval sets and the corpus. Returns the paths every step needs."""
    from huggingface_hub import snapshot_download

    from sfm.hub import pull_folder

    work = Path(work)
    big = scratch_dir(work)
    results_repo = f"{hf_user}/sfm-results"
    res_root = work / "results"
    for path in ("phase2/bpb", "phase4"):
        try:
            pull_folder(results_repo, path, res_root, token=token)
        except Exception as e:  # noqa: BLE001
            print(f"[cpt-run] nothing pulled from {results_repo}/{path}: {type(e).__name__}")
    evalsets = pull_folder(f"{hf_user}/sfm-evalsets", "evalsets", work, token=token)
    assert evalsets is not None, "run notebook 02a first"
    corpus_dir = big / "corpus"
    snapshot_download(
        f"{hf_user}/sfm-corpus-si",
        repo_type="dataset",
        local_dir=corpus_dir,
        allow_patterns=["data/train/*", "data/validation/*", "stats.json"],
        token=token,
    )
    return {
        "work": work,
        "big": big,
        "results_repo": results_repo,
        "res_root": res_root,
        "res": res_root / "phase4",
        "evalsets": evalsets,
        "corpus_dir": corpus_dir,
    }


def extension_tokens(spec_run: dict, runs: dict, tokenizer, hf_user: str, token: str | None) -> list[str]:
    if not spec_run.get("new_tokens"):
        return []
    from huggingface_hub import hf_hub_download

    from sfm.finetune.tokext import select_new_tokens, sinhala_pieces

    sp = hf_hub_download(f"{hf_user}/sfm-tokenizers", f"{runs['extension_sp_model']}.model", token=token)
    return select_new_tokens(sinhala_pieces(sp), tokenizer, spec_run["new_tokens"])


def build_mixes(hf_user: str, token: str | None, work: str | Path, names: list[str] | None = None) -> dict:
    """CPU step (notebook 04a): build and cache every run's mix for the primary base model."""
    from sfm.finetune.cpt import load_tokenizer

    runs = load_runs()
    p = _setup(hf_user, token, work)
    base = runs["base_model"]
    tok = load_tokenizer(base, token)
    out = {}
    _, meta = prepare_mix(
        runs["runs"]["main"], base, tok, [], p["big"], p["corpus_dir"], p["evalsets"], hf_user, token, check_only=True
    )
    out["stability-check"] = meta["tokens"]
    for name in names or list(runs["runs"]):
        spec_run = runs["runs"][name]
        new = extension_tokens(spec_run, runs, tok, hf_user, token)
        _, meta = prepare_mix(spec_run, base, tok, new, p["big"], p["corpus_dir"], p["evalsets"], hf_user, token)
        out[name] = meta["tokens"]
        print(f"[cpt-run] mix for {name}: {json.dumps(meta['tokens'])} short={meta['short']}")
    return out


def run(name: str, hf_user: str, token: str | None, work: str | Path, deadline, runs_file: str = RUNS_FILE) -> dict:
    from sfm.eval import bpb
    from sfm.finetune import cpt_report
    from sfm.finetune.cpt import load_tokenizer, stability_check, train_cpt
    from sfm.hub import push_folder

    runs = load_runs(runs_file)
    spec_run = runs["runs"][name]
    p = _setup(hf_user, token, work)
    big, res_root, res = p["big"], p["res_root"], p["res"]
    results_repo, evalsets, corpus_dir = p["results_repo"], p["evalsets"], p["corpus_dir"]

    def push_results(msg: str) -> None:
        push_folder(res_root, results_repo, token=token, message=msg, allow_patterns=["phase4/**"])

    # ---- 1. base model and precision (once for all runs)
    decision_file = res / "stability" / "decision.json"
    if decision_file.exists():
        decision = json.loads(decision_file.read_text(encoding="utf-8"))
        print(f"[cpt-run] base model decision from an earlier session: {decision['base_model']}")
    else:

        def check(base: str, mods: list[str]) -> dict:
            tok = load_tokenizer(base, token)
            # the check always uses the main run's shares, so notebook 04a can build its mix ahead
            main_run = runs["runs"]["main"]
            data, _ = prepare_mix(main_run, base, tok, [], big, corpus_dir, evalsets, hf_user, token, check_only=True)
            tag = _slug(base) + ("-fp32blocks" if mods else "")
            print(f"[cpt-run] stability check: {base} fp32 blocks={mods}")
            cfg = cpt_config(spec_run, base, mods)
            rep = stability_check(
                cfg, data, big / "stab" / tag, steps=runs["stability_steps"], token=token, tokenizer=tok
            )
            (res / "stability").mkdir(parents=True, exist_ok=True)
            shutil.copy(big / "stab" / tag / "stability.json", res / "stability" / f"{tag}.json")
            print(f"[cpt-run]   passed={rep['passed']} {rep['failures']} {rep['tokens_per_second']} tokens/s")
            _free_gpu()
            return rep

        decision = stability_ladder(check, runs["base_model"], runs["fallback_model"])
        decision_file.parent.mkdir(parents=True, exist_ok=True)
        decision_file.write_text(json.dumps(decision, indent=1), encoding="utf-8")
        push_results("Phase 4 stability check")
        if decision["base_model"] is None:
            raise RuntimeError("no base model passed the stability check; see results/phase4/stability/")
    base = decision["base_model"]
    base_name = runs["base_name"] if base == runs["base_model"] else runs["fallback_name"]

    # ---- 2. data
    tokenizer = load_tokenizer(base, token)
    new_tokens = extension_tokens(spec_run, runs, tokenizer, hf_user, token)
    if new_tokens:
        print(f"[cpt-run] tokenizer extension: {len(new_tokens)} new tokens")
    data, meta = prepare_mix(spec_run, base, tokenizer, new_tokens, big, corpus_dir, evalsets, hf_user, token)
    out = res / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "mix_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    val = validation_texts(corpus_dir)

    # ---- 3. training (keeps ~45 minutes for scoring and uploads)
    repo = f"{hf_user}/sfm-cpt-{name}"
    budget = deadline.remaining_minutes() - 45
    cfg = cpt_config(spec_run, base, decision["fp32_modules"])
    result = train_cpt(
        cfg,
        data,
        big / "cpt" / name,
        tokenizer=tokenizer,
        val_sets=val,
        max_minutes=budget,
        push_to=repo,
        token=token,
        new_tokens=new_tokens,
    )
    (out / "train_result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    log = big / "cpt" / name / "log.jsonl"
    if log.exists():
        shutil.copy(log, out / "log.jsonl")
    _free_gpu()
    if not result["finished"]:
        push_results(f"Phase 4 {name}: step {result['step']}")
        print(f"[cpt-run] NOT FINISHED at step {result['step']}/{result['max_steps']}: run the notebook again")
        return {"finished": False, **result}

    # ---- 4. test-set BPB and the comparison
    models_file = Path("configs/models.json")
    models = json.loads(models_file.read_text(encoding="utf-8"))["models"] if models_file.exists() else []
    base_dtype = next((m["dtype"] for m in models if m.get("name") == base_name), "float32")
    # scored from the adapter just saved in this session when present (same files as the Hub copy)
    local_final = result.get("final_dir")
    adapter = local_final if local_final and Path(local_final).is_dir() else repo
    spec = {
        "name": f"cpt-{name}",
        "repo_id": base,
        "dtype": base_dtype,
        "adapter": adapter,
        "adapter_repo": repo,
        "role": "cpt",
        "run": name,
    }
    if new_tokens:  # the saved tokenizer already holds the new tokens
        spec |= {"tokenizer": adapter, "resize_vocab": len(load_tokenizer(result["final_dir"]))}
    (out / "model_spec.json").write_text(json.dumps({"models": [spec]}, indent=1), encoding="utf-8")
    bpb_dir = res / "bpb"
    bpb_dir.mkdir(parents=True, exist_ok=True)
    bpb.main(
        ["--models", str(out / "model_spec.json"), "--evalsets", str(evalsets), "--out", str(bpb_dir)]
        + ["--isolate", "yes", "--push-to", results_repo, "--path-in-repo", "phase4/bpb"]
    )
    compare_to = spec_run["compare_to"]
    ref = base_name if compare_to == "base" else f"cpt-{compare_to}"
    if compare_to == "base" and not (bpb_dir / f"bpb_{ref}.json").exists():
        shutil.copy(res_root / "phase2" / "bpb" / f"bpb_{ref}.json", bpb_dir / f"bpb_{ref}.json")
    report = None
    if (bpb_dir / f"bpb_{ref}.json").exists() and (bpb_dir / f"bpb_cpt-{name}.json").exists():
        report = cpt_report.main(
            ["--bpb-dir", str(bpb_dir), "--base", ref, "--runs", f"cpt-{name}", "--log", str(out / "log.jsonl")]
            + ["--out", str(out)]
        )
    else:
        print(f"[cpt-run] comparison waits for {ref}: run that one too")
    push_results(f"Phase 4 {name}: finished")
    return {"finished": True, **result, "comparison": report}
