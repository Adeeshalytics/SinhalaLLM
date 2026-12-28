"""Phase 5 orchestration for notebook 05: one call runs (or resumes) one SFT run end to end.

    from sfm.finetune.sft_run import run, run_parallel
    run("sft-main", HF_USER, HF_TOKEN, WORK, deadline)
    run_parallel(["sft-main", "sft-gemma"], HF_USER, HF_TOKEN, WORK, deadline)  # one per T4

Steps, each skipped when its output already exists (locally or on the Hub):
  1. Instruction data (sfm.finetune.sft_data) from the pinned Aya revision, decontaminated against
     the benchmarks and the frozen eval sets; cached in `<user>/sfm-cpt-data/sft/<data id>`.
  2. The start model. sft-main: Gemma-3-1B with the Phase 4 main adapter merged in, saved once to
     the private repo `<user>/sfm-gemma3-1b-si` (with a logit check of the merge). sft-gemma: plain
     Gemma-3-1B.
  3. Training: a new LoRA adapter (sfm.finetune.sft), resumable, pushed to `<user>/sfm-sft-<run>`.
  4. When training has finished, to `<user>/sfm-results/phase5/`:
     - answer BPB on the held-out instruction sets, for the start model and the tuned model;
     - greedy answers to the fixed prompts of configs/sft_prompts.json, for both;
     - BPB on the frozen test sets (plain text, sfm.eval.bpb) and the comparison with the start
       model (sfm.finetune.cpt_report): does instruction tuning cost language modelling?
     - sft-main only: the tuned adapter merged into the start model, with Gemma's chat template, in
       the private repo `<user>/sfm-gemma3-1b-si-it` (the model notebook 05b exports to GGUF).
  The comparison of the two runs is sfm.finetune.sft_report, run by the notebook at the end.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import threading
from pathlib import Path

from sfm.env import use_one_gpu

# Before the notebook first touches CUDA: one GPU per process (DECISIONS.md #61).
use_one_gpu()

RUNS_FILE = "configs/sft_runs.json"
PROMPTS_FILE = "configs/sft_prompts.json"
MERGE_CHECK_TEXTS = [
    "ශ්‍රී ලංකාව ඉන්දියන් සාගරයේ පිහිටි දූපතකි.",
    "mama heta gedara yanawa.",
    "මගේ phone එක slow වෙලා.",
    "The quick brown fox jumps over the lazy dog.",
]


def load_runs(path: str | Path = RUNS_FILE) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def data_config(runs: dict):
    from sfm.finetune.sft_data import SFTDataConfig

    d = runs["data"]
    return SFTDataConfig(**{k: d[k] for k in SFTDataConfig.__dataclass_fields__})


def data_id(runs: dict, tokenizer_name: str) -> str:
    """Cache key: everything that changes the packed data."""
    from dataclasses import asdict

    key = json.dumps(
        {"cfg": asdict(data_config(runs)), "aya": runs["data"]["aya_revision"], "tok": tokenizer_name, "v": 1},
        sort_keys=True,
    )
    return "sft-" + hashlib.sha1(key.encode()).hexdigest()[:10]


def start_name(run: dict, runs: dict) -> str:
    return "cpt-main" if run["start"] == "cpt-main" else runs["base_name"]


def start_repo(run: dict, runs: dict, hf_user: str) -> str:
    return f"{hf_user}/{runs['merged_base_repo']}" if run["start"] == "cpt-main" else runs["base_model"]


def _setup(hf_user: str, token: str | None, work: str | Path) -> dict:
    from sfm.finetune.cpt_run import scratch_dir
    from sfm.hub import pull_folder

    work = Path(work)
    results_repo = f"{hf_user}/sfm-results"
    res_root = work / "results"
    for path in ("phase2/bpb", "phase4/bpb", "phase5"):
        try:
            pull_folder(results_repo, path, res_root, token=token)
        except Exception as e:  # noqa: BLE001
            print(f"[sft-run] nothing pulled from {results_repo}/{path}: {type(e).__name__}")
    evalsets = pull_folder(f"{hf_user}/sfm-evalsets", "evalsets", work, token=token)
    assert evalsets is not None, "run notebook 02a first"
    return {
        "work": work,
        "big": scratch_dir(work),
        "results_repo": results_repo,
        "res_root": res_root,
        "res": res_root / "phase5",
        "evalsets": evalsets,
    }


def decontaminator(evalsets: Path, token: str | None):
    """50-character windows of the benchmarks (configs/benchmarks.json) and of every frozen eval set."""
    from sfm.data_build import benchmark_texts_from_files
    from sfm.decontam import Decontaminator
    from sfm.eval.sets import load_sets
    from sfm.sources import fetch_benchmarks, load_config

    files = fetch_benchmarks(load_config("configs/benchmarks.json", "benchmarks"), token)
    texts = list(benchmark_texts_from_files(files, 50))
    texts += [x["text"] for rows in load_sets(evalsets).values() for x in rows]
    return Decontaminator(texts)


def prepare_data(runs: dict, tokenizer, big: Path, evalsets: Path, hf_user: str | None, token: str | None):
    """Local folder with the packed instruction data: from disk, else the Hub cache, else built (and cached)."""
    from huggingface_hub import hf_hub_download

    from sfm.finetune.sft_data import aya_rows, build_sft_data, special_ids
    from sfm.hub import pull_folder, push_folder

    did = data_id(runs, runs["base_model"])
    local = big / "sftdata" / did
    if (local / "meta.json").exists():
        return local, json.loads((local / "meta.json").read_text(encoding="utf-8"))
    cache_repo = f"{hf_user}/sfm-cpt-data" if hf_user else None
    if cache_repo:
        try:
            got = pull_folder(cache_repo, f"sft/{did}", big / "sftcache", token=token)
        except Exception as e:  # noqa: BLE001
            print(f"[sft-run] no cached instruction data: {type(e).__name__}")
            got = None
        if got is not None and (got / "meta.json").exists():
            local.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(got), local)
            print(f"[sft-run] instruction data {did} downloaded from {cache_repo}")
            return local, json.loads((local / "meta.json").read_text(encoding="utf-8"))
    d = runs["data"]
    files = [
        hf_hub_download(d["aya_repo"], f, repo_type="dataset", revision=d["aya_revision"], token=token)
        for f in d["aya_files"]
    ]
    rows = aya_rows(files)
    print(f"[sft-run] Aya rows: {len(rows):,} Sinhala + English; building {did}")

    def encode(t: str) -> list[int]:
        return tokenizer.encode(t, add_special_tokens=False)

    meta = build_sft_data(
        rows, encode, special_ids(tokenizer), data_config(runs), local, decontam=decontaminator(evalsets, token)
    )
    meta |= {"data_id": did, "aya_repo": d["aya_repo"], "aya_revision": d["aya_revision"]}
    (local / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    if cache_repo:
        push_folder(local, cache_repo, f"sft/{did}", token=token, message=f"SFT data {did}")
    return local, meta


def add_sentencepiece(model_dir: str | Path, base_repo: str, token: str | None) -> None:
    """Copy the base model's tokenizer.model next to the saved tokenizer.json.

    transformers 5 saves only tokenizer.json; llama.cpp's converter reads Gemma's vocabulary from
    tokenizer.model (sfm.export.gguf). The tokenizer is unchanged in Phase 5, so the file is the base's.
    """
    from huggingface_hub import hf_hub_download

    dest = Path(model_dir) / "tokenizer.model"
    if not dest.exists():
        shutil.copy(hf_hub_download(base_repo, "tokenizer.model", token=token), dest)


def _hub_has_model(repo_id: str, token: str | None) -> bool:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    try:
        return api.repo_exists(repo_id) and any(f.endswith(".safetensors") for f in api.list_repo_files(repo_id))
    except Exception:  # noqa: BLE001
        return False


def ensure_merged_base(runs: dict, hf_user: str, token: str | None, big: Path, res: Path) -> str:
    """`<user>/sfm-gemma3-1b-si`: Gemma-3-1B with the Phase 4 main adapter merged in (built once)."""
    from sfm.finetune.sft import merge_adapter, merge_check
    from sfm.hub import push_folder

    repo = f"{hf_user}/{runs['merged_base_repo']}"
    if _hub_has_model(repo, token):
        return repo
    adapter = f"{hf_user}/{runs['cpt_adapter']}"
    out = big / "merged" / runs["merged_base_repo"]
    print(f"[sft-run] merging {adapter} into {runs['base_model']} (CPU, float32)")
    merge_adapter(runs["base_model"], adapter, out, token=token)
    add_sentencepiece(out, runs["base_model"], token)
    check = merge_check(runs["base_model"], adapter, out, MERGE_CHECK_TEXTS, token=token)
    print(f"[sft-run] merge check: {check}")
    if check["max_abs_logit_diff"] > 1e-3 * max(1.0, check["max_abs_logit"]):
        raise RuntimeError(f"merged model differs from base + adapter: {check}")
    (res / "merge").mkdir(parents=True, exist_ok=True)
    (res / "merge" / "cpt-main.json").write_text(json.dumps(check, indent=1), encoding="utf-8")
    push_folder(out, repo, repo_type="model", token=token, message="Gemma-3-1B + CPT main adapter, merged (fp32)")
    shutil.rmtree(out, ignore_errors=True)
    return repo


def _load(repo: str, adapter: str | None, dtype: str, token: str | None):
    from sfm.eval.models import load_causal_lm

    spec = {"name": "x", "repo_id": repo, "dtype": dtype}
    if adapter:
        spec["adapter"] = adapter
    model, tok, _ = load_causal_lm(spec, token=token)
    return model, getattr(tok, "tok", tok)


def score_and_sample(
    start: str,
    adapter: str,
    names: tuple[str, str],
    heldout: Path | None,
    dtype: str,
    token: str | None,
    out: Path,
) -> dict:
    """Answer BPB on each held-out set (skipped when `heldout` is None) and greedy sample answers,
    before and after SFT."""
    from sfm.finetune.cpt_run import _free_gpu
    from sfm.finetune.sft import GENERATION, answer_bpb, generate, load_prompts
    from sfm.finetune.sft_data import load_heldout

    sets = load_heldout(heldout) if heldout else None
    prompts = load_prompts(PROMPTS_FILE)
    scores, samples = {}, {"generation": GENERATION, "prompts": prompts, "answers": {}}
    for name, ad in zip(names, (None, adapter), strict=True):
        model, tok = _load(start, ad, dtype, token)
        if sets is not None:
            scores[name] = {s: answer_bpb(model, tok, rows) for s, rows in sets.items()}
            bpbs = ", ".join(f"{s} {r['bpb']:.4f}" for s, r in scores[name].items())
            print(f"[sft-run] answer BPB {name}: {bpbs}")
        samples["answers"][name] = generate(model, tok, [p["prompt"] for p in prompts], GENERATION["max_new_tokens"])
        del model
        _free_gpu()
    if sets is not None:
        (out / "answer_bpb.json").write_text(json.dumps({"models": scores}, indent=1), encoding="utf-8")
    (out / "samples.json").write_text(json.dumps(samples, indent=1, ensure_ascii=False), encoding="utf-8")
    return {n: {s: round(r["bpb"], 4) for s, r in v.items()} for n, v in scores.items()}


def samples_current(out: Path) -> bool:
    """True when samples.json was written with the current generation settings (DECISIONS.md #76)."""
    from sfm.finetune.sft import GENERATION

    f = out / "samples.json"
    return f.exists() and json.loads(f.read_text(encoding="utf-8")).get("generation") == GENERATION


def scored_before(out: Path, spec_run: dict, runs: dict, hf_user: str, token: str | None) -> bool:
    """True when the run was trained, scored and (for sft-main) merged in an earlier session."""
    tr = out / "train_result.json"
    if not (tr.exists() and json.loads(tr.read_text(encoding="utf-8")).get("finished")):
        return False
    if not all((out / f).exists() for f in ("answer_bpb.json", "samples.json", "comparison.json")):
        return False
    return spec_run["start"] != "cpt-main" or _hub_has_model(f"{hf_user}/{runs['chat_repo']}", token)


def finished_before(out: Path, spec_run: dict, runs: dict, hf_user: str, token: str | None) -> bool:
    """True when the run's results (pulled from the Hub) are complete, so a rerun skips it."""
    return scored_before(out, spec_run, runs, hf_user, token) and samples_current(out)


def run(name: str, hf_user: str, token: str | None, work: str | Path, deadline, runs_file: str = RUNS_FILE) -> dict:
    from sfm.eval import bpb
    from sfm.finetune import cpt_report
    from sfm.finetune.cpt import load_tokenizer, train_cpt
    from sfm.finetune.cpt_run import _free_gpu
    from sfm.finetune.sft import merge_adapter, sft_config
    from sfm.hub import push_folder

    runs = load_runs(runs_file)
    spec_run = runs["runs"][name]
    p = _setup(hf_user, token, work)
    big, res_root, res, results_repo = p["big"], p["res_root"], p["res"], p["results_repo"]

    def push_results(msg: str) -> None:
        patterns = [f"phase5/{name}/**", "phase5/merge/**"]
        push_folder(res_root, results_repo, token=token, message=msg, allow_patterns=patterns)

    out = res / name
    if finished_before(out, spec_run, runs, hf_user, token):
        print(f"[sft-run] {name} finished and scored in an earlier session; nothing to do")
        return {"finished": True, "results_dir": str(out), "earlier_session": True}
    if scored_before(out, spec_run, runs, hf_user, token):
        # trained and scored before; only the sample answers are out of date (DECISIONS.md #76)
        print(f"[sft-run] {name} trained and scored in an earlier session; regenerating the sample answers")
        models = json.loads(Path("configs/models.json").read_text(encoding="utf-8"))["models"]
        dtype = next((m["dtype"] for m in models if m.get("name") == runs["base_name"]), "float32")
        names = (start_name(spec_run, runs), name)
        start = start_repo(spec_run, runs, hf_user)
        score_and_sample(start, f"{hf_user}/sfm-sft-{name}", names, None, dtype, token, out)
        push_results(f"Phase 5 {name}: sample answers regenerated")
        return {"finished": True, "results_dir": str(out), "earlier_session": True, "resampled": True}

    # ---- 1. data, 2. start model
    tokenizer = load_tokenizer(runs["base_model"], token)
    data, meta = prepare_data(runs, tokenizer, big, p["evalsets"], hf_user, token)
    out.mkdir(parents=True, exist_ok=True)
    (out / "data_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    start = (
        ensure_merged_base(runs, hf_user, token, big, res) if spec_run["start"] == "cpt-main" else runs["base_model"]
    )
    sname = start_name(spec_run, runs)

    # ---- 3. training (keeps ~50 minutes for scoring, merging and uploads)
    repo = f"{hf_user}/sfm-sft-{name}"
    cfg = sft_config(runs["train"], start, meta["blocks"], seed=runs["data"]["seed"])
    result = train_cpt(
        cfg,
        data,
        big / "sft" / name,
        tokenizer=tokenizer,
        max_minutes=deadline.remaining_minutes() - 50,
        push_to=repo,
        token=token,
    )
    (out / "train_result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    log = big / "sft" / name / "log.jsonl"
    if log.exists():
        shutil.copy(log, out / "log.jsonl")
    _free_gpu()
    if not result["finished"]:
        push_results(f"Phase 5 {name}: step {result['step']}")
        print(f"[sft-run] NOT FINISHED at step {result['step']}/{result['max_steps']}: run the notebook again")
        return {"finished": False, **result, "results_dir": str(out)}

    # ---- 4. held-out answers, samples, frozen test sets, merged chat model
    local_final = result.get("final_dir")
    adapter = local_final if local_final and Path(local_final).is_dir() else repo
    models = json.loads(Path("configs/models.json").read_text(encoding="utf-8"))["models"]
    dtype = next((m["dtype"] for m in models if m.get("name") == runs["base_name"]), "float32")
    answer = score_and_sample(start, adapter, (sname, name), data / "heldout.jsonl", dtype, token, out)

    spec = {"name": name, "repo_id": start, "dtype": dtype, "adapter": adapter, "adapter_repo": repo, "role": "sft"}
    (out / "model_spec.json").write_text(json.dumps({"models": [spec]}, indent=1), encoding="utf-8")
    bpb_dir = res / "bpb"
    bpb_dir.mkdir(parents=True, exist_ok=True)
    bpb.main(
        ["--models", str(out / "model_spec.json"), "--evalsets", str(p["evalsets"]), "--out", str(bpb_dir)]
        + ["--isolate", "yes", "--push-to", results_repo, "--path-in-repo", "phase5/bpb"]
    )
    ref = res_root / ("phase4" if sname == "cpt-main" else "phase2") / "bpb" / f"bpb_{sname}.json"
    report = None
    if ref.exists():
        shutil.copy(ref, bpb_dir / ref.name)
        report = cpt_report.main(
            ["--bpb-dir", str(bpb_dir), "--base", sname, "--runs", name, "--log", str(out / "log.jsonl")]
            + ["--out", str(out)]
        )
    else:
        print(f"[sft-run] no test-set BPB of {sname} to compare with ({ref})")
    _free_gpu()

    chat_repo = None
    if spec_run["start"] == "cpt-main":
        chat_repo = f"{hf_user}/{runs['chat_repo']}"
        merged = big / "merged" / runs["chat_repo"]
        print(f"[sft-run] merging the SFT adapter into {start} -> {chat_repo}")
        merge_adapter(start, adapter, merged, token=token, chat=True)
        add_sentencepiece(merged, runs["base_model"], token)
        push_folder(merged, chat_repo, repo_type="model", token=token, message=f"{name}: merged chat model (fp32)")
        shutil.rmtree(merged, ignore_errors=True)
    push_results(f"Phase 5 {name}: finished")
    return {
        "finished": True,
        **result,
        "answer_bpb": answer,
        "comparison": report,
        "chat_repo": chat_repo,
        "results_dir": str(out),
    }


def report(hf_user: str, token: str | None, work: str | Path) -> dict | None:
    """Pull every run's Phase 5 results, build the comparison (sfm.finetune.sft_report) and push it."""
    from sfm.finetune import sft_report
    from sfm.hub import pull_folder, push_folder

    work = Path(work)
    results_repo = f"{hf_user}/sfm-results"
    got = pull_folder(results_repo, "phase5", work / "report", token=token)
    if got is None:
        print("[sft-run] no Phase 5 results on the Hub yet")
        return None
    try:
        summary = sft_report.build(got, got / "summary")
    except FileNotFoundError as e:
        print(f"[sft-run] nothing to report yet: {e}")
        return None
    push_folder(
        work / "report", results_repo, token=token, message="Phase 5 summary", allow_patterns=["phase5/summary/**"]
    )
    return summary


# ---- two runs at once, one per GPU (as in Phase 4, DECISIONS.md #65)


def prepare(hf_user: str, token: str | None, work: str | Path, runs_file: str = RUNS_FILE) -> dict:
    """The CPU part, once for both runs (notebook 05a): instruction data and the merged start model."""
    from sfm.finetune.cpt import load_tokenizer
    from sfm.hub import push_folder

    runs = load_runs(runs_file)
    p = _setup(hf_user, token, work)
    _, meta = prepare_data(runs, load_tokenizer(runs["base_model"], token), p["big"], p["evalsets"], hf_user, token)
    merged = None
    if any(r["start"] == "cpt-main" for r in runs["runs"].values()):
        merged = ensure_merged_base(runs, hf_user, token, p["big"], p["res"])
        if (p["res"] / "merge").exists():
            push_folder(
                p["res_root"],
                p["results_repo"],
                token=token,
                message="Phase 5 merge check",
                allow_patterns=["phase5/merge/**"],
            )
    return {"data": meta, "merged_base": merged}


def _prefetch(hf_user: str, token: str | None, work: Path, runs: dict) -> None:
    """Shared downloads once, before the two processes start (prepare() is a no-op after notebook 05a)."""
    from huggingface_hub import snapshot_download

    from sfm.env import ensure_packages

    prepare(hf_user, token, work)
    snapshot_download(runs["base_model"], token=token, allow_patterns=["*.json", "*.safetensors", "*.model"])
    ensure_packages({"peft": "peft>=0.22"})


def child_command(name: str, work: Path, minutes: float, summary: Path) -> list[str]:
    return [
        sys.executable,
        "-m",
        "sfm.finetune.sft_run",
        "--run",
        name,
        "--work",
        str(work),
        "--max-minutes",
        f"{minutes:.1f}",
        "--summary",
        str(summary),
    ]


def run_parallel(
    names: list[str],
    hf_user: str,
    token: str | None,
    work: str | Path,
    deadline,
    runs_file: str = RUNS_FILE,
    n_gpus: int | None = None,
) -> dict[str, dict]:
    """Both SFT runs at the same time, run i on GPU i, each an ordinary `run` in its own process."""
    from sfm.finetune.cpt_run import REPO_ROOT, _ram_gb, _tee, child_env, gpu_count

    runs = load_runs(runs_file)
    if len(names) != 2 or names[0] == names[1] or any(n not in runs["runs"] for n in names):
        raise ValueError(f"run_parallel takes two different runs of {runs_file}, got {names}")
    n = gpu_count() if n_gpus is None else n_gpus
    if n < 2:
        raise RuntimeError(f"{n} GPU(s) visible: set the Kaggle accelerator to GPU T4 x2, or leave RUN2 empty")
    work = Path(work)
    print(f"[sft-run] two runs at once: {names[0]} on GPU 0, {names[1]} on GPU 1; {_ram_gb()}")
    _prefetch(hf_user, token, work, runs)
    minutes = deadline.remaining_minutes() - 2
    procs = []
    for gpu, name in enumerate(names):
        d = work / "parallel" / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "summary.json").unlink(missing_ok=True)
        proc = subprocess.Popen(
            child_command(name, d, minutes, d / "summary.json"),
            env=child_env(gpu, hf_user, token),
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        t = threading.Thread(target=_tee, args=(proc, name, d / "output.log"), daemon=True)
        t.start()
        procs.append((name, proc, d, t))
    summaries = {}
    for name, proc, d, t in procs:
        code = proc.wait()
        t.join()
        f = d / "summary.json"
        if code == 0 and f.exists():
            summaries[name] = json.loads(f.read_text(encoding="utf-8"))
        else:
            print(f"[sft-run] {name} FAILED with exit code {code}; its output is in {d / 'output.log'}")
            summaries[name] = {"finished": False, "error": f"exit code {code}", "results_dir": None}
    return summaries


def main(argv: list[str] | None = None) -> dict:
    """One run in this process (used by run_parallel); secrets come from the environment."""
    from sfm.env import Deadline, get_secret

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--max-minutes", type=float, required=True)
    ap.add_argument("--summary", default=None)
    ap.add_argument("--runs-file", default=RUNS_FILE)
    a = ap.parse_args(argv)
    hf_user = get_secret("HF_USER", required=True)
    token = get_secret("HF_TOKEN")
    summary = run(a.run, hf_user, token, a.work, Deadline(a.max_minutes, margin_minutes=5), runs_file=a.runs_file)
    if a.summary:
        Path(a.summary).write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    return summary


if __name__ == "__main__":
    main()
