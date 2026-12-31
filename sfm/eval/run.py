"""Phase 6 evaluation: `python -m sfm.eval.run {mc,translate,realrom,report}`.

  mc         multiple-choice accuracy (Belebele sin_Sinh / sin_Latn / eng_Latn, SinhalaMMLU), sfm.eval.mc
  translate  FLORES+ English <-> Sinhala, chrF++, sfm.eval.translate
  realrom    BPB on real Romanized text and the same texts in Sinhala script, sfm.eval.realrom
  report     tables, comparisons with paired bootstrap CIs, chart -> <results>/phase6/summary

Results go to `<work>/results/phase6/` and, after every finished model x task, to the Hub dataset
`<HF_USER>/sfm-results` under `phase6/`. A rerun pulls them first and skips finished files, so a
session cut short loses at most the task in progress. `mc` and `translate` with two GPUs run two
child processes (one per GPU), each with half of the models.

    python -m sfm.eval.run mc --suite mc_week1 --work /kaggle/working --max-minutes 300
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
from pathlib import Path

MODELS_FILE = "configs/eval_models.json"
BENCH = {
    "belebele": ("facebook/belebele", "c8e56b6fb6e58e7000e648ffb8828375ac7c059b"),
    "flores_plus": ("openlanguagedata/flores_plus", "678db6d442be1fba659c835c24dffb50e079ce38"),
    "sinhala_mmlu": ("naist-nlp/SinhalaMMLU", "f59f5551d6e8036edee7765997e15e6a003ea4b0"),
}
FLORES_FILES = ["dev/eng_Latn.jsonl", "dev/sin_Sinh.jsonl", "devtest/eng_Latn.jsonl", "devtest/sin_Sinh.jsonl"]
CHANCE = 0.25
MODEL_ORDER = ["gemma-3-1b-pt", "cpt-main", "sft-gemma", "sft-main", "llama-3-8b", "sinllama", "sinhalagpt"]
# (a, b): b - a is reported with a paired bootstrap CI when both results exist
PAIRS = [
    ("gemma-3-1b-pt", "cpt-main"),  # continued pretraining
    ("sft-gemma", "sft-main"),  # continued pretraining, after the same SFT
    ("cpt-main", "sft-main"),  # SFT on the CPT model
    ("gemma-3-1b-pt", "sft-gemma"),  # SFT on plain Gemma
    ("llama-3-8b", "sinllama"),  # what SinLlama adds over its base
    ("sinllama", "cpt-main"),
    ("llama-3-8b", "cpt-main"),
    ("sinhalagpt", "cpt-main"),
]
REALROM_PAIRS = [
    ("gemma-3-1b-pt", "cpt-main"),
    ("cpt-abl-ro0", "cpt-abl-ro10"),  # synthetic Romanized share 0% -> 10% / 15% / 20%
    ("cpt-abl-ro0", "cpt-abl-base"),
    ("cpt-abl-ro0", "cpt-abl-ro20"),
    ("cpt-abl-base", "cpt-abl-base-s2"),  # seed noise
    ("sft-gemma", "sft-main"),
    # added after the first 06a run, descriptive (DECISIONS #89)
    ("cpt-abl-ro10", "cpt-abl-base"),  # each step of the Romanized share
    ("cpt-abl-base", "cpt-abl-ro20"),
    ("cpt-abl-base", "cpt-main"),  # 20M -> 100M training tokens, same mix
    ("cpt-main", "sft-main"),
    ("gemma-3-1b-pt", "sft-gemma"),
]
REALROM_ORDER = [
    "gemma-3-1b-pt", "cpt-abl-ro0", "cpt-abl-ro10", "cpt-abl-base", "cpt-abl-base-s2", "cpt-abl-ro20",
    "cpt-main", "sft-gemma", "sft-main",
]  # fmt: skip
TASK_LABEL = {
    "belebele_sin_Sinh": "Belebele, Sinhala script",
    "belebele_sin_Latn": "Belebele, Romanized",
    "belebele_eng_Latn": "Belebele, English",
    "sinhala_mmlu": "SinhalaMMLU (easy)",
}


# ---------------------------------------------------------------- models and data


def load_specs(hf_user: str, path: str | Path = MODELS_FILE) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    specs = {}
    for name, s in cfg["models"].items():
        s = {k: (v.replace("{hf_user}", hf_user) if isinstance(v, str) else v) for k, v in s.items()}
        specs[name] = {"name": name, **s}
    return {"models": specs, "suites": cfg["suites"]}


def resolve(names: list[str] | None, suite: str | None, cfg: dict) -> list[dict]:
    names = list(names or []) + (cfg["suites"][suite] if suite else [])
    unknown = [n for n in names if n not in cfg["models"]]
    if unknown or not names:
        raise ValueError(f"unknown or no models: {unknown or names}; see {MODELS_FILE}")
    return [cfg["models"][n] for n in dict.fromkeys(names)]


def fetch_benchmarks(
    dest: str | Path, token: str | None, which: tuple[str, ...] = ("belebele", "sinhala_mmlu")
) -> Path:
    """Download the pinned benchmark files into dest/<name>/."""
    from huggingface_hub import snapshot_download

    dest = Path(dest)
    patterns = {
        "belebele": ["data/sin_Sinh.jsonl", "data/sin_Latn.jsonl", "data/eng_Latn.jsonl"],
        "sinhala_mmlu": ["TEST/**/*.json"],
        "flores_plus": FLORES_FILES,
    }
    for name in which:
        repo, rev = BENCH[name]
        snapshot_download(
            repo, repo_type="dataset", revision=rev, local_dir=dest / name, allow_patterns=patterns[name], token=token
        )
    return dest


def mc_items(data: Path, task: str) -> list[dict]:
    from sfm.eval import mc

    if task == mc.MMLU_SET:
        return mc.load_mmlu(sorted((data / "sinhala_mmlu" / "TEST").rglob("*.json")))
    return mc.load_belebele(data / "belebele" / mc.BELEBELE_FILES[task], task)


# ---------------------------------------------------------------- Hub sync


def _paths(work: str | Path) -> dict:
    work = Path(work)
    res = work / "results" / "phase6"
    return {"work": work, "res_root": work / "results", "res": res, "data": work / "benchmarks"}


def pull_results(hf_user: str, token: str | None, work: str | Path) -> None:
    from sfm.hub import pull_folder

    try:
        pull_folder(f"{hf_user}/sfm-results", "phase6", _paths(work)["res_root"], token=token)
    except Exception as e:  # noqa: BLE001  (first run: nothing there yet)
        print(f"[eval] nothing pulled from {hf_user}/sfm-results/phase6: {type(e).__name__}")


def push_file(path: Path, hf_user: str | None, token: str | None, work: str | Path, message: str) -> None:
    if not hf_user:
        return
    from sfm.hub import push_folder

    root = _paths(work)["res_root"]
    push_folder(
        root, f"{hf_user}/sfm-results", token=token, message=message, allow_patterns=[path.relative_to(root).as_posix()]
    )


def _write(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------- mc / translate (GPU)


def todo(specs: list[dict], tasks: list[str], res: Path, kind: str) -> list[tuple[dict, list[str]]]:
    """(spec, tasks without a result file) for every model with something left to do."""
    out = []
    for s in specs:
        left = [t for t in tasks if not (res / kind / s["name"] / f"{t}.json").exists()]
        if left:
            out.append((s, left))
    return out


def run_models(
    kind: str,
    specs: list[dict],
    tasks: list[str],
    work: str | Path,
    deadline,
    hf_user: str | None,
    token: str | None,
    score=None,
) -> dict:
    """Score `tasks` for each model in this process; one result file per model x task, pushed at once.

    `score(model, tok, info, task) -> dict` defaults to the real scorer of `kind` ("mc" or "translate").
    """
    p = _paths(work)
    score = score or _scorer(kind, p["data"])
    status = {}
    for spec, left in todo(specs, tasks, p["res"], kind):
        if deadline.should_stop():
            status[spec["name"]] = {"done": False, "left": left, "reason": "time"}
            continue
        from sfm.eval.models import load_causal_lm

        print(f"[eval] {kind} {spec['name']}: loading; tasks {left}", flush=True)
        try:
            model, tok, info = load_causal_lm(spec, token)
        except Exception as e:  # noqa: BLE001  (gated / missing: record and go on)
            status[spec["name"]] = {"done": False, "left": left, "error": f"{type(e).__name__}: {str(e)[:300]}"}
            print(f"[eval] {spec['name']}: FAILED to load: {status[spec['name']]['error']}", flush=True)
            continue
        done = []
        for task in left:
            if deadline.should_stop():
                break
            r = score(model, tok, info, task)
            r |= {"model": spec["name"], "task": task, "spec": spec, "load": info}
            path = p["res"] / kind / spec["name"] / f"{task}.json"
            _write(path, r)
            push_file(path, hf_user, token, work, f"Phase 6 {kind}: {spec['name']} {task}")
            headline = r.get("acc_byte", r.get("chrf++"))
            print(
                f"[eval] {kind} {spec['name']:<16} {task:<20} {headline} ({r.get('seconds')}s, {r.get('method', '')})"
            )
            done.append(task)
        status[spec["name"]] = {"done": len(done) == len(left), "left": [t for t in left if t not in done]}
        del model
        _free()
    return status


def _scorer(kind: str, data: Path):
    if kind == "mc":
        from sfm.eval import mc

        cache: dict[str, list[dict]] = {}

        def score(model, tok, info, task):
            if task not in cache:
                cache[task] = mc_items(data, task)
            r = mc.evaluate(model, tok, info, cache[task])
            return r

        return score
    if kind == "translate":
        from sfm.eval import translate as tr

        f = data / "flores_plus"
        dev = (tr.load_flores(f / "dev/eng_Latn.jsonl"), tr.load_flores(f / "dev/sin_Sinh.jsonl"))
        test = (tr.load_flores(f / "devtest/eng_Latn.jsonl"), tr.load_flores(f / "devtest/sin_Sinh.jsonl"))
        sents, shots = tr.pick_sentences(*test), tr.pick_shots(*dev)
        return lambda model, tok, info, task: tr.evaluate(model, tok, info, sents, shots, task)
    raise ValueError(kind)


def _free() -> None:
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def split_models(names: list[str], n: int) -> list[list[str]]:
    """Round-robin split, so each GPU gets a similar share of the models."""
    return [names[i::n] for i in range(n) if names[i::n]]


def run_parallel(
    kind: str, names: list[str], tasks: list[str], work: str | Path, deadline, hf_user: str, token: str | None
) -> dict:
    """One child process per GPU (`python -m sfm.eval.run <kind> --models ...`), output prefixed [gpuN]."""
    from sfm.finetune.cpt_run import _tee, child_env

    work = Path(work)
    groups = split_models(names, 2)
    minutes = deadline.remaining_minutes() - 2
    procs = []
    for gpu, group in enumerate(groups):
        d = work / "parallel" / f"eval-gpu{gpu}"
        d.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "sfm.eval.run", kind, "--models", *group, "--tasks", *tasks]
        cmd += ["--work", str(work), "--max-minutes", f"{minutes:.1f}", "--gpus", "1"]
        cmd += ["--status", str(d / "status.json"), "--no-pull"]
        proc = subprocess.Popen(
            cmd,
            env=child_env(gpu, hf_user, token),
            cwd=Path(__file__).resolve().parents[2],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        t = threading.Thread(target=_tee, args=(proc, f"gpu{gpu}", d / "output.log"), daemon=True)
        t.start()
        procs.append((proc, t, d, group))
    status = {}
    for proc, t, d, group in procs:
        code = proc.wait()
        t.join()
        f = d / "status.json"
        if code == 0 and f.exists():
            status |= json.loads(f.read_text(encoding="utf-8"))
        else:
            status |= {n: {"done": False, "error": f"exit code {code}, see {d / 'output.log'}"} for n in group}
    return status


# sacrebleu and its own dependencies ({import name: pip requirement}): the notebooks install the
# requirements with --no-deps, so Kaggle had sacrebleu without portalocker (DECISIONS #87)
SACREBLEU_DEPS = {
    "sacrebleu": "sacrebleu>=2.4",
    "portalocker": "portalocker",
    "regex": "regex",
    "tabulate": "tabulate",
    "colorama": "colorama",
    "lxml": "lxml",
}


def require_sacrebleu() -> None:
    """Install what sacrebleu needs and import it now, before any model is loaded or corpus scanned."""
    from sfm.env import ensure_packages

    ensure_packages(SACREBLEU_DEPS)
    import sacrebleu.metrics  # noqa: F401


def run(
    kind: str,
    models: list[str] | None,
    suite: str | None,
    tasks: list[str] | None,
    hf_user: str,
    token: str | None,
    work: str | Path,
    deadline,
    gpus: int | None = None,
    pull: bool = True,
) -> dict:
    """Everything a notebook cell needs: pull results, fetch data, score (on 1 or 2 GPUs)."""
    from sfm.eval import mc, translate

    if kind == "translate":
        require_sacrebleu()
    cfg = load_specs(hf_user)
    specs = resolve(models, suite, cfg)
    tasks = tasks or (list(mc.TASKS) if kind == "mc" else list(translate.DIRECTIONS))
    p = _paths(work)
    if pull:  # child processes skip both: the parent has done them
        pull_results(hf_user, token, work)
        fetch_benchmarks(p["data"], token, ("belebele", "sinhala_mmlu") if kind == "mc" else ("flores_plus",))
    left = todo(specs, tasks, p["res"], kind)
    if pull and any(s.get("dtype") == "4bit" or s.get("adapter") for s, _ in left):
        from sfm.env import ensure_packages

        ensure_packages({"bitsandbytes": "bitsandbytes>=0.46.1", "peft": "peft>=0.13"})
    if not left:
        print(f"[eval] {kind}: every model x task already has a result")
        return {s["name"]: {"done": True, "left": []} for s in specs}
    if gpus is None:
        from sfm.finetune.cpt_run import gpu_count

        gpus = gpu_count()
    if gpus >= 2 and len(left) >= 2:
        return run_parallel(kind, [s["name"] for s, _ in left], tasks, work, deadline, hf_user, token)
    return run_models(kind, [s for s, _ in left], tasks, work, deadline, hf_user, token)


# ---------------------------------------------------------------- realrom (CPU)


def realrom(hf_user: str, token: str | None, work: str | Path, models: list[str] | None = None, n: int = 1000) -> dict:
    """Build the real Romanized sets (once), score them with sfm.eval.bpb on this machine, push."""
    from huggingface_hub import hf_hub_download, snapshot_download

    from sfm.eval import bpb
    from sfm.eval import realrom as rr
    from sfm.finetune.cpt_run import scratch_dir
    from sfm.hub import push_folder
    from sfm.tokenizer import iter_parquet_texts

    require_sacrebleu()  # the romanizer agreement needs it, after the corpus scan (about 7 minutes)
    p = _paths(work)
    pull_results(hf_user, token, work)
    out = p["res"] / "realrom"
    sets_dir = out / "sets"
    if not (sets_dir / "manifest.json").exists():
        csv_path = hf_hub_download(rr.REPO, "test.csv", repo_type="dataset", revision=rr.REVISION, token=token)
        corpus = scratch_dir(p["work"]) / "corpus"
        snapshot_download(
            f"{hf_user}/sfm-corpus-si",
            repo_type="dataset",
            local_dir=corpus,
            allow_patterns=["data/train/*"],
            token=token,
        )
        m = rr.build(csv_path, sets_dir, iter_parquet_texts(str(corpus / "data/train/*.parquet")), n=n, workers=4)
        print(f"[eval] realrom sets: {json.dumps(m['sources'])}; romanizer chrF {m['romanizer_agreement']['chrf']}")
        push_folder(
            p["res_root"],
            f"{hf_user}/sfm-results",
            token=token,
            message="Phase 6 real Romanized sets",
            allow_patterns=["phase6/realrom/sets/*"],
        )
    cfg = load_specs(hf_user)
    specs = resolve(models, None if models else "realrom", cfg)
    models_file = out / "models.json"
    models_file.write_text(json.dumps({"models": specs}, indent=1), encoding="utf-8")
    bpb.main(
        ["--models", str(models_file), "--evalsets", str(sets_dir), "--out", str(out / "bpb"), "--isolate", "no"]
        + ["--push-to", f"{hf_user}/sfm-results", "--path-in-repo", "phase6/realrom/bpb"]
    )
    return {"sets": str(sets_dir), "bpb": str(out / "bpb")}


# ---------------------------------------------------------------- report (CPU, seconds)


def _rank(name: str) -> tuple[int, str]:
    return (MODEL_ORDER.index(name) if name in MODEL_ORDER else len(MODEL_ORDER), name)


def _load_tree(res: Path, kind: str) -> dict[str, dict[str, dict]]:
    """{task: {model: result}}, models in MODEL_ORDER (then by name)."""
    out: dict[str, dict[str, dict]] = {}
    files = sorted((res / kind).glob("*/*.json"), key=lambda f: _rank(f.parent.name))
    for f in files:
        r = json.loads(f.read_text(encoding="utf-8"))
        out.setdefault(r["task"], {})[r["model"]] = r
    return out


def majority_rate(rows: list[dict]) -> float:
    from collections import Counter

    c = Counter(r["answer"] for r in rows)
    return round(max(c.values()) / len(rows), 4) if rows else 0.0


def option_length_rates(rows: list[dict]) -> dict:
    """Accuracy of always choosing the longest or the shortest option (UTF-8 bytes; ties -> lowest number).

    Added after the first run (DECISIONS #84): not a pre-registered reference line.
    """
    if not rows:
        return {"longest": 0.0, "shortest": 0.0}
    longest = sum(max(range(len(r["n_bytes"])), key=lambda i: (r["n_bytes"][i], -i)) == r["answer"] for r in rows)
    shortest = sum(min(range(len(r["n_bytes"])), key=lambda i: (r["n_bytes"][i], i)) == r["answer"] for r in rows)
    return {"longest": round(longest / len(rows), 4), "shortest": round(shortest / len(rows), 4)}


def prediction_share(rows: list[dict], norm: str = "byte") -> list[float]:
    """Share of the items on which each option number is the model's prediction (position bias)."""
    from sfm.eval import mc

    counts = [0, 0, 0, 0]
    for r in rows:
        counts[mc.pick(r["logprob"], r["n_bytes"], norm)] += 1
    return [round(c / len(rows), 4) for c in counts] if rows else counts


def mc_tables(tree: dict) -> dict:
    from sfm.eval import mc
    from sfm.eval.stats import bootstrap_mean, paired_mean_delta

    out = {}
    for task in [t for t in mc.TASKS if t in tree]:
        res = tree[task]
        any_rows = next(iter(res.values()))["rows"]
        t = {"chance": CHANCE, "majority": majority_rate(any_rows), **option_length_rates(any_rows)}
        t["best_simple"] = max(t["majority"], t["longest"], t["shortest"])
        t["models"], t["pairs"] = {}, []
        for name, r in res.items():
            t["models"][name] = {
                "acc_byte": bootstrap_mean(mc.correct(r["rows"], "byte")),
                "acc_sum": bootstrap_mean(mc.correct(r["rows"], "sum")),
                "pred_share": prediction_share(r["rows"]),
                "method": r.get("method"),
            }
        for a, b in PAIRS:
            if a in res and b in res and [x["id"] for x in res[a]["rows"]] == [x["id"] for x in res[b]["rows"]]:
                d = paired_mean_delta(mc.correct(res[a]["rows"]), mc.correct(res[b]["rows"]))
                t["pairs"].append({"a_name": a, "b_name": b, **d})
        out[task] = t
    return out


def translate_tables(tree: dict) -> dict:
    from sfm.eval.translate import paired_chrf_delta

    out = {}
    for task, res in tree.items():
        t = {"models": {n: {"chrf++": r["chrf++"], "ci": r["ci"], "n": r["n"]} for n, r in res.items()}, "pairs": []}
        for a, b in PAIRS:
            if a in res and b in res:
                refs = [x["ref"] for x in res[a]["rows"]]
                d = paired_chrf_delta([x["hyp"] for x in res[a]["rows"]], [x["hyp"] for x in res[b]["rows"]], refs)
                t["pairs"].append({"a_name": a, "b_name": b, **d})
        out[task] = t
    return out


def _load_realrom(bpb_dir: Path) -> dict[str, dict]:
    """{model: result}, in REALROM_ORDER (then by name); failed runs left out."""
    results = {}
    for f in sorted(bpb_dir.glob("bpb_*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        if "error" not in r:
            results[r["model"]] = r
    rank = {m: i for i, m in enumerate(REALROM_ORDER)}
    return dict(sorted(results.items(), key=lambda kv: (rank.get(kv[0], len(rank)), kv[0])))


def script_gap_table(bpb_dir: Path) -> dict:
    """Per model: total bits for the texts as typed in Roman letters / for the same texts in Sinhala script.

    Added after the first 06a run (DECISIONS #89). Both sets hold the same texts in the same order, so
    the ratio is paired over texts; above 1 means the model needs more bits for the Romanized form.
    """
    from sfm.eval.stats import total_nll_ratio

    out = {}
    for m, r in _load_realrom(bpb_dir).items():
        rom, sin = r["sets"].get("real_romanized"), r["sets"].get("real_romanized_sinhala")
        if rom and sin:
            out[m] = total_nll_ratio(sin["per_text_nll"], rom["per_text_nll"])
    return out


def realrom_tables(bpb_dir: Path) -> dict:
    from sfm.eval.stats import paired_bpb_delta

    results = _load_realrom(bpb_dir)
    out = {}
    for s in ("real_romanized", "real_romanized_sinhala"):
        t = {"models": {m: round(r["sets"][s]["bpb"], 4) for m, r in results.items() if s in r["sets"]}, "pairs": []}
        for a, b in REALROM_PAIRS:
            if a in results and b in results and s in results[a]["sets"] and s in results[b]["sets"]:
                ra, rb = results[a]["sets"][s], results[b]["sets"][s]
                d = paired_bpb_delta(ra["per_text_nll"], ra["per_text_bytes"], rb["per_text_nll"], rb["per_text_bytes"])
                t["pairs"].append({"a_name": a, "b_name": b, **d})
        if t["models"]:
            out[s] = t
    return out


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.1f}"


def tables_md(summary: dict) -> str:
    lines = ["# Phase 6 results", ""]
    if summary["mc"]:
        lines += [
            "## Multiple choice, zero-shot, accuracy % (95% CI)",
            "",
            "Primary: the option with the highest log-likelihood per byte. Chance is 25%.",
            "Simple rules that use no model: always the most common answer (pre-registered), and always",
            "the longest or the shortest option (added after the first run, DECISIONS #84).",
            "",
        ]
        for task, t in summary["mc"].items():
            lines += [
                f"### {TASK_LABEL[task]} (n = {next(iter(t['models'].values()))['acc_byte']['n']})",
                "",
                f"Simple rules: most common answer {_pct(t['majority'])}%, longest option {_pct(t['longest'])}%, "
                f"shortest option {_pct(t['shortest'])}%.",
                "",
                "| model | accuracy (per byte) | 95% CI | accuracy (total) |",
                "|---|---:|---|---:|",
            ]
            for m, v in t["models"].items():
                a = v["acc_byte"]
                lines.append(
                    f"| {m} | {_pct(a['mean'])} | {_pct(a['ci'][0])} to {_pct(a['ci'][1])} | {_pct(v['acc_sum']['mean'])} |"
                )
            if t["pairs"]:
                lines += ["", "| comparison | difference (points) | 95% CI |", "|---|---:|---|"]
                for d in t["pairs"]:
                    lines.append(
                        f"| {d['b_name']} vs {d['a_name']} | {100 * d['delta']:+.1f} | {100 * d['ci'][0]:+.1f} to {100 * d['ci'][1]:+.1f} |"
                    )
            lines.append("")
    if summary["realrom"]:
        lines += ["## Real Romanized text: bits per byte (lower is better)", ""]
        for s, t in summary["realrom"].items():
            lines += [f"### {s}", "", "| model | BPB |", "|---|---:|"] + [
                f"| {m} | {v:.4f} |" for m, v in t["models"].items()
            ]
            if t["pairs"]:
                lines += ["", "| comparison | relative change | 95% CI of the BPB difference |", "|---|---:|---|"]
                for d in t["pairs"]:
                    lines.append(
                        f"| {d['b_name']} vs {d['a_name']} | {100 * d['rel_delta']:+.1f}% | {d['ci'][0]:+.4f} to {d['ci'][1]:+.4f} |"
                    )
            lines.append("")
    if summary.get("script_gap"):
        lines += [
            "### Romanized vs Sinhala script, the same texts",
            "",
            "Extra total bits a model needs for the texts as typed in Roman letters, compared with the same",
            "texts in Sinhala script (paired over texts; added after the first run, DECISIONS #89).",
            "",
            "| model | extra bits | 95% CI |",
            "|---|---:|---|",
        ]
        for m, g in summary["script_gap"].items():
            lo, hi = (100 * (x - 1) for x in g["ci"])
            lines.append(f"| {m} | {100 * (g['ratio'] - 1):+.1f}% | {lo:+.1f}% to {hi:+.1f}% |")
        lines.append("")
    if summary["translate"]:
        lines += ["## FLORES+ translation, chrF++ (95% CI)", ""]
        for task, t in summary["translate"].items():
            lines += [f"### {task}", "", "| model | chrF++ | 95% CI |", "|---|---:|---|"]
            lines += [
                f"| {m} | {v['chrf++']:.1f} | {v['ci'][0]:.1f} to {v['ci'][1]:.1f} |" for m, v in t["models"].items()
            ]
            if t["pairs"]:
                lines += ["", "| comparison | difference | 95% CI |", "|---|---:|---|"]
                lines += [
                    f"| {d['b_name']} vs {d['a_name']} | {d['delta']:+.1f} | {d['ci'][0]:+.1f} to {d['ci'][1]:+.1f} |"
                    for d in t["pairs"]
                ]
            lines.append("")
    return "\n".join(lines)


def plot_mc(mc_summary: dict, path: Path) -> None:
    """One panel per task: accuracy with its 95% CI, the chance line and the most-common-answer line."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from sfm.corpus_report import BLUE, GRID, INK, INK2

    tasks = list(mc_summary)
    n_models = max(len(t["models"]) for t in mc_summary.values())
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.4 * len(tasks), 0.5 * n_models + 1.8), squeeze=False)
    for ax, task in zip(axes[0], tasks, strict=True):
        t = mc_summary[task]
        names = list(t["models"])
        y = list(range(len(names)))[::-1]  # first model on top
        acc = [100 * t["models"][m]["acc_byte"]["mean"] for m in names]
        lo = [a - 100 * t["models"][m]["acc_byte"]["ci"][0] for a, m in zip(acc, names, strict=True)]
        hi = [100 * t["models"][m]["acc_byte"]["ci"][1] - a for a, m in zip(acc, names, strict=True)]
        ax.barh(y, acc, height=0.6, color=BLUE, xerr=[lo, hi], error_kw={"ecolor": INK2, "lw": 1, "capsize": 2})
        ax.axvline(100 * CHANCE, color=INK, lw=1, ls="--")
        ax.axvline(100 * t["best_simple"], color=INK2, lw=1, ls=":")
        ax.set_yticks(y, names, fontsize=9, color=INK)
        ax.set_xlim(0, max(acc + [40]) * 1.2)
        ax.set_title(TASK_LABEL[task], fontsize=10, color=INK, loc="left")
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.set_xlabel("accuracy %", fontsize=8.5, color=INK2)
    fig.suptitle(
        "Phase 6: zero-shot multiple-choice accuracy with 95% CIs\n"
        "dashed line: chance (25%); dotted line: the best simple rule (most common answer, longest or shortest option)",
        x=0.01,
        ha="left",
        fontsize=11,
        color=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def report(results_dir: str | Path) -> dict:
    """Read <results_dir>/phase6/**, write <results_dir>/phase6/summary/{summary.json,tables.md,mc_accuracy.png}."""
    res = Path(results_dir) / "phase6"
    summary = {
        "mc": mc_tables(_load_tree(res, "mc")),
        "translate": translate_tables(_load_tree(res, "translate")),
        "realrom": realrom_tables(res / "realrom" / "bpb"),
        "script_gap": script_gap_table(res / "realrom" / "bpb"),
    }
    out = res / "summary"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (out / "tables.md").write_text(tables_md(summary), encoding="utf-8")
    if summary["mc"]:
        plot_mc(summary["mc"], out / "mc_accuracy.png")
    return summary


# ---------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> dict:
    from sfm.env import Deadline, get_secret

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["mc", "translate", "realrom", "report"])
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--suite", default=None)
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--work", default=".")
    ap.add_argument("--max-minutes", type=float, default=660)
    ap.add_argument("--gpus", type=int, default=None)
    ap.add_argument("--status", default=None, help="write the per-model status JSON here")
    ap.add_argument("--no-pull", action="store_true", help="child process: no Hub pull, no download")
    a = ap.parse_args(argv)
    if a.kind == "report":
        return report(Path(a.work) / "results")
    hf_user = get_secret("HF_USER", required=True)
    token = get_secret("HF_TOKEN")
    if a.kind == "realrom":
        return realrom(hf_user, token, a.work, a.models)
    deadline = Deadline(a.max_minutes, margin_minutes=5)
    status = run(a.kind, a.models, a.suite, a.tasks, hf_user, token, a.work, deadline, a.gpus, pull=not a.no_pull)
    if a.status:
        Path(a.status).write_text(json.dumps(status, indent=1), encoding="utf-8")
    return status


if __name__ == "__main__":
    main()
