"""Rank candidate base models from the Phase 2 BPB results with a rule fixed in advance.

Rule (written before any results existed; see DECISIONS.md):
  1. Score = mean BPB over the Sinhala-relevant sets present for every candidate:
     sinhala, romanized_synth, mixed_synth, romanized_belebele (and romanized_real if present).
     English BPB is reported but not used: it only needs to be retained, not maximised.
  2. Only role == "candidate" models are eligible (they all fit QLoRA on one T4).
  3. Choose the smallest model whose score is within 3% of the best score. Free compute
     makes a smaller model worth more: more CPT tokens per GPU hour.
SinLlama and Llama-3-8B are shown for reference only.

    python -m sfm.eval.select_base --bpb-dir work/results/bpb --tokeval work/results/tokenizer_eval.json \
        --out work/results/selection.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SCORE_SETS = ("sinhala", "romanized_synth", "mixed_synth", "romanized_belebele", "romanized_real")
TOLERANCE = 0.03


def load_results(bpb_dir: str | Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(bpb_dir).glob("bpb_*.json"))]


def expected_candidates(models_json: str | Path) -> list[str]:
    specs = json.loads(Path(models_json).read_text(encoding="utf-8"))["models"]
    return [s["name"] for s in specs if s.get("role") == "candidate" and s.get("enabled", True)]


def rank(results: list[dict], tokeval: list[dict] | None = None, expected: list[str] | None = None) -> dict:
    """Apply the rule. With `expected`, the choice is final only if every expected candidate has a result."""
    ok = [r for r in results if "sets" in r and all(s["finite"] for s in r["sets"].values())]
    cands = [r for r in ok if r["spec"].get("role") == "candidate"]
    if not cands:
        raise ValueError("no candidate results")
    common = [s for s in SCORE_SETS if all(s in r["sets"] for r in cands)]
    fert = {}
    for row in tokeval or []:
        if row["set"] == "sinhala":
            fert[row["tokenizer"]] = row["tokens_per_word"]
    table = []
    for r in ok:
        sets = r["sets"]
        score = sum(sets[s]["bpb"] for s in common) / len(common) if all(s in sets for s in common) else None
        table.append(
            {
                "model": r["model"],
                "role": r["spec"].get("role"),
                "params_m": round(r["load"]["params"] / 1e6),
                "dtype": r["load"]["dtype"],
                "score": score,
                "bpb": {s: sets[s]["bpb"] for s in sets},
                "sinhala_tokens_per_word": fert.get(r["model"]),
            }
        )
    best = min(t["score"] for t in table if t["role"] == "candidate")
    eligible = [t for t in table if t["role"] == "candidate" and t["score"] <= best * (1 + TOLERANCE)]
    chosen = min(eligible, key=lambda t: (t["params_m"], t["score"]))
    have = {t["model"] for t in table if t["role"] == "candidate"}
    missing = [m for m in (expected or []) if m not in have]
    return {
        "score_sets": common,
        "best_score": best,
        "tolerance": TOLERANCE,
        "chosen": chosen["model"],
        "complete": not missing,
        "missing": missing,
        "table": table,
    }


def to_markdown(sel: dict) -> str:
    sets = list(dict.fromkeys(s for t in sel["table"] for s in t["bpb"]))
    lines = [
        f"Score = mean BPB over {', '.join(sel['score_sets'])}. Rule: smallest candidate within "
        f"{sel['tolerance']:.0%} of the best score ({sel['best_score']:.4f}).",
        "",
        (
            f"**Chosen base model: {sel['chosen']}**"
            if sel.get("complete", True)
            else f"**PROVISIONAL, do not use: no results yet for {', '.join(sel['missing'])}.** "
            f"Best so far: {sel['chosen']}. Rerun the notebook to score the missing models."
        ),
        "",
        "| model | role | params (M) | weights | score | " + " | ".join(sets) + " | Sinhala tokens/word |",
        "| --- | --- | ---: | --- | ---: | " + " | ".join("---:" for _ in sets) + " | ---: |",
    ]
    for t in sorted(sel["table"], key=lambda t: (t["score"] is None, t["score"] or 0)):
        score = f"{t['score']:.4f}" if t["score"] is not None else ""
        fert = f"{t['sinhala_tokens_per_word']:.2f}" if t["sinhala_tokens_per_word"] else ""
        cells = " | ".join(f"{t['bpb'][s]:.4f}" if s in t["bpb"] else "" for s in sets)
        lines.append(f"| {t['model']} | {t['role']} | {t['params_m']:,} | {t['dtype']} | {score} | {cells} | {fert} |")
    return "\n".join(lines) + "\n"


def subset_table(results: list[dict]) -> str:
    """BPB of every model on the first n texts of each set, n = the fewest texts any model was scored on.

    The 8B reference models are scored on 500 texts per set to save GPU time; the per-text NLL and
    byte counts stored in each result let every other model be rescored on exactly those texts.
    """
    import math

    ok = [r for r in results if "sets" in r and all("per_text_nll" in s for s in r["sets"].values())]
    sets = list(dict.fromkeys(s for r in ok for s in r["sets"]))
    n = {s: min(len(r["sets"][s]["per_text_nll"]) for r in ok if s in r["sets"]) for s in sets}
    full = {s: max(len(r["sets"][s]["per_text_nll"]) for r in ok if s in r["sets"]) for s in sets}
    if all(n[s] == full[s] for s in sets):
        return ""
    lines = [
        "",
        "### All models on the same texts",
        "",
        "Some models were scored on fewer texts (8B references: 500 per set). Here every model is scored on the "
        "first " + ", ".join(f"{n[s]} {s}" for s in sets) + " texts, recomputed from the stored per-text "
        "values. The choice above does not use this table.",
        "",
        "| model | role | " + " | ".join(sets) + " |",
        "| --- | --- | " + " | ".join("---:" for _ in sets) + " |",
    ]
    rows = []
    for r in ok:
        cells = []
        for s in sets:
            if s not in r["sets"]:
                cells.append(None)
                continue
            st = r["sets"][s]
            nll, nb = sum(st["per_text_nll"][: n[s]]), sum(st["per_text_bytes"][: n[s]])
            cells.append(nll / (math.log(2) * nb))
        rows.append((r["model"], r["spec"].get("role"), cells))
    for model, role, cells in sorted(rows, key=lambda x: x[2][0] if x[2][0] is not None else 9):
        lines.append(f"| {model} | {role} | " + " | ".join(f"{c:.4f}" if c is not None else "" for c in cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bpb-dir", required=True)
    p.add_argument("--tokeval", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--models", default="configs/models.json", help="candidates that must all be scored")
    a = p.parse_args(argv)
    tokeval = (
        json.loads(Path(a.tokeval).read_text(encoding="utf-8")) if a.tokeval and Path(a.tokeval).exists() else None
    )
    expected = expected_candidates(a.models) if Path(a.models).exists() else None
    results = load_results(a.bpb_dir)
    sel = rank(results, tokeval, expected)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    md = to_markdown(sel) + subset_table(results)
    out.write_text(md, encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(sel, indent=1), encoding="utf-8")
    print(md)
    return sel


if __name__ == "__main__":
    main()
