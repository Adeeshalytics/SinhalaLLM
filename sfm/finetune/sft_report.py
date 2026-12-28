"""Phase 5 report: the SFT runs compared on held-out instruction answers, plus the test-set check.

    python -m sfm.finetune.sft_report --results research/results/phase5 --out research/results/phase5/summary

Inputs, written by sfm.finetune.sft_run for each run:
  <run>/answer_bpb.json   answer BPB of the start model and the tuned model on each held-out set,
                          with per-answer NLL and bytes;
  <run>/comparison.json   BPB on the frozen test sets against the start model (sfm.finetune.cpt_report);
  <run>/samples.json      greedy answers to configs/sft_prompts.json.
Outputs: summary.json, tables.md, answer_bpb.png, samples.md.

Every comparison is paired (the same held-out answers) with a bootstrap 95% CI (sfm.eval.stats).
There is no second seed for SFT, so the Phase 4 noise rule (#64b) cannot be applied; an effect is
reported as clear only when its CI excludes zero, and the write-up says this.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sfm.corpus_report import BLUE, GRID, INK, INK2
from sfm.eval.stats import paired_bpb_delta

SETS = ["sinhala", "romanized", "mixed", "english"]
LABELS = {
    "sinhala": "Sinhala (Aya, held out)",
    "romanized": "Romanized (synthetic)",
    "mixed": "Mixed script (synthetic)",
    "english": "English (Aya test split)",
}
MODEL_ORDER = ["gemma-3-1b-pt", "cpt-main", "sft-gemma", "sft-main"]
# (a, b, what b - a measures); negative = b is better
PAIRS = [
    ("sft-gemma", "sft-main", "CPT, after SFT"),
    ("cpt-main", "sft-main", "SFT on the CPT model"),
    ("gemma-3-1b-pt", "sft-gemma", "SFT on plain Gemma"),
    ("gemma-3-1b-pt", "cpt-main", "CPT, before SFT"),
]


def _json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def run_dirs(results: Path) -> list[Path]:
    return sorted(d for d in results.iterdir() if d.is_dir() and (d / "answer_bpb.json").exists())


def load_answers(results: Path) -> dict[str, dict[str, dict]]:
    """{model: {set: answer_bpb result}} over all runs (a start model may appear in one run only)."""
    models: dict[str, dict[str, dict]] = {}
    for d in run_dirs(results):
        for name, sets in _json(d / "answer_bpb.json")["models"].items():
            models.setdefault(name, {}).update(sets)
    return models


def comparisons(models: dict, n_boot: int = 2000) -> list[dict]:
    rows = []
    for a, b, what in PAIRS:
        if a not in models or b not in models:
            continue
        for s in SETS:
            if s in models[a] and s in models[b]:
                x, y = models[a][s], models[b][s]
                r = paired_bpb_delta(
                    x["per_text_nll"], x["per_text_bytes"], y["per_text_nll"], y["per_text_bytes"], n_boot
                )
                clear = r["ci"][1] < 0 or r["ci"][0] > 0
                # r["a"], r["b"] are the two BPB values; the model names go under model_a, model_b
                rows.append({"model_a": a, "model_b": b, "measures": what, "set": s, **r, "ci_excludes_zero": clear})
    return rows


def test_set_rows(results: Path) -> list[dict]:
    rows = []
    for d in run_dirs(results):
        comp = _json(d / "comparison.json")
        if comp:
            for run, sets in comp["runs"].items():
                rows += [{"run": run, "against": comp["base"], "set": s, **r} for s, r in sets.items()]
    return rows


def tables_md(models: dict, comps: list[dict], tests: list[dict]) -> str:
    present = [m for m in MODEL_ORDER if m in models]
    lines = [
        "### Answer BPB on the held-out instruction sets (lower is better)",
        "",
        "| set | answers | " + " | ".join(present) + " |",
        "| --- | ---: |" + " ---: |" * len(present),
    ]
    for s in SETS:
        n = next((models[m][s]["texts"] for m in present if s in models[m]), 0)
        cells = [f"{models[m][s]['bpb']:.4f}" if s in models[m] else "" for m in present]
        lines.append(f"| {s} | {n} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "### Paired comparisons (Δ = b − a, negative = b is better; bootstrap 95% CI over answers)",
        "",
        "| measures | a | b | set | BPB a | BPB b | Δ | 95% CI | relative | CI excludes 0 |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | --- |",
    ]
    for r in comps:
        lines.append(
            f"| {r['measures']} | {r['model_a']} | {r['model_b']} | {r['set']} | {r['a']:.4f} | {r['b']:.4f} | "
            f"{r['delta']:+.4f} | "
            f"[{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}] | {100 * r['rel_delta']:+.1f}% | "
            f"{'yes' if r['ci_excludes_zero'] else 'no'} |"
        )
    if tests:
        lines += [
            "",
            "### Frozen test sets: the tuned model against its start model (plain-text BPB)",
            "",
            "| run | against | set | start BPB | tuned BPB | Δ | 95% CI | relative |",
            "| --- | --- | --- | ---: | ---: | ---: | --- | ---: |",
        ]
        for r in tests:
            lines.append(
                f"| {r['run']} | {r['against']} | {r['set']} | {r['a']:.4f} | {r['b']:.4f} | {r['delta']:+.4f} | "
                f"[{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}] | {100 * r['rel_delta']:+.1f}% |"
            )
    return "\n".join(lines) + "\n"


def samples_md(results: Path, path: Path) -> bool:
    from sfm.finetune.sft import write_samples

    prompts, answers = None, {}
    for d in run_dirs(results):
        s = _json(d / "samples.json")
        if s:
            prompts = prompts or s["prompts"]
            if s["prompts"] != prompts:
                raise ValueError(f"{d.name} answered different prompts")
            answers |= s["answers"]
    if not prompts:
        return False
    order = [m for m in reversed(MODEL_ORDER) if m in answers] + [m for m in answers if m not in MODEL_ORDER]
    write_samples(path, prompts, {m: answers[m] for m in order})
    return True


def plot(models: dict, path: Path) -> None:
    """Small multiples, one held-out set per panel: answer BPB of each model, one series colour."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    present = [m for m in MODEL_ORDER if m in models]
    fig, axes = plt.subplots(1, len(SETS), figsize=(3.3 * len(SETS), 0.55 * len(present) + 1.6), squeeze=False)
    for ax, s in zip(axes[0], SETS, strict=True):
        names = [m for m in present if s in models[m]]
        vals = [models[m][s]["bpb"] for m in names]
        y = list(range(len(names)))[::-1]
        ax.barh(y, vals, height=0.6, color=BLUE)
        for yy, v in zip(y, vals, strict=True):
            ax.annotate(f"{v:.3f}", (v, yy), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8.5)
        ax.set_yticks(y, names, fontsize=9, color=INK)
        ax.set_xlim(0, max(vals + [0.1]) * 1.25)
        ax.set_title(LABELS[s], fontsize=10, color=INK, loc="left")
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.set_xlabel("answer BPB (lower is better)", fontsize=8.5, color=INK2)
    fig.suptitle(
        "Phase 5: bits per byte of held-out answers given the prompt", x=0.01, ha="left", fontsize=12, color=INK
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def build(results: str | Path, out: str | Path, chart: bool = True) -> dict:
    results, out = Path(results), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    models = load_answers(results)
    if not models:
        raise FileNotFoundError(f"no <run>/answer_bpb.json under {results}")
    comps = comparisons(models)
    tests = test_set_rows(results)
    summary = {
        "answer_bpb": {m: {s: v["bpb"] for s, v in sets.items()} for m, sets in models.items()},
        "answer_texts": {m: {s: v["texts"] for s, v in sets.items()} for m, sets in models.items()},
        "comparisons": comps,
        "test_sets": tests,
        "note": "one seed per run: an effect is called clear only when its CI excludes zero (no seed-noise rule)",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (out / "tables.md").write_text(tables_md(models, comps, tests), encoding="utf-8")
    summary["samples"] = samples_md(results, out / "samples.md")
    if chart:
        plot(models, out / "answer_bpb.png")
    return summary


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="research/results/phase5")
    p.add_argument("--out", default="research/results/phase5/summary")
    p.add_argument("--no-chart", action="store_true")
    a = p.parse_args(argv)
    s = build(a.results, a.out, chart=not a.no_chart)
    print((Path(a.out) / "tables.md").read_text(encoding="utf-8"))
    return s


if __name__ == "__main__":
    main()
