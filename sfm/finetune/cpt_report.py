"""Phase 4 report: training curves of a CPT run and its test-set BPB against the base model.

    python -m sfm.finetune.cpt_report --log work/cpt/log.jsonl --bpb-dir results/phase4/bpb \
        --base gemma-3-1b-pt --runs gemma-3-1b-cpt --out results/phase4

The comparison uses the frozen test eval sets scored by sfm.eval.bpb (per-text NLL and bytes), so
each change in BPB gets a paired bootstrap 95% CI (sfm.eval.stats). Negative = the run is better.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sfm.corpus_report import BLUE, GRID, INK, INK2, REMOVED, SURFACE
from sfm.eval.stats import paired_bpb_delta
from sfm.gpt.report import read_log, smooth

SET_ORDER = ("sinhala", "romanized_synth", "mixed_synth", "english", "romanized_belebele", "romanized_real")


def curves_chart(log: list[dict], path: str | Path) -> Path:
    """Small multiples, one measure per panel: training loss, then validation BPB of each set."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    train = [(r["tokens"] / 1e6, r["loss"]) for r in log if "loss" in r and "tokens" in r]
    vals = [r for r in log if "val_bpb" in r]
    sets = [s for s in SET_ORDER if any(s in r["val_bpb"] for r in vals)]
    panels = [("Training loss (nats per token)", train, True)]
    for s in sets:
        pts = [(r["tokens"] / 1e6, r["val_bpb"][s]) for r in vals if s in r["val_bpb"]]
        panels.append((f"Validation BPB: {s}", pts, False))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.2), squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for ax, (title, pts, do_smooth) in zip(axes[0], panels, strict=True):
        if pts:
            x, y = zip(*pts, strict=True)
            window = max(1, len(y) // 50)
            if do_smooth and window > 1:
                ax.plot(x, y, color=REMOVED, linewidth=1)
                y = smooth(list(y), window)
            ax.plot(x, y, color=BLUE, linewidth=2, marker="o" if len(x) < 30 else None, markersize=4)
            ax.annotate(
                f"{y[-1]:.3f}", (x[-1], y[-1]), xytext=(4, 4), textcoords="offset points", fontsize=8, color=INK
            )
        ax.set_title(title, loc="left", fontsize=9, color=INK)
        ax.set_xlabel("training tokens (millions)", fontsize=8, color=INK2)
        ax.grid(color=GRID, linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(REMOVED)
        ax.tick_params(colors=INK2, labelsize=8)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def compare(base: dict, run: dict, n_boot: int = 2000, seed: int = 0) -> dict[str, dict]:
    """Per eval set: BPB of base and run on their common texts (the first n of each), with a paired CI."""
    out = {}
    for s in SET_ORDER:
        if s not in base["sets"] or s not in run["sets"]:
            continue
        a, b = base["sets"][s], run["sets"][s]
        n = min(len(a["per_text_nll"]), len(b["per_text_nll"]))
        out[s] = paired_bpb_delta(
            a["per_text_nll"][:n], a["per_text_bytes"][:n], b["per_text_nll"][:n], b["per_text_bytes"][:n], n_boot, seed
        )
    return out


def markdown(base_name: str, comparisons: dict[str, dict[str, dict]]) -> str:
    lines = [
        f"BPB on the frozen test sets, each run against **{base_name}** on the same texts. "
        "Δ = run − base (negative is better), with a paired bootstrap 95% CI over texts.",
        "",
    ]
    for run, comp in comparisons.items():
        lines += [
            f"### {run}",
            "",
            "| set | texts | base BPB | run BPB | Δ | 95% CI | relative |",
            "| --- | ---: | ---: | ---: | ---: | --- | ---: |",
        ]
        for s, r in comp.items():
            lines.append(
                f"| {s} | {r['n']} | {r['a']:.4f} | {r['b']:.4f} | {r['delta']:+.4f} | "
                f"[{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}] | {100 * r['rel_delta']:+.1f}% |"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bpb-dir", required=True, help="folder with bpb_<name>.json for the base and each run")
    p.add_argument("--base", required=True)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--log", default=None, help="log.jsonl of a run, for the curves chart")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    d, out = Path(a.bpb_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def load(name: str) -> dict:
        return json.loads((d / f"bpb_{name}.json").read_text(encoding="utf-8"))

    base = load(a.base)
    comps = {r: compare(base, load(r)) for r in a.runs}
    (out / "comparison.json").write_text(json.dumps({"base": a.base, "runs": comps}, indent=1), encoding="utf-8")
    (out / "comparison.md").write_text(markdown(a.base, comps), encoding="utf-8")
    if a.log:
        curves_chart(read_log(a.log), out / "training_curves.png")
    return comps


if __name__ == "__main__":
    main()
