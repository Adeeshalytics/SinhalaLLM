"""Training-curve chart and samples summary for a SinhalaGPT run (reads `<run>/log.jsonl`).

python -m sfm.gpt.report --run work/gpt --out work/results/phase3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sfm.corpus_report import BLUE, GRID, INK, INK2, REMOVED, SURFACE


def read_log(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def smooth(values: list[float], window: int) -> list[float]:
    """Trailing mean over `window` points (an EMA lags badly on short runs)."""
    out, acc = [], 0.0
    for i, v in enumerate(values):
        acc += v - (values[i - window] if i >= window else 0.0)
        out.append(acc / min(i + 1, window))
    return out


def curves_chart(log: list[dict], path: str | Path) -> Path:
    """Two panels, one measure each: training loss (nats/token) and validation bits per byte, vs tokens."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    train = [(r["tokens"] / 1e6, r["loss"]) for r in log if "loss" in r]
    val = [(r["tokens"] / 1e6, r["val_bpb"]) for r in log if "val_bpb" in r]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    fig.patch.set_facecolor(SURFACE)
    panels = [
        (axes[0], train, "Training loss (nats per token)", True),
        (axes[1], val, "Validation bits per byte", False),
    ]
    for ax, pts, title, do_smooth in panels:
        if pts:
            x, y = zip(*pts, strict=True)
            window = max(1, len(y) // 50)
            if do_smooth and window > 1:
                ax.plot(x, y, color=REMOVED, linewidth=1)  # raw, recessive
                y = smooth(list(y), window)
            ax.plot(x, y, color=BLUE, linewidth=2, marker="o" if len(x) < 30 else None, markersize=4)
            ax.annotate(
                f"{y[-1]:.3f}", (x[-1], y[-1]), xytext=(4, 4), textcoords="offset points", fontsize=8, color=INK
            )
        ax.set_title(title, loc="left", fontsize=10, color=INK)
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


def summary(log: list[dict]) -> dict:
    vals = [r for r in log if "val_loss" in r]
    trains = [r for r in log if "loss" in r]
    samples = [r for r in log if "samples" in r]
    return {
        "steps": trains[-1]["step"] if trains else 0,
        "tokens": trains[-1]["tokens"] if trains else 0,
        "final_val_loss": vals[-1]["val_loss"] if vals else None,
        "final_val_bpb": vals[-1].get("val_bpb") if vals else None,
        "best_val_bpb": min((r["val_bpb"] for r in vals if "val_bpb" in r), default=None),
        "median_tok_per_s": sorted(r["tok_per_s"] for r in trains)[len(trains) // 2] if trains else None,
        "fp16_overflow_skips": sum(
            1 for a, b in zip(trains, trains[1:], strict=False) if b.get("loss_scale", 1) < a.get("loss_scale", 1)
        ),
        "last_samples": samples[-1]["samples"] if samples else {},
    }


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    log = read_log(Path(a.run) / "log.jsonl")
    out = Path(a.out)
    curves_chart(log, out / "training_curves.png")
    s = summary(log)
    (out / "training_summary.json").write_text(json.dumps(s, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(s, indent=1, ensure_ascii=False))
    return s


if __name__ == "__main__":
    main()
