"""Charts and the Hugging Face dataset card for a corpus build (reads stats.json only)."""

from __future__ import annotations

from pathlib import Path

INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE, REMOVED = "#257de0", "#c8c8c8"  # series slot 1; neutral for "removed"


def _mb(b: float) -> str:
    """Human-readable decimal size: KB / MB / GB."""
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if b >= scale:
            return f"{b / scale:,.1f} {unit}"
    return f"{b:,.0f} B"


def _style(ax, title: str, subtitle: str | None = None) -> None:
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=18 if subtitle else 8)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=INK2, fontsize=9, va="bottom")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(REMOVED)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.set_axisbelow(True)


def make_charts(stats: dict, out_dir: str | Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})
    paths = []

    # 1. size by source: kept vs removed (stacked horizontal bars)
    src = stats["by_source"]
    names = sorted(src, key=lambda k: src[k]["raw_bytes"])
    kept = [src[n]["bytes"] for n in names]
    removed = [max(src[n]["raw_bytes"] - src[n]["bytes"], 0) for n in names]
    fig, ax = plt.subplots(figsize=(8, 1.2 + 0.6 * max(len(names), 1)))
    ax.barh(names, kept, color=BLUE, height=0.55, label="kept", edgecolor=SURFACE, linewidth=2)
    ax.barh(names, removed, left=kept, color=REMOVED, height=0.55, label="removed", edgecolor=SURFACE, linewidth=2)
    for i, n in enumerate(names):
        ax.text(
            kept[i] + removed[i],
            i,
            f"  {_mb(kept[i])} kept of {_mb(src[n]['raw_bytes'])}",
            va="center",
            color=INK,
            fontsize=9,
        )
    ax.set_xlim(0, max([k + r for k, r in zip(kept, removed, strict=True)] + [1]) * 1.45)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: _mb(v)))
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=9, labelcolor=INK2)
    _style(ax, "Corpus size by source", None)
    ax.set_title(
        "Corpus size by source: UTF-8 bytes kept vs removed",
        loc="left",
        color=INK,
        fontsize=12,
        fontweight="bold",
        pad=24,
    )
    fig.tight_layout()
    paths.append(out / "size_by_source.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    # 2. script mix of kept text (share of bytes)
    sc = stats["by_script"]
    total = sum(v["bytes"] for v in sc.values()) or 1
    labels = {"sinhala": "Sinhala script (≥95% Sinhala letters)", "mixed": "Mixed Sinhala/other (50–95%)"}
    keys = [k for k in ("mixed", "sinhala") if k in sc] + [k for k in sc if k not in labels]
    fig, ax = plt.subplots(figsize=(8, 1.2 + 0.6 * max(len(keys), 1)))
    shares = [sc[k]["bytes"] / total * 100 for k in keys]
    ax.barh([labels.get(k, k) for k in keys], shares, color=BLUE, height=0.55)
    for i, k in enumerate(keys):
        ax.text(shares[i], i, f"  {shares[i]:.1f}%  ({sc[k]['docs']:,} docs)", va="center", color=INK, fontsize=9)
    ax.set_xlim(0, 125)
    ax.set_xlabel("% of kept bytes", color=INK2, fontsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    _style(ax, "Script mix of the cleaned corpus")
    fig.tight_layout()
    paths.append(out / "script_mix.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    # 3. document length histogram (log-spaced bins)
    import numpy as np

    hist = stats.get("doc_chars_hist") or {"edges": [], "counts": []}
    edges, counts = np.asarray(hist["edges"]), np.asarray(hist["counts"])
    fig, ax = plt.subplots(figsize=(8, 3.6))
    if counts.sum():
        ax.stairs(counts, edges, fill=True, color=BLUE)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        nz = np.nonzero(counts)[0]
        ax.set_xlim(edges[nz[0]], edges[nz[-1] + 1])
        med = stats["doc_chars"]["p50"]
        ax.axvline(med, color=INK, linewidth=1, linestyle="--")
        ax.text(med, counts.max() * 0.95, f"  median {med:,.0f} chars", color=INK, fontsize=9, va="top")
    ax.set_xlabel("characters per document (log scale)", color=INK2, fontsize=9)
    ax.set_ylabel("documents", color=INK2, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    _style(ax, "Document length", "kept documents, all splits")
    fig.tight_layout()
    paths.append(out / "doc_length.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    # 4. filter funnel: documents left after each stage
    f = stats["funnel"]
    stages = list(f)
    docs = [f[s]["docs"] for s in stages]
    raw = docs[0] or 1
    fig, ax = plt.subplots(figsize=(8, 3.8))
    y = list(range(len(stages)))[::-1]
    ax.barh(y, docs, color=BLUE, height=0.6)
    for yi, d in zip(y, docs, strict=True):
        ax.text(d, yi, f"  {d:,}  ({d / raw * 100:.1f}%)", va="center", color=INK, fontsize=9)
    ax.set_yticks(y, [s.replace("_", " ") for s in stages])
    ax.set_xlim(0, raw * 1.35)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    _style(ax, "Filter funnel", "documents remaining after each pipeline stage (% of raw)")
    fig.tight_layout()
    paths.append(out / "filter_funnel.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)
    return paths


def dataset_card(stats: dict, sources: list[dict]) -> str:
    used = [s for s in sources if s.get("enabled")]
    rows = "\n".join(
        f"| {s['name']} | `{s.get('repo_id', s.get('path', ''))}` | {s.get('license') or 'unverified'} |" for s in used
    )
    split_rows = "\n".join(
        f"| {k} | {v['docs']:,} | {_mb(v['bytes'])} | {v['words']:,} |" for k, v in stats["by_split"].items()
    )
    removed_rows = "\n".join(f"| {k} | {v['docs']:,} | {_mb(v['bytes'])} |" for k, v in stats["removed"].items())
    licenses = sorted({str(s.get("license")) for s in used})
    return f"""---
license: other
language:
- si
pretty_name: SFM cleaned Sinhala corpus
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train/*.parquet
  - split: validation
    path: data/validation/*.parquet
  - split: test
    path: data/test/*.parquet
---

# SFM cleaned Sinhala corpus (private)

Built by `python -m sfm.data_build` from the Sinhala Foundation Model project. Each row keeps
its source id and URL for provenance. The licence is the combination of the source licences
below ({", ".join(licenses)}); check each before redistributing.

## Sources

| Source | Origin | Licence |
| --- | --- | --- |
{rows}

## Splits (deterministic by id hash)

| Split | Documents | Size | Words |
| --- | --- | --- | --- |
{split_rows}

## Removed by rule

| Rule | Documents | Size |
| --- | --- | --- |
{removed_rows}

Truncated by time budget: {stats["truncated"]}. Full numbers: `stats.json`. Charts: `charts/`.
"""
