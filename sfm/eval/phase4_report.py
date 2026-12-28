"""Phase 4 summary: tables and a chart built only from the result files in research/results.

Reads, for each run of configs/cpt_runs.json, its `comparison.json` (BPB against the run it is
compared with, paired bootstrap CI), `train_result.json` and `mix_meta.json`, the per-model BPB
files in `phase4/bpb/`, and the clean-subset pairs of the contamination audit. Writes
`summary.json`, `tables.md` and `ablations.png`.

The effect rule is DECISIONS.md #64b: an ablation effect on a set counts only if its 95% CI
excludes zero AND |delta| > |delta_seed| on that set, where delta_seed is abl-base-s2 against
abl-base. Claims rest on CLAIM_SETS.

    python -m sfm.eval.phase4_report --results research/results/phase4 \
        --contamination research/results/contamination --runs configs/cpt_runs.json \
        --out research/results/phase4/summary
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SETS = ["sinhala", "romanized_belebele", "english", "romanized_synth", "mixed_synth"]
CLAIM_SETS = ["sinhala", "romanized_belebele", "english"]  # DECISIONS.md #64b
SEED_RUN = "abl-base-s2"
BASE_RUN = "abl-base"
LABELS = {
    "sinhala": "Sinhala",
    "romanized_belebele": "Belebele sin_Latn (Romanized)",
    "english": "English",
    "romanized_synth": "Romanized (synthetic)",
    "mixed_synth": "Mixed script (synthetic)",
}
SWEEPS = {  # x-axis config key and the runs on it (abl-base is the 0-delta point of each)
    "romanized_share": ["abl-ro0", "abl-ro10", BASE_RUN, "abl-ro20"],
    "english_share": ["abl-en0", "abl-en5", BASE_RUN],
}


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def counts(row: dict, seed_abs: float) -> bool:
    """DECISIONS.md #64b: the CI excludes zero and the effect is larger than the seed gap."""
    lo, hi = row["ci"]
    return (lo > 0 or hi < 0) and abs(row["delta"]) > seed_abs


def load(results: Path, runs_cfg: dict) -> dict:
    """Everything the tables need, per run that has results."""
    runs = {}
    for name, spec in runs_cfg["runs"].items():
        d = results / name
        if not (d / "comparison.json").exists():
            continue
        comp = _json(d / "comparison.json")
        train = _json(d / "train_result.json")
        mix = _json(d / "mix_meta.json")
        runs[name] = {
            "spec": spec,
            "compare_to": comp["base"],
            "delta": comp["runs"][f"cpt-{name}"],
            "train": {
                k: train.get(k)
                for k in ("step", "start_step", "tokens", "skipped_steps", "tokens_per_second", "new_token_ids")
            },
            "mix_share": mix.get("share"),
        }
    return runs


def load_bpb(bpb_dir: Path) -> dict:
    out = {}
    for f in sorted(bpb_dir.glob("bpb_*.json")):
        r = _json(f)
        if "error" not in r:
            out[r["model"]] = {s: {k: v[k] for k in ("bpb", "tokens", "bytes")} for s, v in r["sets"].items()}
    return out


def ablation_rows(runs: dict) -> tuple[dict, list[dict]]:
    """Seed thresholds per set, and one row per (ablation, set) with the #64b verdict."""
    if SEED_RUN not in runs:
        raise ValueError(f"{SEED_RUN} results are needed for the seed thresholds")
    seed = {s: abs(runs[SEED_RUN]["delta"][s]["delta"]) for s in SETS if s in runs[SEED_RUN]["delta"]}
    rows = []
    for name, r in runs.items():
        if r["compare_to"] != f"cpt-{BASE_RUN}" or name == SEED_RUN:
            continue
        for s in SETS:
            if s not in r["delta"]:
                continue
            d = r["delta"][s]
            rows.append(
                {
                    "run": name,
                    "set": s,
                    "delta": d["delta"],
                    "ci": d["ci"],
                    "rel": d["rel_delta"],
                    "seed_abs": seed[s],
                    "counts": counts(d, seed[s]),
                    "claim_set": s in CLAIM_SETS,
                }
            )
    return seed, rows


def clean_rows(clean_pairs: list[dict], seed_clean: dict) -> list[dict]:
    """The ablation pairs on the uncontaminated paragraphs, with the #64b verdict on that subset."""
    rows = []
    for p in clean_pairs:
        if p["a"] != f"cpt-{BASE_RUN}" or p["b"] == f"cpt-{SEED_RUN}":
            continue
        c = p["clean"]
        rows.append(
            {
                "run": p["b"].removeprefix("cpt-"),
                "set": p["set"],
                "clean_texts": p["clean_texts"],
                "texts": p["texts"],
                "delta_all": p["all"]["delta"],
                "delta_clean": c["delta"],
                "ci_clean": c["ci"],
                "rel_clean": c["rel_delta"],
                "counts_clean": counts(c, seed_clean.get(p["set"], 0.0)),
            }
        )
    return rows


def seed_clean_thresholds(clean_pairs: list[dict]) -> dict:
    return {
        p["set"]: abs(p["clean"]["delta"])
        for p in clean_pairs
        if p["a"] == f"cpt-{BASE_RUN}" and p["b"] == f"cpt-{SEED_RUN}"
    }


def tokens_per_byte(bpb: dict, run: str, ref: str) -> list[dict]:
    a, b = bpb[f"cpt-{ref}"], bpb[f"cpt-{run}"]
    rows = []
    for s in SETS:
        if s in a and s in b:
            rows.append(
                {
                    "set": s,
                    "bytes": b[s]["bytes"],
                    "tokens_ref": a[s]["tokens"],
                    "tokens_run": b[s]["tokens"],
                    "tpb_ref": a[s]["tokens"] / a[s]["bytes"],
                    "tpb_run": b[s]["tokens"] / b[s]["bytes"],
                    "change": b[s]["tokens"] / a[s]["tokens"] - 1,
                }
            )
    return rows


def sweep_points(runs: dict, bpb: dict) -> dict:
    """Per sweep and set: (share, BPB, relative delta vs abl-base, CI as relative) for the chart."""
    out = {}
    for key, names in SWEEPS.items():
        pts = {}
        for s in CLAIM_SETS:
            row = []
            for n in names:
                if n not in runs or f"cpt-{n}" not in bpb:
                    continue
                share = runs[n]["spec"][key]
                b = bpb[f"cpt-{n}"][s]["bpb"]
                if n == BASE_RUN:
                    row.append({"run": n, "share": share, "bpb": b, "rel": 0.0, "ci_rel": [0.0, 0.0]})
                    continue
                d = runs[n]["delta"][s]
                row.append(
                    {
                        "run": n,
                        "share": share,
                        "bpb": b,
                        "rel": d["rel_delta"],
                        "ci_rel": [d["ci"][0] / d["a"], d["ci"][1] / d["a"]],
                    }
                )
            pts[s] = sorted(row, key=lambda p: p["share"])
        out[key] = pts
    return out


def main_rows(results: Path) -> list[dict]:
    """The main run against the base model and the Phase 2-3 reference models."""
    rows = []
    files = [results / "main" / "comparison.json", *sorted((results / "main").glob("vs_*/comparison.json"))]
    for f in files:
        if not f.exists():
            continue
        c = _json(f)
        for s in SETS:
            d = c["runs"]["cpt-main"].get(s)
            if d:
                rows.append(
                    {"vs": c["base"], "set": s, **{k: d[k] for k in ("a", "b", "delta", "ci", "rel_delta", "n")}}
                )
    return rows


def _f(x: float, nd: int = 4) -> str:
    return f"{x:+.{nd}f}"


def _ci(ci: list[float]) -> str:
    return f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"


def _pct(x: float) -> str:
    return f"{100 * x:+.1f}%"


def tables_md(summary: dict) -> str:
    L = ["# Phase 4 results (generated by `python -m sfm.eval.phase4_report`; do not edit)", ""]
    L += [
        "BPB = bits per byte on the frozen test sets (lower is better). Δ = run − reference on the same",
        "texts, with a paired bootstrap 95% CI over texts.",
        "",
        "## Main run (100M tokens) against other models",
        "",
        "| vs | set | texts | their BPB | CPT main BPB | Δ | 95% CI | relative |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for r in summary["main"]:
        L.append(
            f"| {r['vs']} | {r['set']} | {r['n']} | {r['a']:.4f} | {r['b']:.4f} | {_f(r['delta'])} | {_ci(r['ci'])} | {_pct(r['rel_delta'])} |"
        )
    seed = summary["seed_thresholds"]
    L += [
        "",
        "## Ablations (20M tokens) against abl-base",
        "",
        f"Seed gap |Δ_seed| ({SEED_RUN} − {BASE_RUN}): "
        + ", ".join(f"{s} {seed[s]:.4f}" for s in SETS if s in seed)
        + ". An effect counts (✓) if its CI excludes zero and |Δ| > |Δ_seed| (DECISIONS.md #64b).",
        "Claims rest on " + ", ".join(CLAIM_SETS) + ".",
        "",
        "| run | set | Δ | 95% CI | relative | counts |",
        "| --- | --- | ---: | --- | ---: | :---: |",
    ]
    for r in summary["ablations"]:
        L.append(
            f"| {r['run']} | {r['set']} | {_f(r['delta'])} | {_ci(r['ci'])} | {_pct(r['rel'])} | {'✓' if r['counts'] else '–'} |"
        )
    if summary["clean"]:
        L += [
            "",
            "## Ablations on the uncontaminated Sinhala paragraphs",
            "",
            "Same pairs on the test paragraphs that share no 50-character window with the train split",
            "(`research/results/contamination/`); the synthetic sets are the same paragraphs. The seed gap",
            "is re-measured on this subset: "
            + ", ".join(f"{k} {v:.4f}" for k, v in summary["seed_thresholds_clean"].items())
            + ".",
            "",
            "| run | set | clean / all texts | Δ all | Δ clean | 95% CI (clean) | relative (clean) | counts (clean) |",
            "| --- | --- | ---: | ---: | ---: | --- | ---: | :---: |",
        ]
        for r in summary["clean"]:
            L.append(
                f"| {r['run']} | {r['set']} | {r['clean_texts']} / {r['texts']} | {_f(r['delta_all'])} | {_f(r['delta_clean'])} | "
                f"{_ci(r['ci_clean'])} | {_pct(r['rel_clean'])} | {'✓' if r['counts_clean'] else '–'} |"
            )
    for key, title in (("romanized_share", "Romanized share"), ("english_share", "English share")):
        pts = summary["sweeps"][key]
        L += ["", f"## {title}: test-set BPB", "", "| share | run | " + " | ".join(CLAIM_SETS) + " |"]
        L.append("| ---: | --- |" + " ---: |" * len(CLAIM_SETS))
        by_run = {}
        for s in CLAIM_SETS:
            for p in pts[s]:
                by_run.setdefault((p["share"], p["run"]), {})[s] = p["bpb"]
        for (share, run), v in sorted(by_run.items()):
            L.append(f"| {share:.0%} | {run} | " + " | ".join(f"{v[s]:.4f}" for s in CLAIM_SETS) + " |")
    if summary.get("tokens_per_byte"):
        L += [
            "",
            "## abl-tokext: tokens per byte",
            "",
            "Budgets count each run's own tokens, so the extended tokenizer sees more text for the same",
            "compute (DECISIONS.md #64c).",
            "",
            "| set | bytes | tokens (abl-base) | tokens (abl-tokext) | tokens/byte (abl-base) | tokens/byte (abl-tokext) | change |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in summary["tokens_per_byte"]:
            L.append(
                f"| {r['set']} | {r['bytes']:,} | {r['tokens_ref']:,} | {r['tokens_run']:,} | {r['tpb_ref']:.4f} | {r['tpb_run']:.4f} | {_pct(r['change'])} |"
            )
    L += [
        "",
        "## Training",
        "",
        "Speed and skipped (fp16 overflow) steps are of the last session, which started at the step shown.",
        "",
        "| run | steps | tokens | last session from step | tokens/s | skipped steps | new tokens |",
    ]
    L.append("| --- | ---: | ---: | ---: | ---: | --- | ---: |")
    for name, t in summary["training"].items():
        L.append(
            f"| {name} | {t['step']} | {t['tokens']:,} | {t['start_step'] or 0} | {t['tokens_per_second']:,.0f} | {', '.join(map(str, t['skipped_steps'])) or 'none'} | {t['new_token_ids'] or 0} |"
        )
    return "\n".join(L) + "\n"


def _pct_label(v: float) -> str:
    """Point label in %: one decimal, two below 0.1%; a true minus sign."""
    return f"{v:+.{1 if abs(v) >= 0.1 else 2}f}%".replace("-", "\u2212")


# Chart colours: the dataviz reference palette, slot 1 on the light surface; text in its inks.
SERIES = "#257de0"
INK, INK2, GRID, NOISE = "#191919", "#666666", "#e6e6e6", "#efefef"


def plot(sweeps: dict, seed: dict, path: Path) -> None:
    """Small multiples: rows are the two share sweeps, columns the claim sets; y = Δ vs abl-base (%)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, PercentFormatter

    rows = [
        ("romanized_share", "Romanized share of training tokens"),
        ("english_share", "English share of training tokens"),
    ]
    fig, axes = plt.subplots(len(rows), len(CLAIM_SETS), figsize=(12, 6.6), squeeze=False)
    for i, (key, xlabel) in enumerate(rows):
        for j, s in enumerate(CLAIM_SETS):
            ax = axes[i][j]
            pts = sweeps[key][s]
            x = [p["share"] for p in pts]
            y = [100 * p["rel"] for p in pts]
            base_bpb = next(p["bpb"] for p in pts if p["run"] == BASE_RUN)
            band = 100 * seed[s] / base_bpb
            ax.axhspan(-band, band, color=NOISE, lw=0, zorder=0)
            ax.axhline(0, color=INK2, lw=0.8, zorder=1)
            lo = [100 * p["ci_rel"][0] for p in pts]
            hi = [100 * p["ci_rel"][1] for p in pts]
            ax.vlines(x, lo, hi, color=SERIES, lw=2, zorder=2)
            ax.plot(x, y, color=SERIES, lw=2, marker="o", ms=7, mec="white", mew=2, zorder=3)
            last = max(x)
            for p, yy in zip(pts, y, strict=True):
                if p["run"] != BASE_RUN:
                    right = p["share"] == last
                    ax.annotate(
                        _pct_label(yy),
                        (p["share"], yy),
                        textcoords="offset points",
                        xytext=(-6, 6) if right else (8, 0),
                        ha="right" if right else "left",
                        va="bottom" if right else "center",
                        fontsize=8.5,
                        color=INK,
                    )
            ax.set_xticks(x)
            ax.set_xlim(min(x) - 0.02, max(x) + 0.02)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
            span = max(hi + [band]) - min(lo + [-band])
            ax.yaxis.set_major_formatter(PercentFormatter(decimals=0 if span >= 10 else 1 if span >= 1 else 2))
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(GRID)
            ax.tick_params(colors=INK2, labelsize=9)
            if i == 0:
                ax.set_title(LABELS[s], fontsize=11, color=INK, loc="left")
            if j == 0:
                ax.set_ylabel("BPB change vs abl-base", fontsize=9, color=INK2)
            ax.set_xlabel(xlabel, fontsize=9, color=INK2)
    fig.suptitle(
        "Phase 4 ablations at 20M tokens: test-set BPB change against abl-base (lower is better)",
        x=0.01,
        ha="left",
        fontsize=12,
        color=INK,
    )
    fig.text(
        0.01,
        0.005,
        "Bars: paired bootstrap 95% CI. Grey band: the seed gap (abl-base-s2 vs abl-base); "
        "an effect counts only outside it with a CI that excludes zero (DECISIONS.md #64b). "
        "Each panel has its own y scale.",
        fontsize=8.5,
        color=INK2,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def build(results: Path, contamination: Path | None, runs_cfg: dict, out: Path, chart: bool = True) -> dict:
    runs = load(results, runs_cfg)
    bpb = load_bpb(results / "bpb")
    seed, abl = ablation_rows(runs)
    clean, seed_clean = [], {}
    cp = contamination / "clean_bpb.json" if contamination else None
    if cp and cp.exists():
        pairs = _json(cp)["pairs"]
        seed_clean = seed_clean_thresholds(pairs)
        clean = clean_rows(pairs, seed_clean)
    summary = {
        "seed_thresholds": seed,
        "main": main_rows(results),
        "ablations": abl,
        "clean": clean,
        "seed_thresholds_clean": seed_clean,
        "sweeps": sweep_points(runs, bpb),
        "tokens_per_byte": tokens_per_byte(bpb, "abl-tokext", BASE_RUN) if "cpt-abl-tokext" in bpb else [],
        "training": {n: r["train"] for n, r in runs.items()},
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "tables.md").write_text(tables_md(summary), encoding="utf-8", newline="\n")
    if chart:
        plot(summary["sweeps"], seed, out / "ablations.png")
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="research/results/phase4")
    ap.add_argument("--contamination", default="research/results/contamination")
    ap.add_argument("--runs", default="configs/cpt_runs.json")
    ap.add_argument("--out", default="research/results/phase4/summary")
    ap.add_argument("--no-chart", action="store_true")
    a = ap.parse_args(argv)
    s = build(Path(a.results), Path(a.contamination), _json(Path(a.runs)), Path(a.out), chart=not a.no_chart)
    n = sum(r["counts"] for r in s["ablations"] if r["claim_set"])
    print(f"[phase4-report] {len(s['ablations'])} ablation rows, {n} effects count on the claim sets; wrote {a.out}")


if __name__ == "__main__":
    main()
