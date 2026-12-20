"""Tokenizer efficiency on the frozen eval sets.

Per (tokenizer, set):
  tokens_per_word   fertility: tokens / whitespace-separated words (lower = more efficient)
  chars_per_token   characters covered by one token on average (higher = better)
  bytes_per_token   UTF-8 bytes per token
  byte_fallback     share of tokens that are raw UTF-8 byte pieces (SentencePiece only)
  vocab_used        distinct token ids used on this set / vocabulary size
  roundtrip         share of texts where decode(encode(text)) == text
  encode_kchars_s   encoding speed, thousand characters per second (single thread)

Fertility matters for cost: a model sees a fixed number of tokens per context and per training
step, so 3x more tokens per word means 3x less Sinhala per step and per context window.

    python -m sfm.eval.tokenizer_eval --evalsets work/evalsets --tokenizers sp:work/tok/sp_bpe_16k.model \
        hf:Qwen/Qwen2.5-0.5B --out research/results/phase2
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from sfm.tokenizer import Tok, load_tokenizer


def evaluate(tok: Tok, texts: list[str]) -> dict:
    words = chars = nbytes = ntok = nbyte_pieces = exact = 0
    used: set[int] = set()
    t0 = time.perf_counter()
    encoded = [tok.encode(t) for t in texts]
    secs = time.perf_counter() - t0
    for text, ids in zip(texts, encoded, strict=True):
        words += len(text.split())
        chars += len(text)
        nbytes += len(text.encode("utf-8"))
        ntok += len(ids)
        used.update(ids)
        nbyte_pieces += sum(tok.is_byte_piece(i) for i in ids)
        exact += tok.decode(ids) == text
    return {
        "texts": len(texts),
        "words": words,
        "chars": chars,
        "bytes": nbytes,
        "tokens": ntok,
        "tokens_per_word": ntok / max(words, 1),
        "chars_per_token": chars / max(ntok, 1),
        "bytes_per_token": nbytes / max(ntok, 1),
        "byte_fallback": nbyte_pieces / max(ntok, 1),
        "vocab_used": len(used) / tok.vocab_size,
        "roundtrip": exact / max(len(texts), 1),
        "encode_kchars_s": chars / max(secs, 1e-9) / 1000,
    }


def run(tokenizers: dict[str, Tok], sets: dict[str, list[dict]]) -> list[dict]:
    rows = []
    for tname, tok in tokenizers.items():
        for sname, items in sets.items():
            r = evaluate(tok, [x["text"] for x in items])
            rows.append({"tokenizer": tname, "kind": tok.kind, "vocab_size": tok.vocab_size, "set": sname, **r})
            print(
                f"[tokeval] {tname:<28} {sname:<20} tok/word={r['tokens_per_word']:.2f} roundtrip={r['roundtrip']:.3f}"
            )
    return rows


def markdown_table(rows: list[dict], metric: str = "tokens_per_word") -> str:
    sets = list(dict.fromkeys(r["set"] for r in rows))
    toks = list(dict.fromkeys(r["tokenizer"] for r in rows))
    vocab = {r["tokenizer"]: r["vocab_size"] for r in rows}
    val = {(r["tokenizer"], r["set"]): r[metric] for r in rows}
    head = f"| tokenizer | vocab | {' | '.join(sets)} |\n| --- | ---: |{' ---: |' * len(sets)}\n"
    body = "".join(
        f"| {t} | {vocab[t]:,} | " + " | ".join(f"{val[(t, s)]:.2f}" if (t, s) in val else "" for s in sets) + " |\n"
        for t in toks
    )
    return head + body


def fertility_chart(rows: list[dict], out_path: str | Path) -> Path:
    """Small multiples: one panel per eval set, tokens/word against vocab size (log x).

    Our SentencePiece families are lines (BPE, Unigram); other tokenizers are labelled points.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from sfm.corpus_report import GRID, INK, INK2, REMOVED, SURFACE

    blue, orange, gray = "#257de0", "#f47230", "#666666"
    sets = list(dict.fromkeys(r["set"] for r in rows))
    ncol = min(3, len(sets))
    nrow = (len(sets) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.4 * nrow), squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for ax, s in zip(axes.flat, sets, strict=False):
        rs = [r for r in rows if r["set"] == s]
        for fam, color, label in (("sp_bpe_", blue, "SP BPE"), ("sp_unigram_", orange, "SP Unigram")):
            pts = sorted(
                (r["vocab_size"], r["tokens_per_word"])
                for r in rs
                if r["tokenizer"].startswith(fam) and "noroman" not in r["tokenizer"]
            )
            if pts:
                ax.plot(*zip(*pts, strict=True), color=color, linewidth=2, marker="o", markersize=5, label=label)
        # other tokenizers: identical points share one label; nearby labels are stacked, not overlapped
        groups: list[list] = []
        for r in sorted((r for r in rs if r["kind"] == "huggingface"), key=lambda r: -r["tokens_per_word"]):
            name = r["tokenizer"].split("/")[-1]
            for g in groups:
                if abs(g[0] / r["vocab_size"] - 1) < 0.02 and abs(g[1] - r["tokens_per_word"]) < 0.02:
                    g[2].append(name)
                    break
            else:
                groups.append([r["vocab_size"], r["tokens_per_word"], [name]])
        ymax = max([g[1] for g in groups] + [p[1] for r2 in rs for p in [(0, r2["tokens_per_word"])]] + [1])
        last_y = None
        offset = 0
        for vx, vy, names in groups:  # sorted top to bottom
            ax.plot(vx, vy, "D", color=gray, markersize=5)
            offset = offset - 9 if last_y is not None and (last_y - vy) < 0.06 * ymax else 0
            ax.annotate(
                " / ".join(names),
                (vx, vy),
                fontsize=7,
                color=INK2,
                xytext=(-6, 2 + offset),
                textcoords="offset points",
                ha="right",
            )
            last_y = vy
        ax.set_xscale("log")
        ax.set_title(s.replace("_", " "), loc="left", fontsize=10, color=INK)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_ylim(bottom=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(REMOVED)
        ax.tick_params(colors=INK2, labelsize=8)
    for ax in list(axes.flat)[len(sets) :]:
        ax.set_visible(False)
    for ax in axes.flat:
        ax.set_xlabel("vocabulary size (log)", fontsize=8, color=INK2)
    for ax in axes[:, 0]:
        ax.set_ylabel("tokens per word", fontsize=8, color=INK2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=8, ncol=2)
    fig.suptitle(
        "Tokenizer fertility vs vocabulary size (lower is better)",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="bold",
        color=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> list[dict]:
    from sfm.env import get_secret
    from sfm.eval.sets import load_sets

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--evalsets", required=True)
    p.add_argument("--tokenizers", nargs="+", required=True, help="sp:<file.model> or hf:<repo_id>[=name]")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    token = get_secret("HF_TOKEN")
    toks: dict[str, Tok] = {}
    for spec in a.tokenizers:
        spec, _, name = spec.partition("=")
        try:
            t = load_tokenizer(spec, name or None, token)
        except Exception as e:  # e.g. gated model without access: report, don't crash the run
            print(f"[tokeval] SKIPPED {spec}: {type(e).__name__}: {str(e)[:200]}")
            continue
        toks[t.name] = t
    rows = run(toks, load_sets(a.evalsets))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tokenizer_eval.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    md = (
        "## Tokens per word\n\n"
        + markdown_table(rows)
        + "\n## Characters per token\n\n"
        + markdown_table(rows, "chars_per_token")
    )
    md += "\n## Round-trip exactness\n\n" + markdown_table(rows, "roundtrip")
    (out / "tokenizer_eval.md").write_text(md, encoding="utf-8")
    fertility_chart(rows, out / "fertility_vs_vocab.png")
    return rows


if __name__ == "__main__":
    main()
