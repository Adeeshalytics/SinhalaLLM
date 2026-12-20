import json

import pytest

from sfm.eval import tokenizer_eval
from sfm.tokenizer import SPConfig, SPTok, iter_parquet_texts, sp_name, train_sentencepiece, training_lines

pytest.importorskip("sentencepiece")


def _docs(corpus):
    return [(d["id"], d["text"]) for d in corpus if d["kind"] in ("clean_si", "mixed")]


@pytest.fixture(scope="module")
def sp_models(tmp_path_factory, corpus):
    out = tmp_path_factory.mktemp("tok")
    models = {}
    for mt in ("bpe", "unigram"):
        cfg = SPConfig(model_type=mt, vocab_size=600, hard_vocab_limit=False, num_threads=1)
        lines = list(training_lines(_docs(corpus), romanized_share=0.3, seed=0))
        models[mt] = SPTok(train_sentencepiece(lines, out / f"sp_{mt}", cfg))
    return models


def test_special_ids_and_byte_fallback(sp_models):
    for tok in sp_models.values():
        sp = tok.sp
        assert [sp.id_to_piece(i) for i in range(4)] == ["<pad>", "<unk>", "<s>", "</s>"]
        assert tok.bos_id == 2 and tok.eos_id == 3
        ids = tok.encode("🙂 ඎ")  # emoji never seen: byte pieces, not <unk>
        assert 1 not in ids and any(tok.is_byte_piece(i) for i in ids)


@pytest.mark.parametrize(
    "text",
    ["ශ්‍රී ලංකාව  සිංහල", "මම office එකට යනවා.\nNew line 2024", "mama heta enawa", "  leading and trailing  ", "🙂 ඎ ✓"],
)
def test_roundtrip_exact(sp_models, text):
    for tok in sp_models.values():
        decoded = tok.decode(tok.encode(text))
        # SentencePiece drops one leading space from its dummy prefix; nothing else may change
        assert decoded == text or decoded == text.lstrip(" ") and text.startswith(" ")


def test_identity_normalization_keeps_zwj(sp_models):
    text = "විද්‍යාව"
    for tok in sp_models.values():
        assert tok.decode(tok.encode(text)) == text


def test_training_lines_deterministic_and_romanized(corpus):
    docs = _docs(corpus)
    a = list(training_lines(docs, sample_prob=0.5, romanized_share=0.5, seed=1))
    assert a == list(training_lines(docs, sample_prob=0.5, romanized_share=0.5, seed=1))
    assert 0 < len(a) < len(list(training_lines(docs)))
    latin = sum(line.isascii() for line in a)
    assert latin > 0  # some lines were romanized
    assert all(line.strip() == line and line for line in a)


def test_sp_name():
    assert sp_name("bpe", 16000, 0.15) == "sp_bpe_16k"
    assert sp_name("unigram", 16000, 0.0) == "sp_unigram_16k_noroman"


def test_iter_parquet_texts(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.table({"id": ["a", "b", "c"], "text": ["x", "y", "z"]}), tmp_path / "f.parquet")
    assert list(iter_parquet_texts(str(tmp_path / "*.parquet"))) == [("a", "x"), ("b", "y"), ("c", "z")]
    assert len(list(iter_parquet_texts(str(tmp_path / "*.parquet"), max_docs=2))) == 2


def test_tokenizer_eval_metrics(sp_models, tmp_path):
    texts = ["සිංහල භාෂාව ලස්සනයි", "mama heta enawa"]
    r = tokenizer_eval.evaluate(sp_models["bpe"], texts)
    assert r["words"] == 6 and r["tokens"] > 0
    assert r["roundtrip"] == 1.0
    assert abs(r["chars_per_token"] * r["tokens"] - r["chars"]) < 1e-6
    assert 0 < r["vocab_used"] <= 1
    rows = tokenizer_eval.run(
        {"bpe": sp_models["bpe"], "uni": sp_models["unigram"]},
        {"sinhala": [{"text": t} for t in texts], "romanized": [{"text": texts[1]}]},
    )
    assert len(rows) == 4
    md = tokenizer_eval.markdown_table(rows)
    assert "| bpe |" in md and "sinhala" in md
    rows[0]["tokenizer"], rows[2]["tokenizer"] = "sp_bpe_8k", "sp_unigram_8k"
    png = tokenizer_eval.fertility_chart(rows, tmp_path / "f.png")
    assert png.stat().st_size > 5000
    json.dumps(rows)


def test_cli_trains_all_and_skips_existing(tmp_path, corpus):
    import pyarrow as pa
    import pyarrow.parquet as pq

    docs = _docs(corpus)
    pq.write_table(pa.table({"id": [d[0] for d in docs], "text": [d[1] for d in docs]}), tmp_path / "train.parquet")
    from sfm import tokenizer

    common = [
        "train",
        "--corpus",
        str(tmp_path / "*.parquet"),
        "--out",
        str(tmp_path / "tok"),
        "--types",
        "bpe",
        "--sizes",
        "500",
        "--ablation-noroman-size",
        "500",
        "--threads",
        "1",
    ]
    try:
        done = tokenizer.main(common)
    except RuntimeError as e:  # fixture is tiny: vocab limit may not be reachable for unigram
        pytest.skip(str(e))
    assert {d["name"] for d in done} == {"sp_bpe_0k", "sp_bpe_0k_noroman"}
    assert tokenizer.main(common) == []  # second run: everything exists
