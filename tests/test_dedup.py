import random

import numpy as np
import pytest

from sfm.dedup import (
    ExactDedup,
    MinHasher,
    NearDedup,
    estimated_jaccard,
    exact_key,
    jaccard,
    ngram_hashes,
    normalize_for_dedup,
)


def test_ngram_hashes_shape_and_determinism():
    h = ngram_hashes("සිංහල භාෂාව", 5)
    assert h.dtype == np.uint64 and h.size == len("සිංහල භාෂාව") - 4
    assert np.array_equal(h, ngram_hashes("සිංහල භාෂාව", 5))
    assert ngram_hashes("abc", 5).size == 1
    assert ngram_hashes("", 5).size == 0
    # same n-gram at different positions hashes the same
    h2 = ngram_hashes("abcdeXabcde", 5)
    assert h2[0] == h2[6]


def test_exact_dedup_normalises_whitespace_and_case():
    ed = ExactDedup()
    assert not ed.is_duplicate(exact_key("Hello  World\n"))
    assert ed.is_duplicate(exact_key("hello world"))
    assert not ed.is_duplicate(exact_key("hello world!"))


def _shingles(t):
    return set(ngram_hashes(normalize_for_dedup(t), 5).tolist())


def test_minhash_estimates_jaccard(corpus):
    mh = MinHasher(seed=0)
    rng = random.Random(1)
    errs = []
    docs = [d["text"] for d in corpus if d["kind"] == "clean_si"][:20]
    for t in docs:
        words = t.split(" ")
        for frac in (0.05, 0.3):
            w2 = words[:]
            for i in rng.sample(range(len(w2)), int(len(w2) * frac)):
                w2[i] = "x" + w2[i][::-1]
            t2 = " ".join(w2)
            errs.append(
                abs(jaccard(_shingles(t), _shingles(t2)) - estimated_jaccard(mh.signature(t), mh.signature(t2)))
            )
    assert np.mean(errs) < 0.06  # std of a 128-perm estimate is <= 0.045


def test_minhash_deterministic_across_instances():
    t = "මම හෙට පාසල් යනවා " * 20
    assert np.array_equal(MinHasher(seed=0).signature(t), MinHasher(seed=0).signature(t))
    assert not np.array_equal(MinHasher(seed=0).signature(t), MinHasher(seed=1).signature(t))


def test_near_dedup_flags_near_copy_keeps_different(corpus):
    mh, nd = MinHasher(), NearDedup()
    docs = [d["text"] for d in corpus if d["kind"] == "clean_si"][:10]
    for i, t in enumerate(docs):
        assert nd.check_and_add(f"d{i}", mh.signature(t)) is None
    words = docs[3].split(" ")
    words[5] = "වෙනස්"
    assert nd.check_and_add("copy", mh.signature(" ".join(words))) == "d3"
    assert nd.check_and_add("other", mh.signature("සම්පූර්ණයෙන්ම වෙනස් ලේඛනයක් " * 30)) is None


def test_band_config_validated():
    with pytest.raises(ValueError):
        NearDedup(num_perm=128, bands=10, rows=8)
