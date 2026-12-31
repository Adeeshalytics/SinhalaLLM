"""Phase 6: the evaluation runner (resume, GPU split, report) on CPU with fake models and results."""

from __future__ import annotations

import json
import random

import pytest

from sfm.env import Deadline
from sfm.eval import run as er


def _mc_result(model: str, task: str, acc: float, n: int = 40, seed: int = 0) -> dict:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        ans = i % 4
        good = rng.random() < acc
        lp = [-5.0] * 4
        lp[ans if good else (ans + 1) % 4] = -1.0
        rows.append({"id": f"{task}/{i}", "answer": ans, "logprob": lp, "n_bytes": [5] * 4, "n_tokens": [2] * 4})
    return {"model": model, "task": task, "rows": rows, "method": "cache", "acc_byte": acc}


def _write(res, kind, r):
    p = res / kind / r["model"] / f"{r['task']}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(r), encoding="utf-8")


def test_load_specs_and_resolve():
    cfg = er.load_specs("someone")
    assert cfg["models"]["cpt-main"]["repo_id"] == "someone/sfm-gemma3-1b-si"
    assert cfg["models"]["sft-gemma"]["adapter"] == "someone/sfm-sft-sft-gemma"
    specs = er.resolve(None, "mc_week1", cfg)
    assert [s["name"] for s in specs] == ["gemma-3-1b-pt", "cpt-main", "sft-gemma", "sft-main"]
    for suite in cfg["suites"].values():
        assert all(n in cfg["models"] for n in suite)
    with pytest.raises(ValueError):
        er.resolve(["nope"], None, cfg)


def test_split_models():
    assert er.split_models(["a", "b", "c", "d"], 2) == [["a", "c"], ["b", "d"]]
    assert er.split_models(["a"], 2) == [["a"]]


def test_run_models_resumes_and_skips_finished(tmp_path, monkeypatch):
    import sfm.eval.models as models

    loaded = []
    monkeypatch.setattr(
        models, "load_causal_lm", lambda spec, token: (loaded.append(spec["name"]) or "M", "T", {"x": 1})
    )
    res = tmp_path / "results" / "phase6"
    _write(res, "mc", _mc_result("m1", "t1", 0.5))  # finished in an earlier session
    calls = []

    def score(model, tok, info, task):
        calls.append(task)
        return {"acc_byte": 0.3, "seconds": 0.1, "rows": []}

    specs = [{"name": "m1"}, {"name": "m2"}]
    st = er.run_models("mc", specs, ["t1", "t2"], tmp_path, Deadline(100), None, None, score=score)
    assert loaded == ["m1", "m2"] and calls == ["t2", "t1", "t2"]
    assert st == {"m1": {"done": True, "left": []}, "m2": {"done": True, "left": []}}
    assert json.loads((res / "mc" / "m2" / "t1.json").read_text())["model"] == "m2"
    assert er.todo(specs, ["t1", "t2"], res, "mc") == []
    loaded.clear()
    er.run_models("mc", specs, ["t1", "t2"], tmp_path, Deadline(100), None, None, score=score)
    assert loaded == []  # nothing left: no model is even loaded


def test_run_models_stops_at_deadline_and_survives_load_errors(tmp_path, monkeypatch):
    import sfm.eval.models as models

    def boom(spec, token):
        raise OSError("gated")

    monkeypatch.setattr(models, "load_causal_lm", boom)
    st = er.run_models("mc", [{"name": "m"}], ["t"], tmp_path, Deadline(100), None, None, score=lambda *a: {})
    assert st["m"]["done"] is False and "gated" in st["m"]["error"]
    st = er.run_models("mc", [{"name": "m"}], ["t"], tmp_path, Deadline(1, margin_minutes=5), None, None)
    assert st["m"] == {"done": False, "left": ["t"], "reason": "time"}


def test_report_with_partial_results(tmp_path):
    res = tmp_path / "results" / "phase6"
    _write(res, "mc", _mc_result("gemma-3-1b-pt", "belebele_sin_Sinh", 0.3, seed=1))
    _write(res, "mc", _mc_result("cpt-main", "belebele_sin_Sinh", 0.6, seed=2))
    _write(res, "mc", _mc_result("cpt-main", "sinhala_mmlu", 0.4, seed=3))
    s = er.report(tmp_path / "results")
    t = s["mc"]["belebele_sin_Sinh"]
    assert t["chance"] == 0.25 and t["majority"] == 0.25
    assert set(t["models"]) == {"gemma-3-1b-pt", "cpt-main"}
    (pair,) = t["pairs"]
    assert (pair["a_name"], pair["b_name"]) == ("gemma-3-1b-pt", "cpt-main") and pair["delta"] > 0
    assert s["mc"]["sinhala_mmlu"]["pairs"] == [] and s["translate"] == {} and s["realrom"] == {}
    md = (res / "summary" / "tables.md").read_text(encoding="utf-8")
    assert "Belebele, Sinhala script" in md and "cpt-main vs gemma-3-1b-pt" in md
    assert (res / "summary" / "mc_accuracy.png").exists()


def test_report_realrom_and_translate(tmp_path):
    pytest.importorskip("sacrebleu")
    res = tmp_path / "results" / "phase6"
    for m, scale in (("cpt-abl-ro0", 1.0), ("cpt-abl-base", 0.8)):
        sets = {
            s: {"bpb": scale, "per_text_nll": [scale * 10, scale * 12, scale * 9], "per_text_bytes": [20, 25, 18]}
            for s in ("real_romanized", "real_romanized_sinhala")
        }
        p = res / "realrom" / "bpb" / f"bpb_{m}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"model": m, "sets": sets}), encoding="utf-8")
    rows = [{"id": i, "hyp": h, "ref": "a cat sat here"} for i, h in enumerate(["a cat", "cat sat", "a cat sat here"])]
    for m in ("gemma-3-1b-pt", "cpt-main"):
        _write(
            res, "translate", {"model": m, "task": "eng-sin", "chrf++": 50.0, "ci": [40.0, 60.0], "n": 3, "rows": rows}
        )
    s = er.report(tmp_path / "results")
    (d,) = s["realrom"]["real_romanized"]["pairs"]
    assert d["a_name"] == "cpt-abl-ro0" and d["rel_delta"] == pytest.approx(-0.2, abs=1e-3)
    assert s["translate"]["eng-sin"]["pairs"][0]["delta"] == 0.0
    md = (res / "summary" / "tables.md").read_text(encoding="utf-8")
    assert "Real Romanized" in md and "chrF++" in md


def test_total_nll_ratio_is_paired_over_texts():
    from sfm.eval.stats import total_nll_ratio

    r = total_nll_ratio([10.0, 20.0, 30.0], [12.0, 26.0, 37.0])
    assert r["ratio"] == pytest.approx(75 / 60, abs=1e-4) and r["n"] == 3
    assert r["ci"][0] <= r["ratio"] <= r["ci"][1]
    with pytest.raises(ValueError):
        total_nll_ratio([1.0, 2.0], [1.0])


def test_realrom_script_gap_and_order(tmp_path):
    bpb = tmp_path / "bpb"
    bpb.mkdir()
    for m, rom in (("cpt-abl-base", 15.0), ("cpt-abl-ro0", 20.0), ("gemma-3-1b-pt", 30.0)):
        sets = {
            "real_romanized": {"bpb": 1.0, "per_text_nll": [rom, rom], "per_text_bytes": [8, 8]},
            "real_romanized_sinhala": {"bpb": 1.0, "per_text_nll": [10.0, 10.0], "per_text_bytes": [20, 20]},
        }
        (bpb / f"bpb_{m}.json").write_text(json.dumps({"model": m, "sets": sets}), encoding="utf-8")
    t = er.realrom_tables(bpb)
    assert list(t["real_romanized"]["models"]) == ["gemma-3-1b-pt", "cpt-abl-ro0", "cpt-abl-base"]
    gap = er.script_gap_table(bpb)
    assert list(gap) == ["gemma-3-1b-pt", "cpt-abl-ro0", "cpt-abl-base"]
    assert gap["cpt-abl-ro0"]["ratio"] == pytest.approx(2.0) and gap["cpt-abl-base"]["ratio"] == pytest.approx(1.5)
    md = er.tables_md({"mc": {}, "translate": {}, "realrom": t, "script_gap": gap})
    assert "Romanized vs Sinhala script" in md and "| cpt-abl-base | +50.0% |" in md


def test_option_length_rates_and_prediction_share():
    rows = [
        {"answer": 2, "n_bytes": [3, 5, 9, 4], "logprob": [-1.0, -9.0, -9.0, -9.0]},
        {"answer": 0, "n_bytes": [2, 6, 6, 3], "logprob": [-9.0, -1.0, -9.0, -9.0]},
    ]
    assert er.option_length_rates(rows) == {"longest": 0.5, "shortest": 0.5}  # ties: lowest option number
    assert er.prediction_share(rows) == [0.5, 0.5, 0.0, 0.0]
    t = er.mc_tables({"belebele_sin_Sinh": {"m": {"rows": rows}}})["belebele_sin_Sinh"]
    assert t["longest"] == 0.5 and t["best_simple"] == 0.5
    assert t["models"]["m"]["pred_share"] == [0.5, 0.5, 0.0, 0.0]


class _Stop(Exception):
    pass


def test_translate_and_realrom_check_sacrebleu_before_any_work(tmp_path, monkeypatch):
    # Kaggle, 2026-12-31: the notebooks install with --no-deps, so sacrebleu's portalocker was missing and
    # translation crashed only after the first model had generated every sentence
    calls = []

    def stop(*a, **k):
        calls.append("sacrebleu")
        raise _Stop

    monkeypatch.setattr(er, "require_sacrebleu", stop)
    monkeypatch.setattr(er, "pull_results", lambda *a, **k: calls.append("pull"))
    with pytest.raises(_Stop):
        er.run("translate", None, "translate", None, "u", None, tmp_path, Deadline(100))
    with pytest.raises(_Stop):
        er.realrom("u", None, tmp_path)
    assert calls == ["sacrebleu", "sacrebleu"]


def test_require_sacrebleu_installs_its_dependencies(monkeypatch):
    import sfm.env

    seen = {}
    monkeypatch.setattr(sfm.env, "ensure_packages", lambda req: seen.update(req) or [])
    pytest.importorskip("sacrebleu")
    er.require_sacrebleu()
    assert {"portalocker", "sacrebleu", "regex", "tabulate", "colorama", "lxml"} <= set(seen)
