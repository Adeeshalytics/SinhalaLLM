import time

import pytest

from sfm import env


def test_get_secret_from_env(monkeypatch):
    monkeypatch.setenv("SFM_TEST_SECRET", "abc")
    assert env.get_secret("SFM_TEST_SECRET") == "abc"


def test_get_secret_default_and_required(monkeypatch):
    monkeypatch.delenv("SFM_MISSING", raising=False)
    assert env.get_secret("SFM_MISSING") is None
    assert env.get_secret("SFM_MISSING", default="d") == "d"
    with pytest.raises(RuntimeError, match="RUNBOOK"):
        env.get_secret("SFM_MISSING", required=True)


def test_runtime_detection(monkeypatch):
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    assert env.runtime() == "kaggle"


def test_deadline():
    d = env.Deadline(max_minutes=10, margin_minutes=2)
    assert not d.should_stop()
    d.start -= 9 * 60  # pretend 9 minutes passed
    assert d.should_stop()
    assert 0.9 < d.remaining_minutes() < 1.1


def test_every():
    e = env.Every(minutes=1 / 600)  # 0.1 s
    assert not e()
    time.sleep(0.12)
    assert e()
    assert not e()


def test_set_seed_and_report():
    import random

    env.set_seed(7)
    a = random.random()
    env.set_seed(7)
    assert random.random() == a
    rep = env.device_report()
    assert rep["runtime"] in {"kaggle", "colab", "local"}


def test_native_bf16_by_capability():
    assert not env.has_native_bf16((7, 5))  # T4
    assert not env.has_native_bf16((6, 0))  # P100
    assert env.has_native_bf16((8, 0))  # A100
    assert env.has_native_bf16((8, 9))  # L4


def test_ensure_packages_installs_nothing_locally(monkeypatch):
    from sfm import env

    monkeypatch.setattr(env, "runtime", lambda: "local")
    assert env.ensure_packages({"surely_not_a_real_module_xyz": "nope"}) == []
    monkeypatch.setattr(env, "runtime", lambda: "kaggle")
    assert env.ensure_packages({"json": "json"}) == []  # present: nothing to install


def test_use_one_gpu_hides_the_others_unless_already_chosen(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert env.use_one_gpu() is True
    assert env.os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert env.use_one_gpu() is False  # an explicit choice is kept
    assert env.os.environ["CUDA_VISIBLE_DEVICES"] == "1"
