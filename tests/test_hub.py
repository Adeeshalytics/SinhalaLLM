"""sfm.hub.push_folder: the optional history squash after an upload (no network: HfApi is faked)."""

from __future__ import annotations

import sys
import types

import pytest

from sfm.hub import push_folder


class FakeApi:
    calls: list = []
    fail_squash = False

    def __init__(self, token=None):
        pass

    def create_repo(self, repo_id, **kw):
        FakeApi.calls.append(("create", repo_id))

    def upload_folder(self, **kw):
        FakeApi.calls.append(("upload", kw["repo_id"], kw["delete_patterns"]))

    def super_squash_history(self, repo_id, **kw):
        if FakeApi.fail_squash:
            raise RuntimeError("hub said no")
        FakeApi.calls.append(("squash", repo_id, kw["repo_type"]))


@pytest.fixture
def fake_hub(monkeypatch):
    FakeApi.calls, FakeApi.fail_squash = [], False
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=FakeApi))
    return FakeApi


def test_push_does_not_squash_by_default(fake_hub, tmp_path):
    push_folder(tmp_path, "u/r", repo_type="model")
    assert [c[0] for c in fake_hub.calls] == ["create", "upload"]


def test_push_squashes_after_the_upload(fake_hub, tmp_path):
    push_folder(tmp_path, "u/r", "checkpoint", repo_type="model", delete_patterns=["*"], squash=True)
    assert fake_hub.calls == [("create", "u/r"), ("upload", "u/r", ["*"]), ("squash", "u/r", "model")]


def test_failed_squash_only_warns(fake_hub, tmp_path, capsys):
    fake_hub.fail_squash = True
    push_folder(tmp_path, "u/r", repo_type="model", squash=True)
    assert "could not squash" in capsys.readouterr().out
