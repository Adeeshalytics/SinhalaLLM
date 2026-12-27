"""Small Hugging Face Hub helpers used by every notebook: push/pull result folders."""

from __future__ import annotations

from pathlib import Path


def push_folder(
    local: str | Path,
    repo_id: str,
    path_in_repo: str = "",
    repo_type: str = "dataset",
    token: str | None = None,
    private: bool = True,
    message: str = "update",
    allow_patterns: list[str] | None = None,
    delete_patterns: list[str] | None = None,
    squash: bool = False,
) -> str:
    """Upload a folder; delete_patterns removes matching remote files (relative to path_in_repo) in the same commit.

    squash=True then squashes the repo's history into one commit, so files replaced by this upload stop counting
    against the account's private storage (old checkpoints otherwise stay in the history: DECISIONS.md #68).
    A failed squash only prints a warning: the upload itself has succeeded.
    """
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type=repo_type, private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(local),
        repo_id=repo_id,
        repo_type=repo_type,
        path_in_repo=path_in_repo or None,
        commit_message=message,
        allow_patterns=allow_patterns,
        delete_patterns=delete_patterns,
    )
    if squash:
        try:
            api.super_squash_history(repo_id, repo_type=repo_type, commit_message=message)
        except Exception as e:  # noqa: BLE001 (storage clean-up must never stop a training run)
            print(f"[hub] WARNING: could not squash the history of {repo_id}: {e}")
    return f"https://huggingface.co/{'datasets/' if repo_type == 'dataset' else ''}{repo_id}"


def pull_folder(
    repo_id: str, path_in_repo: str, local: str | Path, repo_type: str = "dataset", token: str | None = None
) -> Path | None:
    """Download `path_in_repo/**` into `local` (keeping the sub-path). None if the repo/path is absent."""
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi(token=token)
    if not api.repo_exists(repo_id, repo_type=repo_type):
        return None
    files = [
        f for f in api.list_repo_files(repo_id, repo_type=repo_type) if f.startswith(path_in_repo.rstrip("/") + "/")
    ]
    if not files:
        return None
    snapshot_download(
        repo_id,
        repo_type=repo_type,
        allow_patterns=[f"{path_in_repo.rstrip('/')}/**"],
        local_dir=str(local),
        token=token,
    )
    return Path(local) / path_in_repo
