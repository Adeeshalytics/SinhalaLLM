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
) -> str:
    """Upload a folder; delete_patterns removes matching remote files (relative to path_in_repo) in the same commit."""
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
