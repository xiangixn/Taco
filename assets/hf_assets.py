"""Download, verify, and prepare Tabero_X runtime assets from Hugging Face."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
from typing import Any, Callable, Iterable


COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True)
class AssetLock:
    schema_version: int
    repo_id: str
    repo_type: str
    revision: str
    source_branch: str
    source_commit: str
    manifest_path: str
    total_size_bytes: int
    paths: tuple[str, ...]
    excluded_paths: tuple[str, ...] = ()
    mount_paths: dict[str, str] = field(default_factory=dict)

    @property
    def mounts(self) -> tuple[tuple[str, str], ...]:
        return tuple((source, self.mount_paths.get(source, source)) for source in self.paths)


def validate_repo_relative_path(value: str) -> str:
    """Return a normalized POSIX repository path or raise ValueError."""
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"path must be a non-empty repository-relative POSIX path: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"path must be repository-relative without traversal: {value!r}")
    normalized = path.as_posix()
    if normalized != value or normalized == ".":
        raise ValueError(f"path must be a normalized repository-relative POSIX path: {value!r}")
    return normalized


def _require_commit(value: Any, field: str) -> str:
    if not isinstance(value, str) or COMMIT_RE.fullmatch(value) is None:
        raise ValueError(f"{field} must be a full 40-character lowercase hex commit SHA")
    return value


def load_lock(path: Path) -> AssetLock:
    """Load and validate an asset lock file."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("schema_version must be 1")
    repo_id = payload.get("repo_id")
    if not isinstance(repo_id, str) or repo_id.count("/") != 1:
        raise ValueError("repo_id must have the form OWNER/NAME")
    if payload.get("repo_type") != "dataset":
        raise ValueError("repo_type must be 'dataset'")
    source_git = payload.get("source_git")
    if not isinstance(source_git, dict):
        raise ValueError("source_git must be an object")
    source_branch = source_git.get("branch")
    if not isinstance(source_branch, str) or not source_branch.strip():
        raise ValueError("source_git.branch must be a non-empty string")
    paths_payload = payload.get("paths")
    if not isinstance(paths_payload, list) or not paths_payload:
        raise ValueError("paths must be a non-empty list")
    paths = tuple(validate_repo_relative_path(item) for item in paths_payload)
    if len(set(paths)) != len(paths):
        raise ValueError("paths must not contain duplicates")
    mount_payload = payload.get("mount_paths", {})
    if not isinstance(mount_payload, dict) or not mount_payload.keys() <= set(paths):
        raise ValueError("mount_paths must map entries in paths to local destinations")
    mount_paths = {source: validate_repo_relative_path(destination) for source, destination in mount_payload.items()}
    destinations = {mount_paths.get(source, source) for source in paths}
    if len(destinations) != len(paths):
        raise ValueError("asset mount destinations must not contain duplicates")
    excluded_payload = payload.get("excluded_paths", [])
    if not isinstance(excluded_payload, list):
        raise ValueError("excluded_paths must be a list")
    excluded_paths = tuple(validate_repo_relative_path(item) for item in excluded_payload)
    if len(set(excluded_paths)) != len(excluded_paths):
        raise ValueError("excluded_paths must not contain duplicates")
    total_size_bytes = payload.get("total_size_bytes")
    if not isinstance(total_size_bytes, int) or total_size_bytes < 0:
        raise ValueError("total_size_bytes must be a non-negative integer")
    return AssetLock(
        schema_version=1,
        repo_id=repo_id,
        repo_type="dataset",
        revision=_require_commit(payload.get("revision"), "revision"),
        source_branch=source_branch,
        source_commit=_require_commit(source_git.get("commit"), "source_git.commit"),
        manifest_path=validate_repo_relative_path(payload.get("manifest")),
        total_size_bytes=total_size_bytes,
        paths=paths,
        excluded_paths=excluded_paths,
        mount_paths=mount_paths,
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_within(root: Path, relative_path: str) -> Path:
    root = root.resolve()
    candidate = (root / validate_repo_relative_path(relative_path)).resolve()
    if candidate != root and root not in candidate.parents:
        raise ValueError(f"path resolves outside root: {relative_path}")
    return candidate


def build_manifest(repo_root: Path, asset_paths: Iterable[str], source_git_commit: str) -> dict[str, Any]:
    """Build a deterministic SHA-256 manifest for complete asset trees."""
    source_git_commit = _require_commit(source_git_commit, "source_git_commit")
    root = repo_root.resolve()
    files: list[dict[str, Any]] = []
    normalized_paths = sorted({validate_repo_relative_path(path) for path in asset_paths})
    for relative_path in normalized_paths:
        asset_root = _resolve_within(root, relative_path)
        if not asset_root.is_dir() or asset_root.is_symlink():
            raise FileNotFoundError(f"asset directory is missing or is a symlink: {relative_path}")
        for candidate in sorted(asset_root.rglob("*")):
            if candidate.is_symlink():
                raise ValueError(f"asset tree contains a symlink: {candidate.relative_to(root)}")
            if not candidate.is_file():
                continue
            files.append(
                {
                    "path": (PurePosixPath(relative_path) / candidate.relative_to(asset_root)).as_posix(),
                    "size": candidate.stat().st_size,
                    "sha256": sha256_file(candidate),
                }
            )
    files.sort(key=lambda entry: entry["path"])
    return {
        "schema_version": 1,
        "source_git_commit": source_git_commit,
        "total_size_bytes": sum(entry["size"] for entry in files),
        "files": files,
    }


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or not isinstance(payload.get("files"), list):
        raise ValueError("invalid manifest schema")
    return payload


def verify_manifest(root: Path, manifest: dict[str, Any]) -> list[str]:
    """Return all missing, size-mismatched, or hash-mismatched files."""
    errors: list[str] = []
    seen: set[str] = set()
    for entry in manifest.get("files", []):
        if not isinstance(entry, dict):
            errors.append("manifest contains a non-object file entry")
            continue
        relative_path = validate_repo_relative_path(entry.get("path"))
        if relative_path in seen:
            errors.append(f"duplicate manifest path: {relative_path}")
            continue
        seen.add(relative_path)
        path = _resolve_within(root, relative_path)
        if not path.is_file():
            errors.append(f"missing file: {relative_path}")
            continue
        expected_size = entry.get("size")
        if path.stat().st_size != expected_size:
            errors.append(
                f"size mismatch: {relative_path}: expected {expected_size}, got {path.stat().st_size}"
            )
            continue
        expected_sha = entry.get("sha256")
        actual_sha = sha256_file(path)
        if actual_sha != expected_sha:
            errors.append(f"sha256 mismatch: {relative_path}: expected {expected_sha}, got {actual_sha}")
    expected_total = manifest.get("total_size_bytes")
    actual_total = sum(entry.get("size", 0) for entry in manifest.get("files", []) if isinstance(entry, dict))
    if expected_total != actual_total:
        errors.append(f"manifest total mismatch: expected {expected_total}, entries sum to {actual_total}")
    return errors


def materialization_errors(
    repo_root: Path,
    snapshot_root: Path,
    lock: AssetLock,
    *,
    mode: str = "symlink",
) -> list[str]:
    errors: list[str] = []
    for source_path, destination_path in lock.mounts:
        source = _resolve_within(snapshot_root, source_path)
        destination = repo_root.resolve() / destination_path
        if not source.is_dir():
            errors.append(f"snapshot directory missing: {source_path}")
            continue
        if mode == "copy" and destination.is_dir() and not destination.is_symlink():
            continue
        if destination.is_symlink():
            if destination.resolve() != source.resolve():
                errors.append(f"wrong symlink: {destination_path}")
        elif destination.exists():
            errors.append(f"destination is a real file or directory: {destination_path}")
        else:
            errors.append(f"destination missing: {destination_path}")
    return errors


def materialize_assets(
    repo_root: Path,
    snapshot_root: Path,
    lock: AssetLock,
    *,
    mode: str = "symlink",
    repair_links: bool = False,
) -> None:
    """Materialize all locked asset paths without overwriting real data."""
    if mode not in {"symlink", "copy"}:
        raise ValueError("mode must be 'symlink' or 'copy'")
    repo_root = repo_root.resolve()
    snapshot_root = snapshot_root.resolve()
    actions: list[tuple[Path, Path, bool]] = []
    for source_path, destination_path in lock.mounts:
        source = _resolve_within(snapshot_root, source_path)
        destination = repo_root / destination_path
        if not source.is_dir():
            raise FileNotFoundError(f"snapshot directory missing: {source_path}")
        if destination.is_symlink():
            if destination.resolve() == source.resolve():
                continue
            if not repair_links:
                raise FileExistsError(f"destination is a wrong symlink: {destination_path}")
            actions.append((source, destination, True))
            continue
        if destination.exists():
            raise FileExistsError(f"destination is a real file or directory: {destination_path}")
        actions.append((source, destination, False))

    for source, destination, replace_link in actions:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if replace_link:
            destination.unlink()
        if mode == "copy":
            shutil.copytree(source, destination)
        else:
            relative_target = os.path.relpath(source, start=destination.parent)
            destination.symlink_to(relative_target, target_is_directory=True)


Downloader = Callable[..., Any]


def _preflight_store(asset_store: Path, required_bytes: int) -> None:
    asset_store.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(asset_store).free
    if free_bytes < required_bytes:
        raise OSError(f"asset store has {free_bytes} free bytes but requires at least {required_bytes}")
    with tempfile.NamedTemporaryFile(prefix=".tabero-write-probe-", dir=asset_store):
        pass


def fetch_assets(
    *,
    repo_root: Path,
    lock_path: Path,
    asset_store: Path,
    mode: str = "symlink",
    check: bool = False,
    repair_links: bool = False,
    downloader: Downloader | None = None,
) -> Path:
    """Download, verify, and materialize all assets from one immutable revision."""
    repo_root = repo_root.resolve()
    lock = load_lock(lock_path)
    snapshot_root = asset_store.expanduser().resolve() / lock.revision

    if not check:
        _preflight_store(asset_store.expanduser().resolve(), lock.total_size_bytes)
        if downloader is None:
            from huggingface_hub import snapshot_download

            downloader = snapshot_download
        downloader(
            repo_id=lock.repo_id,
            repo_type=lock.repo_type,
            revision=lock.revision,
            local_dir=snapshot_root,
            allow_patterns=[*(f"{path}/**" for path in lock.paths), lock.manifest_path],
            ignore_patterns=[pattern for path in lock.excluded_paths for pattern in (path, f"{path}/**")],
        )

    manifest_file = snapshot_root / lock.manifest_path
    if not manifest_file.is_file():
        raise FileNotFoundError(f"asset manifest is missing: {manifest_file}")
    manifest = load_manifest(manifest_file)
    if manifest.get("source_git_commit") != lock.source_commit:
        raise RuntimeError("manifest source_git_commit does not match the lock file")
    if manifest.get("total_size_bytes") != lock.total_size_bytes:
        raise RuntimeError("manifest total_size_bytes does not match the lock file")
    # Keep the published manifest immutable; explicitly retired assets need
    # neither downloading nor local verification. The lock's size still refers
    # to the full published revision, preserving its metadata consistency check.
    if lock.excluded_paths:
        if sum(entry["size"] for entry in manifest["files"]) != manifest["total_size_bytes"]:
            raise RuntimeError("manifest total_size_bytes does not match its file entries")
        files = [
            entry for entry in manifest["files"]
            if not any(
                entry["path"] == path or entry["path"].startswith(f"{path}/")
                for path in lock.excluded_paths
            )
        ]
        manifest = {**manifest, "files": files, "total_size_bytes": sum(entry["size"] for entry in files)}
    errors = verify_manifest(snapshot_root, manifest)
    if errors:
        raise RuntimeError("asset verification failed:\n" + "\n".join(errors))

    if check:
        errors = materialization_errors(repo_root, snapshot_root, lock, mode=mode)
        if errors:
            raise RuntimeError("asset materialization check failed:\n" + "\n".join(errors))
    else:
        materialize_assets(
            repo_root,
            snapshot_root,
            lock,
            mode=mode,
            repair_links=repair_links,
        )
    return snapshot_root


def _parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    default_lock = repo_root / "assets" / "hf_assets.lock.json"
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    fetch = commands.add_parser("fetch", help="Download and deploy the pinned assets")
    check = commands.add_parser("check", help="Check local assets and links offline")
    for command in (fetch, check):
        command.add_argument("--repo-root", type=Path, default=repo_root)
        command.add_argument("--lock", type=Path, default=default_lock)
        command.add_argument("--asset-store", type=Path, default=repo_root / ".assets")
        command.add_argument("--mode", choices=("symlink", "copy"), default="symlink")
    fetch.add_argument("--repair-links", action="store_true", help="Replace incorrect symlinks")
    check.set_defaults(repair_links=False)

    create = commands.add_parser("create-manifest", help="Generate a manifest for publishing assets")
    create.add_argument("--repo-root", type=Path, default=repo_root)
    create.add_argument("--lock", type=Path, default=default_lock)
    create.add_argument("--source-git-commit", required=True)
    create.add_argument("--output", type=Path, required=True)

    verify = commands.add_parser("verify-manifest", help="Check a directory against a manifest")
    verify.add_argument("--root", type=Path, required=True)
    verify.add_argument("--manifest", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.command in {"fetch", "check"}:
        check = args.command == "check"
        snapshot_root = fetch_assets(
            repo_root=args.repo_root,
            lock_path=args.lock,
            asset_store=args.asset_store,
            mode=args.mode,
            check=check,
            repair_links=args.repair_links,
        )
        print(f"{'Verified assets at' if check else 'Assets ready at'}: {snapshot_root}")
    elif args.command == "create-manifest":
        lock = load_lock(args.lock)
        manifest = build_manifest(
            args.repo_root, (destination for _, destination in lock.mounts), args.source_git_commit
        )
        write_manifest(args.output, manifest)
        print(f"Manifest: {args.output}")
        print(f"Files: {len(manifest['files'])}")
        print(f"Bytes: {manifest['total_size_bytes']}")
    else:
        manifest = load_manifest(args.manifest)
        errors = verify_manifest(args.root, manifest)
        if errors:
            raise RuntimeError("asset verification failed:\n" + "\n".join(errors))
        print(f"Verified {len(manifest['files'])} files ({manifest['total_size_bytes']} bytes)")


if __name__ == "__main__":
    main()
