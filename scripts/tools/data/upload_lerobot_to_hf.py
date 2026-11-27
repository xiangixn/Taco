#!/usr/bin/env python3
"""Validate and upload a LeRobot v2.1 dataset to Hugging Face.

Only ``data/`` and ``meta/`` are uploaded. The local ``videos/`` directory, if
present, is intentionally excluded.

Examples:

    python scripts/tools/data/upload_lerobot_to_hf.py \
        --dataset realworld \
        --repo-id your_username/realworld_replayed_tabero \
        --validate-only

    python scripts/tools/data/upload_lerobot_to_hf.py \
        --dataset tabero_force \
        --repo-id your_username/tabero_force_all_libero_suites

    python scripts/tools/data/upload_lerobot_to_hf.py \
        --local-dir /absolute/path/to/lerobot_dataset \
        --repo-id your_username/your_dataset
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

try:
    from huggingface_hub.utils import HfHubHTTPError
except ImportError:  # pragma: no cover - compatibility with older huggingface_hub
    from huggingface_hub import HfHubHTTPError  # type: ignore[attr-defined,no-redef]


REPO_TYPE = "dataset"
DEFAULT_TAG = "v2.1"
PROJECT_ROOT = Path(__file__).resolve().parents[3]

EXPECTED_DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
EXPECTED_VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"

DATASET_DEFAULT_DIRS = {
    "tabero": (
        PROJECT_ROOT
        / "benchmarks"
        / "datasets"
        / "tabero_pi0"
        / "tabero_all_libero_suites"
    ),
    "tabero_force": (
        PROJECT_ROOT
        / "benchmarks"
        / "datasets"
        / "tabero_force_pi0"
        / "tabero_force_all_libero_suites"
    ),
    "tabero_binary": (
        PROJECT_ROOT
        / "benchmarks"
        / "datasets"
        / "tabero_pi0_binary"
        / "tabero_binary_all_libero_suites"
    ),
    "realworld": Path(
        "/home/hkust/tactile_umi/dataset/xx_leroobot/realworld_replayed_tabero"
    ),
}


def _default_local_path(dataset: str) -> Path:
    try:
        return DATASET_DEFAULT_DIRS[dataset]
    except KeyError as exc:
        supported = ", ".join(DATASET_DEFAULT_DIRS)
        raise ValueError(f"Unknown dataset preset {dataset!r}; choose one of: {supported}") from exc


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _read_first_jsonl(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                return json.loads(line)
    raise ValueError(f"{path} is empty")


def validate_local_dataset(local_dir: Path) -> None:
    """Reject incomplete, stale, or non-v2.1 LeRobot dataset layouts."""
    required_files = [
        local_dir / "meta" / "info.json",
        local_dir / "meta" / "tasks.jsonl",
        local_dir / "meta" / "episodes.jsonl",
        local_dir / "meta" / "episodes_stats.jsonl",
    ]
    missing = [str(path) for path in required_files if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required meta files:\n" + "\n".join(missing))

    stale_paths = [
        local_dir / "meta" / "stats.json",
        local_dir / "meta" / "tasks.parquet",
        local_dir / "meta" / "episodes",
    ]
    stale = [str(path) for path in stale_paths if path.exists()]
    if stale:
        raise ValueError("Found stale LeRobot v3 files/dirs:\n" + "\n".join(stale))

    bad_parquets = sorted(local_dir.glob("data/chunk-*/file-*.parquet"))
    if bad_parquets:
        raise ValueError(f"Found v3-style parquet names, for example: {bad_parquets[0]}")

    info = _load_json(local_dir / "meta" / "info.json")
    if info.get("codebase_version") != DEFAULT_TAG:
        raise ValueError(
            f"meta/info.json codebase_version is {info.get('codebase_version')!r}, "
            f"expected {DEFAULT_TAG!r}"
        )
    if info.get("data_path") != EXPECTED_DATA_PATH:
        raise ValueError(f"Unexpected data_path: {info.get('data_path')!r}")
    if info.get("video_path") != EXPECTED_VIDEO_PATH:
        raise ValueError(f"Unexpected video_path: {info.get('video_path')!r}")
    if info.get("chunks_size") != 1000:
        raise ValueError(f"Unexpected chunks_size: {info.get('chunks_size')!r}")

    data_files = sorted(local_dir.glob("data/chunk-*/episode_*.parquet"))
    total_episodes = info.get("total_episodes")
    if not data_files:
        raise ValueError(f"No parquet files found under {local_dir / 'data'}")
    if total_episodes is not None and len(data_files) != total_episodes:
        raise ValueError(
            f"Found {len(data_files)} parquet files, but total_episodes={total_episodes}"
        )

    stats_row = _read_first_jsonl(local_dir / "meta" / "episodes_stats.jsonl")
    if set(stats_row) != {"episode_index", "stats"}:
        raise ValueError(
            "episodes_stats.jsonl row keys are "
            f"{sorted(stats_row)}, expected episode_index/stats"
        )
    if not isinstance(stats_row["stats"], dict) or not stats_row["stats"]:
        raise ValueError("episodes_stats.jsonl looks like a placeholder: empty stats")

    for feature, feature_stats in stats_row["stats"].items():
        if not isinstance(feature_stats, dict):
            raise ValueError(f"Stats for {feature!r} must be a dict")
        missing_stats = {"min", "max", "mean", "std", "count"} - set(feature_stats)
        if missing_stats:
            raise ValueError(f"Stats for {feature!r} missing keys: {sorted(missing_stats)}")

    print(f"Local dataset OK: {local_dir}")
    print(f"  codebase_version={info['codebase_version']}")
    print(f"  robot_type={info.get('robot_type')}")
    print(f"  total_episodes={total_episodes}, total_frames={info.get('total_frames')}")
    print(f"  validated_features={len(info.get('features', {}))}")


def upload_dataset(args: argparse.Namespace, api: HfApi) -> None:
    """Upload one commit containing only data/, meta/, and .gitattributes."""
    if args.create_repo:
        api.create_repo(
            repo_id=args.repo_id,
            repo_type=REPO_TYPE,
            private=args.private,
            exist_ok=True,
            token=args.token,
        )

    delete_patterns = ["data/**", "meta/**"] if args.delete_remote else None
    commit_info = api.upload_folder(
        repo_id=args.repo_id,
        repo_type=REPO_TYPE,
        revision=args.revision,
        folder_path=str(args.local_dir),
        allow_patterns=[".gitattributes", "data/**", "meta/**"],
        ignore_patterns=["**/__pycache__/**", "**/*.pyc", ".DS_Store"],
        delete_patterns=delete_patterns,
        commit_message=args.commit_message,
        token=args.token,
    )
    print(f"Uploaded to {args.repo_id}@{args.revision}")
    print(f"  commit: {commit_info.oid}")


def create_or_move_tag(args: argparse.Namespace, api: HfApi) -> None:
    if args.retag:
        try:
            api.delete_tag(
                repo_id=args.repo_id,
                repo_type=REPO_TYPE,
                tag=args.tag,
                token=args.token,
            )
            print(f"Deleted existing tag {args.tag}")
        except HfHubHTTPError as exc:
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
            if status_code != 404:
                raise

    api.create_tag(
        repo_id=args.repo_id,
        repo_type=REPO_TYPE,
        revision=args.revision,
        tag=args.tag,
        tag_message=f"LeRobot {args.tag} dataset format",
        exist_ok=not args.retag,
        token=args.token,
    )
    print(f"Tagged {args.repo_id}@{args.revision} as {args.tag}")
    print(f"  https://huggingface.co/datasets/{args.repo_id}/tree/{args.tag}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate and upload a LeRobot v2.1 dataset to Hugging Face "
            "(only data/ and meta/; never videos/)."
        )
    )
    parser.add_argument(
        "--dataset",
        choices=tuple(DATASET_DEFAULT_DIRS),
        default="realworld",
        help="Local dataset preset used when --local-dir is omitted (default: realworld).",
    )
    parser.add_argument(
        "--local-dir",
        "--local-path",
        dest="local_dir",
        type=Path,
        default=None,
        help="Explicit dataset root; takes precedence over --dataset.",
    )
    parser.add_argument(
        "--repo-id",
        required=True,
        help="Hugging Face dataset repo, for example username/dataset_name.",
    )
    parser.add_argument("--revision", default="main", help="Branch/revision to upload to and tag.")
    parser.add_argument("--tag", default=DEFAULT_TAG)
    parser.add_argument("--token", default=None, help="Defaults to HF_TOKEN or the cached HF login.")
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the dataset repo as private if it does not exist.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Only validate the local folder and exit.",
    )
    parser.add_argument(
        "--tag-only",
        action="store_true",
        help="Skip local validation/upload and only create or move the tag.",
    )
    parser.add_argument("--skip-tag", action="store_true", help="Upload without creating a tag.")
    parser.add_argument("--no-create-repo", dest="create_repo", action="store_false")
    parser.set_defaults(create_repo=True)
    parser.add_argument(
        "--no-delete-remote",
        dest="delete_remote",
        action="store_false",
        help="Do not delete remote data/ and meta/ paths during upload.",
    )
    parser.set_defaults(delete_remote=True)
    parser.add_argument(
        "--no-retag",
        dest="retag",
        action="store_false",
        help="Keep an existing tag instead of moving it to the uploaded revision.",
    )
    parser.set_defaults(retag=True)
    parser.add_argument("--commit-message", default="Upload LeRobot v2.1 dataset")

    args = parser.parse_args()
    if args.validate_only and args.tag_only:
        parser.error("--validate-only and --tag-only cannot be used together")
    if args.tag_only and args.skip_tag:
        parser.error("--tag-only and --skip-tag cannot be used together")

    args.local_dir = (
        args.local_dir.expanduser().resolve()
        if args.local_dir is not None
        else _default_local_path(args.dataset).expanduser().resolve()
    )
    return args


def main() -> None:
    args = parse_args()

    if args.validate_only:
        validate_local_dataset(args.local_dir)
        return

    api = HfApi(token=args.token)
    if not args.tag_only:
        validate_local_dataset(args.local_dir)
        upload_dataset(args, api)

    if not args.skip_tag:
        create_or_move_tag(args, api)


if __name__ == "__main__":
    main()
