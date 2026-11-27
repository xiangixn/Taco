"""File and provenance helpers; importing this module does not start Isaac."""

import hashlib
import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def output_path(path):
    """Resolve generated output inside this checkout, following parent symlinks."""
    path = Path(path).expanduser().resolve()
    if path == PROJECT_ROOT or PROJECT_ROOT not in path.parents:
        raise ValueError(f"Output must stay inside the selected checkout {PROJECT_ROOT}: {path}")
    return path


def new_directory(path):
    path = output_path(path)
    path.mkdir(parents=True, exist_ok=False)
    return path


def replay_output_directories(output_file, video_root):
    """Require unused artifact directories; logs live outside these directories."""
    if not output_file or not video_root:
        raise ValueError("Protected replay requires explicit HDF5 and video output paths")
    raw_directories = [Path(output_file).expanduser().absolute().parent,
                       Path(video_root).expanduser().absolute()]
    directories = []
    for path in raw_directories:
        if any(p.is_symlink() for p in (path, *path.parents)):
            raise ValueError(f"Replay output must not pass through a symlink: {path}")
        path = output_path(path)
        if path.exists():
            raise FileExistsError(f"Replay output already exists; use a new attempt: {path}")
        directories.append(path)
    left, right = directories
    if left == right or left in right.parents or right in left.parents:
        raise ValueError("HDF5 and video output directories must be separate")
    return directories


def reserve_replay_outputs(output_file, video_root):
    """Claim fresh directories before Isaac opens HDF5 or writes video frames."""
    for path in replay_output_directories(output_file, video_root):
        path.mkdir(parents=True, exist_ok=False)


def latest_trial_check(trial):
    """Read the latest attempt, also supporting legacy flat trial directories."""
    trial = Path(trial)
    attempts = sorted(
        (p for p in trial.glob("attempt_*") if p.name[8:].isdigit()),
        key=lambda p: int(p.name[8:]),
    )
    for directory in reversed([trial, *attempts]):
        check = directory / "CHECK.json"
        if check.is_file():
            return check
    return None


def trial_checks(checks_root):
    for trial in sorted(Path(checks_root).glob("*")):
        if trial.is_dir():
            check = latest_trial_check(trial)
            if check is not None:
                yield check


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def asset_file(root, name):
    if Path(name).name != name or name in (".", ".."):
        raise ValueError(f"Invalid asset id: {name}")
    for ext in ("usda", "usdc", "usd"):
        p = Path(root) / name / f"{name}.{ext}"
        if p.is_file():
            return p
    raise FileNotFoundError(f"No wrapper for {name} under {root}")
