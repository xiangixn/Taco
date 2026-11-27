#!/usr/bin/env python3
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Adapted from NathanWu7/Tabero LIBERO converters (f57f147c4abd).
# https://github.com/NathanWu7/Tabero/tree/f57f147c4abd0c223186878ff595e4a0089c0fbe/benchmarks/common
# Modified for Tabero-X: unified profiles and shared conversion functions.
"""Convert Isaac LIBERO replay HDF5 files and videos to LeRobot datasets.

Profiles select the output schema; all profiles share discovery, conversion and
episode writing. See benchmarks/README.md for commands and migration details.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import h5py
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

SUITES = ("libero_10", "libero_spatial", "libero_goal", "libero_object")
ProfileName = Literal["openpi", "tabero-binary", "tabero-force", "tabero"]


@dataclass(frozen=True)
class Profile:
    action_dim: int
    force_key: str | None = None
    tactile: bool = False
    paired: bool = False
    task_suites: tuple[str, ...] = SUITES


PROFILES = {
    "openpi": Profile(7),
    "tabero-binary": Profile(7, paired=True, task_suites=("libero_object",)),
    "tabero-force": Profile(13, force_key="gripper_force"),
    "tabero": Profile(13, force_key="tactile_gripper_force", tactile=True, paired=True),
}


@dataclass
class Config:
    profile: ProfileName
    data_root: Path
    output_dir: Path
    # Dataset name inside output_dir. Derived from the profile/suites if omitted.
    repo_name: str | None = None

    # Defaults to all four suites, or libero_object for tabero-binary.
    task_suites: tuple[str, ...] | None = None

    # Optional JSON mapping suite names to task IDs; otherwise use all selected tasks.
    task_subset: Path | None = None

    fps: int = 20

    # Default: paired for tabero/tabero-binary; single for openpi/tabero-force.
    source_mode: Literal["single", "paired"] | None = None

    hdf5_folder: Path | None = None
    video_dir: Path | None = None
    strong_data_root: Path | None = None
    soft_data_root: Path | None = None
    strong_adverbs: tuple[str, ...] = ("firmly", "tightly")
    soft_adverbs: tuple[str, ...] = ("gently", "softly")
    prompt_seed: int = 0
    force_history_len: int = 8
    marker_history_len: int = 8
    tactile_sensors: tuple[str, str] = ("gsmini_left", "gsmini_right")
    tactile_output_type: str = "tactile_rgb"

    def __post_init__(self):
        profile = PROFILES[self.profile]
        if self.task_suites is None:
            self.task_suites = profile.task_suites
        if self.repo_name is None:
            prefix = "lerobot" if self.profile == "openpi" else self.profile.replace("-", "_")
            suffix = self.task_suites[0] if len(self.task_suites) == 1 else "all_libero_suites"
            self.repo_name = "tabero_binary" if self.profile == "tabero-binary" else f"{prefix}_{suffix}"
        custom_sources = self.strong_data_root is not None or self.soft_data_root is not None
        if (self.strong_data_root is None) != (self.soft_data_root is None):
            raise ValueError("Specify both --strong-data-root and --soft-data-root")
        if self.source_mode is None:
            self.source_mode = "paired" if custom_sources or profile.paired else "single"
        if self.source_mode == "single" and custom_sources:
            raise ValueError("Custom strong/soft roots require --source-mode paired")
        if self.source_mode == "paired" and (self.hdf5_folder is not None or self.video_dir is not None):
            raise ValueError("--hdf5-folder and --video-dir require --source-mode single")
        if profile.force_key and self.force_history_len < 1:
            raise ValueError("--force-history-len must be positive")
        if profile.tactile and not (self.force_history_len <= 8 and self.marker_history_len >= 0):
            raise ValueError("The 4x4 mosaic supports 1..8 history frames; marker history must be nonnegative")


@dataclass(frozen=True)
class Source:
    label: str
    hdf5_dir: Path
    video_root: Path
    adverbs: tuple[str, ...] = ()


def get_sources(config: Config) -> list[Source]:
    root = config.data_root.expanduser()
    if config.source_mode == "single":
        hdf5_dir = config.hdf5_folder or root / "replayed_demos"
        video_root = config.video_dir or root / "video_datasets"
        return [Source("default", hdf5_dir.expanduser(), video_root.expanduser())]
    strong = (config.strong_data_root or root / "firm_force").expanduser()
    soft = (config.soft_data_root or root / "gentle_force").expanduser()
    return [
        Source("strong", strong / "replayed_demos", strong / "video_datasets", config.strong_adverbs),
        Source("soft", soft / "replayed_demos", soft / "video_datasets", config.soft_adverbs),
    ]


def collect_files(config: Config) -> list[tuple[str, int, str, Source, Path]]:
    subset = json.loads(config.task_subset.expanduser().read_text()) if config.task_subset is not None else None
    sources = get_sources(config)
    for source in sources:
        if not source.hdf5_dir.is_dir():
            raise FileNotFoundError(source.hdf5_dir)
    files = []
    for suite in config.task_suites:
        task_config = PROJECT_ROOT / "benchmarks/datasets/libero/config" / f"{suite}.json"
        instructions = {
            task["task_id"]: task["language_instruction"] for task in json.loads(task_config.read_text())["tasks"]
        }
        by_task = {}
        for source in sources:
            paths = source.hdf5_dir.glob(f"{suite}_task*_*demo.hdf5")
            if config.profile == "tabero-binary":
                paths = sorted(paths)
            for path in paths:
                task_id = int(path.name.split("_task")[1].split("_")[0])
                if subset is not None and task_id not in subset.get(suite, []):
                    continue
                by_task.setdefault(task_id, []).append((source, path))
        for task_id, entries in sorted(by_task.items()):
            files.extend((suite, task_id, instructions[task_id], source, path) for source, path in entries)
    if not files:
        raise ValueError("No replay HDF5 files match the selected suites and task subset")
    return files


def read_video(path: Path, length: int) -> np.ndarray:
    capture = cv2.VideoCapture(str(path))
    frames = []
    while len(frames) < length:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (224, 224)))
    capture.release()
    return np.asarray(frames, dtype=np.uint8)


def quaternion_to_axis_angle(quaternions: np.ndarray) -> np.ndarray:
    """Convert Isaac WXYZ quaternions to rotation vectors.

    The original converter adapts robosuite quat2axisangle from XYZW to WXYZ:
    https://github.com/ARISE-Initiative/robosuite/blob/eafb81f54ffc104f905ee48a16bb15f059176ad3/robosuite/utils/transform_utils.py
    """
    rotations = []
    for quaternion in quaternions:
        w = min(1.0, max(-1.0, quaternion[0]))
        denominator = np.sqrt(1.0 - w * w)
        rotation = np.zeros(3) if math.isclose(denominator, 0.0) else quaternion[1:] * 2.0 * math.acos(w) / denominator
        rotations.append(rotation)
    return np.asarray(rotations, dtype=np.float32)


def convert_state(eef_pose: np.ndarray, gripper_position: np.ndarray) -> np.ndarray:
    """Return XYZ, axis-angle and the first finger's position (7D)."""
    gripper = gripper_position[:, :1] if gripper_position.ndim == 2 else gripper_position[:, None]
    return np.concatenate((eef_pose[:, :3], quaternion_to_axis_angle(eef_pose[:, 3:7]), gripper), axis=1).astype(
        np.float32
    )


def convert_actions(actions: np.ndarray, action_dim: int) -> np.ndarray:
    """Keep recorded gripper/force values; convert legacy 8D quaternion actions."""
    if action_dim == 7 and actions.shape[1] == 8:
        actions = np.concatenate((actions[:, :3], quaternion_to_axis_angle(actions[:, 3:7]), actions[:, 7:]), axis=1)
    if actions.shape[1] != action_dim:
        raise ValueError(f"Expected {action_dim}D actions, got {actions.shape[1]}D")
    return actions.astype(np.float32)


def sample_indices(length: int, target_length: int, key: str) -> np.ndarray:
    """Keep the original converters' deterministic sampling for short videos."""
    if target_length == length:
        return np.arange(length)
    seed = int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big")
    return np.sort(np.random.default_rng(seed).choice(length, size=target_length, replace=False))


def history_indices(length: int, window: int) -> np.ndarray:
    """Causal windows, padded at the start with the first observation."""
    return np.maximum(np.arange(length)[:, None] + np.arange(1 - window, 1), 0)


def force_history(force: np.ndarray, window: int) -> np.ndarray:
    """Select the sensor's current sample and retain left/right XYZ order."""
    current = force[:, 0].reshape(len(force), 6).astype(np.float32)
    return current[history_indices(len(force), window)]


def marker_history(markers: np.ndarray, window: int) -> np.ndarray:
    """Prepend the initial marker positions to the current-position history."""
    current = markers[:, :, 1].reshape(len(markers), -1, 2).astype(np.float32)
    initial = markers[0, :, 0].reshape(-1, 2).astype(np.float32)
    reference = np.broadcast_to(initial, (len(markers), 1, *initial.shape))
    return np.concatenate((reference, current[history_indices(len(markers), window)]), axis=1)


def tactile_mosaic(left: np.ndarray, right: np.ndarray, window: int) -> np.ndarray:
    """Build 224x224 mosaics: left history in columns 0/1, right in 2/3."""
    indices = history_indices(len(left), window)
    mosaics = np.zeros((len(left), 224, 224, 3), dtype=np.uint8)
    for offset, frames in ((0, left), (2, right)):
        tiles = np.asarray([cv2.resize(frame, (56, 56)) for frame in frames])
        for k in range(window):
            row, column = k // 2, offset + k % 2
            mosaics[:, row * 56 : (row + 1) * 56, column * 56 : (column + 1) * 56] = tiles[indices[:, k]]
    return mosaics


def choose_adverb(seed: int, key: str, adverbs: tuple[str, ...]) -> str:
    if not adverbs:
        return ""
    digest = hashlib.blake2b(f"{seed}:{key}".encode(), digest_size=8).digest()
    return adverbs[int.from_bytes(digest, "big") % len(adverbs)].strip()


def rewrite_instruction(instruction: str, adverb: str, seed: int, key: str) -> str:
    """Use the same deterministic prefix/suffix choice as the recorded datasets."""
    instruction, adverb = instruction.strip(), adverb.strip()
    if not adverb:
        return instruction
    if not instruction:
        return adverb
    if instruction.lower().startswith(f"{adverb} ") or instruction.lower().endswith(f" {adverb}"):
        return instruction
    if choose_adverb(seed, f"{key}:style", ("prefix", "suffix")) == "suffix":
        return f"{instruction} {adverb}"
    return f"{adverb} {instruction}"


def convert_episode(config: Config, trajectory: h5py.Group, video_root: Path, suite: str, task_id: int) -> dict | None:
    profile = PROFILES[config.profile]
    trajectory_id = trajectory.name.rsplit("/", 1)[-1]
    actions = convert_actions(trajectory["actions"][:], profile.action_dim)
    obs = trajectory["obs"]
    states = convert_state(obs["eef_pose"][:], obs["gripper_pos"][:])
    root = video_root / f"{suite}_task{task_id}"
    videos = {
        "image": root / "videos" / f"{trajectory_id}_agentview_rgb.mp4",
        "wrist_image": root / "videos" / f"{trajectory_id}_eye_in_hand_rgb.mp4",
    }
    if profile.tactile:
        for key, sensor in zip(("left", "right"), config.tactile_sensors):
            videos[key] = root / "tactile_outputs" / f"{trajectory_id}_{sensor}_{config.tactile_output_type}.mp4"
    images = {key: read_video(path, len(actions)) for key, path in videos.items()}
    length = min(len(frames) for frames in images.values())
    if length == 0:
        print(f"[SKIP] {trajectory.file.filename}:{trajectory_id}: missing or empty video")
        return None

    # Preserve each profile's existing short-video sampling, including its seed key.
    key = f"{config.prompt_seed}:{trajectory_id}"
    if config.profile == "openpi":
        key = trajectory_id
    elif config.profile == "tabero-force":
        key = f"{suite}:{task_id}:{trajectory_id}"
    indices = sample_indices(len(actions), length, key)
    episode = {"image": images["image"][:length], "wrist_image": images["wrist_image"][:length]}
    episode.update(state=states[indices], actions=actions[indices])
    if profile.force_key:
        episode[profile.force_key] = force_history(
            obs["gripper_net_force"][:][indices], config.force_history_len
        )
    if profile.tactile:
        episode["tactile_image"] = tactile_mosaic(
            images["left"][:length], images["right"][:length], config.force_history_len
        )
        episode["tactile_marker_motion"] = marker_history(
            obs["gripper_marker_motion"][:][indices], config.marker_history_len
        )
    return episode


def dataset_features(episode: dict[str, np.ndarray]) -> dict:
    return {
        key: {
            "dtype": "image" if key.endswith("image") else "float32",
            "shape": values.shape[1:],
            "names": ["height", "width", "channel"] if key.endswith("image") else [key],
        }
        for key, values in episode.items()
    }


def main(config: Config) -> None:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    files = collect_files(config)
    output_path = config.output_dir.expanduser() / config.repo_name
    print(f"Profile: {config.profile}; output: {output_path}")
    dataset = None
    episodes = frames = 0
    for suite, task_id, instruction, source, path in tqdm(files, desc="Replay files"):
        failed = set()
        # Binary recordings historically rely on the successful episodes in HDF5.
        if config.profile != "tabero-binary":
            video_dir = source.video_root / f"{suite}_task{task_id}" / "videos"
            failed = {f"demo_{p.name.split('_')[1]}" for p in video_dir.glob("*.mp4") if "failed" in p.name}
        with h5py.File(path, "r") as file:
            data = file["data"]
            names = sorted(
                (name for name in data if name.startswith("demo_")), key=lambda name: int(name.split("_")[1])
            )
            for name in names:
                if name in failed:
                    continue
                episode = convert_episode(config, data[name], source.video_root, suite, task_id)
                if episode is None:
                    continue
                if dataset is None:
                    dataset = LeRobotDataset.create(
                        repo_id=config.repo_name,
                        root=output_path,
                        robot_type="franka",
                        fps=config.fps,
                        features=dataset_features(episode),
                        image_writer_threads=10,
                        image_writer_processes=5,
                    )
                key = f"{source.label}:{suite}:{task_id}:{path.name}:{name}"
                adverb = choose_adverb(config.prompt_seed, key, source.adverbs)
                task = (
                    instruction
                    if config.profile == "openpi" and not source.adverbs
                    else rewrite_instruction(instruction, adverb, config.prompt_seed, key)
                )
                for i in range(len(episode["actions"])):
                    frame = {key: values[i] for key, values in episode.items()}
                    try:
                        dataset.add_frame(frame, task=task)
                    except TypeError:
                        # Some LeRobot versions take the task from the frame.
                        frame["task"] = task
                        dataset.add_frame(frame)
                dataset.save_episode()
                episodes += 1
                frames += len(episode["actions"])
    if dataset is None:
        raise ValueError("No valid episodes were converted")
    dataset.finalize()
    print(f"Saved {episodes} episodes, {frames} frames to {output_path}")


if __name__ == "__main__":
    import tyro

    main(tyro.cli(Config))
