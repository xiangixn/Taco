#!/usr/bin/env python3
"""Execute dataset-fed OpenPI predictions in simulation and compare recorded actions.

At frame ``t`` this evaluator sends the recorded LeRobot observation to OpenPI,
executes the first ``replan_steps`` predicted 13D actions in simulation, writes
aligned dataset/simulation camera frames to a 2x2 MP4, compares the prediction
with ``actions[t:t+replan_steps]``, then replans from the recorded observation at
``t + replan_steps``. Simulation observations are never policy inputs.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np
import pandas as pd


_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_OPENPI_CLIENT_SRC = Path(__file__).resolve().parents[1] / "openpi-client" / "src"
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
if str(_OPENPI_CLIENT_SRC) not in sys.path:
    sys.path.insert(0, str(_OPENPI_CLIENT_SRC))

from openpi_client.websocket_client_policy import WebsocketClientPolicy

from benchmarks.openpi import SIM_RESULTS_DIR
from benchmarks.openpi.sim import close_simulation_resources
from benchmarks.common.gripper_action_mapping import (
    PickAndPlaceForceAlignmentActionMapper,
    XarmSimActionChunkFilter,
)


DEFAULT_DATASET_ROOT = Path(
    "/home/hkust/tactile_umi/dataset/xx_leroobot/replay_sim_804"
)
DEFAULT_TASK_INDICES = tuple(range(6))
VIDEO_PANEL_SIZE = (224, 224)


@dataclass(frozen=True)
class ComponentSpec:
    key: str
    group: str
    component: str
    raw_unit: str
    error_unit: str
    error_scale: float = 1.0


COMPONENT_SPECS = (
    ComponentSpec("position_x", "position", "x", "m", "cm", error_scale=100.0),
    ComponentSpec("position_y", "position", "y", "m", "cm", error_scale=100.0),
    ComponentSpec("position_z", "position", "z", "m", "cm", error_scale=100.0),
    ComponentSpec("rotation_rx", "rotation_vector", "rx", "rad", "rad"),
    ComponentSpec("rotation_ry", "rotation_vector", "ry", "rad", "rad"),
    ComponentSpec("rotation_rz", "rotation_vector", "rz", "rad", "rad"),
    ComponentSpec("gripper", "gripper", "gripper", "raw", "raw"),
    ComponentSpec("left_fx", "left_force", "fx", "N", "N"),
    ComponentSpec("left_fy", "left_force", "fy", "N", "N"),
    ComponentSpec("left_fz", "left_force", "fz", "N", "N"),
    ComponentSpec("right_fx", "right_force", "fx", "N", "N"),
    ComponentSpec("right_fy", "right_force", "fy", "N", "N"),
    ComponentSpec("right_fz", "right_force", "fz", "N", "N"),
)
COMPONENT_SPEC_BY_KEY = {spec.key: spec for spec in COMPONENT_SPECS}
POSE_GRIPPER_KEYS = (
    "position_x",
    "position_y",
    "position_z",
    "rotation_rx",
    "rotation_ry",
    "rotation_rz",
    "gripper",
)
FORCE_KEYS = (
    "left_fx",
    "left_fy",
    "left_fz",
    "right_fx",
    "right_fy",
    "right_fz",
)

CHUNK_BOUNDARY_FIELDNAMES = (
    "previous_chunk_index",
    "next_chunk_index",
    "previous_query_frame",
    "next_query_frame",
    "position_jump_mm",
    "rotation_vector_jump_rad",
    "orientation_jump_deg",
    "gripper_jump",
    "left_force_jump_n",
    "right_force_jump_n",
)


@dataclass(frozen=True)
class EpisodeSpec:
    episode_index: int
    task_index: int
    task: str
    length: int


@dataclass
class EpisodeResult:
    spec: EpisodeSpec
    query_frames: np.ndarray
    target_frames: np.ndarray
    predictions: np.ndarray
    ground_truth: np.ndarray
    metrics: dict[str, Any]
    output_dir: Path


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"missing metadata file: {path}")
    with path.open("r", encoding="utf-8") as f:
        value = json.load(f)
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def load_dataset_fps(dataset_root: Path) -> float:
    fps = float(_read_json(dataset_root / "meta" / "info.json").get("fps", 0))
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"dataset fps must be positive and finite, got {fps}")
    return fps


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"missing metadata file: {path}")
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"expected a JSON object at {path}:{line_number}")
            records.append(record)
    return records


def load_catalog(dataset_root: Path) -> tuple[dict[int, str], list[EpisodeSpec]]:
    """Load task and episode metadata from a LeRobot v2.1 dataset."""

    dataset_root = dataset_root.expanduser().resolve()
    tasks_path = dataset_root / "meta" / "tasks.jsonl"
    episodes_path = dataset_root / "meta" / "episodes.jsonl"
    task_records = _read_jsonl(tasks_path)
    episode_records = _read_jsonl(episodes_path)

    tasks: dict[int, str] = {}
    for record in task_records:
        task_index = int(record["task_index"])
        task = str(record["task"])
        if task_index in tasks:
            raise ValueError(f"duplicate task_index {task_index} in {tasks_path}")
        tasks[task_index] = task
    task_index_by_text = {task: task_index for task_index, task in tasks.items()}

    episodes: list[EpisodeSpec] = []
    for record in episode_records:
        episode_index = int(record["episode_index"])
        length = int(record["length"])
        task_values = record.get("tasks")
        if not isinstance(task_values, list) or len(task_values) != 1:
            raise ValueError(
                f"episode {episode_index} must contain exactly one task text, got {task_values!r}"
            )
        task = str(task_values[0])
        if task not in task_index_by_text:
            raise ValueError(f"episode {episode_index} references unknown task: {task!r}")
        if length <= 0:
            raise ValueError(f"episode {episode_index} has invalid length {length}")
        episodes.append(EpisodeSpec(episode_index, task_index_by_text[task], task, length))

    return dict(sorted(tasks.items())), sorted(episodes, key=lambda item: item.episode_index)


def select_episodes(
    episodes: Sequence[EpisodeSpec],
    *,
    task_indices: Sequence[int] = DEFAULT_TASK_INDICES,
    episodes_per_task: int = 1,
) -> list[EpisodeSpec]:
    """Select sorted episodes for every requested task.

    ``episodes_per_task == 0`` means all available episodes for each task.
    """

    if episodes_per_task < 0:
        raise ValueError(f"episodes_per_task must be >= 0, got {episodes_per_task}")
    selected: list[EpisodeSpec] = []
    for task_index in task_indices:
        matches = sorted(
            (episode for episode in episodes if episode.task_index == int(task_index)),
            key=lambda item: item.episode_index,
        )
        if not matches:
            raise ValueError(f"no episode found for task_index {task_index}")
        selected.extend(matches if episodes_per_task == 0 else matches[:episodes_per_task])
    return selected


def plan_query_frames(
    episode_length: int,
    start_frame: int,
    replan_steps: int,
    max_replans: int = 0,
) -> list[int]:
    """Return frames that have a complete ``replan_steps`` ground-truth block."""

    if episode_length <= 0:
        raise ValueError(f"episode_length must be positive, got {episode_length}")
    if start_frame < 0:
        raise ValueError(f"start_frame must be >= 0, got {start_frame}")
    if replan_steps <= 0:
        raise ValueError(f"replan_steps must be positive, got {replan_steps}")
    if max_replans < 0:
        raise ValueError(f"max_replans must be >= 0, got {max_replans}")

    frames = list(range(start_frame, episode_length - replan_steps + 1, replan_steps))
    if max_replans:
        frames = frames[:max_replans]
    if not frames:
        raise ValueError(
            f"no complete {replan_steps}-step block in episode length {episode_length} "
            f"from start frame {start_frame}"
        )
    return frames


def resolve_episode_path(dataset_root: Path, episode_index: int) -> Path:
    info = _read_json(dataset_root / "meta" / "info.json")
    template = info.get("data_path")
    if not isinstance(template, str):
        raise ValueError(f"invalid data_path in {dataset_root / 'meta' / 'info.json'}: {template!r}")
    chunk_size = int(info.get("chunks_size", 1000))
    if chunk_size <= 0:
        raise ValueError(f"invalid chunks_size: {chunk_size}")
    relative = template.format(
        episode_chunk=int(episode_index) // chunk_size,
        episode_index=int(episode_index),
    )
    path = (dataset_root / relative).resolve()
    if not path.exists():
        raise FileNotFoundError(f"episode parquet not found: {path}")
    return path


def load_episode(dataset_root: Path, spec: EpisodeSpec) -> pd.DataFrame:
    path = resolve_episode_path(dataset_root, spec.episode_index)
    frame = pd.read_parquet(path).reset_index(drop=True)
    if len(frame) != spec.length:
        raise ValueError(
            f"episode {spec.episode_index} length mismatch: metadata={spec.length}, parquet={len(frame)}"
        )
    required = {"image", "wrist_image", "tactile_image", "state", "actions"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"episode {spec.episode_index} missing required columns: {missing}")
    if "episode_index" in frame.columns and int(frame.iloc[0]["episode_index"]) != spec.episode_index:
        raise ValueError(f"episode_index column does not match requested episode {spec.episode_index}")
    if "task_index" in frame.columns and int(frame.iloc[0]["task_index"]) != spec.task_index:
        raise ValueError(f"task_index column does not match metadata for episode {spec.episode_index}")
    return frame


def as_float32_array(value: object, *, name: str) -> np.ndarray:
    """Convert regular or pandas-reconstructed nested arrays to finite float32."""

    def convert_nested(item: object) -> np.ndarray:
        try:
            direct = np.asarray(item, dtype=np.float32)
            if direct.dtype != object:
                return direct
        except (TypeError, ValueError):
            pass
        try:
            children = list(item)  # type: ignore[arg-type]
        except TypeError as exc:
            raise ValueError(f"cannot convert a nested value in {name}") from exc
        if not children:
            return np.asarray(children, dtype=np.float32)
        return np.stack([convert_nested(child) for child in children])

    try:
        result = np.asarray(convert_nested(value), dtype=np.float32)
    except Exception as exc:
        raise ValueError(f"cannot convert {name} to a regular numeric array") from exc
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} contains NaN or inf")
    return result


def decode_image(value: object, *, name: str) -> np.ndarray:
    """Decode a LeRobot image cell to RGB uint8."""

    encoded: bytes | None = None
    if isinstance(value, dict):
        raw = value.get("bytes")
        if isinstance(raw, memoryview):
            encoded = raw.tobytes()
        elif isinstance(raw, (bytes, bytearray)):
            encoded = bytes(raw)
    elif isinstance(value, memoryview):
        encoded = value.tobytes()
    elif isinstance(value, (bytes, bytearray)):
        encoded = bytes(value)
    if not encoded:
        raise ValueError(f"{name} does not contain encoded image bytes")
    bgr = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"failed to decode {name}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def normalize_rgb_frame(value: object, *, name: str) -> np.ndarray:
    """Convert a batched tensor or array into one 224x224 RGB uint8 frame."""

    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    frame = np.asarray(value)
    if frame.ndim == 4 and frame.shape[0] == 1:
        frame = frame[0]
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"{name} must have shape (H, W, 3), got {frame.shape}")
    if not np.all(np.isfinite(frame)):
        raise ValueError(f"{name} contains NaN or inf")
    if np.issubdtype(frame.dtype, np.floating):
        scale = 255.0 if frame.size and float(np.max(frame)) <= 1.0 else 1.0
        frame = np.clip(frame * scale, 0, 255).astype(np.uint8)
    else:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    return cv2.resize(frame, VIDEO_PANEL_SIZE, interpolation=cv2.INTER_AREA)


def compose_comparison_frame(
    *,
    dataset_agent: object,
    dataset_wrist: object,
    simulation_agent: object,
    simulation_wrist: object,
) -> np.ndarray:
    """Compose labeled dataset/simulation RGB frames in the requested 2x2 order."""

    panels = [
        (normalize_rgb_frame(dataset_agent, name="dataset image"), "DATASET AGENT"),
        (normalize_rgb_frame(dataset_wrist, name="dataset wrist_image"), "DATASET WRIST"),
        (normalize_rgb_frame(simulation_agent, name="simulation agentview_cam"), "SIM AGENT"),
        (normalize_rgb_frame(simulation_wrist, name="simulation eye_in_hand_cam"), "SIM WRIST"),
    ]
    labeled: list[np.ndarray] = []
    for panel, label in panels:
        panel = panel.copy()
        cv2.putText(
            panel,
            label,
            (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        labeled.append(panel)
    return np.concatenate(
        [np.concatenate(labeled[:2], axis=1), np.concatenate(labeled[2:], axis=1)],
        axis=0,
    )


def read_simulation_camera(env: Any, camera_name: str) -> np.ndarray:
    return normalize_rgb_frame(
        env.unwrapped.scene[camera_name].data.output["rgb"],
        name=f"simulation {camera_name}",
    )


def write_comparison_frame(
    writer: Any,
    env: Any,
    *,
    dataset_agent: np.ndarray,
    dataset_wrist: np.ndarray,
) -> None:
    frame = compose_comparison_frame(
        dataset_agent=dataset_agent,
        dataset_wrist=dataset_wrist,
        simulation_agent=read_simulation_camera(env, "agentview_cam"),
        simulation_wrist=read_simulation_camera(env, "eye_in_hand_cam"),
    )
    writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))


class H264ComparisonWriter:
    """Stream frames through OpenCV, then finalize a browser-previewable H.264 MP4."""

    def __init__(self, path: Path, fps: float) -> None:
        self.path = path
        self.temporary_path = path.with_name(f".{path.stem}.mp4v.tmp.mp4")
        self._writer = cv2.VideoWriter(
            str(self.temporary_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(fps),
            (VIDEO_PANEL_SIZE[0] * 2, VIDEO_PANEL_SIZE[1] * 2),
        )
        self._released = False
        self._frames_written = 0
        if not self._writer.isOpened():
            self._writer.release()
            self.temporary_path.unlink(missing_ok=True)
            raise RuntimeError(f"failed to open comparison video writer: {path}")

    def write(self, frame: np.ndarray) -> None:
        if self._released:
            raise RuntimeError(f"comparison video writer is already released: {self.path}")
        self._writer.write(frame)
        self._frames_written += 1

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        self._writer.release()
        if self._frames_written == 0:
            self.temporary_path.unlink(missing_ok=True)
            return

        command = [
            "/usr/bin/ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(self.temporary_path),
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "medium",
            "-crf",
            "23",
            "-movflags",
            "+faststart",
            str(self.path),
        ]
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            detail = getattr(exc, "stderr", None) or str(exc)
            raise RuntimeError(
                f"failed to finalize H.264 comparison video {self.path}; "
                f"recoverable MP4V source kept at {self.temporary_path}: {detail.strip()}"
            ) from exc
        self.temporary_path.unlink()


def open_comparison_writer(path: Path, fps: float) -> H264ComparisonWriter:
    return H264ComparisonWriter(path, fps)


def build_observation(
    row: Mapping[str, object],
    *,
    prompt: str,
) -> tuple[dict[str | bytes, object], dict[str, np.ndarray]]:
    """Build the same top-level/nested observation contract used by the sim client."""

    images = {
        key: decode_image(row[key], name=key)
        for key in ("image", "wrist_image", "tactile_image")
    }
    state = as_float32_array(row["state"], name="state").reshape(-1)
    if state.shape != (7,):
        raise ValueError(f"state must have shape (7,), got {state.shape}")

    observation: dict[str | bytes, object] = {
        **images,
        "state": state,
        "prompt": str(prompt),
    }
    for optional_key in ("tactile_gripper_force", "tactile_marker_motion"):
        if optional_key in row and row[optional_key] is not None:
            observation[optional_key] = as_float32_array(row[optional_key], name=optional_key)

    nested_keys = (
        "image",
        "wrist_image",
        "tactile_image",
        "state",
        "tactile_gripper_force",
        "tactile_marker_motion",
    )
    for key in nested_keys:
        if key in observation:
            observation[f"observation/{key}"] = observation[key]
    for key in tuple(key for key in observation if isinstance(key, str)):
        observation[key.encode("utf-8")] = observation[key]
    return observation, images


def slice_ground_truth(actions: np.ndarray, query_frame: int, replan_steps: int) -> np.ndarray:
    """Return labels aligned with observation[query_frame], with no extra +1 shift."""

    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim != 2 or actions.shape[1] != 13:
        raise ValueError(f"dataset actions must have shape (T, 13), got {actions.shape}")
    result = actions[query_frame : query_frame + replan_steps]
    if result.shape != (replan_steps, 13):
        raise ValueError(
            f"incomplete ground-truth block at frame {query_frame}: expected {(replan_steps, 13)}, "
            f"got {result.shape}"
        )
    return result


def execute_prediction_chunk(
    env: Any,
    raw_chunk: object,
    *,
    replan_steps: int,
    episode_index: int,
    query_frame: int,
    force_alignment_task_id: int,
    action_filter: XarmSimActionChunkFilter | None = None,
    on_step: Callable[[int], None] | None = None,
) -> np.ndarray:
    """Validate, restore aligned Pick and Place force coordinates, and execute one 13D action block."""

    chunk = np.asarray(raw_chunk, dtype=np.float32)
    if chunk.ndim != 2 or chunk.shape[0] < replan_steps or chunk.shape[1] < 13:
        raise ValueError(f"server actions must be at least ({replan_steps}, 13), got {chunk.shape}")
    selected = chunk[:replan_steps, :13]
    if not np.all(np.isfinite(selected)):
        raise ValueError(f"server returned NaN/inf for episode {episode_index}, frame {query_frame}")
    if action_filter is not None:
        selected = action_filter.filter_model_actions(selected)

    import torch

    execution_chunk = PickAndPlaceForceAlignmentActionMapper(
        task_id=force_alignment_task_id
    )(selected)
    tensor = torch.as_tensor(execution_chunk, dtype=torch.float32, device=env.unwrapped.device)
    for action_step in range(replan_steps):
        try:
            env.step(tensor[action_step : action_step + 1])
        except Exception as exc:
            raise RuntimeError(
                f"simulation step failed for episode {episode_index}, "
                f"frame {query_frame}, action step {action_step}"
            ) from exc
        if on_step is not None:
            on_step(action_step)
    return selected


def reset_simulation_episode(env: Any, *, episode_index: int) -> None:
    try:
        env.reset()
    except Exception as exc:
        raise RuntimeError(f"failed to reset simulation for episode {episode_index}") from exc


def _validate_action_pair(prediction: np.ndarray, ground_truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    prediction = np.asarray(prediction, dtype=np.float64)
    ground_truth = np.asarray(ground_truth, dtype=np.float64)
    if prediction.shape != ground_truth.shape:
        raise ValueError(f"prediction/ground-truth shape mismatch: {prediction.shape} vs {ground_truth.shape}")
    if prediction.ndim != 2 or prediction.shape[1] != 13:
        raise ValueError(f"action arrays must have shape (N, 13), got {prediction.shape}")
    if prediction.shape[0] == 0:
        raise ValueError("cannot compute metrics for zero action steps")
    if not np.all(np.isfinite(prediction)) or not np.all(np.isfinite(ground_truth)):
        raise ValueError("prediction or ground truth contains NaN/inf")
    return prediction, ground_truth


def extract_component_values(actions: np.ndarray) -> dict[str, np.ndarray]:
    """Extract the original 13D action components without pose conversion."""

    actions = np.asarray(actions, dtype=np.float64)
    if actions.ndim != 2 or actions.shape[1] != 13 or actions.shape[0] == 0:
        raise ValueError(f"actions must have shape (N, 13), got {actions.shape}")
    if not np.all(np.isfinite(actions)):
        raise ValueError("actions contains NaN/inf")
    return {
        "position_x": actions[:, 0],
        "position_y": actions[:, 1],
        "position_z": actions[:, 2],
        "rotation_rx": actions[:, 3],
        "rotation_ry": actions[:, 4],
        "rotation_rz": actions[:, 5],
        "gripper": actions[:, 6],
        "left_fx": actions[:, 7],
        "left_fy": actions[:, 8],
        "left_fz": actions[:, 9],
        "right_fx": actions[:, 10],
        "right_fy": actions[:, 11],
        "right_fz": actions[:, 12],
    }


def compute_component_comparison(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
]:
    """Return raw Pred/GT component values and absolute component errors."""

    prediction, ground_truth = _validate_action_pair(prediction, ground_truth)
    pred_values = extract_component_values(prediction)
    gt_values = extract_component_values(ground_truth)

    errors: dict[str, np.ndarray] = {}
    for spec in COMPONENT_SPECS:
        difference = pred_values[spec.key] - gt_values[spec.key]
        errors[spec.key] = np.abs(difference) * spec.error_scale
    return pred_values, gt_values, errors


def compute_metrics(prediction: np.ndarray, ground_truth: np.ndarray) -> dict[str, Any]:
    _, _, errors = compute_component_comparison(prediction, ground_truth)
    return {
        "num_action_steps": int(np.asarray(prediction).shape[0]),
        "components": {
            spec.key: {
                "group": spec.group,
                "component": spec.component,
                "error_unit": spec.error_unit,
                "mean_abs_error": float(np.mean(errors[spec.key])),
                "max_abs_error": float(np.max(errors[spec.key])),
            }
            for spec in COMPONENT_SPECS
        },
    }


def _episode_actions(frame: pd.DataFrame) -> np.ndarray:
    try:
        actions = np.stack(
            [as_float32_array(value, name=f"actions[{index}]").reshape(-1) for index, value in enumerate(frame["actions"])]
        )
    except Exception as exc:
        raise ValueError("failed to stack episode actions") from exc
    if actions.shape != (len(frame), 13):
        raise ValueError(f"episode actions must have shape ({len(frame)}, 13), got {actions.shape}")
    return actions


def _axis_angle_to_unit_quat(axis_angle: np.ndarray) -> np.ndarray:
    axis_angle = np.asarray(axis_angle, dtype=np.float64)
    angle = float(np.linalg.norm(axis_angle))
    if angle < 1.0e-12:
        return np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    half_angle = 0.5 * angle
    quat = np.concatenate(
        (
            np.asarray([np.cos(half_angle)], dtype=np.float64),
            axis_angle / angle * np.sin(half_angle),
        )
    )
    return quat / np.linalg.norm(quat)


def compute_pose_motion_continuity(actions: np.ndarray) -> dict[str, np.ndarray]:
    """Return branch-invariant pose step and increment-change magnitudes."""

    values = np.asarray(actions, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 3 or values.shape[1] < 6:
        raise ValueError(f"actions must have shape (N, D) with N >= 3 and D >= 6, got {values.shape}")
    if not np.all(np.isfinite(values[:, :6])):
        raise ValueError("pose actions contain NaN or inf")

    position_deltas = np.diff(values[:, :3], axis=0)
    quaternions = np.stack([_axis_angle_to_unit_quat(value) for value in values[:, 3:6]])

    def multiply(first: np.ndarray, second: np.ndarray) -> np.ndarray:
        return np.concatenate(
            (
                [first[0] * second[0] - np.dot(first[1:], second[1:])],
                first[0] * second[1:]
                + second[0] * first[1:]
                + np.cross(first[1:], second[1:]),
            )
        )

    orientation_deltas = np.stack(
        [
            multiply(
                quaternions[index + 1],
                np.concatenate(([quaternions[index, 0]], -quaternions[index, 1:])),
            )
            for index in range(len(quaternions) - 1)
        ]
    )
    orientation_step_dot = np.clip(np.abs(orientation_deltas[:, 0]), 0.0, 1.0)
    orientation_delta_change_dot = np.clip(
        np.abs(np.sum(orientation_deltas[:-1] * orientation_deltas[1:], axis=1)),
        0.0,
        1.0,
    )
    return {
        "position_step_mm": np.linalg.norm(position_deltas, axis=1) * 1000.0,
        "position_delta_change_mm": np.linalg.norm(
            np.diff(position_deltas, axis=0), axis=1
        )
        * 1000.0,
        "orientation_step_deg": np.degrees(2.0 * np.arccos(orientation_step_dot)),
        "orientation_delta_change_deg": np.degrees(
            2.0 * np.arccos(orientation_delta_change_dot)
        ),
    }


def compute_chunk_boundaries(
    prediction_chunks: np.ndarray,
    query_frames: np.ndarray,
) -> list[dict[str, float | int]]:
    """Measure command discontinuities between consecutive prediction chunks."""

    chunks = np.asarray(prediction_chunks)
    frames = np.asarray(query_frames)
    if chunks.ndim != 3 or chunks.shape[0] < 1 or chunks.shape[1] < 1 or chunks.shape[2] != 13:
        raise ValueError(f"prediction_chunks must have shape (C, S, 13) with C,S >= 1, got {chunks.shape}")
    if frames.shape != (chunks.shape[0],):
        raise ValueError(f"query_frames must have shape ({chunks.shape[0]},), got {frames.shape}")
    if not np.all(np.isfinite(chunks)):
        raise ValueError("prediction_chunks contains NaN or inf")

    rows: list[dict[str, float | int]] = []
    for next_chunk_index in range(1, chunks.shape[0]):
        previous_chunk_index = next_chunk_index - 1
        previous_action = chunks[previous_chunk_index, -1].astype(np.float64, copy=False)
        next_action = chunks[next_chunk_index, 0].astype(np.float64, copy=False)
        previous_quat = _axis_angle_to_unit_quat(previous_action[3:6])
        next_quat = _axis_angle_to_unit_quat(next_action[3:6])
        quat_dot = float(np.clip(np.abs(np.dot(previous_quat, next_quat)), 0.0, 1.0))
        rows.append(
            {
                "previous_chunk_index": previous_chunk_index,
                "next_chunk_index": next_chunk_index,
                "previous_query_frame": int(frames[previous_chunk_index]),
                "next_query_frame": int(frames[next_chunk_index]),
                "position_jump_mm": float(np.linalg.norm(next_action[:3] - previous_action[:3]) * 1000.0),
                "rotation_vector_jump_rad": float(np.linalg.norm(next_action[3:6] - previous_action[3:6])),
                "orientation_jump_deg": float(np.degrees(2.0 * np.arccos(quat_dot))),
                "gripper_jump": float(abs(next_action[6] - previous_action[6])),
                "left_force_jump_n": float(np.linalg.norm(next_action[7:10] - previous_action[7:10])),
                "right_force_jump_n": float(np.linalg.norm(next_action[10:13] - previous_action[10:13])),
            }
        )
    return rows


def save_chunk_debug_artifacts(
    episode_dir: Path,
    prediction_chunks: np.ndarray,
    query_frames: np.ndarray,
) -> None:
    """Save exact selected chunks and their consecutive-boundary diagnostics."""

    chunks = np.asarray(prediction_chunks)
    for chunk_index, chunk in enumerate(chunks):
        save_prediction_chunk(episode_dir, chunk_index, chunk)
    save_chunk_boundary_csv(episode_dir, chunks, query_frames)


def save_prediction_chunk(episode_dir: Path, chunk_index: int, chunk: np.ndarray) -> None:
    """Persist one selected prediction chunk immediately after validation."""

    selected = np.asarray(chunk)
    if selected.ndim != 2 or selected.shape[0] < 1 or selected.shape[1] != 13:
        raise ValueError(f"chunk must have shape (S, 13) with S >= 1, got {selected.shape}")
    if not np.all(np.isfinite(selected)):
        raise ValueError("chunk contains NaN or inf")
    episode_dir.mkdir(parents=True, exist_ok=True)
    np.save(episode_dir / f"action_{int(chunk_index):04d}.npy", selected)


def save_chunk_boundary_csv(
    episode_dir: Path,
    prediction_chunks: np.ndarray,
    query_frames: np.ndarray,
) -> None:
    """Write completed-episode discontinuities between consecutive chunks."""

    episode_dir.mkdir(parents=True, exist_ok=True)
    rows = compute_chunk_boundaries(prediction_chunks, query_frames)
    with (episode_dir / "chunk_boundary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CHUNK_BOUNDARY_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)


def _get_pyplot():
    mpl_cache = Path("/tmp/tacmanip-openpi-matplotlib")
    mpl_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_cache))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _error_column_name(spec: ComponentSpec) -> str:
    return f"{spec.key}_error_{spec.error_unit.lower()}"


def _component_title(spec: ComponentSpec) -> str:
    if spec.group == spec.component:
        return spec.component
    return f"{spec.group} {spec.component}"


def _save_component_error_csv(
    target_frames: np.ndarray,
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    path: Path,
) -> None:
    pred = prediction.reshape(-1, 13)
    gt = ground_truth.reshape(-1, 13)
    _, _, errors = compute_component_comparison(pred, gt)
    frames = target_frames.reshape(-1)
    fieldnames = (
        "dataset_action_index",
        *(_error_column_name(spec) for spec in COMPONENT_SPECS),
    )
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for index, target_frame in enumerate(frames):
            row: dict[str, object] = {"dataset_action_index": int(target_frame)}
            row.update({_error_column_name(spec): float(errors[spec.key][index]) for spec in COMPONENT_SPECS})
            writer.writerow(row)


def _mark_action_chunk_ends(axis: Any, target_frames: np.ndarray) -> None:
    chunks = np.asarray(target_frames)
    if chunks.ndim != 2 or chunks.shape[1] < 1:
        return
    for frame in chunks[:, -1]:
        axis.axvline(
            int(frame),
            color="tab:gray",
            linestyle=":",
            linewidth=0.8,
            alpha=0.65,
        )


def _save_error_plot(
    target_frames: np.ndarray,
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    path: Path,
    *,
    component_keys: Sequence[str],
    nrows: int,
    ncols: int,
    title: str,
) -> None:
    plt = _get_pyplot()
    frames = target_frames.reshape(-1)
    _, _, errors = compute_component_comparison(
        prediction.reshape(-1, 13), ground_truth.reshape(-1, 13)
    )
    specs = tuple(COMPONENT_SPEC_BY_KEY[key] for key in component_keys)
    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 3.2 * nrows + 0.8), sharex=True)
    flat_axes = np.asarray(axes, dtype=object).reshape(-1)
    for axis, spec in zip(flat_axes, specs):
        axis.plot(frames, errors[spec.key], linewidth=1.0)
        axis.set_title(_component_title(spec))
        axis.set_ylabel(f"Abs error ({spec.error_unit})")
        _mark_action_chunk_ends(axis, target_frames)
        axis.grid(alpha=0.3)
    for axis in flat_axes[len(specs) :]:
        axis.set_visible(False)
    for column in range(ncols):
        visible_indices = [index for index in range(column, len(specs), ncols)]
        if visible_indices:
            flat_axes[visible_indices[-1]].set_xlabel("Dataset action index")
    fig.suptitle(title, fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_comparison_plot(
    target_frames: np.ndarray,
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    path: Path,
    *,
    component_keys: Sequence[str],
    nrows: int,
    ncols: int,
    title: str,
) -> None:
    plt = _get_pyplot()
    frames = target_frames.reshape(-1)
    pred_values, gt_values, _ = compute_component_comparison(
        prediction.reshape(-1, 13), ground_truth.reshape(-1, 13)
    )
    specs = tuple(COMPONENT_SPEC_BY_KEY[key] for key in component_keys)
    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 3.2 * nrows + 0.8), sharex=True)
    flat_axes = np.asarray(axes, dtype=object).reshape(-1)
    for axis, spec in zip(flat_axes, specs):
        axis.plot(frames, gt_values[spec.key], linewidth=1.2, label="Dataset GT")
        axis.plot(
            frames,
            pred_values[spec.key],
            "--",
            linewidth=1.0,
            label="Prediction",
        )
        axis.set_title(_component_title(spec))
        axis.set_ylabel(spec.raw_unit)
        _mark_action_chunk_ends(axis, target_frames)
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    for axis in flat_axes[len(specs) :]:
        axis.set_visible(False)
    for column in range(ncols):
        visible_indices = [index for index in range(column, len(specs), ncols)]
        if visible_indices:
            flat_axes[visible_indices[-1]].set_xlabel("Dataset action index")
    fig.suptitle(title, fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_pose_gripper_error_plot(
    target_frames: np.ndarray,
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    path: Path,
) -> None:
    _save_error_plot(
        target_frames,
        prediction,
        ground_truth,
        path,
        component_keys=POSE_GRIPPER_KEYS,
        nrows=3,
        ncols=3,
        title="Pose and gripper per-component absolute error",
    )


def _save_pose_gripper_pred_vs_gt_plot(
    target_frames: np.ndarray,
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    path: Path,
) -> None:
    _save_comparison_plot(
        target_frames,
        prediction,
        ground_truth,
        path,
        component_keys=POSE_GRIPPER_KEYS,
        nrows=3,
        ncols=3,
        title="Pose and gripper: Dataset GT vs model prediction",
    )


def _save_pose_gripper_filter_plots(
    target_frames: np.ndarray,
    raw_prediction: np.ndarray,
    filtered_prediction: np.ndarray,
    ground_truth: np.ndarray,
    episode_dir: Path,
) -> None:
    _save_pose_gripper_error_plot(
        target_frames,
        raw_prediction,
        ground_truth,
        episode_dir / "pose_gripper_error_before_filter.png",
    )
    _save_pose_gripper_pred_vs_gt_plot(
        target_frames,
        raw_prediction,
        ground_truth,
        episode_dir / "pose_gripper_pred_vs_gt_before_filter.png",
    )
    _save_pose_gripper_error_plot(
        target_frames,
        filtered_prediction,
        ground_truth,
        episode_dir / "pose_gripper_error.png",
    )
    _save_pose_gripper_pred_vs_gt_plot(
        target_frames,
        filtered_prediction,
        ground_truth,
        episode_dir / "pose_gripper_pred_vs_gt.png",
    )
    if np.asarray(filtered_prediction).reshape(-1, 13).shape[0] >= 3:
        _save_pose_motion_continuity_plot(
            target_frames,
            raw_prediction,
            filtered_prediction,
            ground_truth,
            episode_dir / "pose_motion_continuity_before_after.png",
        )


def _save_pose_motion_continuity_plot(
    target_frames: np.ndarray,
    raw_prediction: np.ndarray,
    filtered_prediction: np.ndarray,
    ground_truth: np.ndarray,
    path: Path,
) -> None:
    plt = _get_pyplot()
    frames = np.asarray(target_frames).reshape(-1)
    series = {
        "Dataset GT": compute_pose_motion_continuity(ground_truth.reshape(-1, 13)),
        "Before filter": compute_pose_motion_continuity(raw_prediction.reshape(-1, 13)),
        "After filter": compute_pose_motion_continuity(filtered_prediction.reshape(-1, 13)),
    }
    specs = (
        ("position_step_mm", "Position step", "mm", 1),
        ("position_delta_change_mm", "Position increment change", "mm/step", 2),
        ("orientation_step_deg", "Orientation step", "deg", 1),
        ("orientation_delta_change_deg", "Angular increment change", "deg/step", 2),
    )
    fig, axes = plt.subplots(2, 2, figsize=(16, 8), sharex=True)
    for axis, (key, title, unit, frame_offset) in zip(np.asarray(axes).reshape(-1), specs):
        for label, metrics in series.items():
            axis.plot(frames[frame_offset:], metrics[key], linewidth=1.0, label=label)
        axis.set_title(title)
        axis.set_ylabel(unit)
        _mark_action_chunk_ends(axis, target_frames)
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    for axis in axes[-1]:
        axis.set_xlabel("Dataset action index")
    fig.suptitle("Pose motion continuity: before vs after action filtering", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_force_error_plot(
    target_frames: np.ndarray,
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    path: Path,
) -> None:
    _save_error_plot(
        target_frames,
        prediction,
        ground_truth,
        path,
        component_keys=FORCE_KEYS,
        nrows=2,
        ncols=3,
        title="Finger force per-component absolute error",
    )


def _save_force_pred_vs_gt_plot(
    target_frames: np.ndarray,
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    path: Path,
) -> None:
    _save_comparison_plot(
        target_frames,
        prediction,
        ground_truth,
        path,
        component_keys=FORCE_KEYS,
        nrows=2,
        ncols=3,
        title="Finger force: Dataset GT vs model prediction",
    )


def inspect_episode(
    dataset_root: Path,
    spec: EpisodeSpec,
    *,
    start_frame: int,
    replan_steps: int,
    max_replans: int,
) -> None:
    frame = load_episode(dataset_root, spec)
    query_frames = plan_query_frames(len(frame), start_frame, replan_steps, max_replans)
    observation, _ = build_observation(frame.iloc[query_frames[0]].to_dict(), prompt=spec.task)
    actions = _episode_actions(frame)
    ground_truth = slice_ground_truth(actions, query_frames[0], replan_steps)
    print(
        f"[dry-run] task={spec.task_index} episode={spec.episode_index} frames={len(frame)} "
        f"replans={len(query_frames)} first={query_frames[0]} last={query_frames[-1]}"
    )
    print(f"          prompt={spec.task}")
    print(
        "          shapes="
        f"image{np.asarray(observation['image']).shape}, "
        f"wrist{np.asarray(observation['wrist_image']).shape}, "
        f"tactile{np.asarray(observation['tactile_image']).shape}, "
        f"state{np.asarray(observation['state']).shape}, gt{ground_truth.shape}"
    )


def make_comparison_step_callback(
    *,
    writer: Any,
    env: Any,
    frame: pd.DataFrame,
    query_frame: int,
) -> Callable[[int], None]:
    """Build a writer callback aligned to dataset action indices for one chunk."""

    def write_step(action_step: int) -> None:
        target_index = query_frame + action_step
        row = frame.iloc[target_index]
        write_comparison_frame(
            writer,
            env,
            dataset_agent=decode_image(row["image"], name=f"image[{target_index}]"),
            dataset_wrist=decode_image(row["wrist_image"], name=f"wrist_image[{target_index}]"),
        )

    return write_step


def evaluate_episode(
    client: WebsocketClientPolicy,
    env: Any,
    dataset_root: Path,
    spec: EpisodeSpec,
    run_output_dir: Path,
    *,
    start_frame: int,
    replan_steps: int,
    max_replans: int,
    smooth_action_chunks: bool,
    action_transition_steps: int,
    max_position_step_m: float,
    max_position_delta_change_m: float,
    max_orientation_step_deg: float,
    max_orientation_delta_change_deg: float,
    no_plots: bool,
    video_fps: float,
) -> EpisodeResult:
    frame = load_episode(dataset_root, spec)
    actions = _episode_actions(frame)
    query_frames = plan_query_frames(len(frame), start_frame, replan_steps, max_replans)
    episode_dir = run_output_dir / f"task_{spec.task_index:02d}" / f"episode_{spec.episode_index:06d}"
    episode_dir.mkdir(parents=True, exist_ok=True)
    reset_simulation_episode(env, episode_index=spec.episode_index)
    video_writer = open_comparison_writer(episode_dir / "comparison_2x2.mp4", video_fps)
    action_filter = None
    if smooth_action_chunks:
        action_filter = XarmSimActionChunkFilter(
            executed_steps=replan_steps,
            transition_steps=action_transition_steps,
            max_position_step_m=max_position_step_m,
            max_position_delta_change_m=max_position_delta_change_m,
            max_orientation_step_deg=max_orientation_step_deg,
            max_orientation_delta_change_deg=max_orientation_delta_change_deg,
        )

    raw_predictions: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    ground_truth_blocks: list[np.ndarray] = []
    target_frames: list[np.ndarray] = []

    try:
        for query_number, query_frame in enumerate(query_frames, start=1):
            observation, _ = build_observation(frame.iloc[query_frame].to_dict(), prompt=spec.task)

            response = client.infer(observation)
            if "actions" not in response:
                raise KeyError(f"server response has no 'actions' key; keys={list(response)}")
            raw_predicted_chunk = np.asarray(response["actions"], dtype=np.float32)[
                :replan_steps, :13
            ].copy()
            predicted_chunk = execute_prediction_chunk(
                env,
                response["actions"],
                replan_steps=replan_steps,
                episode_index=spec.episode_index,
                query_frame=query_frame,
                force_alignment_task_id=spec.task_index,
                action_filter=action_filter,
                on_step=make_comparison_step_callback(
                    writer=video_writer,
                    env=env,
                    frame=frame,
                    query_frame=query_frame,
                ),
            )
            save_prediction_chunk(episode_dir, query_number - 1, predicted_chunk)
            ground_truth = slice_ground_truth(actions, query_frame, replan_steps)
            raw_predictions.append(raw_predicted_chunk)
            predictions.append(predicted_chunk)
            ground_truth_blocks.append(ground_truth)
            target_frames.append(np.arange(query_frame, query_frame + replan_steps, dtype=np.int32))
            print(
                f"\r[infer+sim] task={spec.task_index} episode={spec.episode_index} "
                f"replan={query_number}/{len(query_frames)} frame={query_frame}",
                end="",
                flush=True,
            )
    finally:
        video_writer.release()
    print()

    raw_prediction_array = np.stack(raw_predictions)
    prediction_array = np.stack(predictions)
    ground_truth_array = np.stack(ground_truth_blocks)
    target_frame_array = np.stack(target_frames)
    query_frame_array = np.asarray(query_frames, dtype=np.int32)
    save_chunk_boundary_csv(episode_dir, prediction_array, query_frame_array)
    metrics = compute_metrics(prediction_array.reshape(-1, 13), ground_truth_array.reshape(-1, 13))
    _save_component_error_csv(
        target_frame_array,
        prediction_array,
        ground_truth_array,
        episode_dir / "component_error.csv",
    )
    if not no_plots:
        _save_pose_gripper_filter_plots(
            target_frame_array,
            raw_prediction_array,
            prediction_array,
            ground_truth_array,
            episode_dir,
        )
        _save_force_error_plot(
            target_frame_array,
            prediction_array,
            ground_truth_array,
            episode_dir / "force_error.png",
        )
        _save_force_pred_vs_gt_plot(
            target_frame_array,
            prediction_array,
            ground_truth_array,
            episode_dir / "force_pred_vs_gt.png",
        )

    component_metrics = metrics["components"]

    def mean_values(keys: Sequence[str]) -> str:
        return "/".join(f"{component_metrics[key]['mean_abs_error']:.3f}" for key in keys)

    print(
        f"[episode] task={spec.task_index} episode={spec.episode_index} "
        f"xyz_cm={mean_values(('position_x', 'position_y', 'position_z'))} "
        f"rotvec_rad={mean_values(('rotation_rx', 'rotation_ry', 'rotation_rz'))} "
        f"gripper_raw={mean_values(('gripper',))} "
        f"left_fxyz_n={mean_values(('left_fx', 'left_fy', 'left_fz'))} "
        f"right_fxyz_n={mean_values(('right_fx', 'right_fy', 'right_fz'))}"
    )
    return EpisodeResult(
        spec=spec,
        query_frames=query_frame_array,
        target_frames=target_frame_array,
        predictions=prediction_array,
        ground_truth=ground_truth_array,
        metrics=metrics,
        output_dir=episode_dir,
    )


def _aggregate_results(results: Sequence[EpisodeResult]) -> dict[str, Any]:
    if not results:
        raise ValueError("cannot aggregate zero episode results")
    prediction = np.concatenate([result.predictions.reshape(-1, 13) for result in results], axis=0)
    ground_truth = np.concatenate([result.ground_truth.reshape(-1, 13) for result in results], axis=0)
    return compute_metrics(prediction, ground_truth)


def save_run_summary(
    results: Sequence[EpisodeResult],
    run_output_dir: Path,
    *,
    dataset_root: Path,
    host: str,
    port: int,
    replan_steps: int,
    smooth_action_chunks: bool,
    action_transition_steps: int,
    max_position_step_m: float,
    max_position_delta_change_m: float,
    max_orientation_step_deg: float,
    max_orientation_delta_change_deg: float,
) -> None:
    task_documents: list[dict[str, Any]] = []
    for task_index in sorted({result.spec.task_index for result in results}):
        task_results = [result for result in results if result.spec.task_index == task_index]
        task_documents.append(
            {
                "task_index": task_index,
                "task": task_results[0].spec.task,
                "episode_indices": [result.spec.episode_index for result in task_results],
                "num_episodes": len(task_results),
                "metrics": _aggregate_results(task_results),
            }
        )

    document = {
        "dataset_root": str(dataset_root),
        "server": f"{host}:{port}",
        "replan_steps": replan_steps,
        "action_filter": {
            "enabled": smooth_action_chunks,
            "transition_steps": action_transition_steps,
            "max_position_step_m": max_position_step_m,
            "max_position_delta_change_m": max_position_delta_change_m,
            "max_orientation_step_deg": max_orientation_step_deg,
            "max_orientation_delta_change_deg": max_orientation_delta_change_deg,
        },
        "num_tasks": len(task_documents),
        "num_episodes": len(results),
        "alignment": (
            f"recorded observation[t] -> predict/"
            f"{'filter/' if smooth_action_chunks else ''}execute/compare {replan_steps} actions "
            f"and write aligned 2x2 video -> "
            f"recorded observation[t+{replan_steps}]"
        ),
        "tasks": task_documents,
    }
    _write_json(run_output_dir / "summary.json", document)

    csv_path = run_output_dir / "summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "task_index",
            "task",
            "num_episodes",
            "num_action_steps",
            "group",
            "component",
            "error_unit",
            "mean_abs_error",
            "max_abs_error",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in task_documents:
            for spec in COMPONENT_SPECS:
                component = item["metrics"]["components"][spec.key]
                writer.writerow(
                    {
                        "task_index": item["task_index"],
                        "task": item["task"],
                        "num_episodes": item["num_episodes"],
                        "num_action_steps": item["metrics"]["num_action_steps"],
                        "group": component["group"],
                        "component": component["component"],
                        "error_unit": component["error_unit"],
                        "mean_abs_error": component["mean_abs_error"],
                        "max_abs_error": component["max_abs_error"],
                    }
                )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run dataset-fed OpenPI inference, execute predictions in simulation, "
            "and compare recorded actions."
        )
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--server-host", type=str, default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=8000)
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--replan-steps", type=int, default=10)
    parser.add_argument(
        "--smooth-action-chunks",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply the replay_sim_804-derived SE(3) transition and per-step pose limits.",
    )
    parser.add_argument("--action-transition-steps", type=int, default=3)
    parser.add_argument("--max-position-step-m", type=float, default=0.008)
    parser.add_argument("--max-position-delta-change-m", type=float, default=0.006)
    parser.add_argument("--max-orientation-step-deg", type=float, default=2.0)
    parser.add_argument("--max-orientation-delta-change-deg", type=float, default=1.5)
    parser.add_argument(
        "--episodes-per-task",
        type=int,
        default=1,
        help="Number of sorted episodes per task; 0 evaluates every episode.",
    )
    parser.add_argument(
        "--task-indices",
        type=int,
        nargs="+",
        default=list(DEFAULT_TASK_INDICES),
        help="Task indices to evaluate. Default: all six tasks 0 1 2 3 4 5.",
    )
    parser.add_argument(
        "--max-replans-per-episode",
        type=int,
        default=0,
        help="Limit replan blocks for a smoke run; 0 evaluates the complete episode.",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        help="Exact output directory. Defaults to a new run directory under evaluation_results/sim/dataset.",
    )
    parser.add_argument("--scene-task-id", type=int, default=0, help="Scene ID in pick_and_place.")
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--randomize-light", action="store_true", help="Randomize sim fill light per episode reset.")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate selected dataset inputs without connecting or launching simulation.",
    )
    parser.add_argument("--no-plots", action="store_true", help="Skip episode PNG plots; CSV summaries are saved.")
    return parser.parse_args()


def launch_simulation(args: argparse.Namespace) -> tuple[Any, Any]:
    """Lazily launch the existing XArm UMI real-world simulator path."""

    from benchmarks.openpi.sim.closedloop_policy_inference import ClosedLoopPolicyInference
    from benchmarks.openpi.sim.openpi_inference_client import (
        OpenpiClientArguments,
        bootstrap_openpi_simulation,
    )

    sim_args = OpenpiClientArguments(
        task_domain="realworld",
        task_suite="pick_and_place",
        task_id=int(args.scene_task_id),
        control_mode="hybrid_tactile",
        headless=bool(args.headless),
        randomize_light=bool(args.randomize_light),
        device=str(args.device),
        replan_steps=int(args.replan_steps),
        hdf5_folder=_PROJECT_ROOT,
    )
    simulation_app = bootstrap_openpi_simulation(sim_args)
    try:
        env, _, _ = ClosedLoopPolicyInference(sim_args).create_sim_environment()
    except Exception:
        close_simulation_resources(None, simulation_app)
        raise
    return simulation_app, env


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.expanduser().resolve()
    tasks, episodes = load_catalog(dataset_root)
    task_indices = tuple(dict.fromkeys(int(value) for value in args.task_indices))
    if task_indices == DEFAULT_TASK_INDICES and sorted(tasks) != list(DEFAULT_TASK_INDICES):
        raise ValueError(f"default six-task evaluation expected task indices 0..5, found {sorted(tasks)}")
    selected = select_episodes(
        episodes,
        task_indices=task_indices,
        episodes_per_task=args.episodes_per_task,
    )

    print(f"[config] dataset={dataset_root}")
    print(f"[config] tasks={list(task_indices)} episodes_per_task={args.episodes_per_task}")
    print(
        f"[config] start_frame={args.start_frame} replan_steps={args.replan_steps} "
        f"max_replans_per_episode={args.max_replans_per_episode}"
    )
    print(
        f"[config] action_filter={args.smooth_action_chunks} "
        f"transition_steps={args.action_transition_steps} "
        f"max_position_step={args.max_position_step_m * 1000.0:g}mm "
        f"max_position_delta_change={args.max_position_delta_change_m * 1000.0:g}mm "
        f"max_orientation_step={args.max_orientation_step_deg:g}deg "
        f"max_orientation_delta_change={args.max_orientation_delta_change_deg:g}deg"
    )
    for task_index in task_indices:
        task_episodes = [episode.episode_index for episode in selected if episode.task_index == task_index]
        print(f"[select] task={task_index} episodes={task_episodes} prompt={tasks[task_index]}")

    if args.dry_run:
        for spec in selected:
            inspect_episode(
                dataset_root,
                spec,
                start_frame=args.start_frame,
                replan_steps=args.replan_steps,
                max_replans=args.max_replans_per_episode,
            )
        print(f"[dry-run] validated {len(selected)} episodes across {len(task_indices)} tasks; no server call made.")
        return

    video_fps = load_dataset_fps(dataset_root)
    print(
        f"[config] simulation_scene=pick_and_place:{args.scene_task_id} "
        f"headless={args.headless} device={args.device} video_fps={video_fps:g}"
    )

    if args.output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_output_dir = SIM_RESULTS_DIR / "dataset" / f"run_{timestamp}"
    else:
        run_output_dir = args.output_dir.expanduser().resolve()
    run_output_dir.mkdir(parents=True, exist_ok=True)

    simulation_app, env = launch_simulation(args)
    try:
        results: list[EpisodeResult] = []
        for episode_number, spec in enumerate(selected, start=1):
            print(
                f"[server] episode {episode_number}/{len(selected)} connecting to "
                f"ws://{args.server_host}:{args.server_port}"
            )
            client = WebsocketClientPolicy(host=args.server_host, port=args.server_port, api_key=args.api_key)
            metadata = client.get_server_metadata()
            print(
                f"[server] episode {spec.episode_index} connected; "
                f"metadata keys={list(metadata) if isinstance(metadata, dict) else type(metadata)}"
            )
            try:
                results.append(
                    evaluate_episode(
                        client,
                        env,
                        dataset_root,
                        spec,
                        run_output_dir,
                        start_frame=args.start_frame,
                        replan_steps=args.replan_steps,
                        max_replans=args.max_replans_per_episode,
                        smooth_action_chunks=args.smooth_action_chunks,
                        action_transition_steps=args.action_transition_steps,
                        max_position_step_m=args.max_position_step_m,
                        max_position_delta_change_m=args.max_position_delta_change_m,
                        max_orientation_step_deg=args.max_orientation_step_deg,
                        max_orientation_delta_change_deg=args.max_orientation_delta_change_deg,
                        no_plots=args.no_plots,
                        video_fps=video_fps,
                    )
                )
            finally:
                websocket = getattr(client, "_ws", None)
                if websocket is not None:
                    websocket.close()
                print(f"[server] episode {spec.episode_index} connection closed")

        save_run_summary(
            results,
            run_output_dir,
            dataset_root=dataset_root,
            host=args.server_host,
            port=args.server_port,
            replan_steps=args.replan_steps,
            smooth_action_chunks=args.smooth_action_chunks,
            action_transition_steps=args.action_transition_steps,
            max_position_step_m=args.max_position_step_m,
            max_position_delta_change_m=args.max_position_delta_change_m,
            max_orientation_step_deg=args.max_orientation_step_deg,
            max_orientation_delta_change_deg=args.max_orientation_delta_change_deg,
        )
    finally:
        close_simulation_resources(env, simulation_app)
    print(f"[done] evaluated {len(results)} episodes across {len(task_indices)} tasks")
    print(f"[done] summary: {run_output_dir / 'summary.json'}")
    print(f"[done] table  : {run_output_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
