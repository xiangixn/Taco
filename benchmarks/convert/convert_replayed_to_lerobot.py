#!/usr/bin/env python3
"""Convert realworld replayed demos to TabERO-style LeRobot format.

This script is for datasets produced by replaying realworld HDF5 demos in sim:

- replayed_demos/pick_and_place_task*_replayed_demo.hdf5
- video_datasets/pick_and_place_task*/videos/demo_*_{agentview,eye_in_hand}_rgb.mp4
- video_datasets/pick_and_place_task*/tactile_outputs/demo_*_xense_{left,right}_{markers,tactile}_rgb.mp4
- video_datasets/pick_and_place_task*/marker_outputs/demo_*_xense_{left,right}_markers_rgb.mp4
  (Replay writes markers_rgb here when both tactile types are recorded)
- replayed_demos/task_registry.json optionally provides replay_plus task IDs,
  language prompts and object/force media-directory names instead of the above.

Video/tactile handling follows ``convert_libero_to_lerobot.py --profile tabero``. Task text
and shifted state/action semantics follow ``convert_realworld_to_lerobot.py``.
Episodes are written directly in the TabERO/Hugging Face LeRobot v2.1 layout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation as R

# Ensure project root is in sys.path so `import benchmarks.*` works when run as a script.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from benchmarks.convert.lerobot_v21 import write_episode, write_metadata
from benchmarks.common.tabero_eef_pose import continuous_rotvec_sequence
from benchmarks.common.tactile_image_layout import (
    DEFAULT_TACTILE_IMAGE_LAYOUT,
    TACTILE_IMAGE_LAYOUT_CURRENT_LR,
    TACTILE_IMAGE_LAYOUT_MOSAIC_4X4,
    canonical_tactile_image_layout,
)
from benchmarks.common.pick_and_place_force_alignment import (
    FORCE_ALIGNMENT_PICK_AND_PLACE,
    PICK_AND_PLACE_DIRECTION_CAP,
    PICK_AND_PLACE_TANH_WIDTH,
    align_pick_and_place_force_to_model,
)
from benchmarks.common.gripper_action_mapping import (
    map_xarm_sim_gripper_observation_to_model,
)

TARGET_IMAGE_SIZE = (224, 224)
TASK_SUITE = "pick_and_place"
FPS = 20
FORCE_HISTORY_LEN = 8
MARKER_HISTORY_LEN = 8
REALWORLD_REPLAY_ROOT = _PROJECT_ROOT / "benchmarks" / "datasets" / "replay" / "replay"
DEFAULT_HDF5_FOLDER = REALWORLD_REPLAY_ROOT / "replayed_demos"
DEFAULT_VIDEO_DIR = REALWORLD_REPLAY_ROOT / "video_datasets"
REPLAY_FORCE_PLOT_ROOT = _PROJECT_ROOT / "benchmarks" / "datasets" / "realworld" / "convert_replay_force_plot"
DEFAULT_OUTPUT_ROOT = Path("/home/hkust/tactile_umi/dataset/xx_leroobot")
DEFAULT_TASK_NAME = "pick_and_place_realworld_replayed_tabero"
DEFAULT_TACTILE_SENSORS = ("xense_left", "xense_right")
DEFAULT_TACTILE_OUTPUT_TYPE = "auto"
XENSE_FORCE_CHANNEL = "gripper_sdk_force_estimate_N"
TASK_DESCRIPTION_BY_TASK_ID: dict[int, str] = {
    0: "Firmly pick up the Vitasoy and put it into the basket.",
    1: "Gently pick up the Vitasoy and put it into the basket.",
    2: "Firmly pick up the Coca-Cola and put it into the basket.",
    3: "Gently pick up the Coca-Cola and put it into the basket.",
    4: "Firmly pick up the cookie and put it into the basket.",
    5: "Gently pick up the cookie and put it into the basket.",
}


@dataclass
class ConvertConfig:
    hdf5_folder: Path = DEFAULT_HDF5_FOLDER
    video_dir: Path = DEFAULT_VIDEO_DIR
    output_root: Path = DEFAULT_OUTPUT_ROOT
    task_name: str = DEFAULT_TASK_NAME
    task_suite: str = TASK_SUITE
    fps: int = FPS
    overwrite: bool = False
    force_history_len: int = FORCE_HISTORY_LEN
    marker_history_len: int = MARKER_HISTORY_LEN
    tactile_sensors: tuple[str, str] = DEFAULT_TACTILE_SENSORS
    tactile_output_type: str = DEFAULT_TACTILE_OUTPUT_TYPE
    tactile_image_layout: str = DEFAULT_TACTILE_IMAGE_LAYOUT
    task_ids: tuple[int, ...] | None = None
    num_markers: int | None = None
    save_force_plots: bool = False
    force_plot_dir: Path | None = None
    manual_rejections: Path | None = None
    force_alignment: str | None = None
    # replay_plus supplies its own semantic task IDs, prompts and media labels.
    registry_tasks: dict[int, dict] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self.tactile_image_layout = canonical_tactile_image_layout(self.tactile_image_layout)
        if self.task_suite == "real_plus" and self.task_name == DEFAULT_TASK_NAME:
            self.task_name = "real_plus_realworld_replayed_tabero"

    @property
    def output_path(self) -> Path:
        return self.output_root / self.task_name

    @property
    def resolved_force_plot_dir(self) -> Path:
        if self.force_plot_dir is not None:
            return self.force_plot_dir
        return REPLAY_FORCE_PLOT_ROOT / self.task_name


def parse_args() -> ConvertConfig:
    parser = argparse.ArgumentParser(
        description="Convert realworld replayed_demos + video_datasets to TabERO-style LeRobot format."
    )
    parser.add_argument("--hdf5-folder", type=Path, default=DEFAULT_HDF5_FOLDER)
    parser.add_argument("--video-dir", type=Path, default=DEFAULT_VIDEO_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--task-name", default=DEFAULT_TASK_NAME)
    parser.add_argument("--task-suite", default=TASK_SUITE)
    parser.add_argument("--fps", type=int, default=FPS)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--force-history-len", type=int, default=FORCE_HISTORY_LEN)
    parser.add_argument("--marker-history-len", type=int, default=MARKER_HISTORY_LEN)
    parser.add_argument("--tactile-sensors", nargs=2, default=list(DEFAULT_TACTILE_SENSORS))
    parser.add_argument(
        "--tactile-output-type",
        default=DEFAULT_TACTILE_OUTPUT_TYPE,
        help="Auto selects tactile_rgb for both fingers, falling back to markers_rgb for older recordings.",
    )
    parser.add_argument(
        "--tactile-image-layout",
        type=canonical_tactile_image_layout,
        default=DEFAULT_TACTILE_IMAGE_LAYOUT,
        help=(
            "How to compose tactile_image. mosaic_4x4 packs 8-frame left/right history into a 4x4 grid. "
            "current_lr places only the current left and right frames side-by-side. "
            "history and current are accepted as aliases of mosaic_4x4 and current_lr."
        ),
    )
    parser.add_argument(
        "--task-ids",
        type=int,
        nargs="+",
        default=None,
        help="Optional subset of realworld task ids, e.g. --task-ids 0 1 2.",
    )
    parser.add_argument("--num-markers", type=int, default=None)
    parser.add_argument(
        "--save-force-plots",
        action="store_true",
        help="Save one raw-vs-converted force comparison PNG per converted episode.",
    )
    parser.add_argument(
        "--force-plot-dir",
        type=Path,
        default=None,
        help=(
            "Root directory for force comparison PNGs. Supplying this also enables plots. "
            "Default: benchmarks/datasets/realworld/convert_replay_force_plot/<task-name>."
        ),
    )
    parser.add_argument(
        "--manual-rejections",
        type=Path,
        default=None,
        help="Optional JSON file listing compact/output demos to exclude after visual review.",
    )
    parser.add_argument(
        "--force-alignment",
        choices=(FORCE_ALIGNMENT_PICK_AND_PLACE, "raw", "xense"),
        default=None,
        help=(
            "Default: prefer the Xense force estimator on standard replays. Use physical forces when estimates "
            "are unavailable or the dataset uses a task registry. Explicit xense requires estimates, raw uses "
            f"physical forces, and {FORCE_ALIGNMENT_PICK_AND_PLACE} applies the legacy task-specific mapping."
        ),
    )
    args = parser.parse_args()
    for name in ("hdf5_folder", "video_dir", "output_root", "force_plot_dir", "manual_rejections"):
        path = getattr(args, name)
        if path is not None:
            setattr(args, name, path.expanduser().resolve())
    args.tactile_sensors = tuple(args.tactile_sensors)
    args.task_ids = tuple(args.task_ids) if args.task_ids is not None else None
    args.save_force_plots = args.save_force_plots or args.force_plot_dir is not None
    return ConvertConfig(**vars(args))


def _task_description_for_task_id(task_id: int) -> str:
    try:
        return TASK_DESCRIPTION_BY_TASK_ID[int(task_id)]
    except KeyError as exc:
        known = ", ".join(str(k) for k in sorted(TASK_DESCRIPTION_BY_TASK_ID))
        raise ValueError(f"Unknown realworld task id {task_id}; known task ids: {known}") from exc


def _task_id_from_replayed_hdf5(path: Path, task_suite: str) -> int:
    prefix = f"{task_suite}_task"
    if not path.name.startswith(prefix):
        raise ValueError(f"Unexpected HDF5 filename for suite {task_suite!r}: {path.name}")
    tail = path.name[len(prefix) :]
    task_id_text = tail.split("_", 1)[0]
    return int(task_id_text)


def _iter_replayed_hdf5_files(config: ConvertConfig) -> list[tuple[int, Path]]:
    if not config.hdf5_folder.is_dir():
        raise FileNotFoundError(f"HDF5 folder not found: {config.hdf5_folder}")
    registry_path = config.hdf5_folder / "task_registry.json"
    config.registry_tasks.clear()
    if registry_path.is_file():
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
        files = []
        descriptions = set()
        for row in sorted(registry["tasks"], key=lambda row: int(row["task_id"])):
            task_id = int(row["task_id"])
            if config.task_ids is not None and task_id not in config.task_ids:
                continue
            label = row["task_name"]
            description = row["language_instruction"]
            if not label or Path(label).name != label or not description.strip():
                raise ValueError(f"Invalid registered task: {row!r}")
            if task_id in config.registry_tasks or description in descriptions:
                raise ValueError(f"Duplicate registered task ID or prompt: {task_id}")
            path = (config.hdf5_folder.parent / row["hdf5"]).resolve()
            if path.parent != config.hdf5_folder.resolve() or not path.is_file():
                raise ValueError(f"Registered HDF5 is missing or outside the input folder: {path}")
            if not (config.video_dir / label).is_dir():
                raise FileNotFoundError(config.video_dir / label)
            with h5py.File(path, "r") as src:
                if int(src["data"].attrs["task_id"]) != task_id:
                    raise ValueError(f"Registered task ID differs from HDF5: {path}")
            config.registry_tasks[task_id] = dict(row)
            descriptions.add(description)
            files.append((task_id, path))
        if not files:
            raise RuntimeError(f"No selected registered tasks in {registry_path}")
        return files
    files: list[tuple[int, Path]] = []
    for path in sorted(config.hdf5_folder.glob(f"{config.task_suite}_task*_replayed_demo.hdf5")):
        task_id = _task_id_from_replayed_hdf5(path, config.task_suite)
        if config.task_ids is not None and task_id not in set(config.task_ids):
            continue
        _conversion_task_description(config, task_id)
        files.append((task_id, path))
    if not files:
        raise RuntimeError(f"No replayed HDF5 files found in {config.hdf5_folder} for suite {config.task_suite!r}")
    return files


def _conversion_task_description(config: ConvertConfig, task_id: int) -> str:
    if config.registry_tasks:
        return config.registry_tasks[task_id]["language_instruction"]
    if config.task_suite == "real_plus":
        path = _PROJECT_ROOT / "benchmarks/datasets/realworld/config/real_plus.json"
        tasks = json.loads(path.read_text(encoding="utf-8"))["tasks"]
        for task in tasks:
            if task["task_id"] == task_id:
                return task["language_instruction"]
        raise ValueError(f"Unknown real_plus task {task_id}")
    return _task_description_for_task_id(task_id)


def _conversion_task_label(config: ConvertConfig, task_id: int) -> str:
    if config.registry_tasks:
        return config.registry_tasks[task_id]["task_name"]
    return f"{config.task_suite}_task{task_id}"


def _continuous_rotvec_sequence_wxyz(quaternions: np.ndarray) -> np.ndarray:
    """Use the shared fixed-reference Tabero branch for replay WXYZ quaternions."""

    quats = np.asarray(quaternions, dtype=np.float64)
    if quats.ndim != 2 or quats.shape[1] != 4:
        raise ValueError(f"quaternions expected shape (T,4), got {quats.shape}")
    if quats.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)

    rotations = R.from_quat(quats[:, [1, 2, 3, 0]])
    return continuous_rotvec_sequence(
        rotations,
        warning_context="replayed EEF episode",
    )


def _force6_from_gripper_net_force(gripper_net_force: np.ndarray) -> np.ndarray:
    gnf = np.asarray(gripper_net_force, dtype=np.float32)
    if gnf.ndim == 4:
        if gnf.shape[1] < 1 or gnf.shape[2:] != (2, 3):
            raise ValueError(f"gripper_net_force expected (T,H,2,3), got {gnf.shape}")
        inst_force = gnf[:, 0, :, :]
    elif gnf.ndim == 3:
        if gnf.shape[1:] != (2, 3):
            raise ValueError(f"gripper_net_force expected (T,2,3), got {gnf.shape}")
        inst_force = gnf
    else:
        raise ValueError(f"gripper_net_force expected 3D or 4D, got {gnf.shape}")
    return inst_force.reshape(inst_force.shape[0], 6).astype(np.float32)


def _longest_true_segment(mask: np.ndarray) -> tuple[int, int]:
    values = np.asarray(mask, dtype=bool).reshape(-1)
    best_start = best_stop = 0
    start: int | None = None
    for index, active in enumerate(np.r_[values, False]):
        if active and start is None:
            start = index
        elif not active and start is not None:
            if index - start > best_stop - best_start:
                best_start, best_stop = start, index
            start = None
    return best_start, best_stop


def _open_force_baseline(force6: np.ndarray, gripper_unit: np.ndarray) -> np.ndarray:
    """Return the median force from the stable pre-contact open phase."""

    force = np.asarray(force6, dtype=np.float64)
    gripper = np.asarray(gripper_unit, dtype=np.float64).reshape(-1)
    if force.ndim != 2 or force.shape[1] != 6:
        raise ValueError(f"force6 expected (T,6), got {force.shape}")
    if force.shape[0] != gripper.size:
        raise ValueError(f"force/gripper length mismatch: {force.shape[0]} vs {gripper.size}")
    closed_value = float(np.quantile(gripper, 0.05))
    open_value = float(np.quantile(gripper, 0.95))
    span = open_value - closed_value
    if span < 1e-8:
        raise ValueError(f"gripper has no usable open/closed span: {span}")
    closure = np.clip((open_value - gripper) / span, 0.0, 1.0)
    closed_start, closed_stop = _longest_true_segment(closure >= 0.90)
    if closed_stop <= closed_start:
        raise ValueError("no stable closed phase for force baseline")
    open_candidate = (closure <= 0.10) & (np.arange(gripper.size) < closed_start)
    open_start, open_stop = _longest_true_segment(open_candidate)
    open_length = open_stop - open_start
    if open_length < 1:
        raise ValueError("no pre-contact open phase for force baseline")
    trim = int(np.floor(0.25 * open_length))
    if open_length - 2 * trim < 1:
        trim = max(0, (open_length - 1) // 2)
    stable_open = force[open_start + trim : open_stop - trim]
    return np.median(stable_open, axis=0).astype(np.float32)


def _force6_for_conversion(
    force6: np.ndarray,
    *,
    task_id: int,
    force_alignment: str | None = None,
    gripper_position: np.ndarray,
) -> np.ndarray:
    raw_force = np.asarray(force6, dtype=np.float32)
    if force_alignment in (None, "raw"):
        return raw_force.copy()
    if force_alignment == FORCE_ALIGNMENT_PICK_AND_PLACE:
        baseline = _open_force_baseline(raw_force, gripper_position)
        return align_pick_and_place_force_to_model(raw_force, task_id=task_id, open_force_baseline=baseline)
    raise ValueError(f"Unknown force alignment mode: {force_alignment!r}")


def _force_plot_derived_series(force6: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    force = np.asarray(force6, dtype=np.float32)
    if force.ndim != 2 or force.shape[1] != 6:
        raise ValueError(f"force6 expected (T,6), got {force.shape}")

    left = force[:, :3]
    right = force[:, 3:6]
    left_z = left[:, 2]
    right_z = right[:, 2]
    common = np.minimum(np.abs(left_z), np.abs(right_z))
    applied = np.stack(
        (
            left[:, 0] + right[:, 0],
            left[:, 1] + right[:, 1],
            left_z + right_z - common * (np.sign(left_z) + np.sign(right_z)),
        ),
        axis=1,
    )
    return (
        2.0 * common,
        np.linalg.norm(applied, axis=1),
        np.abs(left_z),
        np.abs(right_z),
    )


def _save_force_comparison_plot(
    *,
    raw_force6: np.ndarray,
    converted_force6: np.ndarray,
    save_path: Path,
    title: str,
) -> None:
    """Save a replay-style 3x3 raw-vs-converted force comparison figure."""

    raw = np.asarray(raw_force6, dtype=np.float32)
    converted = np.asarray(converted_force6, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != 6:
        raise ValueError(f"raw_force6 expected (T,6), got {raw.shape}")
    if converted.shape != raw.shape:
        raise ValueError(f"raw/converted force shape mismatch: {raw.shape} vs {converted.shape}")

    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    t = np.arange(raw.shape[0], dtype=np.int64)
    fig, axs = plt.subplots(3, 3, figsize=(14, 8), sharex=True)
    try:
        for side_index, (side_name, color) in enumerate((("Left", "tab:blue"), ("Right", "tab:green"))):
            base = side_index * 3
            for axis_index, axis_name in enumerate(("X", "Y", "Z")):
                ax = axs[side_index, axis_index]
                component = base + axis_index
                ax.plot(t, raw[:, component], color="0.55", linestyle="--", label="Raw replay")
                ax.plot(
                    t,
                    converted[:, component],
                    color=color,
                    linestyle="-",
                    label="Converted",
                )
                ax.set_title(f"{side_name} tactile F{axis_name}")
                ax.set_ylabel(f"F{axis_name} (N)")
                ax.grid(True, alpha=0.2)
                ax.legend(loc="best")

        raw_squeeze, raw_applied, raw_abs_lz, raw_abs_rz = _force_plot_derived_series(raw)
        converted_squeeze, converted_applied, converted_abs_lz, converted_abs_rz = _force_plot_derived_series(converted)

        ax = axs[2, 0]
        ax.plot(t, raw_squeeze, color="0.55", linestyle="--", label="Raw replay")
        ax.plot(t, converted_squeeze, color="tab:red", label="Converted")
        ax.set_title("Positive squeeze: 2*min(|Lz|, |Rz|)")
        ax.set_ylabel("N")
        ax.grid(True, alpha=0.2)
        ax.legend(loc="best")

        ax = axs[2, 1]
        ax.plot(t, raw_applied, color="0.55", linestyle="--", label="Raw replay")
        ax.plot(t, converted_applied, color="tab:purple", label="Converted")
        ax.set_title("Applied force norm")
        ax.set_ylabel("N")
        ax.grid(True, alpha=0.2)
        ax.legend(loc="best")

        ax = axs[2, 2]
        ax.plot(t, raw_abs_lz, color="tab:blue", linestyle="--", alpha=0.55, label="Raw |Lz|")
        ax.plot(t, converted_abs_lz, color="tab:blue", label="Converted |Lz|")
        ax.plot(t, raw_abs_rz, color="tab:green", linestyle="--", alpha=0.55, label="Raw |Rz|")
        ax.plot(t, converted_abs_rz, color="tab:green", label="Converted |Rz|")
        ax.set_title("Abs normal components")
        ax.set_ylabel("N")
        ax.grid(True, alpha=0.2)
        ax.legend(loc="best")

        for ax in axs[-1, :]:
            ax.set_xlabel("Converted frame index")
        fig.suptitle(title)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
        save_path = Path(save_path).expanduser().resolve()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)


def _state7_from_eef_pose_and_gripper(eef_pose: np.ndarray, gripper_pos: np.ndarray) -> np.ndarray:
    eef = np.asarray(eef_pose, dtype=np.float32)
    if eef.ndim != 2 or eef.shape[1] < 7:
        raise ValueError(f"eef_pose expected (T,>=7), got {eef.shape}")
    gripper = np.asarray(gripper_pos, dtype=np.float32)
    if gripper.ndim == 2:
        gripper_scalar = gripper[:, 0].reshape(-1, 1)
    elif gripper.ndim == 1:
        gripper_scalar = gripper.reshape(-1, 1)
    else:
        raise ValueError(f"gripper_pos expected (T,) or (T,D), got {gripper.shape}")
    if gripper_scalar.shape[0] != eef.shape[0]:
        raise ValueError(f"eef_pose and gripper_pos length mismatch: {eef.shape[0]} vs {gripper_scalar.shape[0]}")

    pos = eef[:, :3]
    axisangle = _continuous_rotvec_sequence_wxyz(eef[:, 3:7])
    gripper_unit = map_xarm_sim_gripper_observation_to_model(gripper_scalar)
    return np.concatenate([pos, axisangle, gripper_unit], axis=1).astype(np.float32)


def _shift_actions_forward(current_actions: np.ndarray) -> np.ndarray:
    actions = np.asarray(current_actions, dtype=np.float32).copy()
    if actions.shape[0] > 1:
        actions[:-1] = actions[1:]
    return actions


def _build_state_and_current_actions(
    *,
    eef_pose: np.ndarray,
    gripper_pos: np.ndarray,
    gripper_net_force: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    states = _state7_from_eef_pose_and_gripper(eef_pose, gripper_pos)
    force6 = _force6_from_gripper_net_force(gripper_net_force)
    if states.shape[0] != force6.shape[0]:
        raise ValueError(f"state and force length mismatch: {states.shape[0]} vs {force6.shape[0]}")
    current_actions = np.concatenate([states, force6], axis=1).astype(np.float32)
    return states, current_actions, force6


def _build_sliding_window_with_pad(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 0:
        raise ValueError(f"window must be positive, got {window}")
    values = np.asarray(values)
    out = np.zeros((values.shape[0], window) + values.shape[1:], dtype=values.dtype)
    for t in range(values.shape[0]):
        for k in range(window):
            src_t = max(0, t - (window - 1 - k))
            out[t, k] = values[src_t]
    return out


def _align_frames(frames: list[np.ndarray], target_len: int) -> list[np.ndarray]:
    if target_len <= 0 or len(frames) == 0:
        return []
    if len(frames) >= target_len:
        return frames[:target_len]
    return frames


def _random_keep_indices(total_len: int, target_len: int, seed: int) -> np.ndarray:
    if target_len >= total_len:
        return np.arange(total_len, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    idx = rng.choice(total_len, size=target_len, replace=False)
    return np.sort(idx.astype(np.int64))


def _read_video_frames_rgb(video_path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(cv2.resize(rgb, TARGET_IMAGE_SIZE, interpolation=cv2.INTER_AREA))
    finally:
        cap.release()
    return frames


def _demo_index(name: str) -> int:
    match = re.fullmatch(r"demo_(\d+)", str(name))
    if match is None:
        raise ValueError(f"Expected demo_<non-negative integer>, got {name!r}")
    return int(match.group(1))


def _load_manual_rejections(path: Path, *, task_suite: str) -> dict[int, set[str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Manual rejection file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in manual rejection file: {path}")

    rejections: dict[int, set[str]] = {}
    task_pattern = re.compile(rf"{re.escape(task_suite)}_task(\d+)")
    for task_key, rows in data.items():
        match = task_pattern.fullmatch(str(task_key))
        if match is None:
            raise ValueError(f"Invalid task key {task_key!r} in manual rejection file: {path}")
        task_id = int(match.group(1))
        if not isinstance(rows, list):
            raise ValueError(f"Expected a list at {task_key!r} in manual rejection file: {path}")

        rejected_names: set[str] = set()
        for row_index, row in enumerate(rows):
            if not isinstance(row, dict):
                raise ValueError(f"Expected an object at {task_key}[{row_index}] in {path}")
            output_demo = row.get("output_demo")
            merged_demo = row.get("merged_demo")
            reason = row.get("reason")
            if isinstance(output_demo, bool) or not isinstance(output_demo, int) or output_demo < 0:
                raise ValueError(f"Invalid output_demo {output_demo!r} at {task_key}[{row_index}] in {path}")
            if isinstance(merged_demo, bool) or not isinstance(merged_demo, int) or merged_demo < 0:
                raise ValueError(f"Invalid merged_demo {merged_demo!r} at {task_key}[{row_index}] in {path}")
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError(f"Invalid reason {reason!r} at {task_key}[{row_index}] in {path}")

            demo_name = f"demo_{output_demo}"
            if demo_name in rejected_names:
                raise ValueError(f"Duplicate output_demo {output_demo} at {task_key!r} in {path}")
            rejected_names.add(demo_name)
        rejections[task_id] = rejected_names
    return rejections


def _exclude_manual_rejections(
    *,
    replayed_demo_names: list[str],
    rejected_demo_names: set[str],
    task_id: int,
) -> list[str]:
    hdf5_names = sorted(replayed_demo_names, key=_demo_index)
    unknown_names = rejected_demo_names.difference(hdf5_names)
    if unknown_names:
        raise ValueError(
            f"Manual rejections for task {task_id} reference demos absent from replayed HDF5: "
            f"{sorted(unknown_names, key=_demo_index)}"
        )
    return [name for name in hdf5_names if name not in rejected_demo_names]


def _build_hdf5_to_video_demo_map(
    *,
    replayed_demo_names: list[str],
) -> dict[str, str]:
    hdf5_names = sorted(replayed_demo_names, key=_demo_index)
    expected_hdf5_names = [f"demo_{idx}" for idx in range(len(hdf5_names))]
    if hdf5_names != expected_hdf5_names:
        raise ValueError(
            f"Replayed HDF5 episodes are not consecutive: expected {expected_hdf5_names}, got {hdf5_names}"
        )
    return {name: name for name in hdf5_names}


def _load_camera_frames(
    *,
    video_root: Path,
    task_suite: str,
    task_id: int,
    trajectory_id: str,
    target_len: int,
    task_label: str | None = None,
) -> dict[str, list[np.ndarray]]:
    video_dir = video_root / (task_label or f"{task_suite}_task{task_id}") / "videos"
    image_frames = _read_video_frames_rgb(video_dir / f"{trajectory_id}_agentview_rgb.mp4")
    wrist_frames = _read_video_frames_rgb(video_dir / f"{trajectory_id}_eye_in_hand_rgb.mp4")
    image_frames = _align_frames(image_frames, target_len)
    wrist_frames = _align_frames(wrist_frames, target_len)
    if not image_frames or not wrist_frames:
        raise RuntimeError(f"Missing or empty camera video for {task_suite}_task{task_id}/{trajectory_id}")
    return {"image": image_frames, "wrist_image": wrist_frames}


def _load_tactile_frames(
    *,
    video_root: Path,
    task_suite: str,
    task_id: int,
    trajectory_id: str,
    tactile_sensors: tuple[str, str],
    tactile_output_type: str,
    target_len: int,
    task_label: str | None = None,
    source_info: dict | None = None,
) -> dict[str, list[np.ndarray]]:
    task_video_root = video_root / (task_label or f"{task_suite}_task{task_id}")
    if tactile_output_type == "auto":
        # Resolve both sensors together. A partial RGB export is an error.
        rgb_files = [task_video_root / "tactile_outputs" / f"{trajectory_id}_{side}_tactile_rgb.mp4"
                     for side in tactile_sensors]
        tactile_output_type = "tactile_rgb" if any(p.is_file() for p in rgb_files) else "markers_rgb"
    if source_info is not None:
        source_info["tactile_output_type"] = tactile_output_type
    print(f"  [tactile image] {tactile_output_type}")
    search_dirs = [task_video_root / "tactile_outputs"]
    if tactile_output_type == "markers_rgb":
        search_dirs.insert(0, task_video_root / "marker_outputs")
    frames_by_sensor: dict[str, list[np.ndarray]] = {}
    for sensor in tactile_sensors:
        filename = f"{trajectory_id}_{sensor}_{tactile_output_type}.mp4"
        frames: list[np.ndarray] = []
        for directory in search_dirs:
            candidate = directory / filename
            if candidate.is_file():
                frames = _read_video_frames_rgb(candidate)
                break
        frames = _align_frames(frames, target_len)
        if not frames:
            searched = ", ".join(str(directory / filename) for directory in search_dirs)
            raise RuntimeError(f"Missing or empty tactile video for {filename}; searched: {searched}")
        frames_by_sensor[sensor] = frames
    return frames_by_sensor


def _build_tactile_mosaic_4x4(
    left_frames: list[np.ndarray],
    right_frames: list[np.ndarray],
    *,
    history_len: int,
) -> np.ndarray:
    target_len = min(len(left_frames), len(right_frames))
    h_out, w_out = TARGET_IMAGE_SIZE
    cell_h, cell_w = h_out // 4, w_out // 4
    tactile_images = np.zeros((target_len, h_out, w_out, 3), dtype=np.uint8)
    for t in range(target_len):
        canvas = np.zeros((h_out, w_out, 3), dtype=np.uint8)
        indices = [max(0, t - (history_len - 1 - k)) for k in range(history_len)]
        for k, idx in enumerate(indices):
            r = k // 2
            c = k % 2
            y0, y1 = r * cell_h, (r + 1) * cell_h
            x0, x1 = c * cell_w, (c + 1) * cell_w
            canvas[y0:y1, x0:x1] = cv2.resize(left_frames[idx], (cell_w, cell_h), interpolation=cv2.INTER_AREA)
        for k, idx in enumerate(indices):
            r = k // 2
            c = k % 2
            y0, y1 = r * cell_h, (r + 1) * cell_h
            x0, x1 = (c + 2) * cell_w, (c + 3) * cell_w
            canvas[y0:y1, x0:x1] = cv2.resize(right_frames[idx], (cell_w, cell_h), interpolation=cv2.INTER_AREA)
        tactile_images[t] = canvas
    return tactile_images


def _build_tactile_current_lr(
    left_frames: list[np.ndarray],
    right_frames: list[np.ndarray],
) -> np.ndarray:
    """Place current left/right frames side-by-side on a 224x224 canvas.

    Source frames are already INTER_AREA-resized to TARGET_IMAGE_SIZE by
    ``_read_video_frames_rgb``. Each current frame is then INTER_AREA-resized
    again to fill one half of the same 224x224 canvas (left | right).
    """
    target_len = min(len(left_frames), len(right_frames))
    h_out, w_out = TARGET_IMAGE_SIZE
    half_w = w_out // 2
    tactile_images = np.zeros((target_len, h_out, w_out, 3), dtype=np.uint8)
    for t in range(target_len):
        canvas = np.zeros((h_out, w_out, 3), dtype=np.uint8)
        canvas[:, :half_w] = cv2.resize(
            left_frames[t],
            (half_w, h_out),
            interpolation=cv2.INTER_AREA,
        )
        canvas[:, half_w:] = cv2.resize(
            right_frames[t],
            (w_out - half_w, h_out),
            interpolation=cv2.INTER_AREA,
        )
        tactile_images[t] = canvas
    return tactile_images


def _build_tactile_images(
    left_frames: list[np.ndarray],
    right_frames: list[np.ndarray],
    *,
    layout: str,
    history_len: int,
) -> np.ndarray:
    if layout == TACTILE_IMAGE_LAYOUT_CURRENT_LR:
        return _build_tactile_current_lr(left_frames, right_frames)
    if layout == TACTILE_IMAGE_LAYOUT_MOSAIC_4X4:
        return _build_tactile_mosaic_4x4(left_frames, right_frames, history_len=history_len)
    raise ValueError(f"Unknown tactile image layout: {layout}")


def _build_tactile_marker_motion(gripper_marker_motion: np.ndarray, marker_history_len: int) -> np.ndarray:
    gmm = np.asarray(gripper_marker_motion, dtype=np.float32)
    if gmm.ndim != 5 or gmm.shape[1] != 2 or gmm.shape[2] != 2 or gmm.shape[-1] != 2:
        raise ValueError(f"gripper_marker_motion expected (T,2,2,M,2), got {gmm.shape}")
    _, _, _, num_markers, _ = gmm.shape
    init_pos = gmm[:, :, 0, :, :]
    curr_pos = gmm[:, :, 1, :, :]
    init_concat = init_pos[0].reshape(2 * num_markers, 2).astype(np.float32)
    curr_concat = curr_pos.reshape(gmm.shape[0], 2 * num_markers, 2).astype(np.float32)
    curr_hist = _build_sliding_window_with_pad(curr_concat, marker_history_len)
    marker_motion = np.zeros((gmm.shape[0], 1 + marker_history_len, 2 * num_markers, 2), dtype=np.float32)
    marker_motion[:, 0, :, :] = init_concat[None, :, :]
    marker_motion[:, 1:, :, :] = curr_hist
    return marker_motion


def _infer_num_markers(hdf5_files: list[tuple[int, Path]]) -> int:
    for _, hdf5_path in hdf5_files:
        with h5py.File(hdf5_path, "r") as src:
            data_group = src.get("data")
            if data_group is None:
                continue
            for demo_name in sorted(data_group.keys()):
                if not demo_name.startswith("demo_"):
                    continue
                obs = data_group[demo_name].get("obs")
                if obs is None or "gripper_marker_motion" not in obs:
                    continue
                gmm = np.asarray(obs["gripper_marker_motion"])
                if gmm.ndim == 5:
                    return int(gmm.shape[3])
    raise KeyError("Could not infer marker count from obs/gripper_marker_motion")


def _combine_trajectory(
    *,
    config: ConvertConfig,
    task_id: int,
    trajectory_id: str,
    trajectory: h5py.Group,
    source_info: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray | list[np.ndarray]]]:
    obs = trajectory["obs"]
    states, current_actions, force6 = _build_state_and_current_actions(
        eef_pose=np.asarray(obs["eef_pose"]),
        gripper_pos=np.asarray(obs["gripper_pos"]),
        gripper_net_force=np.asarray(obs["gripper_net_force"]),
    )
    raw_force6 = force6.copy()
    # The calibrated channel is already in SDK coordinates. Never project it a second time.
    use_xense = config.force_alignment == "xense" or (
        config.force_alignment is None and not config.registry_tasks and XENSE_FORCE_CHANNEL in obs
    )
    if use_xense:
        if XENSE_FORCE_CHANNEL not in obs:
            raise ValueError(f"{trajectory.name} has no Xense estimates (obs/{XENSE_FORCE_CHANNEL})")
        force6 = _force6_from_gripper_net_force(np.asarray(obs[XENSE_FORCE_CHANNEL]))
        if force6.shape != raw_force6.shape or not np.isfinite(force6).all():
            raise ValueError(f"Invalid Xense force track in {trajectory.name}")
    else:
        force6 = _force6_for_conversion(
            force6,
            task_id=task_id,
            force_alignment=config.force_alignment,
            gripper_position=np.asarray(obs["gripper_pos"], dtype=np.float32).mean(axis=1),
        )
    force_channel = XENSE_FORCE_CHANNEL if use_xense else "gripper_net_force"
    if source_info is not None:
        source_info["force_channel"] = force_channel
    print(f"  [force] {force_channel}")
    current_actions[:, 7:13] = force6
    target_len = int(states.shape[0])

    images_dict = _load_camera_frames(
        video_root=config.video_dir,
        task_suite=config.task_suite,
        task_id=task_id,
        trajectory_id=trajectory_id,
        target_len=target_len,
        task_label=_conversion_task_label(config, task_id),
    )
    tactile_frames = _load_tactile_frames(
        video_root=config.video_dir,
        task_suite=config.task_suite,
        task_id=task_id,
        trajectory_id=trajectory_id,
        tactile_sensors=config.tactile_sensors,
        tactile_output_type=config.tactile_output_type,
        source_info=source_info,
        target_len=target_len,
        task_label=_conversion_task_label(config, task_id),
    )

    stream_lens = [
        len(images_dict["image"]),
        len(images_dict["wrist_image"]),
        len(tactile_frames[config.tactile_sensors[0]]),
        len(tactile_frames[config.tactile_sensors[1]]),
    ]
    aligned_len = min([x for x in stream_lens if x > 0], default=0)
    if aligned_len <= 0:
        raise RuntimeError(f"No valid frames for {trajectory_id}")
    if config.registry_tasks and any(length != target_len for length in stream_lens):
        raise ValueError(
            f"Registered replay stream lengths must match without resampling: {stream_lens} vs {target_len}"
        )

    keep_idx: np.ndarray | None = None
    if aligned_len < target_len:
        seed = int.from_bytes(
            hashlib.blake2b(f"{config.task_suite}:{task_id}:{trajectory_id}".encode("utf-8"), digest_size=8).digest(),
            "big",
        )
        keep_idx = _random_keep_indices(target_len, aligned_len, seed=seed)
        states = states[keep_idx]
        current_actions = current_actions[keep_idx]
        raw_force6 = raw_force6[keep_idx]
        force6 = force6[keep_idx]
        images_dict["image"] = images_dict["image"][:aligned_len]
        images_dict["wrist_image"] = images_dict["wrist_image"][:aligned_len]
        for sensor in config.tactile_sensors:
            tactile_frames[sensor] = tactile_frames[sensor][:aligned_len]

    actions = _shift_actions_forward(current_actions)

    tactile_images = _build_tactile_images(
        tactile_frames[config.tactile_sensors[0]],
        tactile_frames[config.tactile_sensors[1]],
        layout=config.tactile_image_layout,
        history_len=config.force_history_len,
    )
    tactile_force = _build_sliding_window_with_pad(force6.astype(np.float32), config.force_history_len)
    gripper_marker_motion = np.asarray(obs["gripper_marker_motion"])
    if keep_idx is not None:
        gripper_marker_motion = gripper_marker_motion[keep_idx]
    tactile_marker_motion = _build_tactile_marker_motion(gripper_marker_motion, config.marker_history_len)

    if tactile_marker_motion.shape[2] != 2 * config.num_markers:
        raise ValueError(f"Expected {config.num_markers} markers per sensor, got {tactile_marker_motion.shape[2] // 2}")
    frame_data = {
        "image": images_dict["image"],
        "wrist_image": images_dict["wrist_image"],
        "tactile_image": tactile_images,
        "tactile_gripper_force": tactile_force,
        "tactile_marker_motion": tactile_marker_motion,
    }
    if config.save_force_plots:
        hdf5_demo_name = trajectory.name.rsplit("/", 1)[-1]
        if use_xense:
            force_mode = "Xense SDK-equivalent XYZ"
        elif config.force_alignment == FORCE_ALIGNMENT_PICK_AND_PLACE:
            force_mode = (
                f"{FORCE_ALIGNMENT_PICK_AND_PLACE}: tanh width={PICK_AND_PLACE_TANH_WIDTH:g}, "
                f"direction cap={PICK_AND_PLACE_DIRECTION_CAP:.0%}, norm preserved"
            )
        else:
            force_mode = "raw simulated XYZ force"
        save_path = (
            config.resolved_force_plot_dir
            / _conversion_task_label(config, task_id)
            / "force_plots"
            / f"{trajectory_id}_force_comparison.png"
        )
        _save_force_comparison_plot(
            raw_force6=raw_force6,
            converted_force6=force6,
            save_path=save_path,
            title=(
                f"Tabero force comparison | task {task_id} | "
                f"HDF5 {hdf5_demo_name} -> videos {trajectory_id} | "
                f"{force_mode}"
            ),
        )
        print(f"  [force plot] saved {save_path}")
    return actions, states, frame_data


def convert_dataset(config: ConvertConfig) -> Path:
    if config.fps <= 0:
        raise ValueError("fps must be positive")
    hdf5_files = _iter_replayed_hdf5_files(config)
    manual_rejections = (
        _load_manual_rejections(config.manual_rejections, task_suite=config.task_suite)
        if config.manual_rejections is not None
        else {}
    )
    if config.num_markers is None:
        config.num_markers = _infer_num_markers(hdf5_files)

    output_path = config.output_path
    if output_path.exists():
        if not config.overwrite:
            raise FileExistsError(f"Output path already exists: {output_path}. Pass --overwrite to replace it.")
        shutil.rmtree(output_path)

    output_path.mkdir(parents=True)

    task_texts = list(dict.fromkeys(_conversion_task_description(config, task_id) for task_id, _ in hdf5_files))
    task_index_by_text = {task_text: idx for idx, task_text in enumerate(task_texts)}
    episode_task_indices: list[int] = []
    episode_lengths: list[int] = []
    episode_stats: list[dict[str, dict[str, np.ndarray]]] = []
    total_frames_written = 0
    source_episodes: list[dict] = []

    print(
        f"[tactile image] layout={config.tactile_image_layout} "
        f"size={TARGET_IMAGE_SIZE[0]}x{TARGET_IMAGE_SIZE[1]} "
        f"output_type={config.tactile_output_type}"
    )

    for task_id, hdf5_path in hdf5_files:
        task_description = _conversion_task_description(config, task_id)
        task_index = task_index_by_text[task_description]
        with h5py.File(hdf5_path, "r") as src:
            data_group = src["data"]
            demo_names = sorted(
                [name for name in data_group.keys() if name.startswith("demo_")],
                key=lambda name: int(name.split("_")[1]),
            )
            video_demo_by_hdf5_demo = _build_hdf5_to_video_demo_map(
                replayed_demo_names=demo_names,
            )
            rejected_demo_names = manual_rejections.get(task_id, set())
            demo_names_to_convert = _exclude_manual_rejections(
                replayed_demo_names=demo_names,
                rejected_demo_names=rejected_demo_names,
                task_id=task_id,
            )
            print(
                f"[task {task_id}] {hdf5_path.name}: "
                f"using direct same-ID media for {len(video_demo_by_hdf5_demo)} recorded episodes"
            )
            if rejected_demo_names:
                print(f"  [manual rejection] skipping {', '.join(sorted(rejected_demo_names, key=_demo_index))}")
            if config.force_alignment == FORCE_ALIGNMENT_PICK_AND_PLACE:
                print(
                    f"  [force alignment] {FORCE_ALIGNMENT_PICK_AND_PLACE}: "
                    f"tanh_width={PICK_AND_PLACE_TANH_WIDTH:g}, "
                    f"direction_cap={PICK_AND_PLACE_DIRECTION_CAP:.0%}, "
                    "rank-1 norm preserved (actions + tactile_gripper_force)"
                )
            for demo_name in demo_names_to_convert:
                video_demo_name = video_demo_by_hdf5_demo[demo_name]
                print(f"  [mapping] HDF5 {demo_name} -> videos {video_demo_name}")
                source_info = {}
                actions, states, frame_data = _combine_trajectory(
                    config=config,
                    task_id=task_id,
                    trajectory_id=video_demo_name,
                    trajectory=data_group[demo_name],
                    source_info=source_info,
                )

                episode_index = len(episode_lengths)
                episode_length = int(actions.shape[0])
                stats = write_episode(
                    output_path,
                    episode_index=episode_index,
                    task_index=task_index,
                    global_start_index=total_frames_written,
                    fps=config.fps,
                    states=states,
                    actions=actions,
                    frame_data=frame_data,
                )
                episode_task_indices.append(task_index)
                episode_lengths.append(episode_length)
                episode_stats.append(stats)
                total_frames_written += episode_length
                if config.registry_tasks:
                    source_group = data_group[demo_name]
                    source_episodes.append(
                        dict(
                            episode_index=episode_index,
                            task_index=task_index,
                            replay_task_id=task_id,
                            source_task_id=int(source_group.attrs["source_task_id"]),
                            hdf5=str(hdf5_path),
                            demo=demo_name,
                            video_task=_conversion_task_label(config, task_id),
                            pair_index=int(source_group.attrs["pair_index"]),
                            force_mode=str(source_group.attrs["force_mode"]),
                            stiffness=float(source_group.attrs["gripper_stiffness"]),
                            damping=float(source_group.attrs["gripper_damping"]),
                            native_success=bool(source_group.attrs["success"]),
                            frames=episode_length,
                            **source_info,
                        )
                    )
                print(f"  [saved] HDF5 {demo_name} + videos {video_demo_name}: frames={actions.shape[0]}")

    write_metadata(
        output_path,
        marker_dim_2m=2 * config.num_markers,
        state_dim=7,
        action_dim=13,
        task_texts=task_texts,
        episode_task_indices=episode_task_indices,
        episode_lengths=episode_lengths,
        episode_stats=episode_stats,
        fps=config.fps,
        force_history_len=config.force_history_len,
        marker_history_len=config.marker_history_len,
    )
    if config.registry_tasks:
        tactile_types = {episode["tactile_output_type"] for episode in source_episodes}
        force_alignment = config.force_alignment or "raw"
        manifest = dict(
            source_registry=str(config.hdf5_folder / "task_registry.json"),
            force_alignment=force_alignment,
            force_units="SDK-equivalent N" if force_alignment == "xense" else "N",
            force_frame={
                "xense": "SDK XYZ",
                "raw": "original simulated sensor-local XYZ",
                FORCE_ALIGNMENT_PICK_AND_PLACE: "Pick and Place training XYZ",
            }[force_alignment],
            force_order=["left_x", "left_y", "left_z", "right_x", "right_y", "right_z"],
            force_history=f"{config.force_history_len} current-and-past frames, first frame repeated for initial padding",
            actions="reference converter semantics: next-frame measured state7 + force6; repeat final frame",
            tactile_output_type=next(iter(tactile_types)) if len(tactile_types) == 1 else "mixed",
            tactile_image_layout=config.tactile_image_layout,
            episodes=source_episodes,
        )
        (output_path / "meta" / "conversion_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(f"Dataset saved to: {output_path}")
    return output_path


def main() -> None:
    convert_dataset(parse_args())


if __name__ == "__main__":
    main()
