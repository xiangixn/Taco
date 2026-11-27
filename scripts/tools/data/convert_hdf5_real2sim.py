#!/usr/bin/env python3
"""
Batch-convert Tacumi recordings to assembled HDF5 trajectories for realworld replay.

This converter only writes action data:
  /data/demo_0/actions

Timing follows benchmarks/convert/convert_realworld_to_lerobot.py:
  1. Build a fixed-frequency clock from third-camera timestamps, falling back to action timestamps.
  2. Align the selected action stream to that master clock by nearest timestamp.
  3. Align gripper_position by its own timestamps/gripper stream.

Supported action modes:
  eef   : observations/xarm_eef_pose, mm+deg -> m+rad, add link7->EEF offset.
  vr    : action or observations/qpos -> xArm EEF target, then add offset.
  joint : observations/xarm_joint_state, deg -> rad, append gripper as the 8th dim.

Replay eef/vr trajectories with --action_type eef and joint trajectories with --action_type joint.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation as R


XARM_UMI_EEF_OFFSET_FROM_LINK7 = np.array([0.0, 0.0, 0.232], dtype=np.float64)
TARGET_HZ = 5.0

REPO_ROOT = Path(__file__).resolve().parents[3]
DATASET_ROOT = REPO_ROOT / "benchmarks/datasets/realworld/pick_and_place"
OUTPUT_ROOT = REPO_ROOT / "benchmarks/datasets/realworld/assembled_hdf5"
REALWORLD_CONFIG_DIR = REPO_ROOT / "benchmarks/datasets/realworld/config"

# task_name -> (task_id, list_of_glob_patterns_relative_to_DATASET_ROOT)
# task indices按任务定义:
#   0: Firmly pick up the Vitasoy    1: Gently pick up the Vitasoy
#   2: Firmly pick up the Coca-Cola  3: Gently pick up the Coca-Cola
#   4: Firmly pick up the cookie     5: Gently pick up the cookie
TASK_EPISODE_DIRS: dict[str, tuple[int, list[str]]] = {
    "milkf":   (0, ["taskmilkf/*/episode_0000.hdf5"]),
    "milkg":   (1, ["taskmilkg/*/episode_0000.hdf5"]),
    "colof":   (2, ["taskcolof/*/episode_0000.hdf5"]),
    "colog":   (3, ["taskcolog/*/episode_0000.hdf5"]),
    "cookief": (4, ["taskcookief/*/episode_0000.hdf5"]),
    "cookieg": (5, ["taskcookieg/*/episode_0000.hdf5"]),
}

DEFAULT_ENV_ARGS = {
    "env_name": "Isaac-RealWorld-PickAndPlace-XarmUmi-IK-Camera-Tactile-v0",
    "type": 2,
    "task_suite": "pick_and_place",
}

# Tacumi feedback: 0 rad is open and positive motion closes the gripper.
# Contact usually stops before the 2.95 rad no-object closed endpoint.
GRIPPER_RAW_CLOSE_THRESHOLD = 1.0
GRIPPER_ACTION_OPEN = 0.0
GRIPPER_ACTION_CLOSE = -1.0


@dataclass(frozen=True)
class TimestampedStream:
    name: str
    data: np.ndarray
    timestamps: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch-convert Tacumi recordings into assembled HDF5 actions for realworld replay."
    )
    parser.add_argument(
        "--task",
        choices=sorted(TASK_EPISODE_DIRS.keys()),
        default=None,
        help="只转换指定任务。可选: " + ", ".join(sorted(TASK_EPISODE_DIRS.keys())) + "。默认: 转换全部任务。",
    )
    parser.add_argument(
        "--action-type",
        choices=["eef", "vr", "vrd", "joint"],
        default="eef",
        help="Action source/conversion mode. 'vrd' is accepted as an alias of 'vr'.",
    )
    parser.add_argument(
        "--vrd-dataset-key",
        choices=["auto", "action", "observations/qpos"],
        default="auto",
        help="VRD source dataset for --action-type vr/vrd.",
    )
    parser.add_argument(
        "--vrd-pose-mode",
        choices=["absolute", "relative"],
        default="absolute",
        help="How to interpret VRD poses before converting to xArm EEF targets.",
    )
    parser.add_argument(
        "--target-hz",
        type=float,
        default=TARGET_HZ,
        help="Fixed master clock rate.",
    )
    parser.add_argument(
        "--task-suite",
        choices=(DEFAULT_ENV_ARGS["task_suite"],),
        default=DEFAULT_ENV_ARGS["task_suite"],
        help="Task suite and HDF5 filename prefix.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=OUTPUT_ROOT,
        help="Directory for assembled HDF5 outputs.",
    )
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT, help="Raw task dataset root.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output files.")
    return parser.parse_args()


def _ensure_exists(path: Path) -> Path:
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"文件不存在: {path}")
    return path


def _dataset_exists(root: h5py.File | h5py.Group, dataset_path: str) -> bool:
    obj: h5py.File | h5py.Group | h5py.Dataset = root
    for part in dataset_path.split("/"):
        if not isinstance(obj, (h5py.File, h5py.Group)) or part not in obj:
            return False
        obj = obj[part]
    return isinstance(obj, h5py.Dataset)


def _read_dataset(root: h5py.File | h5py.Group, dataset_path: str, dtype=np.float64) -> np.ndarray:
    if not _dataset_exists(root, dataset_path):
        raise KeyError(f"HDF5 缺少数据集: {dataset_path}")
    return np.asarray(root[dataset_path][()], dtype=dtype)


def _validate_timestamps(values: np.ndarray, name: str) -> None:
    ts = np.asarray(values, dtype=np.float64)
    if ts.ndim != 1 or ts.size == 0:
        raise ValueError(f"{name}: 时间戳必须是一维非空数组，实际 {ts.shape}")
    if not np.all(np.isfinite(ts)):
        raise ValueError(f"{name}: 时间戳包含非有限值")
    if np.any(np.diff(ts) <= 0):
        raise ValueError(f"{name}: 时间戳必须严格递增")


def _preflight(path: Path, action_type: str, vrd_dataset_key: str) -> None:
    with h5py.File(path, "r") as src:
        if action_type == "eef":
            stream = _load_eef_stream(src)
        elif action_type == "joint":
            stream = _load_joint_stream(src)
        else:
            stream = _load_vrd_stream(src, vrd_dataset_key)
        gripper = _load_gripper_stream(src)
        _validate_timestamps(stream.timestamps, stream.name)
        _validate_timestamps(gripper.timestamps, gripper.name)
        if _dataset_exists(src, "timestamps/images/third_camera"):
            _validate_timestamps(_read_dataset(src, "timestamps/images/third_camera"), "timestamps/images/third_camera")


def _compute_nearest_indices(source_timestamps: np.ndarray, target_timestamps: np.ndarray) -> np.ndarray:
    source_timestamps = np.asarray(source_timestamps, dtype=np.float64).reshape(-1)
    target_timestamps = np.asarray(target_timestamps, dtype=np.float64).reshape(-1)
    if source_timestamps.size == 0:
        raise ValueError("source_timestamps 为空，无法做最近邻对齐")
    if target_timestamps.size == 0:
        return np.zeros((0,), dtype=np.int64)

    sort_idx = np.argsort(source_timestamps, kind="stable")
    sorted_ts = source_timestamps[sort_idx]
    insert_pos = np.searchsorted(sorted_ts, target_timestamps, side="left")
    right_idx = np.clip(insert_pos, 0, sorted_ts.shape[0] - 1)
    left_idx = np.clip(insert_pos - 1, 0, sorted_ts.shape[0] - 1)
    left_dist = np.abs(target_timestamps - sorted_ts[left_idx])
    right_dist = np.abs(sorted_ts[right_idx] - target_timestamps)
    nearest_sorted_idx = np.where(left_dist <= right_dist, left_idx, right_idx)
    return sort_idx[nearest_sorted_idx]


def _align_by_timestamps(source_data: np.ndarray, source_ts: np.ndarray, target_ts: np.ndarray) -> np.ndarray:
    source_data = np.asarray(source_data)
    source_ts = np.asarray(source_ts, dtype=np.float64).reshape(-1)
    target_ts = np.asarray(target_ts, dtype=np.float64).reshape(-1)
    if source_data.shape[0] != source_ts.shape[0]:
        raise ValueError(f"source_data 与 source_ts 长度不一致: {source_data.shape[0]} vs {source_ts.shape[0]}")
    return source_data[_compute_nearest_indices(source_ts, target_ts)]


def _fixed_target_timestamps_by_hz(source_ts: np.ndarray, target_hz: float) -> np.ndarray:
    ts = np.asarray(source_ts, dtype=np.float64).reshape(-1)
    if ts.size == 0:
        raise ValueError("源时间戳为空，无法生成固定频率时间轴")
    if target_hz <= 0:
        raise ValueError("target_hz 必须为正")

    period = 1.0 / float(target_hz)
    start = float(ts[0])
    end = float(ts[-1])
    if end < start:
        raise ValueError("源时间戳必须按时间升序排列")

    count = int(np.floor((end - start) / period + 1e-9)) + 1
    if count <= 0:
        raise ValueError("固定频率时间轴为空")
    return start + np.arange(count, dtype=np.float64) * period


def _load_master_timestamps(
    src_file: h5py.File,
    fallback_timestamps: np.ndarray,
    target_hz: float,
) -> tuple[np.ndarray, str]:
    if _dataset_exists(src_file, "timestamps/images/third_camera"):
        third_ts = _read_dataset(src_file, "timestamps/images/third_camera")
        master_ts = _fixed_target_timestamps_by_hz(third_ts, target_hz)
        return master_ts, f"fixed {target_hz:g}Hz from timestamps/images/third_camera"

    master_ts = _fixed_target_timestamps_by_hz(fallback_timestamps, target_hz)
    return master_ts, f"fixed {target_hz:g}Hz from selected action timestamps"


def _load_eef_stream(src_file: h5py.File) -> TimestampedStream:
    data = _read_dataset(src_file, "observations/xarm_eef_pose")
    timestamps = _read_dataset(src_file, "timestamps/xarm_eef")
    if data.ndim != 2 or data.shape[1] < 6:
        raise ValueError(f"observations/xarm_eef_pose 期望 (N,>=6)，实际 {data.shape}")
    if timestamps.ndim != 1 or timestamps.shape[0] != data.shape[0]:
        raise ValueError(f"xarm_eef 时间戳长度不一致: {data.shape[0]} vs {timestamps.shape}")
    return TimestampedStream("observations/xarm_eef_pose", data[:, :6], timestamps)


def _load_joint_stream(src_file: h5py.File) -> TimestampedStream:
    data = _read_dataset(src_file, "observations/xarm_joint_state")
    timestamps = _read_dataset(src_file, "timestamps/xarm_joint")
    if data.ndim != 2 or data.shape[1] < 7:
        raise ValueError(f"observations/xarm_joint_state 期望 (N,>=7)，实际 {data.shape}")
    if timestamps.ndim != 1 or timestamps.shape[0] != data.shape[0]:
        raise ValueError(f"xarm_joint 时间戳长度不一致: {data.shape[0]} vs {timestamps.shape}")
    return TimestampedStream("observations/xarm_joint_state", data[:, :7], timestamps)


def _resolve_vrd_dataset_key(src_file: h5py.File, requested_key: str) -> str:
    if requested_key != "auto":
        if not _dataset_exists(src_file, requested_key):
            raise KeyError(f"HDF5 缺少 VRD 数据集: {requested_key}")
        return requested_key
    if _dataset_exists(src_file, "action"):
        return "action"
    if _dataset_exists(src_file, "observations/qpos"):
        return "observations/qpos"
    raise KeyError("HDF5 缺少 VRD 数据集: action 或 observations/qpos")


def _load_vrd_stream(src_file: h5py.File, dataset_key: str) -> TimestampedStream:
    key = _resolve_vrd_dataset_key(src_file, dataset_key)
    data = _read_dataset(src_file, key)
    if data.ndim != 2 or data.shape[1] < 6:
        raise ValueError(f"{key} 期望 (N,>=6)，实际 {data.shape}")

    timestamps = None
    for ts_key in ("trajectory", "vrd", "qpos"):
        ts_path = f"timestamps/{ts_key}"
        if _dataset_exists(src_file, ts_path):
            ts = _read_dataset(src_file, ts_path)
            if ts.ndim == 1 and ts.shape[0] == data.shape[0]:
                timestamps = ts
                break
    if timestamps is None:
        raise KeyError(f"{key} 缺少匹配长度的时间戳，候选: timestamps/trajectory, timestamps/vrd, timestamps/qpos")

    return TimestampedStream(key, data[:, :6], timestamps)


def _load_gripper_stream(src_file: h5py.File) -> TimestampedStream:
    data_path = None
    for candidate in ("observations/gripper_position", "observations/gripper"):
        if _dataset_exists(src_file, candidate):
            data_path = candidate
            break
    if data_path is None:
        raise KeyError("HDF5 缺少 observations/gripper_position 或 observations/gripper")

    ts_path = None
    for candidate in ("timestamps/gripper", "timestamps/gripper_position"):
        if _dataset_exists(src_file, candidate):
            ts_path = candidate
            break
    if ts_path is None:
        raise KeyError("HDF5 缺少 timestamps/gripper 或 timestamps/gripper_position")

    data = _read_dataset(src_file, data_path)
    if data.ndim == 2 and data.shape[1] == 1:
        data = data[:, 0]
    elif data.ndim != 1:
        raise ValueError(f"{data_path} 期望 (N,) 或 (N,1)，实际 {data.shape}")

    timestamps = _read_dataset(src_file, ts_path)
    if timestamps.ndim != 1 or timestamps.shape[0] != data.shape[0]:
        raise ValueError(f"gripper 时间戳长度不一致: {data.shape[0]} vs {timestamps.shape}")
    return TimestampedStream(data_path, data.reshape(-1), timestamps)


def _apply_delta_pose(
    base_position: np.ndarray,
    base_rotation: np.ndarray,
    delta_position: np.ndarray,
    delta_rotation_rpy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    base_position = np.asarray(base_position, dtype=np.float64).copy()
    base_rotation = np.asarray(base_rotation, dtype=np.float64).copy()
    base_position += np.asarray(delta_position, dtype=np.float64)

    current_rotation = R.from_euler("xyz", base_rotation, degrees=True)
    if not np.allclose(delta_rotation_rpy, 0.0):
        delta_rotation = R.from_euler("xyz", delta_rotation_rpy, degrees=True)
        current_rotation = delta_rotation * current_rotation
    base_rotation = current_rotation.as_euler("xyz", degrees=True)
    return base_position, base_rotation


def _convert_vrd_to_xarm_targets(
    vrd_pose: np.ndarray,
    pose_mode: str,
    start_position: np.ndarray,
    start_rotation: np.ndarray,
) -> np.ndarray:
    if pose_mode not in {"absolute", "relative"}:
        raise ValueError(f"unsupported pose_mode: {pose_mode}")

    base_position = np.asarray(start_position, dtype=np.float64).copy()
    base_rotation = np.asarray(start_rotation, dtype=np.float64).copy()
    last_absolute_position = None
    last_absolute_rotation = None
    targets = np.zeros((vrd_pose.shape[0], 6), dtype=np.float64)

    for index, pose in enumerate(np.asarray(vrd_pose, dtype=np.float64)):
        if pose_mode == "absolute":
            absolute_position = np.asarray(pose[:3], dtype=np.float64)
            absolute_rotation = np.asarray(pose[3:6], dtype=np.float64)
            if last_absolute_position is None:
                last_absolute_position = absolute_position.copy()
                last_absolute_rotation = absolute_rotation.copy()
                targets[index, :3] = base_position
                targets[index, 3:] = base_rotation
                continue

            delta_position = absolute_position - last_absolute_position
            delta_rotation = np.zeros(3, dtype=np.float64)
            if not np.allclose(absolute_rotation, last_absolute_rotation):
                last_rot = R.from_euler("xyz", last_absolute_rotation, degrees=True)
                current_rot = R.from_euler("xyz", absolute_rotation, degrees=True)
                delta_rotation = (current_rot * last_rot.inv()).as_euler("xyz", degrees=True)

            last_absolute_position = absolute_position
            last_absolute_rotation = absolute_rotation
        else:
            delta_position = np.asarray(pose[:3], dtype=np.float64)
            delta_rotation = np.asarray(pose[3:6], dtype=np.float64)

        base_position, base_rotation = _apply_delta_pose(base_position, base_rotation, delta_position, delta_rotation)
        targets[index, :3] = base_position
        targets[index, 3:] = base_rotation

    return targets


def _load_vrd_base_pose(src_file: h5py.File) -> tuple[np.ndarray, np.ndarray]:
    if _dataset_exists(src_file, "observations/xarm_eef_pose"):
        eef = _read_dataset(src_file, "observations/xarm_eef_pose")
        if eef.ndim == 2 and eef.shape[0] > 0 and eef.shape[1] >= 6:
            return eef[0, :3].astype(np.float64), eef[0, 3:6].astype(np.float64)
    return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)


def _pose_mm_deg_to_eef_m_rad(pose_data: np.ndarray) -> np.ndarray:
    pose_data = np.asarray(pose_data, dtype=np.float64)
    if pose_data.ndim != 2 or pose_data.shape[1] < 6:
        raise ValueError(f"pose_data 期望 (N,>=6)，实际 {pose_data.shape}")
    if pose_data.shape[0] == 0:
        return np.zeros((0, 6), dtype=np.float32)

    rotations = R.from_euler("xyz", pose_data[:, 3:6], degrees=True)
    offsets = rotations.apply(XARM_UMI_EEF_OFFSET_FROM_LINK7)
    out = np.zeros((pose_data.shape[0], 6), dtype=np.float32)
    out[:, :3] = (pose_data[:, :3] / 1000.0 + offsets).astype(np.float32)
    out[:, 3:6] = np.deg2rad(pose_data[:, 3:6]).astype(np.float32)
    return out


def _gripper_raw_to_binary_action(gripper_raw: np.ndarray) -> np.ndarray:
    raw = np.asarray(gripper_raw, dtype=np.float64).reshape(-1)
    return np.where(
        raw > GRIPPER_RAW_CLOSE_THRESHOLD,
        GRIPPER_ACTION_CLOSE,
        GRIPPER_ACTION_OPEN,
    ).astype(np.float32)


def _load_realworld_env_args(task_suite: str, task_id: int, object_name: str) -> dict:
    env_args = dict(DEFAULT_ENV_ARGS)
    env_args["task_suite"] = task_suite
    env_args["task_id"] = int(task_id)
    env_args["task_name"] = f"{task_suite}_task{task_id}"
    env_args["language_instruction"] = "Pick up the target object and put it into the basket."
    env_args["object_type"] = object_name

    suite_file = REALWORLD_CONFIG_DIR / f"{task_suite}.json"
    if not suite_file.exists():
        return env_args

    suite_cfg = json.loads(suite_file.read_text(encoding="utf-8"))
    for task_cfg in suite_cfg.get("tasks", []):
        if int(task_cfg.get("task_id", -1)) == int(task_id):
            env_args["task_name"] = task_cfg.get("task_name", env_args["task_name"])
            env_args["language_instruction"] = task_cfg.get(
                "language_instruction",
                env_args["language_instruction"],
            )
            break
    return env_args


def _build_output_path(
    output_root: Path,
    task_suite: str,
    task_name: str,
    task_id: int,
    episode_folder: str,
    action_type: str,
) -> Path:
    return output_root / f"{task_suite}_task{task_id}_{task_name}_{episode_folder}_{action_type}_demo.hdf5"


def _build_actions(
    src_file: h5py.File,
    action_type: str,
    vrd_dataset_key: str,
    vrd_pose_mode: str,
    target_hz: float,
) -> tuple[np.ndarray, dict[str, object]]:
    action_type = "vr" if action_type == "vrd" else action_type

    if action_type == "eef":
        stream = _load_eef_stream(src_file)
        source_data = stream.data
    elif action_type == "joint":
        stream = _load_joint_stream(src_file)
        source_data = stream.data
    elif action_type == "vr":
        stream = _load_vrd_stream(src_file, vrd_dataset_key)
        start_position, start_rotation = _load_vrd_base_pose(src_file)
        source_data = _convert_vrd_to_xarm_targets(
            stream.data,
            pose_mode=vrd_pose_mode,
            start_position=start_position,
            start_rotation=start_rotation,
        )
    else:
        raise ValueError(f"不支持 action_type: {action_type}")

    master_ts, master_name = _load_master_timestamps(src_file, stream.timestamps, target_hz)
    aligned_source = _align_by_timestamps(source_data, stream.timestamps, master_ts)

    gripper_stream = _load_gripper_stream(src_file)
    aligned_gripper_raw = _align_by_timestamps(gripper_stream.data, gripper_stream.timestamps, master_ts)
    gripper_action = _gripper_raw_to_binary_action(aligned_gripper_raw)

    if action_type in {"eef", "vr"}:
        arm_action = _pose_mm_deg_to_eef_m_rad(aligned_source)
        actions = np.zeros((arm_action.shape[0], 7), dtype=np.float32)
        actions[:, :6] = arm_action
        actions[:, 6] = gripper_action
    else:
        actions = np.zeros((aligned_source.shape[0], 8), dtype=np.float32)
        actions[:, :7] = np.deg2rad(aligned_source[:, :7]).astype(np.float32)
        actions[:, 7] = gripper_action

    metadata = {
        "source_name": stream.name,
        "source_samples": int(stream.data.shape[0]),
        "master_name": master_name,
        "master_samples": int(master_ts.shape[0]),
        "gripper_source_name": gripper_stream.name,
        "gripper_samples": int(gripper_stream.data.shape[0]),
        "closed_count": int(np.sum(gripper_action < 0.0)),
        "open_count": int(np.sum(gripper_action >= 0.0)),
    }
    return actions, metadata


def convert_one(
    task_name: str,
    task_id: int,
    input_hdf5: Path,
    action_type: str,
    vrd_dataset_key: str,
    vrd_pose_mode: str,
    target_hz: float,
    task_suite: str,
    output_root: Path,
    overwrite: bool,
) -> Path:
    input_hdf5 = _ensure_exists(input_hdf5)
    output_root = output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    normalized_action_type = "vr" if action_type == "vrd" else action_type
    episode_folder = input_hdf5.parent.name
    output_hdf5 = _build_output_path(output_root, task_suite, task_name, task_id, episode_folder, normalized_action_type)

    if output_hdf5.exists() and not overwrite:
        raise FileExistsError(f"输出文件已存在: {output_hdf5}，请加 --overwrite")

    env_args = _load_realworld_env_args(task_suite, task_id, task_name)

    print(f"\n处理 {task_name} / {episode_folder}:")
    print(f"  输入: {input_hdf5}")
    print(f"  输出: {output_hdf5}")
    print(f"  action_type: {normalized_action_type}")

    with h5py.File(input_hdf5, "r") as src_file, h5py.File(output_hdf5, "w") as dst_file:
        actions, metadata = _build_actions(
            src_file=src_file,
            action_type=normalized_action_type,
            vrd_dataset_key=vrd_dataset_key,
            vrd_pose_mode=vrd_pose_mode,
            target_hz=target_hz,
        )
        expected_dim = 8 if normalized_action_type == "joint" else 7
        if actions.ndim != 2 or actions.shape[1] != expected_dim:
            raise ValueError(f"输出 actions 必须是 (T,{expected_dim})，实际 {actions.shape}")

        data_group = dst_file.create_group("data")
        demo_group = data_group.create_group("demo_0")
        actions_dataset = demo_group.create_dataset("actions", data=actions.astype(np.float32))
        actions_dataset.attrs["action_type"] = normalized_action_type
        actions_dataset.attrs["source_hdf5"] = str(input_hdf5)
        actions_dataset.attrs["target_hz"] = float(target_hz)
        for key, value in metadata.items():
            actions_dataset.attrs[key] = value
        data_group.attrs["env_args"] = json.dumps(env_args, ensure_ascii=False)

    print(f"  actions: {actions.shape}, dtype={actions.dtype}")
    print(
        "  gripper: "
        f"closed={metadata['closed_count']} open={metadata['open_count']} "
        f"(raw > {GRIPPER_RAW_CLOSE_THRESHOLD:g} -> close)"
    )
    if normalized_action_type == "joint":
        print("  注意: joint 模式输出 [joint1..joint7(rad), gripper]，共 8 维。")
    return output_hdf5


def main() -> None:
    args = parse_args()

    dataset_root = args.dataset_root.expanduser().resolve()
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"输入目录不存在或不是目录: {dataset_root}")
    if not np.isfinite(args.target_hz) or args.target_hz <= 0:
        raise ValueError("target_hz 必须为有限正数")

    # 收集需要转换的任务及其 episode 列表
    task_keys = [args.task] if args.task else list(TASK_EPISODE_DIRS.keys())
    episodes: list[tuple[str, int, Path]] = []  # (task_name, task_id, input_hdf5)
    for task_name in task_keys:
        task_id, glob_patterns = TASK_EPISODE_DIRS[task_name]
        found: list[Path] = []
        for pattern in glob_patterns:
            found.extend(dataset_root.glob(pattern))
        found = sorted(set(found))
        if not found:
            raise FileNotFoundError(f"未找到 {task_name} 的 episode: {dataset_root}, patterns: {glob_patterns}")
        for ep in found:
            episodes.append((task_name, task_id, ep))

    print(f"共发现 {len(episodes)} 个 episode，任务: {task_keys}")
    print(f"输出目录: {args.output_root.expanduser().resolve()}")

    # Check every source before creating or overwriting any output.
    for _, _, input_hdf5 in episodes:
        try:
            _preflight(input_hdf5, args.action_type, args.vrd_dataset_key)
        except Exception as exc:
            raise ValueError(f"输入预检失败 {input_hdf5}: {exc}") from exc

    outputs = []
    errors = []
    for task_name, task_id, input_hdf5 in episodes:
        try:
            out = convert_one(
                task_name=task_name,
                task_id=task_id,
                input_hdf5=input_hdf5,
                action_type=args.action_type,
                vrd_dataset_key=args.vrd_dataset_key,
                vrd_pose_mode=args.vrd_pose_mode,
                target_hz=args.target_hz,
                task_suite=args.task_suite,
                output_root=args.output_root,
                overwrite=args.overwrite,
            )
            outputs.append(out)
        except Exception as exc:  # noqa: BLE001
            print(f"  [错误] {input_hdf5}: {exc}")
            errors.append((input_hdf5, exc))

    print(f"\n转换完成: 成功 {len(outputs)} / 共 {len(episodes)} 个")
    for path in outputs:
        print(f"  {path}")
    if errors:
        print(f"\n失败 {len(errors)} 个:")
        for ep, exc in errors:
            print(f"  {ep}: {exc}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
