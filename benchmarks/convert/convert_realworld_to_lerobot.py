#!/usr/bin/env python3
"""
将真实世界采集数据转换为 LeRobot/tabero 格式。

VR/UMI 输入为六维轨迹(mm + XYZ Euler deg)。--action-type umi 处理当前
TCP 局部位姿：相对录制首帧求变化量，旋转到机械臂基坐标，再合成 SDK
位姿；默认首帧起点为截图中的 [235.9, -7.8, 161.2, 45, -89.2, 134]。
原有 vr 分支保持世界/基坐标增量逻辑，默认读取机械臂首帧。
--vr-start-pose 可显式覆盖对应的 SDK 起点；--normalize-units 应用
与 eef 模式相同的 Tabero EEF remap；--gripper-range 可覆盖夹爪标定。
--episode-cut-manifest 可指定逐集尾部裁剪，JSON 的 records 每项包含
source_hdf5 和 source_camera_review_frame（第三视角末保留帧，从0计数）。
各路输入先按该帧时间截尾，再以 --fps 对齐；原始文件不改写。
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation as R

# Ensure project root is in sys.path so `import benchmarks.*` works when running as a script.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from benchmarks.convert.lerobot_v21 import write_episode, write_metadata
from benchmarks.common.tabero_eef_pose import (
    TABERO_EEF_OFFSET_BODY_M,
    continuous_rotvec_sequence,
)
from benchmarks.common.tactile_force_filter import (
    PICK_AND_PLACE_FORCE_FILTER_CONFIG,
    filter_force_sequence,
)
from benchmarks.common.tactile_image_layout import (
    DEFAULT_TACTILE_IMAGE_LAYOUT,
    TACTILE_IMAGE_LAYOUT_CURRENT_LR,
    canonical_tactile_image_layout,
)

XARM_UMI_EEF_OFFSET_FROM_LINK7 = TABERO_EEF_OFFSET_BODY_M.copy()
TARGET_IMAGE_SIZE = (224, 224)
FORCE_HISTORY_LEN = 8
MARKER_HISTORY_LEN = 8
LEGACY_MARKER_GRID_HW = (26, 14)
TARGET_MARKER_GRID_HW = (20, 11)
TARGET_MARKERS_PER_SENSOR = 20 * 11
_PICK_AND_PLACE_RAW_ROOT = _PROJECT_ROOT / "benchmarks" / "datasets" / "realworld" / "pick_and_place"
DATASET_ROOTS = tuple(
    _PICK_AND_PLACE_RAW_ROOT / task_dir
    for task_dir in ("taskmilkf", "taskmilkg", "taskcolof", "taskcolog", "taskcookief", "taskcookieg")
)
OUTPUT_ROOT = _PROJECT_ROOT / "benchmarks" / "datasets" / "lerobot"
FILTERED_FORCE_PLOT_ROOT = _PROJECT_ROOT / "benchmarks" / "datasets" / "realworld" / "convert_raw_force_plot"
TASK_NAME = "realworld_pick_and_place"
FPS = 5
THIRD_CAMERA_TARGET_HZ = 5.0
ACTION_TYPE = "eef"
VRD_POSE_MODE = "absolute"
# UMI：录制首帧对应的 SDK 位姿，xyz 毫米、XYZ Euler 度。
UMI_START_POSE = (235.9, -7.8, 161.2, 45.0, -89.2, 134.0)
GRIPPER_RAW_OPEN = 0.0
GRIPPER_RAW_CLOSE = 2.95
TASK_DESCRIPTION_BY_DIR_PREFIX: tuple[tuple[str, str], ...] = (
    ("task_blackboard", "Erase the writing on the whiteboard."),
    ("task_fan", "Turn the knob to turn on the fan."),
    ("task_post", "Swipe the card through the card reader."),
    ("taskmilkf", "Firmly pick up the Vitasoy and put it into the basket."),
    ("taskmilkg", "Gently pick up the Vitasoy and put it into the basket."),
    ("taskcolof", "Firmly pick up the Coca-Cola and put it into the basket."),
    ("taskcolog", "Gently pick up the Coca-Cola and put it into the basket."),
    ("taskcookief", "Firmly pick up the cookie and put it into the basket."),
    ("taskcookieg", "Gently pick up the cookie and put it into the basket."),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="将固定真实世界数据集转换为 LeRobot / tabero 兼容格式。")
    parser.add_argument(
        "--dataset-roots",
        type=Path,
        nargs="+",
        default=list(DATASET_ROOTS),
        help="输入数据集根目录，可传多个；每个目录下应包含 task* 子目录",
    )
    parser.add_argument(
        "--task-name",
        type=str,
        default=TASK_NAME,
        help="输出的 LeRobot 子目录名",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=OUTPUT_ROOT,
        help="LeRobot 输出根目录；最终目录为 <output-root>/<task-name>",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=FPS,
        help=f"输出采样频率，同时控制固定主时间轴与 LeRobot 元数据（默认: {FPS} Hz）",
    )
    parser.add_argument("--overwrite", action="store_true", help="若输出目录已存在则覆盖")
    parser.add_argument(
        "--episode-cut-manifest",
        type=Path,
        default=None,
        help=(
            "逐集裁尾JSON：records包含source_hdf5与source_camera_review_frame"
            "（第三视角末保留帧，0起算）；必须覆盖本次全部episode，省略则不裁尾"
        ),
    )
    parser.add_argument(
        "--action-type",
        type=str,
        choices=["eef", "joint", "vr", "umi"],
        default=ACTION_TYPE,
        help="Action数据类型：eef(机械臂反馈) | joint(关节) | vr(原有世界/基坐标增量) | umi(当前TCP局部位姿)",
    )
    parser.add_argument(
        "--vr-start-pose",
        type=float,
        nargs=6,
        metavar=("X", "Y", "Z", "ROLL", "PITCH", "YAW"),
        help=(
            "vr/umi 可选：录制首帧对应的机械臂SDK位姿，xyz毫米、XYZ欧拉角度；"
            f"vr 默认读取文件内机械臂首帧，umi 默认 {UMI_START_POSE}"
        ),
    )
    parser.add_argument(
        "--gripper-range",
        type=float,
        nargs=2,
        metavar=("OPEN", "CLOSE"),
        help=f"标准化时使用的夹爪原始张开/闭合标定，分别映射到1/0；默认 {GRIPPER_RAW_OPEN}, {GRIPPER_RAW_CLOSE}",
    )
    parser.add_argument(
        "--task-description",
        type=str,
        default=None,
        help="为本次所有输入指定统一任务描述；省略时沿用目录名前缀映射",
    )
    parser.add_argument(
        "--normalize-units",
        action="store_true",
        help=(
            "启用单位标准化：EEF/VR/UMI做mm→m、Euler degree→连续axis-angle rad转换并加"
            "link7→EEF offset；Joint做deg→rad；Gripper映射到[0,1]"
        ),
    )
    parser.add_argument(
        "--tactile-image-layout",
        type=canonical_tactile_image_layout,
        default=DEFAULT_TACTILE_IMAGE_LAYOUT,
        help=(
            "触觉图像布局：mosaic_4x4 为左右各8帧历史拼成 4×4 宫格；"
            "current_lr 仅当前帧左右并排（输出 224×224）。"
            "history/current 是这两项的旧写法。"
        ),
    )
    parser.add_argument(
        "--disable-force-filter",
        action="store_true",
        help="关闭默认启用的触觉力尖峰过滤，直接使用按时间排序后的原始力",
    )
    parser.add_argument(
        "--exclude-task-dirs",
        nargs="+",
        default=None,
        metavar="TASK_DIR",
        help="按精确目录名排除已发现的 task 子目录；未知名称会报错",
    )
    parser.add_argument(
        "--save-force-plots",
        action="store_true",
        help="为每个 episode 保存约60Hz力图；过滤开启时对比raw/filtered，关闭时只画raw",
    )
    parser.add_argument(
        "--force-plot-dir",
        type=Path,
        default=None,
        help=(
            "力图输出目录；指定后自动开启绘图。"
            "未指定时默认为 benchmarks/datasets/realworld/convert_raw_force_plot/<task-name>"
        ),
    )
    return parser.parse_args()


def _ensure_exists(path: Path) -> Path:
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"文件不存在: {path}")
    return path


def _task_description_for_dir(task_dir_name: str) -> str:
    for prefix, description in TASK_DESCRIPTION_BY_DIR_PREFIX:
        if task_dir_name.startswith(prefix):
            return description
    known = ", ".join(p for p, _ in TASK_DESCRIPTION_BY_DIR_PREFIX)
    raise ValueError(f"无法为子目录 {task_dir_name!r} 推断任务描述；已知前缀: {known}")


def _collect_task_dirs_from_roots(dataset_roots: list[Path]) -> list[Path]:
    task_dirs: list[Path] = []
    seen_names: set[str] = set()
    for dataset_root in dataset_roots:
        dataset_root = _ensure_exists(dataset_root)
        for p in sorted(dataset_root.iterdir()):
            if not p.is_dir() or not p.name.startswith("task"):
                continue
            if not _iter_episode_files(p):
                continue
            if p.name in seen_names:
                raise ValueError(f"重复的 task 子目录名 {p.name!r}（来自 {dataset_root}）")
            seen_names.add(p.name)
            task_dirs.append(p)
    return task_dirs


def _filter_excluded_task_dirs(task_dirs: list[Path], excluded_names: set[str]) -> list[Path]:
    discovered_names = {path.name for path in task_dirs}
    unknown_names = excluded_names - discovered_names
    if unknown_names:
        unknown = ", ".join(sorted(unknown_names))
        raise ValueError(f"要排除的 task 子目录未找到: {unknown}")
    return [path for path in task_dirs if path.name not in excluded_names]


def _iter_episode_files(task_dir: Path) -> list[Path]:
    return sorted([p for p in task_dir.iterdir() if p.is_file() and re.match(r"episode_\d+\.hdf5$", p.name)])


def _load_episode_cut_frames(
    manifest_path: Path | None,
    episode_paths: list[Path],
) -> dict[Path, int]:
    """Validate complete source-file coverage before creating/overwriting output."""
    if manifest_path is None:
        return {}
    manifest_path = manifest_path.expanduser().resolve()
    payload = json.loads(manifest_path.read_text())
    if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
        raise ValueError("裁剪清单必须包含 records 数组")
    cuts: dict[Path, int] = {}
    for record in payload["records"]:
        if not isinstance(record, dict) or not isinstance(record.get("source_hdf5"), str):
            raise ValueError("每个裁剪记录必须包含 source_hdf5 路径")
        source = Path(record["source_hdf5"]).expanduser()
        if not source.is_absolute():
            source = manifest_path.parent / source
        source = source.resolve()
        frame = record.get("source_camera_review_frame")
        if isinstance(frame, bool) or not isinstance(frame, int) or frame < 0:
            raise ValueError(f"{source}: source_camera_review_frame 必须为非负整数")
        if source in cuts:
            raise ValueError(f"裁剪清单有重复源文件: {source}")
        cuts[source] = frame
    expected = {p.resolve() for p in episode_paths}
    if set(cuts) != expected:
        missing = sorted(str(p) for p in expected - set(cuts))
        extra = sorted(str(p) for p in set(cuts) - expected)
        raise ValueError(f"裁剪清单与本次episode不一致: missing={missing}, extra={extra}")
    for source, frame in cuts.items():
        with h5py.File(source, "r") as src:
            timestamps = _load_image_timestamps(src, "third_camera")
        if frame >= len(timestamps):
            raise ValueError(f"{source}: 裁剪帧 {frame} 超出第三视角帧数 {len(timestamps)}")
        if not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) < 0):
            raise ValueError(f"{source}: 第三视角时间戳必须有限且单调")
    return cuts


def _source_indices_before_end(
    timestamps: np.ndarray,
    end_timestamp: float | None,
    name: str,
) -> np.ndarray:
    """Keep each source stream's own sample indices up to the inclusive cutoff."""
    ts = np.asarray(timestamps, dtype=np.float64)
    if end_timestamp is None:
        return np.arange(len(ts), dtype=np.int64)
    indices = np.flatnonzero(ts <= end_timestamp)
    if indices.size == 0:
        raise ValueError(f"{name}: 裁剪时间之前没有有效样本")
    return indices


def _clip_stream_before_end(
    values: np.ndarray,
    timestamps: np.ndarray,
    end_timestamp: float | None,
    name: str,
) -> tuple[np.ndarray, np.ndarray]:
    if end_timestamp is None:
        return values, timestamps
    if len(values) != len(timestamps):
        raise ValueError(f"{name}: 数值与时间戳长度不匹配")
    indices = _source_indices_before_end(timestamps, end_timestamp, name)
    return values[indices], timestamps[indices]


def _compute_nearest_indices(source_timestamps: np.ndarray, target_timestamps: np.ndarray) -> np.ndarray:
    source_timestamps = np.asarray(source_timestamps, dtype=np.float64)
    target_timestamps = np.asarray(target_timestamps, dtype=np.float64)
    if source_timestamps.ndim != 1 or target_timestamps.ndim != 1:
        raise ValueError("source_timestamps 和 target_timestamps 必须都是一维数组")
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


def _compute_latest_not_newer_indices(
    source_timestamps: np.ndarray,
    target_timestamps: np.ndarray,
) -> np.ndarray:
    """Select the latest source sample at or before every target timestamp."""

    source_timestamps = np.asarray(source_timestamps, dtype=np.float64)
    target_timestamps = np.asarray(target_timestamps, dtype=np.float64)
    if source_timestamps.ndim != 1 or target_timestamps.ndim != 1:
        raise ValueError("source_timestamps and target_timestamps must be one-dimensional")
    if source_timestamps.size == 0:
        raise ValueError("source_timestamps is empty")
    if target_timestamps.size == 0:
        return np.zeros((0,), dtype=np.int64)

    sort_idx = np.argsort(source_timestamps, kind="stable")
    sorted_ts = source_timestamps[sort_idx]
    selected_sorted = np.searchsorted(sorted_ts, target_timestamps, side="right") - 1
    if np.any(selected_sorted < 0):
        raise ValueError("target timestamp is earlier than the first source sample")
    return sort_idx[selected_sorted]


def _trim_master_for_tactile_start(
    master_ts: np.ndarray,
    third_idx: np.ndarray,
    left_force_ts: np.ndarray,
    right_force_ts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Drop startup master frames that precede either tactile-force stream."""

    master = np.asarray(master_ts, dtype=np.float64)
    indices = np.asarray(third_idx, dtype=np.int64)
    left_ts = np.asarray(left_force_ts, dtype=np.float64)
    right_ts = np.asarray(right_force_ts, dtype=np.float64)
    if master.ndim != 1 or indices.ndim != 1 or master.shape[0] != indices.shape[0]:
        raise ValueError("master_ts and third_idx must be aligned one-dimensional arrays")
    if left_ts.size == 0 or right_ts.size == 0:
        raise ValueError("left/right tactile-force timestamps must not be empty")
    first_complete_ts = max(float(np.min(left_ts)), float(np.min(right_ts)))
    keep = master >= first_complete_ts
    if not np.any(keep):
        raise ValueError("no master timestamp has both left and right tactile-force history")
    return master[keep], indices[keep]


def _align_by_timestamps(source_data: np.ndarray, source_ts: np.ndarray, target_ts: np.ndarray) -> np.ndarray:
    source_data = np.asarray(source_data)
    source_ts = np.asarray(source_ts, dtype=np.float64)
    target_ts = np.asarray(target_ts, dtype=np.float64)
    if source_data.shape[0] != source_ts.shape[0]:
        raise ValueError(f"source_data 与 source_ts 长度不一致: {source_data.shape[0]} vs {source_ts.shape[0]}")
    idx = _compute_nearest_indices(source_ts, target_ts)
    return source_data[idx]


def _filter_tactile_wrench_stream(
    source_force6: np.ndarray,
    source_ts: np.ndarray,
    filter_enabled: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray] | None]:
    """Sort one raw wrench stream and optionally run the causal filter once."""

    force = np.asarray(source_force6, dtype=np.float32)
    timestamps = np.asarray(source_ts, dtype=np.float64)
    if force.ndim != 2 or force.shape[1] != 6:
        raise ValueError(f"source_force6 must have shape (T,6), got {force.shape}")
    if timestamps.ndim != 1 or timestamps.shape[0] != force.shape[0]:
        raise ValueError("source force and timestamp lengths do not match")
    order = np.argsort(timestamps, kind="stable")
    sorted_ts = timestamps[order]
    sorted_force = force[order]
    if not filter_enabled:
        return sorted_ts, sorted_force, sorted_force.copy(), None
    filtered, stats = filter_force_sequence(sorted_force, PICK_AND_PLACE_FORCE_FILTER_CONFIG)
    return sorted_ts, sorted_force, filtered, stats


def _save_raw_filtered_force_plot(
    *,
    left_timestamps: np.ndarray,
    left_raw_force6: np.ndarray,
    left_filtered_force6: np.ndarray,
    right_timestamps: np.ndarray,
    right_raw_force6: np.ndarray,
    right_filtered_force6: np.ndarray,
    save_path: Path,
    title: str,
    filter_enabled: bool = True,
) -> None:
    """Save a 2x3 XYZ force plot using each sensor's own clock."""

    streams = (
        ("Left", left_timestamps, left_raw_force6, left_filtered_force6, "#E69F00", "#0072B2"),
        ("Right", right_timestamps, right_raw_force6, right_filtered_force6, "#CC79A7", "#009E73"),
    )
    prepared: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, str, str]] = []
    for side, timestamps, raw_force6, filtered_force6, raw_color, filtered_color in streams:
        ts = np.asarray(timestamps, dtype=np.float64)
        raw = np.asarray(raw_force6, dtype=np.float32)
        filtered = np.asarray(filtered_force6, dtype=np.float32)
        if raw.ndim != 2 or raw.shape[1] != 6:
            raise ValueError(f"{side} raw force must have shape (T,6), got {raw.shape}")
        if filtered.shape != raw.shape:
            raise ValueError(f"{side} filtered force shape {filtered.shape} does not match raw {raw.shape}")
        if ts.ndim != 1 or ts.shape[0] != raw.shape[0] or ts.size == 0:
            raise ValueError(f"{side} force timestamps do not match force rows")
        prepared.append((side, ts - ts[0], raw, filtered, raw_color, filtered_color))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), sharex="row")
    try:
        axis_names = ("Fx", "Fy", "Fz")
        for row, (side, elapsed, raw, filtered, raw_color, filtered_color) in enumerate(prepared):
            for axis, axis_name in enumerate(axis_names):
                ax = axes[row, axis]
                raw_label = "Raw" if filter_enabled else "Raw (filter disabled)"
                ax.plot(
                    elapsed,
                    raw[:, axis],
                    linestyle="solid",
                    color=raw_color,
                    linewidth=1.3,
                    label=raw_label,
                )
                if filter_enabled:
                    ax.plot(
                        elapsed,
                        filtered[:, axis],
                        linestyle="solid",
                        color=filtered_color,
                        linewidth=1.8,
                        label="Filtered",
                    )
                ax.set_title(f"{side} {axis_name}")
                ax.set_xlabel("Elapsed time (s)")
                ax.set_ylabel("Force (N)")
                ax.grid(alpha=0.25)
                ax.legend(loc="best")
        plot_title = title if filter_enabled else f"{title} (force filter disabled)"
        fig.suptitle(plot_title)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
        fig.savefig(save_path, dpi=150)
    finally:
        plt.close(fig)


def _load_image_timestamps(src_file: h5py.File, camera_name: str) -> np.ndarray:
    if "timestamps" not in src_file or "images" not in src_file["timestamps"]:
        raise KeyError("HDF5 缺少 timestamps/images 组")
    if camera_name not in src_file["timestamps"]["images"]:
        raise KeyError(f"HDF5 缺少 timestamps/images/{camera_name}")
    ts = np.asarray(src_file["timestamps"]["images"][camera_name][()], dtype=np.float64)
    if ts.ndim != 1 or ts.size == 0:
        raise ValueError(f"{camera_name} 时间戳非法，shape={ts.shape}")
    return ts


def _fixed_target_timestamps_by_hz(source_ts: np.ndarray, target_hz: float) -> np.ndarray:
    """按源时间戳范围生成固定频率时间轴：t0, t0 + 1/target_hz, ..convert.。"""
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


def _third_camera_indices_for_target_timestamps(third_ts: np.ndarray, target_ts: np.ndarray) -> np.ndarray:
    """将固定主时钟对齐到 third_camera 最近邻帧索引。"""
    ts = np.asarray(third_ts, dtype=np.float64).reshape(-1)
    if ts.size == 0:
        raise ValueError("third_camera 时间戳为空")
    return _compute_nearest_indices(ts, target_ts)


def _apply_delta_pose(
    base_position: np.ndarray,
    base_rotation: np.ndarray,
    delta_position: np.ndarray,
    delta_rotation_rpy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """应用增量姿态（相对增量 → 绝对位姿）。"""
    base_position = np.asarray(base_position, dtype=np.float64).copy()
    base_rotation = np.asarray(base_rotation, dtype=np.float64).copy()
    base_position += np.asarray(delta_position, dtype=np.float64)

    current_rotation = R.from_euler("xyz", base_rotation, degrees=True)
    if not np.allclose(delta_rotation_rpy, 0.0):
        delta_rotation = R.from_euler("xyz", delta_rotation_rpy, degrees=True)
        current_rotation = delta_rotation * current_rotation
    base_rotation = current_rotation.as_euler("xyz", degrees=True)
    return base_position, base_rotation


def _convert_vrd_to_eef_targets(
    vrd_pose: np.ndarray,
    pose_mode: str,
    start_position: np.ndarray,
    start_rotation: np.ndarray,
) -> np.ndarray:
    """
    将VRD数据（teleop/action或observations/qpos）转换为xArm EEF目标位姿。

    参数：
    - vrd_pose: (N, >=6) 形状的VRD数据
    - pose_mode: "absolute" 或 "relative"，指定VRD数据的含义
    - start_position: 初始位置 (3,)
    - start_rotation: 初始姿态欧拉角(xyz, 度) (3,)

    返回：
    - targets: (N, 6) 形状的xArm EEF目标数据
    """
    if pose_mode not in {"absolute", "relative"}:
        raise ValueError(f"unsupported pose mode: {pose_mode}")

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
        else:  # relative
            delta_position = np.asarray(pose[:3], dtype=np.float64)
            delta_rotation = np.asarray(pose[3:6], dtype=np.float64)

        base_position, base_rotation = _apply_delta_pose(base_position, base_rotation, delta_position, delta_rotation)
        targets[index, :3] = base_position
        targets[index, 3:] = base_rotation

    return targets.astype(np.float64)


def _convert_tcp_vr_to_eef_targets(
    vrd_pose: np.ndarray,
    start_position: np.ndarray,
    start_rotation: np.ndarray,
) -> np.ndarray:
    """当前 TCP 位姿：S_i = S_start @ inv(U_first) @ U_i，单位 mm/deg。

    输入是相对发布参考系的位姿，录制首帧不一定为零。先用完整的首帧
    位姿消除参考偏移，再映射到指定 SDK 起点；不逐帧累加相对起点位姿。
    必须先处理原始完整序列，再对齐到输出主时间轴。
    """
    poses = np.asarray(vrd_pose, dtype=np.float64)
    if poses.ndim != 2 or poses.shape[1] < 6:
        raise ValueError(f"TCP VR 位姿期望 (N, >=6)，实际 {poses.shape}")
    if not np.all(np.isfinite(poses[:, :6])):
        raise ValueError("TCP VR 位姿包含非有限数值")
    position = _require_finite_vector(start_position, 3, "VR SDK 起始位置")
    rotation = _require_finite_vector(start_rotation, 3, "VR SDK 起始朝向")
    targets = np.empty((len(poses), 6), dtype=np.float64)
    if len(poses) == 0:
        return targets

    input_rotations = R.from_euler("xyz", poses[:, 3:6], degrees=True)
    start_rot = R.from_euler("xyz", rotation, degrees=True)
    input_to_base = start_rot * input_rotations[0].inv()
    targets[:, :3] = position + input_to_base.apply(poses[:, :3] - poses[0, :3])
    targets[:, 3:6] = (input_to_base * input_rotations).as_euler("xyz", degrees=True)
    targets[0, :3] = position
    targets[0, 3:6] = rotation
    return targets


def _require_finite_vector(values: np.ndarray | None, size: int, name: str) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float64)
    if vector.shape != (size,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} 必须提供 {size} 个有限数值")
    return vector


def _validate_gripper_range(values: np.ndarray | None) -> np.ndarray:
    endpoints = _require_finite_vector(values, 2, "--gripper-range OPEN CLOSE")
    if abs(endpoints[1] - endpoints[0]) < 1e-8:
        raise ValueError("--gripper-range 的 OPEN 和 CLOSE 必须不同")
    return endpoints


def _validate_conversion_options(
    action_type: str,
    vr_start_pose: np.ndarray | None,
    gripper_range: np.ndarray | None,
) -> None:
    if vr_start_pose is not None:
        if action_type not in {"vr", "umi"}:
            raise ValueError("--vr-start-pose 仅用于 --action-type vr 或 umi")
        _require_finite_vector(vr_start_pose, 6, "--vr-start-pose")
    if gripper_range is not None:
        _validate_gripper_range(gripper_range)


def _load_master_timestamps(
    src_file: h5py.File,
    target_hz: float = THIRD_CAMERA_TARGET_HZ,
) -> tuple[np.ndarray, np.ndarray]:
    third_ts = _load_image_timestamps(src_file, "third_camera")
    master_ts = _fixed_target_timestamps_by_hz(third_ts, target_hz)
    third_idx = _third_camera_indices_for_target_timestamps(third_ts, master_ts)
    return master_ts, third_idx


def _map_gripper_open_close_to_unit(
    gripper_raw: np.ndarray,
    open_value: float,
    close_value: float,
) -> np.ndarray:
    """把 gripper_position 映射到 [0, 1]：0=闭合，1=张开。"""
    g = np.asarray(gripper_raw, dtype=np.float32).reshape(-1)
    if g.size == 0:
        return g
    denom = float(close_value - open_value)
    if abs(denom) < 1e-8:
        return np.zeros_like(g, dtype=np.float32)
    mapped = (float(close_value) - g) / denom
    return np.clip(mapped, 0.0, 1.0).astype(np.float32)


def _state_action_dims(action_type: str) -> tuple[int, int]:
    """Return (state_dim, action_dim) where action_dim includes the appended 6D force."""
    if action_type == "joint":
        return 8, 14
    if action_type in {"eef", "vr", "umi"}:
        return 7, 13
    raise ValueError(f"不支持的 action_type: {action_type}")


def _convert_pose_to_eef_absolute(pose_data: np.ndarray) -> np.ndarray:
    """
    输入已是绝对 link 位姿 (mm + deg)，逐帧做：
    - 位置 mm→m，并按当前姿态旋转后加 EEF offset
    - XYZ Euler degree→连续 axis-angle rad
    - 首帧使用跨 episode 固定参考，后续帧选择距离上一帧最近的等价分支
    不做 INITIAL_BASE_POSE 积分或帧间 delta 累加。
    """
    pose_data = np.asarray(pose_data, dtype=np.float64)
    if pose_data.ndim != 2 or pose_data.shape[1] != 6:
        raise ValueError(f"pose_data 期望 (N,6)，实际 {pose_data.shape}")
    if pose_data.shape[0] == 0:
        return np.zeros((0, 6), dtype=np.float32)

    rotations = R.from_euler("xyz", pose_data[:, 3:6], degrees=True)
    absolute_pose = np.zeros((pose_data.shape[0], 6), dtype=np.float32)
    absolute_pose[:, :3] = (pose_data[:, :3] / 1000.0 + rotations.apply(XARM_UMI_EEF_OFFSET_FROM_LINK7)).astype(
        np.float32
    )
    absolute_pose[:, 3:] = continuous_rotvec_sequence(
        rotations,
        warning_context="raw EEF episode",
    ).astype(np.float32)
    return absolute_pose


def _load_xarm_eef_pose6_and_timestamps(src_file: h5py.File) -> tuple[np.ndarray, np.ndarray]:
    obs = src_file.get("observations")
    if obs is None or "xarm_eef_pose" not in obs:
        raise KeyError("HDF5 缺少 observations/xarm_eef_pose")
    eef = np.asarray(obs["xarm_eef_pose"][()], dtype=np.float64)
    if eef.ndim != 2 or eef.shape[1] < 6:
        raise ValueError(f"xarm_eef_pose 期望 (N,>=6)，实际 {eef.shape}")
    eef6 = eef[:, :6]
    if "timestamps" not in src_file or "xarm_eef" not in src_file["timestamps"]:
        raise KeyError("HDF5 缺少 timestamps/xarm_eef")
    ts = np.asarray(src_file["timestamps"]["xarm_eef"][()], dtype=np.float64)
    if ts.ndim != 1 or ts.shape[0] != eef6.shape[0]:
        raise ValueError(f"xarm_eef_pose 与 xarm_eef 时间戳长度不一致: {eef6.shape[0]} vs {ts.shape[0]}")
    return eef6, ts


def _load_gripper_and_timestamps(src_file: h5py.File) -> tuple[np.ndarray, np.ndarray]:
    obs = src_file.get("observations")
    if obs is None:
        raise KeyError("HDF5 缺少 observations 组")

    gripper = None
    for key in ("gripper_position", "gripper"):
        if key in obs:
            gripper = np.asarray(obs[key][()], dtype=np.float64)
            break
    if gripper is None:
        raise KeyError("observations 下未找到 gripper_position 或 gripper")
    if gripper.ndim == 2 and gripper.shape[1] == 1:
        gripper = gripper[:, 0]
    elif gripper.ndim != 1:
        raise ValueError(f"gripper 数据必须为 (N,) 或 (N,1)，实际 {gripper.shape}")

    ts_group = src_file.get("timestamps")
    if ts_group is None:
        raise KeyError("HDF5 缺少 timestamps 组")
    if "gripper" in ts_group:
        gripper_ts = np.asarray(ts_group["gripper"][()], dtype=np.float64)
    elif "gripper_position" in ts_group:
        gripper_ts = np.asarray(ts_group["gripper_position"][()], dtype=np.float64)
    else:
        raise KeyError("timestamps 下未找到 gripper 或 gripper_position")
    if gripper_ts.ndim != 1 or gripper_ts.shape[0] != gripper.shape[0]:
        raise ValueError(f"gripper 与其时间戳长度不一致: {gripper.shape[0]} vs {gripper_ts.shape}")
    return gripper, gripper_ts


def _load_xarm_joint_state_and_timestamps(src_file: h5py.File) -> tuple[np.ndarray, np.ndarray]:
    """加载 xarm_joint_state（7维关节角，单位：度）。"""
    obs = src_file.get("observations")
    if obs is None or "xarm_joint_state" not in obs:
        raise KeyError("HDF5 缺少 observations/xarm_joint_state")
    joint = np.asarray(obs["xarm_joint_state"][()], dtype=np.float64)
    if joint.ndim != 2 or joint.shape[1] < 7:
        raise ValueError(f"xarm_joint_state 期望 (N,>=7)，实际 {joint.shape}")
    joint7 = joint[:, :7]
    if "timestamps" not in src_file or "xarm_joint" not in src_file["timestamps"]:
        raise KeyError("HDF5 缺少 timestamps/xarm_joint")
    ts = np.asarray(src_file["timestamps"]["xarm_joint"][()], dtype=np.float64)
    if ts.ndim != 1 or ts.shape[0] != joint7.shape[0]:
        raise ValueError(f"xarm_joint_state 与时间戳长度不一致: {joint7.shape[0]} vs {ts.shape[0]}")
    return joint7, ts


def _load_vrd_data_and_timestamps(src_file: h5py.File) -> tuple[np.ndarray, np.ndarray]:
    """加载VRD数据（action或observations/qpos，6维或更高）。"""
    # 优先加载 action，再加载 observations/qpos
    vrd_data = None
    vrd_path = None

    if "action" in src_file:
        vrd_data = np.asarray(src_file["action"][()], dtype=np.float64)
        vrd_path = "action"

    obs = src_file.get("observations")
    if vrd_data is None and obs is not None and "qpos" in obs:
        vrd_data = np.asarray(obs["qpos"][()], dtype=np.float64)
        vrd_path = "observations/qpos"

    if vrd_data is None:
        raise KeyError("HDF5 缺少 action 或 observations/qpos")

    if vrd_data.ndim != 2 or vrd_data.shape[1] < 6:
        raise ValueError(f"{vrd_path} 期望 (N,>=6)，实际 {vrd_data.shape}")

    # 查找对应的时间戳
    ts_group = src_file.get("timestamps")
    if ts_group is None:
        raise KeyError("HDF5 缺少 timestamps 组")

    ts = None
    for ts_key in ("trajectory", "vrd", "qpos"):
        if ts_key in ts_group:
            ts = np.asarray(ts_group[ts_key][()], dtype=np.float64)
            break

    if ts is None:
        raise KeyError(f"缺少 {vrd_path} 对应的时间戳（期望 trajectory/vrd/qpos）")

    if ts.ndim != 1 or ts.shape[0] != vrd_data.shape[0]:
        raise ValueError(f"{vrd_path} 与时间戳长度不一致: {vrd_data.shape[0]} vs {ts.shape[0]}")

    return vrd_data[:, :6], ts


def _process_arm_action_data(
    src_file: h5py.File,
    action_type: str,
    action_data: np.ndarray,
    normalize_units: bool,
    vrd_start_index: int = 0,
    vr_start_pose: np.ndarray | None = None,
) -> np.ndarray:
    """
    处理不同类型的action数据，只生成机械臂部分。

    参数：
    - action_type: "eef", "joint", "vr", 或 "umi" (TCP)
    - action_data: 原始action数据
    - normalize_units: 是否标准化单位（mm→m, deg→rad等）
    - vrd_start_index: 仅原有 vr 分支用于选择文件内机械臂起点的索引
    - vr_start_pose: 可选SDK起点；vr 默认文件首帧，umi 默认截图起点

    输出：
    - eef/vr/umi: (N, 6)
    - joint:  (N, 7)
    """
    action_data = np.asarray(action_data, dtype=np.float64)

    if action_type == "eef":
        # EEF mode: 第一个6维为EEF位姿
        if action_data.shape[1] < 6:
            raise ValueError(f"EEF action 期望至少6维，实际 {action_data.shape[1]}")

        eef_data = action_data[:, :6]
        if normalize_units:
            eef_data = _convert_pose_to_eef_absolute(eef_data)
        else:
            eef_data = eef_data.astype(np.float32)

        return eef_data.astype(np.float32)

    elif action_type == "joint":
        # Joint mode: 7维关节角
        if action_data.shape[1] < 7:
            raise ValueError(f"Joint action 期望至少7维，实际 {action_data.shape[1]}")

        joint_data = action_data[:, :7]
        if normalize_units:
            # deg → rad
            return np.deg2rad(joint_data).astype(np.float32)
        return joint_data.astype(np.float32)

    elif action_type in {"vr", "umi"}:
        # 两种输入的参考系不同，分别重建 SDK 位姿后复用 EEF remap。
        vrd_data = action_data[:, :6]

        # 当前 TCP 默认使用截图起点；旧 VR 仍读取各段的机器人反馈。
        if vr_start_pose is not None:
            start_pose = _require_finite_vector(vr_start_pose, 6, "--vr-start-pose")
        elif action_type == "umi":
            start_pose = np.asarray(UMI_START_POSE, dtype=np.float64)
        else:
            try:
                eef_data, _ = _load_xarm_eef_pose6_and_timestamps(src_file)
            except KeyError as exc:
                raise ValueError("VR数据缺少机械臂起始位姿，请指定 --vr-start-pose") from exc
            if len(eef_data) == 0:
                raise ValueError("VR数据的机械臂位姿为空，请指定 --vr-start-pose")
            if len(eef_data) > vrd_start_index:
                start_pose = eef_data[vrd_start_index]
            else:
                start_pose = eef_data[0]

        # VRD转换后仍是 xArm 控制单位：mm + deg。
        if action_type == "umi":
            eef_targets = _convert_tcp_vr_to_eef_targets(
                vrd_data,
                start_position=start_pose[:3],
                start_rotation=start_pose[3:6],
            )
        else:
            eef_targets = _convert_vrd_to_eef_targets(
                vrd_data,
                VRD_POSE_MODE,
                start_position=start_pose[:3],
                start_rotation=start_pose[3:6],
            )

        if normalize_units:
            # 转成训练用单位：m + rad，并加 link7->EEF offset。
            eef_targets = _convert_pose_to_eef_absolute(eef_targets)
        else:
            eef_targets = eef_targets.astype(np.float32)

        return eef_targets[:, :6].astype(np.float32)

    else:
        raise ValueError(f"不支持的 action_type: {action_type}")


def _combine_arm_and_gripper(
    arm_data: np.ndarray,
    gripper_raw: np.ndarray,
    action_type: str,
    normalize_units: bool,
    gripper_range: np.ndarray | None = None,
) -> np.ndarray:
    """
    拼接机械臂数据和已对齐到同一 master clock 的 gripper。

    输出：
    - eef/vr/umi: (N, 7) = [eef6, gripper]
    - joint:  (N, 8) = [joint7, gripper]
    """
    arm_data = np.asarray(arm_data, dtype=np.float32)
    gripper_raw = np.asarray(gripper_raw, dtype=np.float64).reshape(-1)
    N = arm_data.shape[0]
    if N != gripper_raw.shape[0]:
        raise ValueError(f"arm 与 gripper 对齐后长度不一致: {N} vs {gripper_raw.shape[0]}")

    state_dim, _ = _state_action_dims(action_type)
    expected_arm_dim = state_dim - 1
    if arm_data.ndim != 2 or arm_data.shape[1] != expected_arm_dim:
        raise ValueError(f"{action_type} arm 数据期望 (N,{expected_arm_dim})，实际 {arm_data.shape}")

    action_out = np.zeros((N, state_dim), dtype=np.float32)
    action_out[:, :expected_arm_dim] = arm_data

    # 处理 gripper（EEF/VR 为第7维；joint 为第8维，避免覆盖 joint7）
    gripper_col = state_dim - 1
    if normalize_units:
        # 映射gripper到[0, 1]
        open_value, close_value = (
            _validate_gripper_range(gripper_range)
            if gripper_range is not None
            else (GRIPPER_RAW_OPEN, GRIPPER_RAW_CLOSE)
        )
        gripper_norm = _map_gripper_open_close_to_unit(
            gripper_raw,
            open_value=open_value,
            close_value=close_value,
        )
        action_out[:, gripper_col] = gripper_norm
    else:
        action_out[:, gripper_col] = gripper_raw.astype(np.float32)

    return action_out


def _load_hdf5_tactile_wrench_pair(src_file: h5py.File) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    obs = src_file["observations"]
    if "tactile_force_left" not in obs or "tactile_force_right" not in obs:
        raise KeyError("HDF5 缺少 observations/tactile_force_left 或 tactile_force_right")
    lf = np.asarray(obs["tactile_force_left"][()], dtype=np.float64)
    rf = np.asarray(obs["tactile_force_right"][()], dtype=np.float64)
    ts_g = src_file["timestamps"]
    lts = np.asarray(ts_g["tactile_force_left"][()], dtype=np.float64)
    rts = np.asarray(ts_g["tactile_force_right"][()], dtype=np.float64)
    if lts.ndim != 1 or lts.shape[0] != lf.shape[0]:
        raise ValueError(f"tactile_force_left 与时间戳长度不一致: {lf.shape[0]} vs {lts.shape[0]}")
    if rts.ndim != 1 or rts.shape[0] != rf.shape[0]:
        raise ValueError(f"tactile_force_right 与时间戳长度不一致: {rf.shape[0]} vs {rts.shape[0]}")
    return lf, lts, rf, rts


def _load_hdf5_tactile_marker_pair(src_file: h5py.File) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    obs = src_file["observations"]
    if "tactile_marker_left" not in obs or "tactile_marker_right" not in obs:
        raise KeyError("HDF5 缺少 observations/tactile_marker_left 或 tactile_marker_right")
    lm = np.asarray(obs["tactile_marker_left"][()], dtype=np.float32)
    rm = np.asarray(obs["tactile_marker_right"][()], dtype=np.float32)
    ts_g = src_file["timestamps"]
    lts = np.asarray(ts_g["tactile_marker_left"][()], dtype=np.float64)
    rts = np.asarray(ts_g["tactile_marker_right"][()], dtype=np.float64)
    if lts.ndim != 1 or lts.shape[0] != lm.shape[0]:
        raise ValueError(f"tactile_marker_left 与时间戳长度不一致: {lm.shape[0]} vs {lts.shape[0]}")
    if rts.ndim != 1 or rts.shape[0] != rm.shape[0]:
        raise ValueError(f"tactile_marker_right 与时间戳长度不一致: {rm.shape[0]} vs {rts.shape[0]}")
    return lm, lts, rm, rts


def _load_tactile_image_timestamps(src_file: h5py.File) -> tuple[np.ndarray, np.ndarray]:
    ts_g = src_file["timestamps"]
    if "tactile_images" not in ts_g:
        raise KeyError("HDF5 缺少 timestamps/tactile_images")
    img_ts = ts_g["tactile_images"]
    if "left" not in img_ts or "right" not in img_ts:
        raise KeyError("HDF5 缺少 timestamps/tactile_images/left 或 right")
    lts = np.asarray(img_ts["left"][()], dtype=np.float64)
    rts = np.asarray(img_ts["right"][()], dtype=np.float64)
    if lts.ndim != 1 or rts.ndim != 1:
        raise ValueError("tactile_images 时间戳必须为一维")
    return lts, rts


def _read_video_frames_rgb(video_path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, TARGET_IMAGE_SIZE, interpolation=cv2.INTER_AREA)
            frames.append(rgb)
    finally:
        cap.release()
    if not frames:
        raise RuntimeError(f"视频为空: {video_path}")
    return frames


def _crop_frames_and_timestamps_to_min(
    frames: list[np.ndarray],
    timestamps: np.ndarray,
    stream_name: str,
) -> tuple[list[np.ndarray], np.ndarray]:
    timestamps = np.asarray(timestamps, dtype=np.float64)
    if timestamps.ndim != 1:
        raise ValueError(f"{stream_name} timestamps 必须是一维数组，实际 {timestamps.shape}")
    if len(frames) == 0 or timestamps.size == 0:
        raise ValueError(f"{stream_name} 视频或时间戳为空")
    if len(frames) != timestamps.shape[0]:
        min_len = min(len(frames), int(timestamps.shape[0]))
        print(f"[警告] {stream_name} 帧数与时间戳不一致: {len(frames)} vs {timestamps.shape[0]}，截断为 {min_len}")
        frames = frames[:min_len]
        timestamps = timestamps[:min_len]
    return frames, timestamps


def build_tactile_mosaic_4x4(
    left_frames: list[np.ndarray],
    right_frames: list[np.ndarray],
    history_len: int,
) -> np.ndarray:
    T = min(len(left_frames), len(right_frames))
    if T == 0:
        return np.zeros((0, TARGET_IMAGE_SIZE[0], TARGET_IMAGE_SIZE[1], 3), dtype=np.uint8)

    H_out, W_out = TARGET_IMAGE_SIZE
    cell_h, cell_w = H_out // 4, W_out // 4
    mosaic_images = np.zeros((T, H_out, W_out, 3), dtype=np.uint8)

    for t in range(T):
        canvas = np.zeros((H_out, W_out, 3), dtype=np.uint8)
        indices = [max(0, t - (history_len - 1 - k)) for k in range(history_len)]

        for k, idx in enumerate(indices):
            r = k // 2
            c = k % 2
            y0, y1 = r * cell_h, (r + 1) * cell_h
            x0, x1 = c * cell_w, (c + 1) * cell_w
            img = cv2.resize(left_frames[idx], (cell_w, cell_h), interpolation=cv2.INTER_AREA)
            canvas[y0:y1, x0:x1] = img

        for k, idx in enumerate(indices):
            r = k // 2
            c = k % 2
            y0, y1 = r * cell_h, (r + 1) * cell_h
            x0, x1 = (c + 2) * cell_w, (c + 3) * cell_w
            img = cv2.resize(right_frames[idx], (cell_w, cell_h), interpolation=cv2.INTER_AREA)
            canvas[y0:y1, x0:x1] = img

        mosaic_images[t] = canvas

    return mosaic_images


def build_tactile_mosaic_current(
    left_frames: list[np.ndarray],
    right_frames: list[np.ndarray],
) -> np.ndarray:
    """Pack only the aligned current left/right frames into two columns."""
    num_frames = min(len(left_frames), len(right_frames))
    height, width = TARGET_IMAGE_SIZE
    split = width // 2
    mosaics = np.zeros((num_frames, height, width, 3), dtype=np.uint8)
    for t in range(num_frames):
        mosaics[t, :, :split] = cv2.resize(left_frames[t], (split, height), interpolation=cv2.INTER_AREA)
        mosaics[t, :, split:] = cv2.resize(right_frames[t], (width - split, height), interpolation=cv2.INTER_AREA)
    return mosaics


def build_sliding_window_with_pad(values: np.ndarray, window: int) -> np.ndarray:
    T = values.shape[0]
    out = np.zeros((T, window) + values.shape[1:], dtype=values.dtype)
    for t in range(T):
        for k in range(window):
            src_t = t - (window - 1 - k)
            if src_t < 0:
                src_t = 0
            out[t, k] = values[src_t]
    return out


def _marker_to_M2(marker: np.ndarray) -> np.ndarray:
    if marker.ndim == 4:
        T, h, w, d = marker.shape
        if d != 2:
            raise ValueError(f"marker 最后一维应为2，实际 {d}")
        return marker.reshape(T, h * w, 2)
    if marker.ndim == 3:
        _, _, d = marker.shape
        if d != 2:
            raise ValueError(f"marker 最后一维应为2，实际 {d}")
        return marker
    if marker.ndim == 2:
        T, n = marker.shape
        if n % 2 != 0:
            raise ValueError(f"扁平 marker 维度必须为偶数，实际 {n}")
        return marker.reshape(T, n // 2, 2)
    raise ValueError(f"不支持的 marker 形状: {marker.shape}")


def _resize_marker_grid(marker: np.ndarray) -> np.ndarray:
    """Resize legacy marker grids to the policy-facing 20x11 contract in memory."""

    values = np.asarray(marker, dtype=np.float32)
    if values.ndim != 4 or values.shape[-1] != 2:
        raise ValueError(f"marker grid expected (T,H,W,2), got {values.shape}")
    if values.shape[1:3] == TARGET_MARKER_GRID_HW:
        return values
    if values.shape[1:3] != LEGACY_MARKER_GRID_HW:
        raise ValueError(f"unsupported marker grid {values.shape[1:3]}")
    return np.stack(
        [
            cv2.resize(
                frame,
                (TARGET_MARKER_GRID_HW[1], TARGET_MARKER_GRID_HW[0]),
                interpolation=cv2.INTER_LINEAR,
            )
            for frame in values
        ],
        axis=0,
    ).astype(np.float32)


def _build_tactile_marker_history(
    left_marker: np.ndarray,
    right_marker: np.ndarray,
) -> np.ndarray:
    left_m2 = _marker_to_M2(_resize_marker_grid(left_marker))
    right_m2 = _marker_to_M2(_resize_marker_grid(right_marker))
    if left_m2.shape[0] != right_m2.shape[0]:
        raise ValueError(f"左右 marker 帧数不一致: {left_m2.shape[0]} vs {right_m2.shape[0]}")
    if left_m2.shape[0] == 0:
        return np.zeros(
            (0, 1 + MARKER_HISTORY_LEN, 2 * TARGET_MARKERS_PER_SENSOR, 2),
            dtype=np.float32,
        )
    if left_m2.shape[1] != right_m2.shape[1]:
        raise ValueError(f"左右 marker 数量不一致: {left_m2.shape[1]} vs {right_m2.shape[1]}")
    if left_m2.shape[1] != TARGET_MARKERS_PER_SENSOR:
        raise ValueError(f"marker 数量应为 {TARGET_MARKERS_PER_SENSOR}，实际 {left_m2.shape[1]}")

    init_concat = np.concatenate([left_m2[0], right_m2[0]], axis=0)
    curr_concat = np.concatenate([left_m2, right_m2], axis=1)
    curr_hist = build_sliding_window_with_pad(curr_concat, MARKER_HISTORY_LEN)
    marker_motion = np.zeros(
        (
            curr_concat.shape[0],
            1 + MARKER_HISTORY_LEN,
            2 * TARGET_MARKERS_PER_SENSOR,
            2,
        ),
        dtype=np.float32,
    )
    marker_motion[:, 0] = init_concat[None]
    marker_motion[:, 1:] = curr_hist
    return marker_motion


def _build_episode_aligned_sequences(
    task_dir: Path,
    episode_path: Path,
    action_type: str = "eef",
    normalize_units: bool = False,
    force_plot_path: Path | None = None,
    force_filter_enabled: bool = True,
    tactile_image_layout: str = DEFAULT_TACTILE_IMAGE_LAYOUT,
    fps: int = FPS,
    vr_start_pose: np.ndarray | None = None,
    gripper_range: np.ndarray | None = None,
    last_third_camera_frame: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray | list[np.ndarray]]]:
    episode_stem = episode_path.stem
    with h5py.File(episode_path, "r") as src:
        third_ts = _load_image_timestamps(src, "third_camera")
        end_timestamp = None
        if last_third_camera_frame is None:
            master_ts, third_idx = _load_master_timestamps(src, target_hz=float(fps))
        else:
            if (
                isinstance(last_third_camera_frame, bool)
                or not isinstance(last_third_camera_frame, (int, np.integer))
                or not 0 <= last_third_camera_frame < len(third_ts)
            ):
                raise ValueError(f"{episode_path}: 第三视角裁剪帧无效: {last_third_camera_frame}")
            end_timestamp = float(third_ts[last_third_camera_frame])
            retained_third_ts = third_ts[: last_third_camera_frame + 1]
            master_ts = _fixed_target_timestamps_by_hz(retained_third_ts, float(fps))
            third_idx = _third_camera_indices_for_target_timestamps(retained_third_ts, master_ts)
            print(
                f"[裁剪] {task_dir.name}/{episode_stem}: 第三视角保留 "
                f"{last_third_camera_frame + 1}/{len(third_ts)} 帧，"
                f"截止 {end_timestamp - third_ts[0]:.6f}s；各路按相同时间截尾"
            )

        # 加载指定类型的action数据
        if action_type == "eef":
            action_data, action_ts = _load_xarm_eef_pose6_and_timestamps(src)
        elif action_type == "joint":
            action_data, action_ts = _load_xarm_joint_state_and_timestamps(src)
        elif action_type in {"vr", "umi"}:
            action_data, action_ts = _load_vrd_data_and_timestamps(src)
        else:
            raise ValueError(f"不支持的action_type: {action_type}")
        action_data, action_ts = _clip_stream_before_end(action_data, action_ts, end_timestamp, "arm_pose")

        wrist_ts = _load_image_timestamps(src, "wrist_camera")
        lf, lft, rf, rft = _load_hdf5_tactile_wrench_pair(src)
        lm, lmt, rm, rmt = _load_hdf5_tactile_marker_pair(src)
        left_img_ts, right_img_ts = _load_tactile_image_timestamps(src)
        lf, lft = _clip_stream_before_end(lf, lft, end_timestamp, "left_force")
        rf, rft = _clip_stream_before_end(rf, rft, end_timestamp, "right_force")
        lm, lmt = _clip_stream_before_end(lm, lmt, end_timestamp, "left_marker")
        rm, rmt = _clip_stream_before_end(rm, rmt, end_timestamp, "right_marker")
        master_ts, third_idx = _trim_master_for_tactile_start(master_ts, third_idx, lft, rft)

        if action_type in {"vr", "umi"}:
            # 先转换原始全量轨迹并连续化旋转，再对齐到指定 fps。
            # 保留原始首帧作为差分参考，不能先抽帧再计算变化量。
            arm_data = _process_arm_action_data(
                src,
                action_type,
                action_data,
                normalize_units,
                vrd_start_index=0,
                vr_start_pose=vr_start_pose,
            )
            aligned_arm_data = _align_by_timestamps(arm_data, action_ts, master_ts)
        else:
            # EEF/joint 是逐帧绝对量，先按时间对齐再做单位转换即可。
            aligned_action_data = _align_by_timestamps(action_data, action_ts, master_ts)
            aligned_arm_data = _process_arm_action_data(
                src,
                action_type,
                aligned_action_data,
                normalize_units,
                vrd_start_index=0,
            )

        gripper_raw, gripper_ts = _load_gripper_and_timestamps(src)
        gripper_raw, gripper_ts = _clip_stream_before_end(gripper_raw, gripper_ts, end_timestamp, "gripper")
        aligned_gripper = _align_by_timestamps(gripper_raw, gripper_ts, master_ts)
        aligned_state_action = _combine_arm_and_gripper(
            aligned_arm_data,
            aligned_gripper,
            action_type,
            normalize_units,
            gripper_range=gripper_range,
        )

    third_video_path = _ensure_exists(task_dir / f"{episode_stem}_third_camera.mp4")
    wrist_video_path = _ensure_exists(task_dir / f"{episode_stem}_wrist_camera.mp4")
    third_frames_all = _read_video_frames_rgb(third_video_path)
    wrist_frames_all = _read_video_frames_rgb(wrist_video_path)
    if len(third_frames_all) != int(third_ts.shape[0]):
        raise ValueError(
            f"{episode_stem} third_camera 帧数与时间戳不一致: {len(third_frames_all)} vs {third_ts.shape[0]}"
        )
    if len(wrist_frames_all) != int(wrist_ts.shape[0]):
        raise ValueError(
            f"{episode_stem} wrist_camera 帧数与时间戳不一致: {len(wrist_frames_all)} vs {wrist_ts.shape[0]}"
        )
    third_frames = [third_frames_all[i] for i in third_idx]
    wrist_source_idx = _source_indices_before_end(wrist_ts, end_timestamp, "wrist_camera")
    wrist_idx = wrist_source_idx[_compute_nearest_indices(wrist_ts[wrist_source_idx], master_ts)]
    wrist_frames = [wrist_frames_all[i] for i in wrist_idx]

    left_sorted_ts, left_raw_force, left_selected_force, left_force_filter_stats = _filter_tactile_wrench_stream(
        lf, lft, filter_enabled=force_filter_enabled
    )
    right_sorted_ts, right_raw_force, right_selected_force, right_force_filter_stats = _filter_tactile_wrench_stream(
        rf, rft, filter_enabled=force_filter_enabled
    )
    left_aligned_idx = _compute_latest_not_newer_indices(left_sorted_ts, master_ts)
    right_aligned_idx = _compute_latest_not_newer_indices(right_sorted_ts, master_ts)
    aligned_lw = left_selected_force[left_aligned_idx]
    aligned_rw = right_selected_force[right_aligned_idx]
    aligned_force_6 = np.concatenate([aligned_lw[:, :3], aligned_rw[:, :3]], axis=1)
    if force_filter_enabled:
        assert left_force_filter_stats is not None and right_force_filter_stats is not None
        print(
            f"[force-filter] {episode_stem}: "
            f"left={{held:{left_force_filter_stats['held_samples'].tolist()}, "
            f"spike:{left_force_filter_stats['transient_spikes'].tolist()}, "
            f"invalid:{left_force_filter_stats['invalid_samples'].tolist()}, "
            f"step:{left_force_filter_stats['confirmed_plateaus'].tolist()}}}; "
            f"right={{held:{right_force_filter_stats['held_samples'].tolist()}, "
            f"spike:{right_force_filter_stats['transient_spikes'].tolist()}, "
            f"invalid:{right_force_filter_stats['invalid_samples'].tolist()}, "
            f"step:{right_force_filter_stats['confirmed_plateaus'].tolist()}}}"
        )
    else:
        print(f"[force-filter] {episode_stem}: disabled; using raw force")
    if force_plot_path is not None:
        _save_raw_filtered_force_plot(
            left_timestamps=left_sorted_ts,
            left_raw_force6=left_raw_force,
            left_filtered_force6=left_selected_force,
            right_timestamps=right_sorted_ts,
            right_raw_force6=right_raw_force,
            right_filtered_force6=right_selected_force,
            save_path=force_plot_path,
            title=f"{task_dir.parent.name}/{task_dir.name}/{episode_stem}",
            filter_enabled=force_filter_enabled,
        )
        print(f"[force-plot] {force_plot_path}")

    aligned_lm = _align_by_timestamps(lm, lmt, master_ts).astype(np.float32)
    aligned_rm = _align_by_timestamps(rm, rmt, master_ts).astype(np.float32)
    aligned_marker_motion = _build_tactile_marker_history(aligned_lm, aligned_rm)

    left_tactile_path = _ensure_exists(task_dir / f"{episode_stem}_tactile_left_rectify.mp4")
    right_tactile_path = _ensure_exists(task_dir / f"{episode_stem}_tactile_right_rectify.mp4")
    left_tactile_all = _read_video_frames_rgb(left_tactile_path)
    right_tactile_all = _read_video_frames_rgb(right_tactile_path)
    left_tactile_all, l_ts = _crop_frames_and_timestamps_to_min(left_tactile_all, left_img_ts, "left_tactile")
    right_tactile_all, r_ts = _crop_frames_and_timestamps_to_min(right_tactile_all, right_img_ts, "right_tactile")
    # 左右原始帧数无需相同：各自按自己的时间戳对齐第三视角主时间轴。
    # 先跨路裁成相同帧数会丢掉较快一路的有效尾帧，并引入额外重复。
    left_source_idx = _source_indices_before_end(l_ts, end_timestamp, "left_tactile")
    right_source_idx = _source_indices_before_end(r_ts, end_timestamp, "right_tactile")
    tactile_idx_l = left_source_idx[_compute_nearest_indices(l_ts[left_source_idx], master_ts)]
    tactile_idx_r = right_source_idx[_compute_nearest_indices(r_ts[right_source_idx], master_ts)]
    left_tactile = [left_tactile_all[i] for i in tactile_idx_l]
    right_tactile = [right_tactile_all[i] for i in tactile_idx_r]
    if tactile_image_layout == TACTILE_IMAGE_LAYOUT_CURRENT_LR:
        tactile_mosaic = build_tactile_mosaic_current(left_tactile, right_tactile)
    else:
        tactile_mosaic = build_tactile_mosaic_4x4(left_tactile, right_tactile, history_len=FORCE_HISTORY_LEN)

    tactile_force_hist = build_sliding_window_with_pad(aligned_force_6.astype(np.float32), FORCE_HISTORY_LEN)

    states = aligned_state_action.copy()
    actions = np.concatenate([states, aligned_force_6.astype(np.float32)], axis=1).astype(np.float32)
    frame_data = {
        "image": third_frames,
        "wrist_image": wrist_frames,
        "tactile_image": tactile_mosaic,
        "tactile_gripper_force": tactile_force_hist,
        "tactile_marker_motion": aligned_marker_motion,
    }

    if states.shape[0] > 1:
        actions[:-1] = actions[1:]

    return actions, states, frame_data


def _resolve_task_texts_and_indices(
    task_dirs: list[Path],
    task_description: str | None = None,
) -> tuple[list[str], dict[Path, int]]:
    if task_description is not None:
        task_description = task_description.strip()
        if not task_description:
            raise ValueError("--task-description 不能为空")
        return [task_description], {task_dir: 0 for task_dir in task_dirs}
    descriptions = [_task_description_for_dir(task_dir.name) for task_dir in task_dirs]
    task_texts = list(dict.fromkeys(descriptions))
    task_index_by_dir = {task_dir: task_texts.index(_task_description_for_dir(task_dir.name)) for task_dir in task_dirs}
    return task_texts, task_index_by_dir


def _convert_task_group_to_lerobot(
    task_name: str,
    task_dirs: list[Path],
    overwrite: bool,
    action_type: str = "eef",
    normalize_units: bool = False,
    output_root: Path = OUTPUT_ROOT,
    force_plot_dir: Path | None = None,
    force_filter_enabled: bool = True,
    tactile_image_layout: str = DEFAULT_TACTILE_IMAGE_LAYOUT,
    fps: int = FPS,
    vr_start_pose: np.ndarray | None = None,
    gripper_range: np.ndarray | None = None,
    task_description: str | None = None,
    episode_cut_manifest: Path | None = None,
) -> None:
    task_texts, task_index_by_dir = _resolve_task_texts_and_indices(task_dirs, task_description)
    episodes_by_dir = {task_dir: _iter_episode_files(task_dir) for task_dir in task_dirs}
    total_episodes = sum(len(v) for v in episodes_by_dir.values())
    if total_episodes == 0:
        joined = ", ".join(p.name for p in task_dirs)
        print(f"[跳过] {task_name}: {joined} 中都没有 episode_*.hdf5")
        return

    cut_frames = _load_episode_cut_frames(
        episode_cut_manifest, [ep for episodes in episodes_by_dir.values() for ep in episodes]
    )
    out_dir = output_root / task_name
    output_root.mkdir(parents=True, exist_ok=True)
    if out_dir.exists():
        if overwrite:
            shutil.rmtree(out_dir)
        else:
            raise FileExistsError(f"输出目录已存在，请加 --overwrite: {out_dir}")

    state_dim, action_dim = _state_action_dims(action_type)
    out_dir.mkdir()

    # 打印配置信息
    print(f"[配置] Action类型: {action_type}")
    print(f"[配置] 输出频率: {fps} Hz")
    if cut_frames:
        print(f"[配置] 按逐集清单裁尾: {episode_cut_manifest}（{len(cut_frames)} 集）")
    print(f"[配置] 触觉图像布局: {tactile_image_layout}")
    print(f"[配置] 触觉力尖峰过滤: {'开启' if force_filter_enabled else '关闭（使用原始力）'}")
    if normalize_units:
        print("[配置] 单位标准化已开启:")
        if action_type in ("eef", "vr", "umi"):
            print("       - EEF/VR/UMI: mm→m, Euler degree→continuous axis-angle rad, link7→EEF offset")
        if action_type == "joint":
            print("       - Joint: deg→rad")
        open_value, close_value = gripper_range if gripper_range is not None else (GRIPPER_RAW_OPEN, GRIPPER_RAW_CLOSE)
        print(f"       - Gripper: OPEN={open_value} → 1, CLOSE={close_value} → 0")
    if action_type in {"vr", "umi"}:
        if action_type == "umi":
            print("[配置] UMI坐标: TCP局部位姿，S_start @ inv(U_first) @ U_i")
        else:
            print(f"[配置] VR姿态模式: {VRD_POSE_MODE}")
        if vr_start_pose is not None:
            print(f"[配置] {action_type.upper()}录制首帧对应的SDK起点(mm/deg): {list(vr_start_pose)}")
        elif action_type == "umi":
            print(f"[配置] UMI录制首帧对应的SDK起点(mm/deg): {list(UMI_START_POSE)}（截图默认值）")
        else:
            print("[配置] VR起点: 各段文件内的机械臂首帧")

    print(f"[任务] 共 {len(task_texts)} 条语言描述:")
    for i, text in enumerate(task_texts):
        print(f"  task_index={i}: {text}")
    episode_task_indices: list[int] = []
    episode_lengths: list[int] = []
    episode_stats: list[dict[str, dict[str, np.ndarray]]] = []
    total_frames_written = 0

    for task_dir in task_dirs:
        episodes = episodes_by_dir[task_dir]
        if not episodes:
            print(f"[跳过] {task_dir.name}: 没有 episode_*.hdf5")
            continue
        episode_task_index = task_index_by_dir[task_dir]
        print(f"[分组] {task_name} <- {task_dir.name} (episodes={len(episodes)}, task_index={episode_task_index})")
        for ep in episodes:
            force_plot_path = None
            if force_plot_dir is not None:
                force_plot_path = (
                    force_plot_dir / task_dir.parent.name / task_dir.name / f"{ep.stem}_raw_vs_filtered_force.png"
                )
            actions, states, frame_data = _build_episode_aligned_sequences(
                task_dir=task_dir,
                episode_path=ep,
                action_type=action_type,
                normalize_units=normalize_units,
                force_plot_path=force_plot_path,
                force_filter_enabled=force_filter_enabled,
                tactile_image_layout=tactile_image_layout,
                fps=fps,
                vr_start_pose=vr_start_pose,
                gripper_range=gripper_range,
                last_third_camera_frame=cut_frames.get(ep.resolve()),
            )
            n = len(states)
            episode_stats.append(
                write_episode(
                    out_dir,
                    episode_index=len(episode_lengths),
                    task_index=episode_task_index,
                    global_start_index=total_frames_written,
                    fps=fps,
                    states=states,
                    actions=actions,
                    frame_data=frame_data,
                )
            )
            episode_task_indices.append(episode_task_index)
            episode_lengths.append(int(n))
            total_frames_written += int(n)
            print(f"{task_dir.name}/{ep.name}: 写入 LeRobot episode，帧数 {n}")

    write_metadata(
        out_dir,
        marker_dim_2m=2 * TARGET_MARKERS_PER_SENSOR,
        state_dim=state_dim,
        action_dim=action_dim,
        task_texts=task_texts,
        episode_task_indices=episode_task_indices,
        episode_lengths=episode_lengths,
        episode_stats=episode_stats,
        fps=fps,
    )
    print(f"[完成] {task_name}: LeRobot 输出目录 {out_dir}")
    print(f"  episodes={len(episode_lengths)}, frames={sum(episode_lengths)}")


def convert_dataset(
    task_name: str,
    overwrite: bool,
    action_type: str = "eef",
    normalize_units: bool = False,
    dataset_roots: list[Path] | tuple[Path, ...] | None = None,
    output_root: Path = OUTPUT_ROOT,
    save_force_plots: bool = False,
    force_plot_dir: Path | None = None,
    disable_force_filter: bool = False,
    exclude_task_dirs: list[str] | tuple[str, ...] | None = None,
    tactile_image_layout: str = DEFAULT_TACTILE_IMAGE_LAYOUT,
    fps: int = FPS,
    vr_start_pose: np.ndarray | None = None,
    gripper_range: np.ndarray | None = None,
    task_description: str | None = None,
    episode_cut_manifest: Path | None = None,
) -> None:
    _validate_conversion_options(action_type, vr_start_pose, gripper_range)
    if not task_name:
        raise ValueError("--task-name 不能为空")
    if fps <= 0:
        raise ValueError("fps 必须为正整数")
    tactile_image_layout = canonical_tactile_image_layout(tactile_image_layout)
    dataset_roots = list(DATASET_ROOTS) if dataset_roots is None else list(dataset_roots)
    dataset_roots = [_ensure_exists(p) for p in dataset_roots]
    output_root = output_root.expanduser().resolve()
    if save_force_plots or force_plot_dir is not None:
        if force_plot_dir is None:
            force_plot_dir = FILTERED_FORCE_PLOT_ROOT / task_name
        force_plot_dir = force_plot_dir.expanduser().resolve()
        print(f"[配置] 原始频率力图输出目录: {force_plot_dir}")
    task_dirs = _collect_task_dirs_from_roots(dataset_roots)
    if not task_dirs:
        roots = ", ".join(str(p) for p in dataset_roots)
        raise FileNotFoundError(f"在 {roots} 下未找到含 episode_*.hdf5 的 task* 子目录")
    task_dirs = _filter_excluded_task_dirs(task_dirs, set(exclude_task_dirs or ()))
    if not task_dirs:
        raise ValueError("排除后没有可转换的 task 子目录")

    src_names = ", ".join(p.name for p in task_dirs)
    print(f"\n===== 处理任务: {task_name} =====")
    print(f"来源目录: {src_names}")
    _convert_task_group_to_lerobot(
        task_name=task_name,
        task_dirs=task_dirs,
        overwrite=overwrite,
        action_type=action_type,
        normalize_units=normalize_units,
        output_root=output_root,
        force_plot_dir=force_plot_dir,
        force_filter_enabled=not disable_force_filter,
        tactile_image_layout=tactile_image_layout,
        fps=fps,
        vr_start_pose=vr_start_pose,
        gripper_range=gripper_range,
        task_description=task_description,
        episode_cut_manifest=episode_cut_manifest,
    )


def main() -> None:
    convert_dataset(**vars(parse_args()))


if __name__ == "__main__":
    main()
