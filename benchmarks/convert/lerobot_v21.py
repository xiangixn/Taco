"""Write the embedded-image LeRobot v2.1 format used by Tabero datasets.

The info/Parquet schemas follow NathanWu7/tabero. Realworld conversion and
augmentation share this writer so feature shapes and statistics stay consistent.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

CODEBASE_VERSION = "v2.1"
CHUNKS_SIZE = 1000
DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
IMAGE_KEYS = ("image", "wrist_image", "tactile_image")


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


def _sample_indices(data_len: int) -> np.ndarray:
    min_num_samples = min(100, data_len)
    num_samples = max(min_num_samples, min(int(data_len**0.75), 10_000))
    return np.round(np.linspace(0, data_len - 1, num_samples)).astype(np.int64)


def _numeric_stats(values: np.ndarray) -> dict[str, np.ndarray]:
    arr = np.asarray(values)
    if arr.ndim == 0:
        arr = arr.reshape(1, 1)
    elif arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.shape[0] == 0:
        raise ValueError("Cannot compute stats for an empty array")
    return {
        "min": np.min(arr, axis=0),
        "max": np.max(arr, axis=0),
        "mean": np.mean(arr, axis=0),
        "std": np.std(arr, axis=0),
        "count": np.array([arr.shape[0]], dtype=np.int64),
    }


def _image_stats(frames: list[np.ndarray] | np.ndarray) -> dict[str, np.ndarray]:
    if len(frames) == 0:
        raise ValueError("Cannot compute stats for an empty image sequence")
    keep_idx = _sample_indices(len(frames))
    sampled = np.stack([np.asarray(frames[int(i)], dtype=np.float32) for i in keep_idx], axis=0) / 255.0
    return {
        "min": np.min(sampled, axis=(0, 1, 2)).reshape(3, 1, 1),
        "max": np.max(sampled, axis=(0, 1, 2)).reshape(3, 1, 1),
        "mean": np.mean(sampled, axis=(0, 1, 2)).reshape(3, 1, 1),
        "std": np.std(sampled, axis=(0, 1, 2)).reshape(3, 1, 1),
        "count": np.array([len(keep_idx)], dtype=np.int64),
    }


def episode_stats(
    *,
    episode_index: int,
    global_start_index: int,
    task_index: int,
    fps: int = 5,
    images: list[np.ndarray] | np.ndarray,
    wrist_images: list[np.ndarray] | np.ndarray,
    tactile_images: list[np.ndarray] | np.ndarray,
    states: np.ndarray,
    actions: np.ndarray,
    tactile_force: np.ndarray,
    tactile_marker: np.ndarray,
) -> dict[str, dict[str, np.ndarray]]:
    n = int(states.shape[0])
    timestamps = (np.arange(n, dtype=np.float64) / float(fps)).astype(np.float32)
    frame_indices = np.arange(n, dtype=np.int64)
    episode_indices = np.full((n,), int(episode_index), dtype=np.int64)
    global_indices = np.arange(global_start_index, global_start_index + n, dtype=np.int64)
    task_indices = np.full((n,), int(task_index), dtype=np.int64)

    return {
        "image": _image_stats(images),
        "wrist_image": _image_stats(wrist_images),
        "tactile_image": _image_stats(tactile_images),
        "state": _numeric_stats(states),
        "actions": _numeric_stats(actions),
        "tactile_gripper_force": _numeric_stats(tactile_force),
        "tactile_marker_motion": _numeric_stats(tactile_marker),
        "timestamp": _numeric_stats(timestamps),
        "frame_index": _numeric_stats(frame_indices),
        "episode_index": _numeric_stats(episode_indices),
        "index": _numeric_stats(global_indices),
        "task_index": _numeric_stats(task_indices),
    }


def parquet_metadata(
    marker_dim_2m: int,
    state_dim: int,
    action_dim: int,
    force_history_len: int = 8,
    marker_history_len: int = 8,
) -> dict[bytes, bytes]:
    hf_features = {
        "image": {"_type": "Image"},
        "wrist_image": {"_type": "Image"},
        "tactile_image": {"_type": "Image"},
        "state": {"feature": {"dtype": "float32", "_type": "Value"}, "length": int(state_dim), "_type": "Sequence"},
        "actions": {"feature": {"dtype": "float32", "_type": "Value"}, "length": int(action_dim), "_type": "Sequence"},
        "tactile_gripper_force": {"shape": [int(force_history_len), 6], "dtype": "float32", "_type": "Array2D"},
        "tactile_marker_motion": {
            "shape": [1 + int(marker_history_len), int(marker_dim_2m), 2],
            "dtype": "float32",
            "_type": "Array3D",
        },
        "timestamp": {"dtype": "float32", "_type": "Value"},
        "frame_index": {"dtype": "int64", "_type": "Value"},
        "episode_index": {"dtype": "int64", "_type": "Value"},
        "index": {"dtype": "int64", "_type": "Value"},
        "task_index": {"dtype": "int64", "_type": "Value"},
    }
    payload = json.dumps({"info": {"features": hf_features}})
    return {b"huggingface": payload.encode("utf-8")}


def write_episode(
    out_dir: Path,
    *,
    episode_index: int,
    task_index: int,
    global_start_index: int,
    fps: int,
    states: np.ndarray,
    actions: np.ndarray,
    frame_data: dict[str, np.ndarray | list[np.ndarray]],
) -> dict[str, dict[str, np.ndarray]]:
    """Write one Parquet episode directly, returning its per-feature statistics."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from datasets.features.features import Array2DExtensionType, Array3DExtensionType

    n = len(states)
    force_shape = frame_data["tactile_gripper_force"].shape[1:]
    marker_shape = frame_data["tactile_marker_motion"].shape[1:]

    def numeric(values, fixed=False):
        values = np.ascontiguousarray(values, dtype=np.float32)
        column = pa.array(values.reshape(-1), type=pa.float32())
        for width in reversed(values.shape[1:]):
            if fixed:
                column = pa.FixedSizeListArray.from_arrays(column, width)
            else:
                offsets = pa.array(np.arange(0, len(column) + 1, width), type=pa.int32())
                column = pa.ListArray.from_arrays(offsets, column)
        return column

    def png(frame):
        # OpenCV's PNG encoder expects BGR; stored images decode back to RGB.
        ok, encoded = cv2.imencode(".png", np.asarray(frame)[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 3])
        if not ok:
            raise RuntimeError("Could not encode a converted RGB image")
        return encoded.tobytes()

    columns = {}
    paths = pa.array([f"frame_{i:06d}.png" for i in range(n)])
    with ThreadPoolExecutor(max_workers=4) as pool:
        for key in IMAGE_KEYS:
            encoded = list(pool.map(png, frame_data[key]))
            columns[key] = pa.StructArray.from_arrays(
                [pa.array(encoded, type=pa.binary()), paths], names=["bytes", "path"]
            )
    columns.update(
        {
            "state": numeric(states, fixed=True),
            "actions": numeric(actions, fixed=True),
            "tactile_gripper_force": pa.ExtensionArray.from_storage(
                Array2DExtensionType(force_shape, "float32"),
                numeric(frame_data["tactile_gripper_force"]),
            ),
            "tactile_marker_motion": pa.ExtensionArray.from_storage(
                Array3DExtensionType(marker_shape, "float32"),
                numeric(frame_data["tactile_marker_motion"]),
            ),
            "timestamp": pa.array((np.arange(n, dtype=np.float64) / fps).astype(np.float32)),
            "frame_index": pa.array(np.arange(n, dtype=np.int64)),
            "episode_index": pa.array(np.full(n, episode_index, dtype=np.int64)),
            "index": pa.array(np.arange(global_start_index, global_start_index + n, dtype=np.int64)),
            "task_index": pa.array(np.full(n, task_index, dtype=np.int64)),
        }
    )
    metadata = parquet_metadata(
        marker_dim_2m=marker_shape[1],
        state_dim=states.shape[1],
        action_dim=actions.shape[1],
        force_history_len=force_shape[0],
        marker_history_len=marker_shape[0] - 1,
    )
    table = pa.table(columns).replace_schema_metadata(metadata)
    destination = out_dir / DATA_PATH.format(episode_chunk=episode_index // CHUNKS_SIZE, episode_index=episode_index)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".parquet.tmp")
    pq.write_table(table, temporary, compression="snappy", use_dictionary=True)
    temporary.replace(destination)

    return episode_stats(
        episode_index=episode_index,
        task_index=task_index,
        global_start_index=global_start_index,
        fps=fps,
        images=frame_data["image"],
        wrist_images=frame_data["wrist_image"],
        tactile_images=frame_data["tactile_image"],
        states=states,
        actions=actions,
        tactile_force=frame_data["tactile_gripper_force"],
        tactile_marker=frame_data["tactile_marker_motion"],
    )


def write_metadata(
    out_dir: Path,
    *,
    marker_dim_2m: int,
    state_dim: int,
    action_dim: int,
    task_texts: list[str],
    episode_task_indices: list[int],
    episode_lengths: list[int],
    episode_stats: list[dict[str, dict[str, np.ndarray]]],
    fps: int = 5,
    force_history_len: int = 8,
    marker_history_len: int = 8,
) -> None:
    total_episodes = len(episode_lengths)
    if total_episodes == 0:
        raise ValueError("No episodes were converted")
    meta_dir = out_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    info = {
        "codebase_version": CODEBASE_VERSION,
        "robot_type": "xarm",
        "total_episodes": int(total_episodes),
        "total_frames": sum(episode_lengths),
        "total_tasks": len(task_texts),
        "total_videos": 0,
        "total_chunks": int((total_episodes + CHUNKS_SIZE - 1) // CHUNKS_SIZE),
        "chunks_size": CHUNKS_SIZE,
        "fps": int(fps),
        "splits": {"train": f"0:{int(total_episodes)}"},
        "data_path": DATA_PATH,
        "video_path": VIDEO_PATH,
        "features": {
            "image": {"dtype": "image", "shape": [224, 224, 3], "names": ["height", "width", "channel"]},
            "wrist_image": {"dtype": "image", "shape": [224, 224, 3], "names": ["height", "width", "channel"]},
            "tactile_image": {"dtype": "image", "shape": [224, 224, 3], "names": ["height", "width", "channel"]},
            "state": {"dtype": "float32", "shape": [int(state_dim)], "names": ["state"]},
            "actions": {"dtype": "float32", "shape": [int(action_dim)], "names": ["actions"]},
            "tactile_gripper_force": {
                "dtype": "float32",
                "shape": [int(force_history_len), 6],
                "names": ["tactile_gripper_force"],
            },
            "tactile_marker_motion": {
                "dtype": "float32",
                "shape": [1 + int(marker_history_len), int(marker_dim_2m), 2],
                "names": ["tactile_marker_motion"],
            },
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        },
    }
    with open(meta_dir / "info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=4)

    with open(meta_dir / "tasks.jsonl", "w", encoding="utf-8") as f:
        for i, task in enumerate(task_texts):
            f.write(json.dumps({"task_index": i, "task": task}, ensure_ascii=False) + "\n")

    with open(meta_dir / "episodes.jsonl", "w", encoding="utf-8") as f:
        for ep_idx, task_idx in enumerate(episode_task_indices):
            ep_len = int(episode_lengths[ep_idx])
            f.write(
                json.dumps(
                    {"episode_index": ep_idx, "tasks": [task_texts[task_idx]], "length": ep_len},
                    ensure_ascii=False,
                )
                + "\n"
            )

    with open(meta_dir / "episodes_stats.jsonl", "w", encoding="utf-8") as f:
        for ep_idx, stats in enumerate(episode_stats):
            row = {"episode_index": ep_idx, "stats": jsonable(stats)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
