# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Browse LeRobot episodes interactively or export a preview MP4."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

IMAGE_KEYS = ("image", "wrist_image", "tactile_image")
VALUE_KEYS = ("actions", "state")
TACTILE_KEYS = ("tactile_gripper_force", "tactile_marker_motion")


def _is_lerobot_root(path: Path) -> bool:
    meta = path / "meta"
    return (path / "data").is_dir() and (
        any((meta / "episodes").rglob("*.parquet"))
        or ((meta / "episodes.jsonl").is_file() and (meta / "info.json").is_file())
    )


def _scan_datasets(parent: Path) -> list[Path]:
    return sorted(path for path in parent.iterdir() if path.is_dir() and _is_lerobot_root(path))


@dataclass
class Episode:
    index: int
    task: str
    frames: pd.DataFrame


class LeRobotEpisodes:
    """Read episode metadata and slice either v2.1 or sharded Parquet data."""

    def __init__(self, root: Path) -> None:
        self.root = root
        meta = root / "meta"
        shards = sorted((meta / "episodes").rglob("*.parquet"))
        self.sharded = bool(shards)
        self.file_offsets: dict[tuple[int, int], int] = {}
        if self.sharded:
            episodes = pd.concat([pd.read_parquet(path) for path in shards], ignore_index=True)
            file_columns = ["data/chunk_index", "data/file_index"]
            if all(key in episodes for key in file_columns):
                self.file_offsets = episodes.groupby(file_columns)["dataset_from_index"].min().to_dict()
        else:
            episodes = pd.read_json(meta / "episodes.jsonl", lines=True)
            info = json.loads((meta / "info.json").read_text(encoding="utf-8"))
            self.data_path = info["data_path"]
            self.chunk_size = info.get("chunks_size", 1000)
        self.episodes = episodes.set_index("episode_index", verify_integrity=True).sort_index()
        self.indices = [int(index) for index in self.episodes.index]
        if not self.indices:
            raise ValueError(f"No episodes found in {root}")

    def load(self, index: int) -> Episode:
        row = self.episodes.loc[index]
        tasks = row.get("tasks")
        if isinstance(tasks, np.ndarray):
            tasks = tasks.tolist()
        task = str(tasks[0]) if isinstance(tasks, list) and tasks else ""

        if self.sharded:
            chunk = int(row.get("data/chunk_index", 0))
            file = int(row.get("data/file_index", 0))
            offset = self.file_offsets.get((chunk, file), 0)
            start = int(row["dataset_from_index"]) - offset
            end = int(row["dataset_to_index"]) - offset
            data_path = f"data/chunk-{chunk:03d}/file-{file:03d}.parquet"
        else:
            start, end = 0, int(row["length"])
            data_path = self.data_path.format(episode_chunk=index // self.chunk_size, episode_index=index)

        frames = pd.read_parquet(self.root / data_path).iloc[start:end].reset_index(drop=True)
        if frames.empty:
            raise ValueError(f"Empty episode {index} in {self.root / data_path}")
        return Episode(index, task, frames)

    def print_episodes(self) -> None:
        table = self.episodes.copy()
        if self.sharded and "length" not in table:
            table["length"] = table["dataset_to_index"] - table["dataset_from_index"]
        columns = [key for key in ("tasks", "length") if key in table]
        print(f"[viewer] {self.root}: {len(table)} episodes")
        print(table[columns].head(50).to_string())
        if len(table) > 50:
            print(f"... showing the first 50 of {len(table)} episodes")


def _image_keys(frames: pd.DataFrame, requested: list[str] | None) -> list[str]:
    if requested is not None:
        return requested
    first_frame = frames.iloc[0]
    preferred = [key for key in IMAGE_KEYS if key in frames]
    extra = [
        key
        for key, value in first_frame.items()
        if key not in IMAGE_KEYS and isinstance(value, dict) and "bytes" in value
    ]
    return preferred + extra


def _frame_images(row: pd.Series, keys: list[str]) -> list[np.ndarray]:
    images = []
    for key in keys or [""]:
        cell = row.get(key)
        payload = cell.get("bytes") if isinstance(cell, dict) else cell
        if isinstance(payload, (bytes, bytearray)) and payload:
            image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is not None:
                images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                continue
        images.append(np.zeros((224, 224, 3), dtype=np.uint8))
    return images


def _value_lines(row: pd.Series, keys: list[str] | tuple[str, ...], summarize_tactile: bool = False) -> list[str]:
    lines = []
    for key in keys:
        if key not in row:
            continue
        value = row[key]
        if not isinstance(value, np.ndarray):
            lines.append(f"{key}: {value}")
            continue
        # Pandas exposes nested numeric Parquet arrays as arrays of NumPy objects.
        while value.dtype == object and value.size and isinstance(value.flat[0], np.ndarray):
            stacked = np.stack(list(value.flat))
            value = stacked.reshape((*value.shape, *stacked.shape[1:]))
        if summarize_tactile and key in TACTILE_KEYS:
            lines.append(f"{key}: shape={value.shape} mean={value.mean():.6f}")
        else:
            flat = value.ravel()
            shown = ", ".join(f"{float(x):.3f}" for x in flat[:6])
            more = f" ... (+{flat.size - 6})" if flat.size > 6 else ""
            lines.append(f"{key}: {value.shape} [{shown}]{more}")
    return lines


class LeRobotViewerUI:
    def __init__(
        self,
        datasets: list[Path],
        fps: float,
        episode_index: int | None = None,
        image_keys: list[str] | None = None,
        value_keys: list[str] | None = None,
    ) -> None:
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button

        self.datasets = datasets
        self.requested_images = image_keys
        self.value_keys = value_keys if value_keys is not None else VALUE_KEYS + TACTILE_KEYS
        self.playing = True
        self.dataset_scroll = 0
        self.image_axes = []
        self.fig = plt.figure(figsize=(14, 7))
        self.ax_ds = self.fig.add_axes([0.02, 0.10, 0.18, 0.85])
        self.ax_ep = self.fig.add_axes([0.21, 0.10, 0.12, 0.85])
        ax_text = self.fig.add_axes([0.35, 0.10, 0.62, 0.20])
        ax_text.set_xticks([])
        ax_text.set_yticks([])
        self.text = ax_text.text(0, 1, "", va="top", family="monospace", fontsize=10)

        controls = [
            ("Play", lambda _: self._set_play(True)),
            ("Pause", lambda _: self._set_play(False)),
            ("Resume", lambda _: self._set_play(True)),
            ("Prev", lambda _: self._step(-1)),
            ("Next", lambda _: self._step(1)),
        ]
        self.buttons = []
        for i, (label, callback) in enumerate(controls):
            button = Button(self.fig.add_axes([0.35 + i * 0.11, 0.01, 0.10, 0.06]), label)
            button.on_clicked(callback)
            self.buttons.append(button)

        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.fig.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.timer = self.fig.canvas.new_timer(interval=max(1, round(1000 / fps)))
        self.timer.add_callback(self._tick)
        self._load_dataset(0, episode_index)
        self.timer.start()

    def _set_play(self, playing: bool) -> None:
        self.playing = playing
        self._render()

    def _tick(self) -> None:
        if self.playing and self.frame_index < len(self.episode.frames) - 1:
            self._step(1)

    def _step(self, step: int) -> None:
        self.frame_index = int(np.clip(self.frame_index + step, 0, len(self.episode.frames) - 1))
        self._render()

    def _load_dataset(self, index: int, episode_index: int | None = None) -> None:
        self.dataset_idx = index
        self.dataset = LeRobotEpisodes(self.datasets[index])
        selected = self.dataset.indices.index(episode_index) if episode_index is not None else 0
        self.episode_scroll = max(0, selected - 29)
        self._load_episode(selected)

    def _load_episode(self, index: int) -> None:
        self.episode_idx = index
        self.episode = self.dataset.load(self.dataset.indices[index])
        self.frame_index = 0
        self.image_keys = _image_keys(self.episode.frames, self.requested_images)
        for ax in self.image_axes:
            ax.remove()
        self.image_axes = []
        self.images = []
        width = 0.63 / max(1, len(self.image_keys))
        for i, key in enumerate(self.image_keys or ["Images"]):
            ax = self.fig.add_axes([0.35 + i * width, 0.35, width - 0.01, 0.55])
            ax.set_title(key)
            ax.set_xticks([])
            ax.set_yticks([])
            self.image_axes.append(ax)
            self.images.append(ax.imshow(np.zeros((224, 224, 3), dtype=np.uint8)))
        self._draw_lists()
        self._render()

    @staticmethod
    def _draw_list(ax, title: str, items, selected: int, offset: int, limit: int, row_height: float) -> None:
        ax.clear()
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        for j, name in enumerate(items[offset : offset + limit]):
            prefix = "▶ " if offset + j == selected else "  "
            ax.text(0, 1 - row_height * j, f"{prefix}{name}", va="top", fontsize=10, transform=ax.transAxes)

    def _draw_lists(self) -> None:
        self._draw_list(
            self.ax_ds, "Datasets", [p.name for p in self.datasets], self.dataset_idx, self.dataset_scroll, 20, 0.05
        )
        self._draw_list(self.ax_ep, "Episodes", self.dataset.indices, self.episode_idx, self.episode_scroll, 30, 0.03)
        self.fig.canvas.draw_idle()

    def _render(self) -> None:
        row = self.episode.frames.iloc[self.frame_index]
        for plot, image in zip(self.images, _frame_images(row, self.image_keys)):
            plot.set_data(image)
        lines = [
            f"dataset: {self.datasets[self.dataset_idx].name}",
            f"episode: {self.episode.index}  frame: {self.frame_index}/{len(self.episode.frames) - 1}  playing: {self.playing}",
            f"task: {self.episode.task}",
            *_value_lines(row, self.value_keys, summarize_tactile=True),
        ]
        self.text.set_text("\n".join(lines))
        self.fig.canvas.draw_idle()

    def _on_click(self, event) -> None:
        if event.inaxes not in (self.ax_ds, self.ax_ep) or event.ydata is None:
            return
        if event.inaxes is self.ax_ds:
            row = int((1 - event.ydata) / 0.05)
            index = self.dataset_scroll + row
            if 0 <= row < 20 and index < len(self.datasets):
                self._load_dataset(index)
        else:
            row = int((1 - event.ydata) / 0.03)
            index = self.episode_scroll + row
            if 0 <= row < 30 and index < len(self.dataset.indices):
                self._load_episode(index)

    def _on_scroll(self, event) -> None:
        step = -3 if event.button == "up" else 3
        if event.inaxes is self.ax_ep:
            self.episode_scroll = int(np.clip(self.episode_scroll + step, 0, max(0, len(self.dataset.indices) - 30)))
        elif event.inaxes is self.ax_ds:
            self.dataset_scroll = int(np.clip(self.dataset_scroll + step, 0, max(0, len(self.datasets) - 20)))
        self._draw_lists()


def _export_mp4(episode: Episode, output: Path, fps: float, image_keys: list[str], value_keys: list[str]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    try:
        for i in range(len(episode.frames)):
            row = episode.frames.iloc[i]
            images = _frame_images(row, image_keys)
            height = max(image.shape[0] for image in images)
            canvas = cv2.hconcat(
                [
                    image
                    if image.shape[0] == height
                    else cv2.resize(
                        image,
                        (max(1, round(image.shape[1] * height / image.shape[0])), height),
                        interpolation=cv2.INTER_AREA,
                    )
                    for image in images
                ]
            )
            lines = [
                f"episode={episode.index} frame={i}/{len(episode.frames) - 1}",
                f"task: {episode.task}",
                *_value_lines(row, value_keys),
            ]
            for j, line in enumerate(lines):
                origin = (10, 22 + 20 * j)
                cv2.putText(canvas, line[:140], origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(canvas, line[:140], origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            bgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
            if writer is None:
                h, w = bgr.shape[:2]
                frame_size = (w + w % 2, h + h % 2)
                writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, frame_size)
                if not writer.isOpened():
                    raise RuntimeError(f"Could not open MP4 for writing: {output}")
            writer.write(cv2.resize(bgr, frame_size, interpolation=cv2.INTER_AREA))
    finally:
        if writer is not None:
            writer.release()
    print(f"[viewer] saved {len(episode.frames)} frames at {fps:g} FPS to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--dataset", "--root", type=Path, help="Browse one LeRobot dataset.")
    sources.add_argument("--datasets_parent", type=Path, help="Browse datasets under this directory.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--list_episodes", action="store_true", help="List episode IDs, tasks and lengths.")
    modes.add_argument("--export_mp4", type=Path, help="Export the selected episode to this MP4 path.")
    parser.add_argument("--episode", type=int, help="Select the initial or exported episode. Defaults to the first.")
    parser.add_argument("--fps", type=float, default=20.0, help="Playback and export FPS.")
    parser.add_argument("--image_keys", nargs="*", help="Image columns to display. Defaults to embedded images.")
    parser.add_argument("--value_keys", nargs="*", help="Data columns to display next to the images.")
    args = parser.parse_args()
    fps = args.fps if args.fps > 0 else 20.0

    if args.dataset is not None:
        root = args.dataset.expanduser().resolve()
        if not _is_lerobot_root(root):
            parser.error(f"Not a LeRobot dataset: {root}")
        datasets = [root]
    else:
        parent = (args.datasets_parent or Path.cwd()).expanduser().resolve()
        if not parent.is_dir():
            parser.error(f"Dataset parent not found: {parent}")
        datasets = _scan_datasets(parent)
        if not datasets:
            parser.error(f"No LeRobot datasets found under {parent}")

    if args.list_episodes:
        for dataset in datasets:
            LeRobotEpisodes(dataset).print_episodes()
    elif args.export_mp4 is not None:
        if len(datasets) != 1:
            parser.error("Use --dataset to choose one dataset for MP4 export")
        dataset = LeRobotEpisodes(datasets[0])
        selected = args.episode if args.episode is not None else dataset.indices[0]
        episode = dataset.load(selected)
        keys = _image_keys(episode.frames, args.image_keys)
        values = args.value_keys if args.value_keys is not None else list(VALUE_KEYS)
        _export_mp4(episode, args.export_mp4.expanduser().resolve(), fps, keys, values)
    else:
        import matplotlib.pyplot as plt

        viewer = LeRobotViewerUI(datasets, fps, args.episode, args.image_keys, args.value_keys)
        plt.show()
        viewer.timer.stop()


if __name__ == "__main__":
    main()
