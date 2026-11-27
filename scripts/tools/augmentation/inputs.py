"""Resolve augmentation scene configs and the recordings they refer to."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from .io import read_json

PICK_AND_PLACE_SUITE = "pick_and_place"
LEGACY_SUITE = "gentle_grasp"
AUGMENTATION_CONFIG = f"{LEGACY_SUITE}.json"
AUGMENTATION_SCENE_ID = 6
TABLE_HEIGHT_M = 0.709

TASK_SLOTS = {
    0: "target_object_1",
    1: "target_object_1",
    2: "target_object_2",
    3: "target_object_2",
    4: "target_object_3",
    5: "target_object_3",
}


def load_scene_config(path: Path) -> dict:
    """Adapt the shared pick-and-place layout to the saved trial config format."""
    path = Path(path)
    config = read_json(path)
    if config["task_suite_name"] != PICK_AND_PLACE_SUITE:
        return config
    if "scene" not in config:
        raise ValueError(f"Missing shared scene in {path}")
    scene = {
        **config["scene"],
        "task_id": AUGMENTATION_SCENE_ID,
        "task_name": "pick_and_place_augmentation",
        "language_instruction": "Pick up the target object and put it into the basket.",
    }
    return {"task_suite_name": LEGACY_SUITE, "total_tasks": AUGMENTATION_SCENE_ID + 1, "tasks": [scene]}


def get_scene(config: dict, task_id: int = AUGMENTATION_SCENE_ID) -> dict:
    for scene in config["tasks"]:
        if scene["task_id"] == task_id:
            return scene
    raise ValueError(f"Scene {task_id} is missing from {config['task_suite_name']}.json")


def assembled_demos(root: Path) -> Iterator[tuple[int, Path]]:
    """Read the pick-and-place EEF trajectories in the supplied directory."""
    if not root.is_dir():
        raise FileNotFoundError(root)
    for task_id in TASK_SLOTS:
        for path in sorted(root.glob(f"{PICK_AND_PLACE_SUITE}_task{task_id}_*eef_demo.hdf5")):
            if path.is_file():
                yield task_id, path


def resolve_seed_demo(path: Path, demo_root: Path | None) -> Path:
    if not path.is_absolute():
        if demo_root is None:
            raise ValueError("Relative source_demo requires --demo-root")
        path = Path(demo_root) / path
    if not path.is_file():
        raise FileNotFoundError(f"Assembled seed trajectory not found: {path}")
    return path.resolve()
