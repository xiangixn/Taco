#!/usr/bin/env python3
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Replay realworld trajectories in xArm UMI simulation.

Design goals:
- Pick-and-place task definitions come from pick_and_place.json.
- Pass --task_suite pick_and_place without a task ID or dataset file to replay the listed tasks.
- Resolve input HDF5 strictly by (task_suite, task_id) unless --dataset_file is provided.
- Treat assembled/replayed actions as 7D: [pos(3), euler_xyz(3), gripper(1)].
- Convert 7D euler actions to IK 8D actions: [pos(3), quat_wxyz(4), gripper(1)].
- Keep optional video/tactile exports compatible with existing folder conventions.
"""

import argparse
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
from datetime import datetime
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

DEFAULT_ASSEMBLED_DIR = _PROJECT_ROOT / "benchmarks" / "datasets" / "realworld" / "assembled_hdf5"
REALWORLD_REPLAY_ROOT = _PROJECT_ROOT / "benchmarks" / "datasets" / "replay" / "replay"

PICK_AND_PLACE_CONFIG = _PROJECT_ROOT / "benchmarks/datasets/realworld/config/pick_and_place.json"
with PICK_AND_PLACE_CONFIG.open(encoding="utf-8") as config_file:
    PICK_AND_PLACE = json.load(config_file)
PICK_AND_PLACE_SUITE = PICK_AND_PLACE["task_suite_name"]
PICK_AND_PLACE_TASKS = {task["task_id"]: task for task in PICK_AND_PLACE["tasks"]}
BASKET_OBJECT = (PICK_AND_PLACE["basket"]["label"], PICK_AND_PLACE["basket"]["name"])


def _target_object_for_task(task_id: int) -> tuple[str, str]:
    if task_id not in PICK_AND_PLACE_TASKS:
        raise ValueError(f"No target object mapping for data task_id={task_id}.")
    task = PICK_AND_PLACE_TASKS[task_id]
    return task["object_label"], task["object_name"]


def _output_task_id_for(source_task_id: int, even_to_odd: bool) -> int:
    if not even_to_odd:
        return source_task_id
    paired_task_id = PICK_AND_PLACE_TASKS[source_task_id].get("paired_gentle_task_id")
    if paired_task_id is None:
        raise ValueError(f"No paired gentle task configured for task {source_task_id}.")
    return paired_task_id


def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0.0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def _resolve_scene_task_id(task_suite: str, task_id: int, scene_task_id: int | None) -> int:
    if scene_task_id is None or (task_suite == PICK_AND_PLACE_SUITE and scene_task_id == 6):
        # The former shared scene now has one success condition per data task.
        return int(task_id)
    return int(scene_task_id)


def _parse_batch_args() -> tuple[argparse.Namespace, list[str]]:
    run_root = REALWORLD_REPLAY_ROOT.with_name(f"replay_{datetime.now():%Y%m%d_%H%M%S}")
    parser = argparse.ArgumentParser(
        description="Replay matching realworld demos by task ID. Default outputs use "
        "benchmarks/datasets/replay/replay_<timestamp>/."
    )
    parser.add_argument(
        "--task_suite", default=PICK_AND_PLACE_SUITE,
        choices=[PICK_AND_PLACE_SUITE],
    )
    parser.add_argument(
        "--task_ids", type=int, nargs="+", choices=list(PICK_AND_PLACE_TASKS),
        help="Task IDs to replay. Defaults to the tasks in pick_and_place.json.",
    )
    parser.add_argument(
        "--even_to_odd",
        action="store_true",
        help="Replay the firm inputs as their paired gentle tasks from pick_and_place.json.",
    )
    parser.add_argument(
        "--scene_task_id",
        type=int,
        default=None,
        help="Override the scene task ID in pick_and_place.json.",
    )
    parser.add_argument(
        "--assembled_dir", type=Path,
        default=os.getenv("HDF5_TRAJ_SOURCE_DIR") or DEFAULT_ASSEMBLED_DIR,
        help="Overrides HDF5_TRAJ_SOURCE_DIR.",
    )
    parser.add_argument("--dataset_file", help=argparse.SUPPRESS)
    parser.add_argument(
        "--output_replayed_demos_dir", type=Path,
        default=os.getenv("OUTPUT_REPLAYED_DEMOS_DIR") or run_root / "replayed_demos",
        help="Overrides OUTPUT_REPLAYED_DEMOS_DIR.",
    )
    parser.add_argument(
        "--output_replayed_videos_dir", type=Path,
        default=os.getenv("OUTPUT_REPLAYED_VIDEOS_DIR") or run_root / "video_datasets",
        help="Overrides OUTPUT_REPLAYED_VIDEOS_DIR.",
    )
    parser.add_argument(
        "--work_dir", type=Path,
        help="Parent for this run's private merged inputs. Defaults to the system temporary directory.",
    )
    parser.add_argument(
        "--limit_per_task", type=int, default=0,
        help="Maximum input HDF5 files per task in filename order. 0 means all matching files.",
    )
    parser.add_argument("--action_type", choices=["eef", "joint"], default="eef")
    parser.add_argument(
        "--target_squeeze_force",
        type=_positive_float,
        default=None,
        help="Enable replay-only gripper force feedback with this total two-finger squeeze-force target (N).",
    )
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--video", action="store_true", help="Forward --video to replay script.")
    parser.add_argument("--randomize_light", action="store_true", help="Randomize fill light per replayed demo.")
    parser.add_argument("--save_depth", action="store_true", help="Forward --save_depth to replay script.")
    parser.add_argument(
        "--save_force_plot",
        action="store_true",
        help="Save one sim tactile force plot PNG per replayed demo.",
    )
    parser.add_argument(
        "--force_plot_dir",
        type=Path,
        default=os.getenv("OUTPUT_REPLAYED_FORCE_PLOTS_DIR") or run_root / "force_plot_datasets",
        help=(
            "Root directory for force plot PNGs. Overrides OUTPUT_REPLAYED_FORCE_PLOTS_DIR. Defaults to "
            "the force_plot_datasets subdirectory of the run directory. "
            "Per-demo plots are saved under <root>/<task_suite>_task<id>/force_plots."
        ),
    )
    parser.add_argument(
        "--camera_view_list",
        nargs="+",
        default=["agentview", "eye_in_hand"],
        help="Forwarded when --video is set.",
    )
    parser.add_argument(
        "--tactile_sensor_list",
        nargs="+",
        default=["xense_left", "xense_right"],
        help="Forwarded when --video is set.",
    )
    parser.add_argument("--tactile_output_type", default="tactile_rgb", choices=["markers_rgb", "tactile_rgb"])
    parser.add_argument(
        "--tactile_output_types",
        nargs="+",
        choices=["markers_rgb", "tactile_rgb"],
        default=None,
        help="Record one or more tactile output types in the same replay.",
    )
    parser.add_argument("--headless", action="store_true", help="Forward --headless to replay script.")
    parser.add_argument("--overwrite", action="store_true", help="Remove existing per-task outputs before replay.")
    parser.add_argument("--dry_run", action="store_true", help="Print commands without launching replay.")
    parser.add_argument("--keep_work_dir", action="store_true", help="Keep merged temporary HDF5 files.")
    args, extra_args = parser.parse_known_args()
    if args.dataset_file is not None:
        parser.error("--dataset_file cannot be used in batch mode")
    if args.task_ids is None:
        args.task_ids = [
            task_id for task_id, task in PICK_AND_PLACE_TASKS.items()
            if not args.even_to_odd or "paired_gentle_task_id" in task
        ]
    return args, extra_args


def _episode_sort_key(name: str) -> tuple[int, str]:
    match = re.match(r"demo_(\d+)$", name)
    if match:
        return int(match.group(1)), name
    return 10**9, name


def _collect_files(assembled_dir: Path, task_suite: str, task_id: int, limit: int) -> list[Path]:
    files = sorted(
        path
        for path in assembled_dir.expanduser().resolve().glob(
            f"{task_suite}_task{task_id}_*_demo.hdf5"
        )
        if not path.with_suffix(".sampling.json").exists()
    )
    if limit > 0:
        files = files[:limit]
    return files


def _copy_attrs(src, dst) -> None:
    for key, value in src.attrs.items():
        dst.attrs[key] = value


def _merged_hdf5_for_task(
    task_suite: str,
    task_id: int,
    files: list[Path],
    out_path: Path,
    *,
    retarget_metadata: bool = False,
) -> list[dict]:
    import h5py

    out_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict] = []
    instruction = PICK_AND_PLACE_TASKS[task_id]["language_instruction"]
    with h5py.File(out_path, "w") as dst:
        dst_data = dst.create_group("data")
        demo_index = 0
        for src_path in files:
            with h5py.File(src_path, "r") as src:
                if "data" not in src:
                    raise KeyError(f"{src_path} missing /data group")
                src_data = src["data"]
                if demo_index == 0:
                    _copy_attrs(src_data, dst_data)
                episode_names = sorted(src_data.keys(), key=_episode_sort_key)
                for src_demo_name in episode_names:
                    dst_demo_name = f"demo_{demo_index}"
                    src_data.copy(src_data[src_demo_name], dst_data, name=dst_demo_name)
                    dst_data[dst_demo_name].attrs["source_file"] = src_path.name
                    dst_data[dst_demo_name].attrs["source_demo"] = src_demo_name
                    manifest_rows.append(
                        {
                            "task_suite": task_suite,
                            "task_id": int(task_id),
                            "language_instruction": instruction,
                            "merged_demo": dst_demo_name,
                            "source_file": str(src_path),
                            "source_demo": src_demo_name,
                        }
                    )
                    demo_index += 1
        if retarget_metadata:
            env_args = json.loads(dst_data.attrs["env_args"])
            env_args["task_suite"] = task_suite
            env_args["task_id"] = int(task_id)
            env_args["language_instruction"] = instruction
            dst_data.attrs["env_args"] = json.dumps(env_args, ensure_ascii=False)
    return manifest_rows


def _write_manifest(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _build_replay_command(
    *,
    args: argparse.Namespace,
    replay_script: Path,
    task_id: int,
    merged_hdf5: Path,
    output_hdf5: Path,
    failure_file: Path,
    completion_file: Path,
    force_plot_dir: Path | None,
    extra_args: list[str],
) -> list[str]:
    scene_task_id = _resolve_scene_task_id(args.task_suite, task_id, args.scene_task_id)
    cmd = [
        sys.executable,
        str(replay_script),
        "--task_suite",
        str(args.task_suite),
        "--task_id",
        str(task_id),
        "--scene_task_id",
        str(scene_task_id),
        "--dataset_file",
        str(merged_hdf5),
        "--action_type",
        str(args.action_type),
        "--num_envs",
        str(args.num_envs),
        "--dump_data",
        "--output_file",
        str(output_hdf5),
        "--output_failure_record_file",
        str(failure_file),
        "--batch_completion_file",
        str(completion_file),
    ]
    if args.video:
        cmd.append("--video")
        if args.save_depth:
            cmd.append("--save_depth")
        if args.camera_view_list:
            cmd.extend(["--camera_view_list", *map(str, args.camera_view_list)])
        if args.tactile_sensor_list:
            cmd.extend(["--tactile_sensor_list", *map(str, args.tactile_sensor_list)])
        if args.tactile_output_types:
            output_types = list(dict.fromkeys(args.tactile_output_types))
            cmd.extend(["--tactile_output_types", *map(str, output_types)])
        else:
            cmd.extend(["--tactile_output_type", str(args.tactile_output_type)])
    if args.randomize_light:
        cmd.append("--randomize_light")
    if args.headless:
        cmd.append("--headless")
    if args.target_squeeze_force is not None:
        cmd.extend(["--target_squeeze_force", str(args.target_squeeze_force)])
    if force_plot_dir is not None:
        cmd.append("--save_force_plot")
        cmd.extend(["--force_plot_dir", str(force_plot_dir)])
    cmd.extend(extra_args)
    return cmd


def _run_batch() -> int:
    args, extra_args = _parse_batch_args()
    assembled_dir = args.assembled_dir.expanduser().resolve()
    if not assembled_dir.is_dir():
        raise FileNotFoundError(f"assembled_dir is not a directory: {assembled_dir}")

    work_parent = args.work_dir.expanduser().resolve() if args.work_dir is not None else None
    if work_parent is not None:
        work_parent.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="taco-replay-", dir=work_parent))
    status = 1
    try:
        status = _replay_batch(args, extra_args, assembled_dir, work_dir)
        return status
    finally:
        if not (args.keep_work_dir or (args.dry_run and status == 0)):
            shutil.rmtree(work_dir)


def _replay_batch(
    args: argparse.Namespace, extra_args: list[str], assembled_dir: Path, work_dir: Path,
) -> int:
    replay_script = Path(__file__).resolve()
    out_demo_dir = args.output_replayed_demos_dir.expanduser().resolve()
    out_video_dir = args.output_replayed_videos_dir.expanduser().resolve()
    force_plot_root = args.force_plot_dir.expanduser().resolve()
    failure_dir = out_demo_dir / "failure_records"
    manifest_dir = (work_dir if args.dry_run else out_demo_dir) / "batch_manifests"

    env = os.environ.copy()
    env["OUTPUT_REPLAYED_DEMOS_DIR"] = str(out_demo_dir)
    if args.video:
        env["OUTPUT_REPLAYED_VIDEOS_DIR"] = str(out_video_dir)
    if args.save_force_plot:
        env["OUTPUT_REPLAYED_FORCE_PLOTS_DIR"] = str(force_plot_root)
    env["HDF5_TRAJ_SOURCE_DIR"] = str(assembled_dir)

    command_count = 0
    for source_task_id_value in args.task_ids:
        source_task_id = int(source_task_id_value)
        output_task_id = _output_task_id_for(source_task_id, args.even_to_odd)
        scene_task_id = _resolve_scene_task_id(args.task_suite, output_task_id, args.scene_task_id)
        object_label, object_name = _target_object_for_task(output_task_id)
        files = _collect_files(assembled_dir, args.task_suite, source_task_id, int(args.limit_per_task))
        if not files:
            print(f"[skip] no files for {args.task_suite}_task{source_task_id}")
            continue

        task_label = f"{args.task_suite}_task{output_task_id}"
        merged_hdf5 = work_dir / f"{task_label}_merged_demo.hdf5"
        manifest_rows = _merged_hdf5_for_task(
            args.task_suite,
            output_task_id,
            files,
            merged_hdf5,
            retarget_metadata=args.even_to_odd,
        )
        if not manifest_rows:
            raise ValueError(f"No demos found in the inputs for {task_label}")
        manifest_path = manifest_dir / f"{task_label}_manifest.jsonl"

        output_hdf5 = out_demo_dir / f"{task_label}_replayed_demo.hdf5"
        failure_file = failure_dir / f"{task_label}_failures.jsonl"
        completion_file = work_dir / f"{task_label}.complete"
        force_plot_dir = force_plot_root / task_label / "force_plots" if args.save_force_plot else None
        video_task_dir = out_video_dir / task_label
        if args.overwrite and not args.dry_run:
            if output_hdf5.exists():
                output_hdf5.unlink()
            if failure_file.exists():
                failure_file.unlink()
            if force_plot_dir is not None and force_plot_dir.exists():
                shutil.rmtree(force_plot_dir)
            if args.video and video_task_dir.exists():
                shutil.rmtree(video_task_dir)
        elif not args.overwrite and output_hdf5.exists():
            raise FileExistsError(f"output exists; pass --overwrite to replace it: {output_hdf5}")
        elif not args.overwrite and force_plot_dir is not None and force_plot_dir.exists():
            raise FileExistsError(f"force plot dir exists; pass --overwrite to replace it: {force_plot_dir}")
        elif not args.overwrite and args.video and video_task_dir.exists():
            raise FileExistsError(f"video output exists; pass --overwrite to replace it: {video_task_dir}")

        _write_manifest(manifest_path, manifest_rows)
        cmd = _build_replay_command(
            args=args,
            replay_script=replay_script,
            task_id=output_task_id,
            merged_hdf5=merged_hdf5,
            output_hdf5=output_hdf5,
            failure_file=failure_file,
            completion_file=completion_file,
            force_plot_dir=force_plot_dir,
            extra_args=extra_args,
        )
        command_count += 1
        progress_label = (
            f"[source task {source_task_id} -> output task {output_task_id}]"
            if args.even_to_odd
            else f"[task {source_task_id}]"
        )
        print(
            f"{progress_label} files={len(files)} demos={len(manifest_rows)} "
            f"scene_task_id={scene_task_id} object={object_label}/{object_name} "
            f"basket={BASKET_OBJECT[0]}/{BASKET_OBJECT[1]} "
            f"language={PICK_AND_PLACE_TASKS[output_task_id]['language_instruction']!r}"
        )
        print(f"  merged:   {merged_hdf5}")
        print(f"  manifest: {manifest_path}")
        print(f"  output:   {output_hdf5}")
        if force_plot_dir is not None:
            print(f"  force:    {force_plot_dir}")
        print("  command:  " + " ".join(cmd))

        if not args.dry_run:
            result = subprocess.run(cmd, cwd=str(_PROJECT_ROOT), env=env)
            if result.returncode != 0:
                return int(result.returncode)
            # Kit can exit with status 0 before the Python replay finishes.
            if not completion_file.is_file():
                print(f"[error] Isaac exited before completing {task_label}. Check its log above.", file=sys.stderr)
                return 1
            completion_file.unlink()

    if command_count == 0:
        print(f"[error] no matching replay input files in {assembled_dir}", file=sys.stderr)
        return 1
    if args.dry_run:
        print(f"[dry-run] prepared {command_count} replay command(s) in {work_dir}.")
    return 0


def _batch_requested(argv: list[str]) -> bool:
    flags = {arg.partition("=")[0] for arg in argv}
    if flags & {"--assembled_dir", "--task_ids"}:
        return True
    if flags & {"--task_id", "--dataset_file"}:
        return False

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--task_suite")
    args, _ = parser.parse_known_args(argv)
    return args.task_suite == PICK_AND_PLACE_SUITE


# Batch mode prepares inputs before launching a fresh Isaac process per task.
if __name__ == "__main__" and _batch_requested(sys.argv[1:]):
    raise SystemExit(_run_batch())

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(
    description="Replay realworld demos with IK (EEF+gripper) actions.",
    epilog="For batch replay, use --task_suite pick_and_place without a task ID or dataset file, "
    "or pass --assembled_dir DIR or --task_ids ID [ID ...]. "
    "Use --task_suite pick_and_place --help for batch options.",
)
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments.")
parser.add_argument(
    "--task_suite",
    type=str,
    default=None,
    choices=[PICK_AND_PLACE_SUITE, "gentle_grasp", "real_plus"],
    help="Realworld task suite.",
)
parser.add_argument("--task_id", type=int, help="Defaults to 3 for real_plus, 0 otherwise.")
parser.add_argument(
    "--scene_task_id",
    type=int,
    default=None,
    help="Scene and success-check task ID. Defaults to --task_id.",
)
parser.add_argument("--demo_id", type=int, default=None, help="Replay only one demo id.")
parser.add_argument("--batch_completion_file", type=Path, help=argparse.SUPPRESS)
parser.add_argument("--task", type=str, default=None, help="Override env id explicitly.")
parser.add_argument(
    "--dataset_file",
    type=str,
    default=None,
    help="Input dataset file path. If omitted, auto-resolve from env vars by task_suite/task_id.",
)
parser.add_argument(
    "--replay_source",
    type=str,
    default="assembled",
    choices=["assembled", "replayed", "recorded", "auto"],
    help=(
        "Data source used when --dataset_file is omitted. "
        "Default is assembled (HDF5_TRAJ_SOURCE_DIR)."
    ),
)
parser.add_argument("--dump_data", action="store_true", default=False, help="Dump successful replay episodes to HDF5.")
parser.add_argument("--force_export_on_fail", action="store_true", help="Keep a failed single-demo HDF5 for augmentation diagnostics; success remains false.")
parser.add_argument("--augmentation_render_profile", choices=["material-safe-v6", "material-safe-v6-right-surface-v1"], default=None)
parser.add_argument("--augmentation_effort_limit", type=_positive_float, default=None)
parser.add_argument("--augmentation_stiffness", type=_positive_float, default=None)
parser.add_argument("--augmentation_damping", type=_positive_float, default=None)
parser.add_argument("--augmentation_no_overwrite", action="store_true",
                    help="Reserve fresh HDF5/video directories for an augmentation attempt.")
parser.add_argument(
    "--output_file",
    type=str,
    default=None,
    help="Output replayed demos HDF5 path (used with --dump_data).",
)
parser.add_argument("--video", action="store_true", default=False, help="Save replay videos.")
parser.add_argument(
    "--randomize_light",
    action="store_true",
    default=False,
    help="Randomize the RealWorld simulation fill-light intensity once per demo reset (default off).",
)
parser.add_argument("--save_depth", action="store_true", default=False, help="Save depth videos for cameras.")
parser.add_argument(
    "--viz_camera",
    action="store_true",
    default=False,
    help="Show live agentview and eye_in_hand RGB camera windows during replay.",
)
parser.add_argument(
    "--viz_tactile",
    action="store_true",
    default=False,
    help="Show live left/right tactile images during replay.",
)
parser.add_argument(
    "--camera_view_list",
    type=str,
    nargs="+",
    default=None,
    help="Camera views (e.g., agentview eye_in_hand).",
)
parser.add_argument(
    "--tactile_sensor_list",
    type=str,
    nargs="+",
    default=None,
    help="Tactile sensors (e.g., xense_left xense_right).",
)
parser.add_argument(
    "--tactile_output_type",
    type=str,
    default="tactile_rgb",
    choices=["markers_rgb", "tactile_rgb"],
    help="Tactile output type to export.",
)
parser.add_argument(
    "--tactile_output_types",
    type=str,
    nargs="+",
    default=None,
    choices=["markers_rgb", "tactile_rgb"],
    help="Tactile output types to record in the same replay.",
)
parser.add_argument(
    "--output_failure_record_file",
    type=str,
    default="failure.jsonl",
    help="Failure record output jsonl.",
)
parser.add_argument(
    "--eef_twist_offset_deg",
    type=float,
    default=0.0,
    help="Fixed twist compensation angle on EEF orientation (degrees).",
)
parser.add_argument(
    "--eef_twist_axis",
    type=str,
    default="x",
    choices=["x", "y", "z"],
    help="Axis for EEF twist compensation.",
)
parser.add_argument(
    "--eef_twist_frame",
    type=str,
    default="world",
    choices=["local", "world"],
    help="Apply EEF twist in local or world frame.",
)
parser.add_argument(
    "--action_type",
    type=str,
    default="eef",
    choices=["eef", "joint"],
    help="Replay action interpretation: eef uses 7D EEF+gripper demos, joint uses 7 joint values plus gripper.",
)
parser.add_argument(
    "--target_squeeze_force",
    type=_positive_float,
    default=None,
    help="Enable replay-only gripper force feedback with this total two-finger squeeze-force target (N).",
)
parser.add_argument(
    "--tactile_backend",
    type=str,
    default=None,
    choices=["taxim_fots", "xensim"],
    help="Default: XenSim for RealWorld. Physics-only runs skip optical simulation.",
)
parser.add_argument(
    "--visualize_tactile_force",
    action="store_true",
    default=False,
    help="Show live sim-only left/right tactile XYZ force curves during replay.",
)
parser.add_argument(
    "--save_force_plot",
    action="store_true",
    default=False,
    help="Save one sim force plot PNG per demo.",
)
parser.add_argument(
    "--force_plot_file",
    type=str,
    default=None,
    help="Save one force plot PNG to this file.",
)
parser.add_argument(
    "--force_plot_dir",
    type=str,
    default=None,
    help="Directory for per-demo force plot PNGs.",
)
parser.add_argument("--physics_only", action="store_true", help="Replay dynamics without optical sensors.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
os.environ["REALWORLD_RANDOMIZE_LIGHT"] = "1" if args_cli.randomize_light else "0"

if args_cli.task_id is None:
    args_cli.task_id = 3 if args_cli.task_suite == "real_plus" else 0
if args_cli.task_suite == "real_plus" and (args_cli.task_id != 3 or args_cli.scene_task_id not in (None, 3)):
    parser.error("Only real_plus task 3 (tube) has a simulation scene. Tasks 0-2 are recording metadata.")
if args_cli.tactile_backend is None:
    args_cli.tactile_backend = (
        "taxim_fots" if args_cli.physics_only else os.getenv("TACTILE_BACKEND", "xensim").strip().lower()
    )
if args_cli.physics_only and args_cli.task_suite in (PICK_AND_PLACE_SUITE, "real_plus"):
    os.environ.setdefault("TACO_PAD_CONTACTS", "1")
if args_cli.task_suite is None:
    parser.error("--task_suite is required.")
if args_cli.task_suite == PICK_AND_PLACE_SUITE and args_cli.task_id not in PICK_AND_PLACE_TASKS:
    parser.error(f"--task_id must be one of {sorted(PICK_AND_PLACE_TASKS)} for {PICK_AND_PLACE_SUITE}.")

if args_cli.camera_view_list is None:
    args_cli.camera_view_list = []
if args_cli.tactile_sensor_list is None:
    args_cli.tactile_sensor_list = []
if args_cli.video and len(args_cli.camera_view_list) == 0 and len(args_cli.tactile_sensor_list) == 0:
    args_cli.camera_view_list = ["agentview", "eye_in_hand"]
    args_cli.tactile_sensor_list = ["xense_left", "xense_right"]
if args_cli.viz_tactile and len(args_cli.tactile_sensor_list) == 0:
    args_cli.tactile_sensor_list = ["xense_left", "xense_right"]
if args_cli.task_suite == "real_plus":
    os.environ.setdefault("HDF5_TRAJ_SOURCE_DIR", str(DEFAULT_ASSEMBLED_DIR))
    # The compliant rack and small tube use CPU PhysX. RTX cameras can still render.
    if not any(x == "--device" or x.startswith("--device=") for x in sys.argv[1:]):
        args_cli.device = "cpu"
if args_cli.physics_only and (
    args_cli.video or args_cli.viz_camera or args_cli.viz_tactile
    or args_cli.dump_data or args_cli.tactile_backend != "taxim_fots"
):
    parser.error("--physics_only requires taxim_fots without optical outputs or data export.")
args_cli.enable_cameras = not args_cli.physics_only

if args_cli.augmentation_no_overwrite:
    if not args_cli.dump_data or not args_cli.output_file or not args_cli.video:
        parser.error("--augmentation_no_overwrite requires --dump_data, --output_file and --video")
    if args_cli.force_plot_file or args_cli.force_plot_dir:
        parser.error("Protected augmentation uses the default force plot path inside its fresh output directory")
    from scripts.tools.augmentation.io import reserve_replay_outputs
    reserve_replay_outputs(args_cli.output_file, os.environ.get("OUTPUT_REPLAYED_VIDEOS_DIR"))
    os.environ["OUTPUT_REPLAYED_FORCE_PLOTS_DIR"] = str(
        Path(args_cli.output_file).expanduser().resolve().parent / "force_plot_datasets"
    )

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from isaaclab.devices import Se3Keyboard, Se3KeyboardCfg
from isaaclab.utils.datasets import EpisodeData, HDF5DatasetFileHandler
from isaaclab.utils.math import quat_apply_inverse
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
import tac_manip  # noqa: F401  # ensure gym envs are registered

from scripts.tools.common.camera_teardown import detach_camera_annotators
from scripts.tools.replay.replay_utils import (
    annotate_tactile_forces,
    apply_twist_to_quat_wxyz,
    build_tactile_display_mosaic,
    build_replay_episode_label,
    convert_eef_7d_euler_to_8d,
    display_action_info,
    extract_sim_tactile_force_lr_xyz,
    get_episode_map,
    normalize_tactile_output_types,
    process_failed_demo_videos,
    process_failed_tactile_videos,
    process_successful_demo_videos,
    process_successful_tactile_videos,
    read_hdf5_episode_source_info,
    ReplaySimTactileForceVisualizer,
    resolve_input_hdf5,
    save_camera_images,
    save_tactile_images,
    setup_replay_output_directories,
    write_failure_jsonl,
)
from tac_manip.core.recorders import AbsEEFPoseAxisAngleAbsGripperActionStateRecorderManagerCfg
from tac_manip.assets.robots.xarm_umi import (
    XARM_UMI_GRIPPER_CLOSE_VAL,
    XARM_UMI_GRIPPER_DRIVEN_JOINT_NAMES,
    XARM_UMI_GRIPPER_OPEN_VAL,
)
from tac_manip.core.sensors.tacex.xense_force import model_path as xense_model_path
from tac_manip.tasks.manipulation.realworld.mdp.terminations import TubePlacement
from tac_manip.tasks.manipulation.realworld.mdp.replay_force_gripper_action import (
    ReplayForceGripperActionCfg,
)
from tac_manip.utils.task_configs import setup_task_objects


if args_cli.tactile_output_types is not None:
    args_cli.tactile_output_types = normalize_tactile_output_types(
        args_cli.tactile_output_type,
        args_cli.tactile_output_types,
    )


DEFAULT_REALWORLD_TASK = {
    "eef": {
        "gentle_grasp": "Isaac-RealWorld-GentleGrasp-XarmUmi-IK-Camera-Tactile-v0",
        "pick_and_place": "Isaac-RealWorld-PickAndPlace-XarmUmi-IK-Camera-Tactile-v0",
        "real_plus": "Isaac-RealWorld-RealPlus-XarmUmi-IK-Camera-Tactile-v0",
    },
    "joint": {
        "gentle_grasp": "Isaac-RealWorld-GentleGrasp-XarmUmi-Joint-Camera-Tactile-v0",
        "pick_and_place": "Isaac-RealWorld-PickAndPlace-XarmUmi-Joint-Camera-Tactile-v0",
        "real_plus": "Isaac-RealWorld-RealPlus-XarmUmi-Joint-Camera-Tactile-v0",
    },
}

is_paused = False
LIVE_CAMERA_VIEW_LIST = ["agentview", "eye_in_hand"]


def _play_cb():
    global is_paused
    is_paused = False


def _pause_cb():
    global is_paused
    is_paused = True


def _update_live_camera_display(env, env_id: int = 0) -> None:
    try:
        import cv2
        import numpy as np
    except ImportError:
        return

    images = []
    for view in LIVE_CAMERA_VIEW_LIST:
        sensor_name = f"{view}_cam"
        if sensor_name not in env.scene.sensors or env.scene.sensors[sensor_name] is None:
            continue
        out = getattr(env.scene.sensors[sensor_name].data, "output", None)
        if out is None or "rgb" not in out:
            continue
        img = out["rgb"].cpu().numpy()[env_id]
        if img.ndim == 3 and img.shape[-1] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        elif img.ndim == 3 and img.shape[-1] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
        images.append(img)
    if images:
        cv2.imshow("Replay Camera: agentview | eye_in_hand", np.hstack(images))
        cv2.waitKey(1)


def _update_live_tactile_display(env, env_id: int = 0) -> None:
    try:
        import cv2
    except ImportError:
        return

    mosaic = build_tactile_display_mosaic(
        env,
        args_cli.tactile_sensor_list,
        output_type=args_cli.tactile_output_type,
        env_id=env_id,
    )
    cv2.imshow("Replay Tactile: left | right", mosaic)
    cv2.waitKey(1)


def _resolve_dataset_file() -> str:
    if args_cli.dataset_file:
        p = Path(args_cli.dataset_file).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"dataset_file does not exist: {p}")
        return str(p)
    # Realworld replay defaults to assembled trajectories unless explicitly overridden.
    prefer = str(getattr(args_cli, "replay_source", "assembled")).strip().lower()
    p, desc = resolve_input_hdf5(
        task=args_cli.task, task_suite=args_cli.task_suite, task_id=args_cli.task_id, prefer=prefer,
    )
    print(f"📊 {desc}")
    return p


def _build_ik_actions(episode_data: EpisodeData, device: torch.device) -> torch.Tensor:
    act = episode_data.data.get("actions", None)
    if not isinstance(act, torch.Tensor) or act.ndim != 2:
        raise ValueError("Episode actions are missing/invalid. Expected shape (T, 7).")
    if act.shape[1] != 7:
        raise ValueError(f"Unsupported action dim: {act.shape}. Only 7D [pos+euler+gripper] is allowed.")

    actions_8d = convert_eef_7d_euler_to_8d(act)
    if abs(float(args_cli.eef_twist_offset_deg)) > 1e-12:
        actions_8d[:, 3:7] = apply_twist_to_quat_wxyz(
            actions_8d[:, 3:7],
            twist_deg=args_cli.eef_twist_offset_deg,
            axis=args_cli.eef_twist_axis,
            frame=args_cli.eef_twist_frame,
        )
    return actions_8d.to(device=device, dtype=torch.float32)


def _build_joint_actions(episode_data: EpisodeData, device: torch.device) -> torch.Tensor:
    act = episode_data.data.get("actions", None)
    if not isinstance(act, torch.Tensor) or act.ndim != 2:
        raise ValueError("Episode actions are missing/invalid. Expected shape (T, 8).")
    if act.shape[1] != 8:
        raise ValueError(f"Unsupported action dim: {act.shape}. Expected 8D [joint1..joint7, gripper].")

    return act.to(device=device, dtype=torch.float32)


def _resolve_output_file(dataset_file: str) -> str:
    if args_cli.output_file:
        return str(Path(args_cli.output_file).expanduser().resolve())
    out_dir = os.environ.get("OUTPUT_REPLAYED_DEMOS_DIR", "").strip()
    if not out_dir:
        raise ValueError(
            "Missing required env var for recording output: OUTPUT_REPLAYED_DEMOS_DIR\n"
            "Please set:\n"
            "  export OUTPUT_REPLAYED_DEMOS_DIR=/path/to/output/replayed_demos\n"
            "Or pass --output_file explicitly."
        )
    out_dir_path = Path(out_dir).expanduser().resolve()
    out_dir_path.mkdir(parents=True, exist_ok=True)
    src_name = Path(dataset_file).name
    if src_name.endswith("_demo.hdf5"):
        filename = src_name[: -len("_demo.hdf5")] + "_replayed_demo.hdf5"
    elif src_name.endswith(".hdf5"):
        filename = src_name[: -len(".hdf5")] + "_replayed_demo.hdf5"
    else:
        filename = src_name + "_replayed_demo.hdf5"
    return str(out_dir_path / filename)


def _resolve_force_plot_outputs(dataset_file: str, replay_output_file: str | None) -> tuple[str | None, str | None]:
    if not args_cli.save_force_plot:
        return None, None
    if args_cli.force_plot_file:
        return None, str(Path(args_cli.force_plot_file).expanduser().resolve())
    if args_cli.force_plot_dir:
        return str(Path(args_cli.force_plot_dir).expanduser().resolve()), None
    task_leaf = f"{args_cli.task_suite}_task{args_cli.task_id}"
    force_plot_root = os.environ.get("OUTPUT_REPLAYED_FORCE_PLOTS_DIR", "").strip()
    if force_plot_root:
        return str((Path(force_plot_root).expanduser() / task_leaf / "force_plots").resolve()), None
    output_dir = (Path(replay_output_file).parent if replay_output_file
                  else os.environ.get("OUTPUT_REPLAYED_DEMOS_DIR", "").strip())
    if output_dir:
        demos_dir = Path(output_dir).expanduser().resolve()
        replay_root = demos_dir.parent if demos_dir.name == "replayed_demos" else demos_dir
    else:
        replay_root = REALWORLD_REPLAY_ROOT
    return str(replay_root / "force_plot_datasets" / task_leaf / "force_plots"), None


def _save_force_plot_for_episode(
    force_viz,
    force_plot_dir: str | None,
    episode_index: int | None,
    prefix: str,
) -> None:
    if force_viz is None or force_plot_dir is None or episode_index is None:
        return
    save_path = Path(force_plot_dir).expanduser().resolve() / f"{prefix}_{int(episode_index)}_force_plot.png"
    try:
        force_viz.save(save_path)
        print(f"[ReplayTactileForceViz] saved sim-only tactile force plot to {save_path}")
    except Exception as exc:
        print(f"[ReplayTactileForceViz] failed to save force plot: {exc}")


def _iter_relationship_goals(goals: list[dict] | None):
    for goal in goals or []:
        if "any_of" in goal:
            yield from _iter_relationship_goals(goal.get("any_of") or [])
        elif "relationship" in goal:
            yield goal


def _format_episode_position_debug(
    *,
    task_id: int,
    demo_id: int,
    env_id: int,
    is_success: bool,
    object_xyz,
    basket_xyz,
    goal: dict,
    basket_local_xy=None,
    placement_xy_bounds=None,
) -> str:
    object_label, object_name = _target_object_for_task(task_id)
    basket_label, basket_name = BASKET_OBJECT
    object_xyz = tuple(float(value) for value in object_xyz)
    basket_xyz = tuple(float(value) for value in basket_xyz)
    delta_xyz = tuple(obj - basket for obj, basket in zip(object_xyz, basket_xyz))
    abs_delta = tuple(abs(value) for value in delta_xyz)

    if placement_xy_bounds is not None:
        x_min, y_min = placement_xy_bounds[0]
        x_max, y_max = placement_xy_bounds[1]
        x, y = basket_local_xy
        xy_threshold = (
            f"basket_local_xy=({x:.4f},{y:.4f}) "
            f"basket_x_bounds=({x_min:.4f},{x_max:.4f}) basket_y_bounds=({y_min:.4f},{y_max:.4f})"
        )
    elif "xy_box_threshold" in goal:
        threshold_x, threshold_y = (float(value) for value in goal["xy_box_threshold"])
        xy_threshold = f"threshold_x={threshold_x:.4f} threshold_y={threshold_y:.4f}"
    else:
        xy_threshold = f"threshold_radius={float(goal['xy_threshold']):.4f}"

    def _xyz(values: tuple[float, float, float]) -> str:
        return f"({values[0]:.4f}, {values[1]:.4f}, {values[2]:.4f})"

    return (
        f"[ReplayPosition] task_id={task_id} demo={demo_id} env={env_id} success={is_success} "
        f"object={object_label}/{object_name} xyz_w={_xyz(object_xyz)} "
        f"basket={basket_label}/{basket_name} xyz_w={_xyz(basket_xyz)} "
        f"delta_xyz={_xyz(delta_xyz)} abs_delta={_xyz(abs_delta)} "
        f"{xy_threshold} height_threshold={float(goal['height_threshold']):.4f} "
        f"height_diff={float(goal['height_diff']):.4f}"
    )


def _print_episode_position_debug(
    env,
    env_id: int,
    task_id: int,
    demo_id: int,
    is_success: bool,
    goals: list[dict] | None,
    objects: dict | None,
) -> None:
    task = PICK_AND_PLACE_TASKS.get(task_id)
    if task is None:
        return
    object_name = task["object_name"]
    _, basket_name = BASKET_OBJECT
    goal = next((
        goal for goal in _iter_relationship_goals(goals)
        if goal["ref_obj"] == object_name and goal["target"] == basket_name
    ), None)
    if goal is None:
        return
    object_pos = env.scene[object_name].data.root_pos_w[env_id]
    basket = env.scene[basket_name].data
    basket_pos = basket.root_pos_w[env_id]
    bounds = None
    basket_local_xy = None
    if goal["relationship"] == "inside":
        bounds = (objects or {})[basket_name]["placement_xy_bounds"]
        local_delta = quat_apply_inverse(basket.root_quat_w[env_id], object_pos - basket_pos)
        basket_local_xy = local_delta[:2].detach().cpu().tolist()
    print(
        _format_episode_position_debug(
            task_id=task_id,
            demo_id=demo_id,
            env_id=env_id,
            is_success=is_success,
            object_xyz=object_pos.detach().cpu().tolist(),
            basket_xyz=basket_pos.detach().cpu().tolist(),
            goal=goal,
            basket_local_xy=basket_local_xy,
            placement_xy_bounds=bounds,
        ),
        flush=True,
    )


def main():
    # Reuse shared setup to align with existing task-suite environment conventions.
    scene_task_id = _resolve_scene_task_id(args_cli.task_suite, args_cli.task_id, args_cli.scene_task_id)
    setup_task_objects(args_cli.task_suite, scene_task_id, customized_file_paths=True)
    if scene_task_id != int(args_cli.task_id):
        print(
            f"[RealWorldReplay] scene_task_id={scene_task_id} for scene setup; "
            f"task_id={args_cli.task_id} for dataset/output grouping."
    )
    dataset_file = _resolve_dataset_file()
    replay_output_file = _resolve_output_file(dataset_file) if args_cli.dump_data else None
    force_plot_dir, force_plot_file = _resolve_force_plot_outputs(dataset_file, replay_output_file)
    env_name = args_cli.task or DEFAULT_REALWORLD_TASK[args_cli.action_type][args_cli.task_suite]

    ds = HDF5DatasetFileHandler()
    ds.open(dataset_file)
    episode_count = ds.get_num_episodes()
    if episode_count == 0:
        raise RuntimeError("No episodes found in dataset.")
    episode_map = get_episode_map(ds.get_episode_names())
    episode_indices = [args_cli.demo_id] if args_cli.demo_id is not None else sorted(episode_map.keys())
    if len(episode_indices) == 0:
        raise RuntimeError("No valid episode indices to replay.")

    replay_videos_root = ""
    if args_cli.video:
        replay_videos_root = os.environ.get("OUTPUT_REPLAYED_VIDEOS_DIR", "").strip()
        if not replay_videos_root:
            raise ValueError(
                "Missing required env var: OUTPUT_REPLAYED_VIDEOS_DIR\n"
                "Please set:\n"
                "  export OUTPUT_REPLAYED_VIDEOS_DIR=/path/to/output/video_datasets"
            )
        video_save_dir, tactile_outputs_save_dir = setup_replay_output_directories(
            True,
            args_cli.tactile_sensor_list,
            args_cli.task_suite,
            args_cli.task_id,
            env_name,
            root_dir_prefix=replay_videos_root,
            tactile_output_types=args_cli.tactile_output_types,
        )
    else:
        video_save_dir, tactile_outputs_save_dir = None, None

    os.environ["TACTILE_BACKEND"] = args_cli.tactile_backend
    print(f"[TactileBackend] TACTILE_BACKEND={args_cli.tactile_backend}")

    env_cfg = parse_env_cfg(env_name, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.env_name = env_name
    if args_cli.physics_only:
        for name in ("agentview_cam", "eye_in_hand_cam", "xense_left", "xense_right"):
            setattr(env_cfg.scene, name, None)
        env_cfg.observations.policy.gripper_marker_motion = None
        env_cfg.rerender_on_reset = False
    if args_cli.target_squeeze_force is not None:
        env_cfg.actions.gripper_action = ReplayForceGripperActionCfg(
            asset_name="robot",
            joint_names=list(XARM_UMI_GRIPPER_DRIVEN_JOINT_NAMES),
            target_squeeze_force=float(args_cli.target_squeeze_force),
            # Source replay binary contract is preserved: -1=close, 0=open.
            close_action_is_negative=True,
            close_position=float(XARM_UMI_GRIPPER_CLOSE_VAL),
            open_position=float(XARM_UMI_GRIPPER_OPEN_VAL),
        )
        print(
            "[ReplayForceGripper] enabled: "
            f"target_squeeze_force={float(args_cli.target_squeeze_force):g} N"
        )
    success_term = None
    if hasattr(env_cfg.terminations, "success"):
        success_term = env_cfg.terminations.success
        env_cfg.terminations.success = None
    env_cfg.terminations.time_out = None
    env_cfg.observations.policy.concatenate_terms = False
    if args_cli.dump_data:
        output_dir = str(Path(replay_output_file).parent)
        output_name = Path(replay_output_file).stem
        # Keep a single recorder mode: 7D (axis-angle/euler-like rotation + abs gripper).
        env_cfg.recorders = AbsEEFPoseAxisAngleAbsGripperActionStateRecorderManagerCfg()
        env_cfg.recorders.dataset_export_dir_path = output_dir
        env_cfg.recorders.dataset_filename = output_name
        env_cfg.recorders.export_in_record_pre_reset = False
    env_cfg.sim.physx.enable_ccd = True
    if args_cli.force_export_on_fail and (args_cli.num_envs != 1 or args_cli.demo_id is None):
        raise ValueError("Diagnostic failed export requires one explicit --demo_id and --num_envs 1")
    if args_cli.augmentation_render_profile:
        if not args_cli.dump_data:
            raise ValueError("Augmentation render provenance requires --dump_data")
        from scripts.tools.augmentation.rendering import configure
        configure(env_cfg, args_cli.augmentation_render_profile)
    if any(value is not None for value in (
        args_cli.augmentation_effort_limit, args_cli.augmentation_stiffness, args_cli.augmentation_damping
    )):
        gripper = env_cfg.scene.robot.actuators["xarm_gripper"]
        if args_cli.augmentation_effort_limit is not None:
            gripper.effort_limit_sim = args_cli.augmentation_effort_limit
        if args_cli.augmentation_stiffness is not None:
            gripper.stiffness = args_cli.augmentation_stiffness
        if args_cli.augmentation_damping is not None:
            gripper.damping = args_cli.augmentation_damping
    print(f"[ReplayInit] creating environment: {env_name}", flush=True)
    try:
        env = gym.make(env_name, cfg=env_cfg).unwrapped
    except Exception as exc:
        print(
            f"[ReplayInit] environment creation aborted: {type(exc).__name__}: {exc!r}",
            file=sys.stderr,
            flush=True,
        )
        raise
    print("[ReplayInit] environment created.", flush=True)
    if args_cli.augmentation_render_profile:
        from scripts.tools.augmentation.rendering import record
        record(env_cfg, Path(replay_output_file).parent.parent)

    teleop = None
    if not args_cli.headless:
        teleop = Se3Keyboard(Se3KeyboardCfg(pos_sensitivity=0.1, rot_sensitivity=0.1))
        teleop.add_callback("N", _play_cb)
        teleop.add_callback("B", _pause_cb)
        print('Press "B" to pause and "N" to resume replay.')
    force_term = getattr(env_cfg.observations.policy, "gripper_sdk_force_estimate_N", None)
    force_viz = None
    if args_cli.visualize_tactile_force or args_cli.save_force_plot:
        try:
            force_viz = ReplaySimTactileForceVisualizer(interactive=bool(args_cli.visualize_tactile_force))
            if args_cli.visualize_tactile_force:
                print("[ReplayTactileForceViz] visualizing sim-only left/right tactile XYZ force.")
            if force_plot_dir is not None:
                print(f"[ReplayTactileForceViz] will save per-demo sim-only tactile force plots under {force_plot_dir}")
            if force_plot_file is not None:
                print(f"[ReplayTactileForceViz] will save sim-only tactile force plot to {force_plot_file}")
        except Exception as exc:
            print(f"[ReplayTactileForceViz] disabled: failed to create force plot ({exc}).")
    if args_cli.viz_camera:
        print(f"[ReplayCameraViz] visualizing cameras: {LIVE_CAMERA_VIEW_LIST}")
    if args_cli.viz_tactile:
        print(
            f"[ReplayTactileViz] visualizing {args_cli.tactile_output_type}: "
            f"{args_cli.tactile_sensor_list}"
        )

    if hasattr(env_cfg, "idle_action"):
        idle_action = env_cfg.idle_action.repeat(args_cli.num_envs, 1)
    else:
        idle_action = torch.zeros(env.action_space.shape, device=env.device, dtype=torch.float32)
        if args_cli.action_type == "eef" and idle_action.shape[-1] >= 8:
            idle_action[..., 3] = 1.0
            idle_action[..., 4:7] = 0.0

    env.reset()
    if teleop is not None:
        teleop.reset()

    placement = None
    if args_cli.task_suite == "real_plus" and success_term is not None:
        placement = TubePlacement(env, success_term.params["goals"][0])
    replayed = 0
    succeeded = 0
    failed_demo_ids: list[int] = []
    current_episode_indices = [None] * args_cli.num_envs
    replay_complete = False

    with contextlib.suppress(KeyboardInterrupt), torch.inference_mode():
        while simulation_app.is_running() and not simulation_app.is_exiting():
            env_episode_data_map = {idx: EpisodeData() for idx in range(args_cli.num_envs)}
            first_loop = True
            has_next_action = True
            episode_ended = [False] * args_cli.num_envs

            while has_next_action:
                actions = idle_action.clone()
                has_next_action = False
                frame_indices_for_step = [None] * args_cli.num_envs

                for env_id in range(args_cli.num_envs):
                    env_next_action = env_episode_data_map[env_id].get_next_action()

                    if env_next_action is None:
                        next_episode_index = episode_indices.pop(0) if episode_indices else None

                        if success_term is not None and current_episode_indices[env_id] is not None:
                            is_success = bool(success_term.func(env, **success_term.params)[env_id])
                            if placement is not None:
                                is_success = placement.finish(env_id) and is_success
                            _print_episode_position_debug(
                                env,
                                env_id,
                                args_cli.task_id,
                                current_episode_indices[env_id],
                                is_success,
                                success_term.params.get("goals"),
                                success_term.params.get("objects"),
                            )
                            if is_success:
                                if not episode_ended[env_id]:
                                    output_episode_index = succeeded
                                    succeeded += 1
                                    episode_ended[env_id] = True
                                    if args_cli.dump_data:
                                        env.recorder_manager.set_success_to_episodes(
                                            [env_id], torch.tensor([[True]], dtype=torch.bool, device=env.device)
                                        )
                                        env.recorder_manager.export_episodes([env_id])
                                        env.recorder_manager.reset([env_id])
                                        print(f"💾 Replayed demos HDF5 saved at: {replay_output_file}")
                                    if args_cli.dump_data or args_cli.video or args_cli.save_force_plot:
                                        print(
                                            "[ReplayArtifactID] "
                                            f"merged demo_{current_episode_indices[env_id]} "
                                            f"-> output demo_{output_episode_index}"
                                        )
                                    if args_cli.video:
                                        process_successful_demo_videos(
                                            current_episode_indices[env_id],
                                            video_save_dir,
                                            True,
                                            args_cli.camera_view_list,
                                            save_depth=args_cli.save_depth,
                                            task_suite=args_cli.task_suite,
                                            task_id=args_cli.task_id,
                                            task=env_name,
                                            root_dir_prefix=replay_videos_root,
                                            output_episode_index=output_episode_index,
                                        )
                                        process_successful_tactile_videos(
                                            current_episode_indices[env_id],
                                            tactile_outputs_save_dir,
                                            True,
                                            args_cli.tactile_sensor_list,
                                            tactile_output_type=args_cli.tactile_output_type,
                                            task_suite=args_cli.task_suite,
                                            task_id=args_cli.task_id,
                                            task=env_name,
                                            root_dir_prefix=replay_videos_root,
                                            tactile_output_types=args_cli.tactile_output_types,
                                            output_episode_index=output_episode_index,
                                        )
                                    if env_id == 0:
                                        _save_force_plot_for_episode(
                                            force_viz,
                                            force_plot_dir,
                                            output_episode_index,
                                            "demo",
                                        )
                            elif not episode_ended[env_id]:
                                if current_episode_indices[env_id] is not None:
                                    failed_demo_ids.append(current_episode_indices[env_id])
                                episode_ended[env_id] = True
                                if args_cli.dump_data:
                                    if args_cli.force_export_on_fail:
                                        env.recorder_manager.set_success_to_episodes(
                                            [env_id], torch.tensor([[False]], dtype=torch.bool, device=env.device)
                                        )
                                        env.recorder_manager.export_episodes([env_id])
                                        print(f"[AugmentationDiagnostic] Failed episode saved with success=false: {replay_output_file}")
                                    # Drop failed episode buffers before the next demo starts.
                                    env.recorder_manager.reset([env_id])
                                if args_cli.video and not first_loop and current_episode_indices[env_id] is not None:
                                    process_failed_demo_videos(
                                        current_episode_indices[env_id],
                                        video_save_dir,
                                        True,
                                        args_cli.camera_view_list,
                                        save_depth=args_cli.save_depth,
                                        task_suite=args_cli.task_suite,
                                        task_id=args_cli.task_id,
                                        task=env_name,
                                        root_dir_prefix=replay_videos_root,
                                    )
                                    process_failed_tactile_videos(
                                        current_episode_indices[env_id],
                                        tactile_outputs_save_dir,
                                        True,
                                        args_cli.tactile_sensor_list,
                                        tactile_output_type=args_cli.tactile_output_type,
                                        task_suite=args_cli.task_suite,
                                        task_id=args_cli.task_id,
                                        task=env_name,
                                        root_dir_prefix=replay_videos_root,
                                        tactile_output_types=args_cli.tactile_output_types,
                                    )
                                if env_id == 0:
                                    _save_force_plot_for_episode(
                                        force_viz,
                                        force_plot_dir,
                                        current_episode_indices[env_id],
                                        "failed",
                                    )

                        if next_episode_index is None:
                            current_episode_indices[env_id] = None
                            continue

                        replayed += 1
                        current_episode_indices[env_id] = next_episode_index
                        episode_ended[env_id] = False
                        episode_name = episode_map[next_episode_index]
                        episode_data = ds.load_episode(episode_name, env.device)

                        if args_cli.action_type == "eef":
                            episode_data.data["actions"] = _build_ik_actions(episode_data, env.device)
                        else:
                            episode_data.data["actions"] = _build_joint_actions(episode_data, env.device)
                        if hasattr(episode_data, "next_action_index"):
                            episode_data.next_action_index = 0
                        env_episode_data_map[env_id] = episode_data
                        source_info = read_hdf5_episode_source_info(dataset_file, episode_name)
                        episode_label = build_replay_episode_label(
                            replay_count=replayed,
                            demo_index=next_episode_index,
                            episode_name=episode_name,
                            env_id=env_id,
                            dataset_file=dataset_file,
                            action_shape=tuple(episode_data.data["actions"].shape),
                            source_file=source_info.get("source_file"),
                            source_demo=source_info.get("source_demo"),
                        )
                        print(episode_label)
                        if force_viz is not None and env_id == 0:
                            with contextlib.suppress(Exception):
                                force_viz.reset(episode_label + (" | Xense SDK estimate (equivalent N)" if force_term else ""))
                        display_action_info(
                            episode_data,
                            env_name,
                            dataset_file,
                            env.device,
                            converted_to_task_space=args_cli.action_type == "eef",
                        )

                        env_ids = torch.tensor([env_id], device=env.device)
                        if "initial_state" in episode_data.data:
                            initial_state = episode_data.get_initial_state()
                            env.reset_to(initial_state, env_ids, is_relative=True)
                        else:
                            env.reset(seed=None, env_ids=env_ids)
                            print(f"   → Reset env_{env_id} with scene defaults (episode has no initial_state).")

                        env_next_action = env_episode_data_map[env_id].get_next_action()
                        has_next_action = True
                    else:
                        has_next_action = True

                    actions[env_id] = env_next_action
                    frame_indices_for_step[env_id] = env_episode_data_map[env_id].next_action_index - 1

                if first_loop:
                    first_loop = False
                else:
                    while is_paused:
                        env.sim.render()
                        continue

                if has_next_action:
                    if args_cli.video:
                        for env_id in range(args_cli.num_envs):
                            if current_episode_indices[env_id] is None:
                                continue
                            frame_index = frame_indices_for_step[env_id]
                            if frame_index is None:
                                continue
                            save_tactile_images(
                                env,
                                env_id,
                                current_episode_indices[env_id],
                                frame_index,
                                True,
                                args_cli.tactile_sensor_list,
                                tactile_output_type=args_cli.tactile_output_type,
                                task_suite=args_cli.task_suite,
                                task_id=args_cli.task_id,
                                task=env_name,
                                root_dir_prefix=replay_videos_root,
                                tactile_output_types=args_cli.tactile_output_types,
                            )
                            save_camera_images(
                                env,
                                env_id,
                                current_episode_indices[env_id],
                                frame_index,
                                True,
                                args_cli.camera_view_list,
                                save_depth=args_cli.save_depth,
                                task_suite=args_cli.task_suite,
                                task_id=args_cli.task_id,
                                task=env_name,
                                root_dir_prefix=replay_videos_root,
                            )
                    # Video and HDF5 obs both sample the state before applying this action.
                    if force_viz is not None and frame_indices_for_step[0] is not None:
                        try:
                            sim_lr_xyz = extract_sim_tactile_force_lr_xyz(
                                obs=env.obs_buf, env_id=0,
                                channel="gripper_sdk_force_estimate_N" if force_term else "gripper_net_force",
                            )
                            force_viz.update(
                                sim_lr_xyz=sim_lr_xyz,
                                step_index=frame_indices_for_step[0],
                            )
                        except Exception as exc:
                            print(f"[ReplayTactileForceViz] disabled after update error: {exc}")
                            with contextlib.suppress(Exception):
                                force_viz.close()
                            force_viz = None
                    result = env.step(actions)
                    if placement is not None:
                        obs = result[0] if isinstance(result, (tuple, list)) else result
                        placement.update(env, actions, obs["policy"]["gripper_net_force"], frame_indices_for_step)
                    if args_cli.viz_camera:
                        _update_live_camera_display(env, env_id=0)
                    if args_cli.viz_tactile:
                        _update_live_tactile_display(env, env_id=0)
            replay_complete = True
            break

    if failed_demo_ids:
        key = f"{args_cli.task_suite}_task{args_cli.task_id}"
        write_failure_jsonl(args_cli.output_failure_record_file, key, failed_demo_ids)

    print(f"Finished replaying {replayed} episodes, success={succeeded}, failed={len(failed_demo_ids)}.")
    if force_viz is not None:
        if force_plot_file is not None:
            try:
                force_viz.save(force_plot_file)
                print(f"[ReplayTactileForceViz] saved sim-only tactile force plot to {force_plot_file}")
            except Exception as exc:
                print(f"[ReplayTactileForceViz] failed to save force plot: {exc}")
        with contextlib.suppress(Exception):
            force_viz.close()
    if args_cli.viz_camera:
        with contextlib.suppress(Exception):
            import cv2

            cv2.destroyWindow("Replay Camera: agentview | eye_in_hand")
    if args_cli.viz_tactile:
        with contextlib.suppress(Exception):
            import cv2

            cv2.destroyWindow("Replay Tactile: left | right")
    detach_camera_annotators(env)
    env.close()
    if force_term is not None and replay_output_file and Path(replay_output_file).is_file() and replayed:
        annotate_tactile_forces(replay_output_file, xense_model_path(force_term.params["calibration"]))
    if replay_complete and args_cli.batch_completion_file is not None:
        args_cli.batch_completion_file.touch()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        simulation_app.app.post_quit(1)
        raise
    finally:
        try:
            simulation_app.close()
        except Exception:
            pass
