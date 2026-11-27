# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Replay LIBERO demonstrations or report retention from existing HDF5 files."""

import argparse
import os
import sys
from pathlib import Path

# 确保项目根目录在 sys.path 中，便于在 Isaac/Kit 改变工作目录后仍能导入 `benchmarks.*` 等顶层包。
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# Offline retention analysis.
def _collect_retention_tasks(replayed_demos_dir: Path, task_suites: tuple[str, ...]) -> dict[str, list[Path]]:
    tasks: dict[str, list[Path]] = {}
    for suite in task_suites:
        for path in replayed_demos_dir.glob(f'{suite}_task*_*demo.hdf5'):
            task_id = int(path.name.split('_task')[1].split('_')[0])
            tasks.setdefault(f'{suite}_task{task_id}', []).append(path)
    return tasks


def _infer_demo_steps(demo_group) -> int | None:
    import h5py

    if 'actions' in demo_group:
        ds = demo_group['actions']
        if isinstance(ds, h5py.Dataset) and ds.shape and len(ds.shape) >= 1:
            return int(ds.shape[0])

    if 'obs' not in demo_group:
        return None
    obs = demo_group['obs']

    def _walk(g) -> int | None:
        for k in g.keys():
            item = g[k]
            if isinstance(item, h5py.Dataset):
                if item.shape and len(item.shape) >= 1:
                    return int(item.shape[0])
            elif isinstance(item, h5py.Group):
                out = _walk(item)
                if out is not None:
                    return out
        return None

    return _walk(obs) if isinstance(obs, h5py.Group) else None


def _retention_force_metrics(demo_group) -> dict | None:
    from benchmarks.common.metrics import (
        compute_contact_force_metrics_from_13d,
        compute_contact_force_metrics_from_lr_forces,
    )

    force = demo_group.get('obs/gripper_net_force')
    metrics = None
    if force is not None:
        try:
            values = force[...]
            if values.ndim == 4 and values.shape[1:] == (1, 2, 3):
                values = values[:, 0]
            if values.ndim == 3 and values.shape[1:] == (2, 3):
                values = values.astype('float32')
                metrics = compute_contact_force_metrics_from_lr_forces(values[:, 0], values[:, 1])
        except Exception:
            pass

    actions = demo_group.get('actions')
    if metrics is None and actions is not None:
        try:
            values = actions[...]
            if values.ndim == 2 and values.shape[1] == 13:
                metrics = compute_contact_force_metrics_from_13d(values)
        except Exception:
            pass
    if metrics is None:
        return None
    return {
        'squeeze_mean': float(metrics.squeeze_mean),
        'squeeze_max': float(metrics.squeeze_max),
        'applied_mean': float(metrics.external_norm_mean),
        'applied_max': float(metrics.external_norm_max),
    }


def _analyze_retention(
    replayed_demos_dir: Path,
    task_suites: tuple[str, ...],
    expected_episodes_per_file: int,
    *,
    label: str,
    dataset_kind: str,
    compute_force_metrics: bool,
) -> dict:
    import h5py

    replayed_demos_dir = replayed_demos_dir.resolve()
    task_files = _collect_retention_tasks(replayed_demos_dir, task_suites)
    results = {}
    for key in sorted(task_files.keys()):
        suite_name, task_token = key.split('_task')
        task_id = int(task_token)
        files = task_files[key]

        successes = 0
        max_steps_success = 0
        force_demo_count = 0
        squeeze_mean_sum = 0.0
        squeeze_max_sum = 0.0
        applied_mean_sum = 0.0
        applied_max_sum = 0.0
        for hdf5_path in files:
            with h5py.File(hdf5_path, 'r') as f:
                data_group = f['data']
                demos = [k for k in data_group.keys() if k.startswith('demo_')]
                successes += len(demos)
                for demo_id in demos:
                    demo_group = data_group[demo_id]
                    steps = _infer_demo_steps(demo_group)
                    if steps is not None:
                        max_steps_success = max(max_steps_success, int(steps))
                    if compute_force_metrics:
                        m = _retention_force_metrics(demo_group)
                        if m is not None:
                            force_demo_count += 1
                            squeeze_mean_sum += float(m["squeeze_mean"])
                            squeeze_max_sum += float(m["squeeze_max"])
                            applied_mean_sum += float(m["applied_mean"])
                            applied_max_sum += float(m["applied_max"])

        expected = expected_episodes_per_file * max(len(files), 1)
        ratio = successes / expected if expected > 0 else 0.0

        results[key] = {
            'dataset_kind': dataset_kind,
            'category': label,
            'task_suite': suite_name,
            'task_id': task_id,
            'num_files': len(files),
            'successes': successes,
            'expected': expected,
            'retention_ratio': ratio,
            'max_steps_success': max_steps_success,
            'force_demo_count': force_demo_count,
            'squeeze_mean': (squeeze_mean_sum / force_demo_count) if force_demo_count > 0 else None,
            'squeeze_max': (squeeze_max_sum / force_demo_count) if force_demo_count > 0 else None,
            'applied_mean': (applied_mean_sum / force_demo_count) if force_demo_count > 0 else None,
            'applied_max': (applied_max_sum / force_demo_count) if force_demo_count > 0 else None,
        }

    total_successes = sum(r['successes'] for r in results.values())
    total_expected = sum(r['expected'] for r in results.values())
    overall_ratio = total_successes / total_expected if total_expected > 0 else 0.0
    overall_max_steps = max((r.get('max_steps_success', 0) for r in results.values()), default=0)

    return {
        'dataset_kind': dataset_kind,
        'category': label,
        'replayed_demos_dir': str(replayed_demos_dir),
        'per_task': results,
        'overall': {
            'total_successes': total_successes,
            'total_expected': total_expected,
            'overall_retention_ratio': overall_ratio,
            'overall_max_steps_success': overall_max_steps,
        },
    }


def _compare_retention(results_by_label: dict) -> dict:
    firm = results_by_label['firm']
    gentle = results_by_label['gentle']
    firm_tasks: dict[str, dict] = firm.get('per_task', {})
    gentle_tasks: dict[str, dict] = gentle.get('per_task', {})

    common_keys = sorted(set(firm_tasks.keys()) & set(gentle_tasks.keys()))
    only_firm = sorted(set(firm_tasks.keys()) - set(gentle_tasks.keys()))
    only_gentle = sorted(set(gentle_tasks.keys()) - set(firm_tasks.keys()))

    BOTH_RETENTION_THRESHOLD = 0.2
    SQUEEZE_MEAN_THRESHOLD = 5.0

    both_ge_threshold: list[dict] = []
    cross_50_and_gap: list[dict] = []
    gentle_dominant: list[dict] = []
    firm_dominant: list[dict] = []
    max_gap: dict | None = None
    max_abs_gap = -1.0

    for key in common_keys:
        rf = float(firm_tasks[key].get('retention_ratio', 0.0))
        rg = float(gentle_tasks[key].get('retention_ratio', 0.0))
        sf = firm_tasks[key].get('squeeze_mean')
        sg = gentle_tasks[key].get('squeeze_mean')
        sf_val = float(sf) if sf is not None else None
        sg_val = float(sg) if sg is not None else None
        diff = rg - rf
        absdiff = abs(diff)

        if (
            rf >= BOTH_RETENTION_THRESHOLD
            and rg >= BOTH_RETENTION_THRESHOLD
            and (sf_val is not None and sf_val > SQUEEZE_MEAN_THRESHOLD)
            and (sg_val is not None and sg_val > SQUEEZE_MEAN_THRESHOLD)
        ):
            both_ge_threshold.append(
                {
                    'task': key,
                    'firm': rf,
                    'gentle': rg,
                    'diff(gentle-firm)': diff,
                    'sq_mean_firm': sf_val,
                    'sq_mean_gentle': sg_val,
                }
            )

        if ((rf >= 0.5 and rg <= 0.5) or (rg >= 0.5 and rf <= 0.5)) and absdiff >= 0.1:
            cross_50_and_gap.append({'task': key, 'firm': rf, 'gentle': rg, 'diff(gentle-firm)': diff, 'abs_diff': absdiff})

        if diff >= 0.1:
            gentle_dominant.append({'task': key, 'firm': rf, 'gentle': rg, 'diff(gentle-firm)': diff})
        elif diff <= -0.1:
            firm_dominant.append({'task': key, 'firm': rf, 'gentle': rg, 'diff(gentle-firm)': diff})

        if absdiff > max_abs_gap:
            max_abs_gap = absdiff
            max_gap = {'task': key, 'firm': rf, 'gentle': rg, 'diff(gentle-firm)': diff, 'abs_diff': absdiff}

    both_ge_threshold.sort(key=lambda x: min(x['firm'], x['gentle']), reverse=True)
    cross_50_and_gap.sort(key=lambda x: x['abs_diff'], reverse=True)
    gentle_dominant.sort(key=lambda x: x['diff(gentle-firm)'], reverse=True)
    firm_dominant.sort(key=lambda x: x['diff(gentle-firm)'])

    return {
        'thresholds': {
            'both_gt': BOTH_RETENTION_THRESHOLD,
            'sq_mean_gt': SQUEEZE_MEAN_THRESHOLD,
            'dominant_gap': 0.1,
        },
        'common_task_count': len(common_keys),
        'only_in_firm': only_firm,
        'only_in_gentle': only_gentle,
        'both_retention_gt_0_5': both_ge_threshold,
        'cross_0_5_and_gap_ge_0_1': cross_50_and_gap,
        'max_gap_task': max_gap,
        'gentle_dominant_tasks': gentle_dominant,
        'firm_dominant_tasks': firm_dominant,
    }


def _retention_report(results: dict, expected: int, force_metrics: bool) -> str:
    from io import StringIO

    f = StringIO()
    dataset_kind = results['dataset_kind']
    f.write('Raw Data Retention (replayed_demos)\n')
    if results.get('category'):
        f.write(f'Category: {results["category"]}\n')
    f.write(f'Dataset kind: {results["dataset_kind"]}\n')
    f.write(f'Replayed demos dir: {results["replayed_demos_dir"]}\n')
    f.write(f'Expected episodes per file: {expected}\n\n')
    if force_metrics:
        f.write('Force metrics (mean over demos; contact-only steps; max = top5% mean):\n')
        f.write('  sq_mean=avg squeeze, ap_mean=avg applied force norm, sq_max=top5% squeeze, ap_max=top5% applied\n\n')

    for key in sorted(results['per_task'].keys()):
        r = results['per_task'][key]
        line = (
            f'{key:24s} | files={r["num_files"]:2d} | '
            f'retained={r["successes"]:3d}/{r["expected"]:3d} | '
            f'ratio={r["retention_ratio"]:5.3f} | '
            f'max_steps={r.get("max_steps_success", 0):4d}'
        )
        if force_metrics:
            if r.get("force_demo_count", 0) > 0:
                line += (
                    f' | sq_mean={r.get("squeeze_mean"):6.3f}'
                    f' ap_mean={r.get("applied_mean"):6.3f}'
                    f' sq_max={r.get("squeeze_max"):6.3f}'
                    f' ap_max={r.get("applied_max"):6.3f}'
                    f' (n={int(r.get("force_demo_count", 0))})'
                )
            else:
                line += ' | sq_mean=N/A ap_mean=N/A sq_max=N/A ap_max=N/A'
        f.write(line + "\n")

    overall = results['overall']
    f.write('\nOverall:\n')
    f.write(
        f'  total_retained={overall["total_successes"]}/{overall["total_expected"]} '
        f'(ratio={overall["overall_retention_ratio"]:5.3f})\n'
    )
    f.write(f'  max_steps_success={overall.get("overall_max_steps_success", 0)}\n')
    return f.getvalue()


def _retention_comparison_report(compare: dict, dataset_kind: str) -> str:
    from io import StringIO

    f = StringIO()
    BOTH_RETENTION_THRESHOLD = compare['thresholds']['both_gt']
    SQUEEZE_MEAN_THRESHOLD = compare['thresholds']['sq_mean_gt']
    both_ge_threshold = compare['both_retention_gt_0_5']
    max_gap = compare['max_gap_task']
    cross_50_and_gap = compare['cross_0_5_and_gap_ge_0_1']
    only_firm = compare['only_in_firm']
    only_gentle = compare['only_in_gentle']
    gentle_dominant = compare['gentle_dominant_tasks']
    firm_dominant = compare['firm_dominant_tasks']
    f.write('Cross-category Compare (firm vs gentle)\n')
    f.write(f'Dataset: {dataset_kind}\n')
    f.write(f'Common tasks: {compare["common_task_count"]}\n')
    f.write(f'Only in firm: {len(only_firm)}\n')
    f.write(f'Only in gentle: {len(only_gentle)}\n')
    f.write(
        f'\n(1) firm & gentle retention >= {BOTH_RETENTION_THRESHOLD} '
        f'AND sq_mean > {SQUEEZE_MEAN_THRESHOLD}:\n'
    )
    if both_ge_threshold:
        for item in both_ge_threshold:
            f.write(
                f'  {item["task"]:24s} | firm={item["firm"]:.3f} | gentle={item["gentle"]:.3f} | '
                f'diff={item["diff(gentle-firm)"]:+.3f} | '
                f'sq_mean(firm)={item.get("sq_mean_firm", float("nan")):.3f} '
                f'sq_mean(gentle)={item.get("sq_mean_gentle", float("nan")):.3f}\n'
            )
    else:
        f.write('  (none)\n')
    f.write('\n(2) max retention gap task:\n')
    if max_gap is not None:
        f.write(
            f'  {max_gap["task"]:24s} | firm={max_gap["firm"]:.3f} | gentle={max_gap["gentle"]:.3f} | '
            f'diff={max_gap["diff(gentle-firm)"]:+.3f} | abs={max_gap["abs_diff"]:.3f}\n'
        )
    else:
        f.write('  (none)\n')

    f.write('\n(3) cross 0.5 threshold & gap >= 0.1:\n')
    if cross_50_and_gap:
        for item in cross_50_and_gap:
            f.write(
                f'  {item["task"]:24s} | firm={item["firm"]:.3f} | gentle={item["gentle"]:.3f} | '
                f'diff={item["diff(gentle-firm)"]:+.3f} | abs={item["abs_diff"]:.3f}\n'
            )
    else:
        f.write('  (none)\n')

    f.write('\n(4) dominant tasks (gap >= 0.1):\n')
    f.write(f'  gentle dominant: {len(gentle_dominant)}\n')
    for item in gentle_dominant:
        f.write(
            f'    {item["task"]:24s} | firm={item["firm"]:.3f} | gentle={item["gentle"]:.3f} | '
            f'diff={item["diff(gentle-firm)"]:+.3f}\n'
        )
    f.write(f'  firm dominant:   {len(firm_dominant)}\n')
    for item in firm_dominant:
        f.write(
            f'    {item["task"]:24s} | firm={item["firm"]:.3f} | gentle={item["gentle"]:.3f} | '
            f'diff={item["diff(gentle-firm)"]:+.3f}\n'
        )
    return f.getvalue()


def _write_retention_report(output_dir: Path, basename: str, result: dict, report: str) -> None:
    import json

    (output_dir / f'{basename}.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    (output_dir / f'{basename}.txt').write_text(report, encoding='utf-8')
    print(report)


def _run_retention(args: list[str]) -> None:
    from dataclasses import dataclass
    from typing import Literal

    import tyro

    @dataclass
    class Config:
        """Count retained LIBERO demonstrations and compare firm and gentle replay."""

        dataset_kind: Literal['tabero', 'tabero_force'] | None = None
        task_suites: tuple[str, ...] = ('libero_10', 'libero_spatial', 'libero_goal', 'libero_object')
        expected_episodes_per_file: int = 50
        compute_force_metrics: bool = True
        output_dir: Path | None = None

    cfg = tyro.cli(Config, args=args, prog=f'{Path(sys.argv[0]).name} --retention')
    datasets = _PROJECT_ROOT / 'benchmarks' / 'datasets'
    dataset_kind = cfg.dataset_kind
    if dataset_kind is None:
        available = [name for name in ('tabero', 'tabero_force') if (datasets / name).is_dir()]
        if len(available) != 1:
            raise SystemExit('Specify --dataset-kind tabero or --dataset-kind tabero_force.')
        dataset_kind = available[0]

    dataset_root = datasets / dataset_kind
    category_dirs = {
        category: dataset_root / f'{category}_force' / 'replayed_demos'
        for category in ('firm', 'gentle')
    }
    if not any(path.is_dir() for path in category_dirs.values()):
        raise SystemExit(f'No firm/gentle replayed_demos directories under {dataset_root}.')

    output_dir = (cfg.output_dir or Path('.')).expanduser()
    if output_dir == Path('.'):
        output_dir = dataset_root / 'evaluation_results'
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for category, directory in category_dirs.items():
        if not directory.is_dir():
            print(f'Skipping missing replay directory: {directory}')
            continue
        result = _analyze_retention(
            directory,
            cfg.task_suites,
            cfg.expected_episodes_per_file,
            label=category,
            dataset_kind=dataset_kind,
            compute_force_metrics=cfg.compute_force_metrics,
        )
        results[category] = result
        report = _retention_report(result, cfg.expected_episodes_per_file, cfg.compute_force_metrics)
        _write_retention_report(output_dir, f'raw_data_retention_{category}_{dataset_kind}', result, report)

    if len(results) == 2:
        compare = _compare_retention(results)
        _write_retention_report(
            output_dir,
            f'raw_data_retention_compare_{dataset_kind}',
            {'dataset_kind': dataset_kind, 'compare': compare},
            _retention_comparison_report(compare, dataset_kind),
        )
    print(f'Retention reports: {output_dir.resolve()}')


if __name__ == "__main__" and sys.argv[1:2] == ["--retention"]:
    _run_retention(sys.argv[2:])
    raise SystemExit(0)

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(
    description="Replay demonstrations in Isaac Lab environments.",
    epilog="Use --retention --help to see the offline LIBERO replay retention options.",
)
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to replay episodes.")
parser.add_argument(
    "--task",
    type=str,
    default=None,
    help="Force to use the specified task.",
)
parser.add_argument(
    "--demo_id",
    type=int,
    default=None,
    help=(
        "Replay a single demo/episode id. "
        "Prefer using (task_suite, task_id, demo_id) instead of specifying a single dataset file path."
    ),
)
parser.add_argument(
    "--validate_states",
    action="store_true",
    default=False,
    help=(
        "Validate if the states, if available, match between loaded from datasets and replayed. Only valid if"
        " --num_envs is 1."
    ),
)
parser.add_argument(
    "--enable_pinocchio",
    action="store_true",
    default=False,
    help="Enable Pinocchio.",
)
parser.add_argument(
    "--dump_data", action="store_true", default=False, help="Whether to dump dataset file during demo replay."
)

parser.add_argument(
    "--output_file",
    type=str,
    default=None,
    help="File path to export recorded demos with absolute ee_pose as actions.",
)
parser.add_argument(
    "--task_suite",
    type=str,
    nargs="+",
    default=None,
    help="Task suite(s) to generate dataset for (space-separated), e.g. libero_goal libero_10 libero_spatial libero_object.",
)
parser.add_argument(
    "--task_id",
    type=int,
    nargs="+",
    default=None,
    help=(
        "Task ID to generate dataset for, select from: [416, 425, 443, 461, 470, 480] for xhumanoid, [0-90] for libero."
    ),
)
parser.add_argument(
    "--camera_view_list",
    type=str,
    nargs="+",
    default=None,
    help=(
        "A list of camera views to record videos (e.g., agentview eye_in_hand). "
        "If omitted and --video is set, defaults will be auto-filled."
    ),
)
parser.add_argument(
    "--tactile_sensor_list",
    type=str,
    nargs="+",
    default=None,
    help=(
        "A list of tactile sensors to record videos (e.g., gsmini_left gsmini_right). "
        "If omitted and --video is set in a *Tactile* env, defaults will be auto-filled."
    ),
)
parser.add_argument(
    "--tactile_output_type",
    type=str,
    default="markers_rgb",
    help="The type of tactile output to record videos, select from: [markers_rgb, tactile_rgb].",
)
parser.add_argument("--video", action="store_true", default=False, help="Record videos during demo replay.")
parser.add_argument("--save_depth", action="store_true", default=False, help="Save depth images during demo replay.")
parser.add_argument(
    "--output_failure_record_file",
    type=str,
    default="failure.jsonl",
    help="File path to the failure record file.",
)
parser.add_argument(
    "--recorder_type",
    type=str,
    default=None,
    choices=["7d2", "8d2", "8dp", "7dp", "7dpf"],
    help=(
        "Select recorder type:\n"
        "  7d2:  Axis-angle (3) + Position (3) + Binary Gripper (1)         = 7D\n"
        "  8d2:  Quaternion (4) + Position (3) + Binary Gripper (1)         = 8D\n"
        "  8dp:  Quaternion (4) + Position (3) + Abs Gripper (1)            = 8D\n"
        "  7dp:  Axis-angle (3) + Position (3) + Abs Gripper (1)            = 7D\n"
        "  7dpf: Axis-angle (3) + Position (3) + Abs Gripper (1) + Force(6) = 13D\n"
    ),
)
parser.add_argument(
    "--viz_force_position",
    action="store_true",
    default=False,
    help="Enable online visualization for hybrid force-position control (Hybrid env only).",
)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

libero_config_dir = Path(
    os.environ.get("LIBERO_CONFIG_DIR") or _PROJECT_ROOT / "benchmarks/datasets/libero/config"
).expanduser().resolve()
os.environ["LIBERO_CONFIG_DIR"] = str(libero_config_dir)

# Normalize: treat single task_id as scalar int to keep downstream logic unchanged.
if isinstance(args_cli.task_id, list) and len(args_cli.task_id) == 1:
    args_cli.task_id = int(args_cli.task_id[0])

# Normalize optional lists to avoid None downstream
if args_cli.camera_view_list is None:
    args_cli.camera_view_list = []
if args_cli.tactile_sensor_list is None:
    args_cli.tactile_sensor_list = []

# 默认启用相机以便录制视频/图像
args_cli.enable_cameras = True
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True
    # Auto-fill defaults for UX:
    # - If neither camera views nor tactile sensors are provided, record the default camera views.
    # - If the task is tactile and tactile sensors are not provided, record default GelSight sensors.
    is_tactile_task = bool(args_cli.task) and ("Tactile" in args_cli.task)

    if len(args_cli.camera_view_list) == 0 and len(args_cli.tactile_sensor_list) == 0:
        # NOTE: replay_utils uses env.scene.sensors[f"{view}_cam"], so view names should be like "agentview"/"eye_in_hand".
        args_cli.camera_view_list = ["agentview", "eye_in_hand"]

    if is_tactile_task and len(args_cli.tactile_sensor_list) == 0:
        if "XarmUmi" in (args_cli.task or ""):
            args_cli.tactile_sensor_list = ["xense_left", "xense_right"]
        else:
            args_cli.tactile_sensor_list = ["gsmini_left", "gsmini_right"]

# 兼容旧版行为：如果只指定了 --task_suite 而没有指定 --task_id，则自动遍历该 suite 的所有任务。
# 注意：这里通过子进程逐个 task_id 调用自身脚本，避免在单进程里反复重建 Isaac/Kit 环境导致不稳定。
if args_cli.task_suite is not None and (
    len(args_cli.task_suite) > 1
    or args_cli.task_id is None
    or (isinstance(args_cli.task_id, list) and len(args_cli.task_id) > 0)
):
    import json
    import subprocess

    subset = None
    use_subset = os.environ.get("USE_TABERO_TASKS", "").strip().lower() in {"1", "true", "yes", "y", "on"}
    if args_cli.task_id is None and use_subset:
        subset_path = _PROJECT_ROOT / "benchmarks/datasets/tabero/config/tabero_tasks.json"
        if not subset_path.is_file():
            parser.error(f"USE_TABERO_TASKS requires {subset_path}. Use --task_id to select tasks explicitly.")
        with subset_path.open(encoding="utf-8") as file:
            subset = json.load(file)

    def _infer_task_ids_for_suite(task_suite: str) -> list[int]:
        if task_suite.startswith("libero"):
            cfg_path = libero_config_dir / f"{task_suite}.json"
            if not cfg_path.exists():
                raise FileNotFoundError(f"Cannot find suite config: {cfg_path}")
            with cfg_path.open(encoding="utf-8") as f:
                cfg = json.load(f)
            tasks = cfg.get("tasks", [])
            # Prefer explicit task_id field when present.
            ids = []
            for t in tasks:
                try:
                    ids.append(int(t.get("task_id")))
                except Exception:
                    pass
            if ids:
                all_ids = sorted(set(ids))
            else:
                all_ids = list(range(len(tasks)))

            if subset is not None:
                allowed = {int(task_id) for task_id in subset.get(task_suite, [])}
                return [task_id for task_id in all_ids if task_id in allowed]
            return all_ids
        raise ValueError(
            f"--task_id is required for task_suite='{task_suite}'. "
            "Auto-enumeration currently supports libero_* suites via benchmarks/datasets/libero/config/<suite>.json."
        )

    suites = list(args_cli.task_suite)

    base_args = list(sys.argv[1:])

    def _remove_flag_and_values_until_next_flag(argv: list[str], flag: str) -> list[str]:
        out: list[str] = []
        i = 0
        while i < len(argv):
            if argv[i] == flag:
                i += 1
                while i < len(argv) and not argv[i].startswith("-"):
                    i += 1
                continue
            out.append(argv[i])
            i += 1
        return out

    def _remove_flag_and_one_value(argv: list[str], flag: str) -> list[str]:
        out: list[str] = []
        i = 0
        while i < len(argv):
            if argv[i] == flag:
                i += 2
                continue
            out.append(argv[i])
            i += 1
        return out

    base_args = _remove_flag_and_values_until_next_flag(base_args, "--task_suite")
    base_args = _remove_flag_and_values_until_next_flag(base_args, "--task_id")

    failed: list[tuple[str, int]] = []
    for suite in suites:
        if isinstance(args_cli.task_id, list) and len(args_cli.task_id) > 0:
            task_ids = [int(x) for x in args_cli.task_id]
            print(f"[replay_libero] Will run suite='{suite}' with task_ids={task_ids}")
        elif args_cli.task_id is None:
            task_ids = _infer_task_ids_for_suite(suite)
            print(f"[replay_libero] --task_id not set; will run all tasks in suite '{suite}': {task_ids}")
        else:
            task_ids = [int(args_cli.task_id)]
            print(f"[replay_libero] Will run suite='{suite}' with task_id={task_ids[0]}")

        for tid in task_ids:
            cmd = (
                [sys.executable, str(Path(__file__).resolve())]
                + base_args
                + ["--task_suite", suite, "--task_id", str(tid)]
            )
            print(f"\n[replay_libero] Running suite='{suite}' task_id={tid}: {' '.join(cmd)}")
            r = subprocess.run(cmd, env=os.environ.copy())
            if r.returncode != 0:
                # Isaac Sim / Replicator 在退出阶段偶发 pybind11::error_already_set（常见为 SIGABRT=-6）。
                # 该崩溃通常发生在 episode 已全部回放完成之后；这里将其视为“已完成但退出异常”，不计为任务失败。
                if r.returncode == -6:
                    print(
                        f"[replay_libero] ⚠️ exit=-6 (shutdown crash) for suite='{suite}' task_id={tid}; treat as completed, continue..."
                    )
                    continue
                failed.append((suite, tid))
                print(f"[replay_libero] ⚠️ failed suite='{suite}' task_id={tid} (exit={r.returncode}), continue...")
    if failed:
        raise SystemExit(f"[replay_libero] Some runs failed: {failed}")
    raise SystemExit(0)

# Normalize to a single suite for the rest of the script (single-run mode).
if args_cli.task_suite is not None and isinstance(args_cli.task_suite, list):
    args_cli.task_suite = args_cli.task_suite[0]

# args_cli.headless = True

if args_cli.enable_pinocchio:
    # Import pinocchio before AppLauncher to force the use of the version installed by IsaacLab and not the one installed by Isaac Sim
    # pinocchio is required by the Pink IK controllers and the GR1T2 retargeter
    import pinocchio  # noqa: F401


# launch the simulator
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""
Add configs for dataset generation for various task_suite and task_id,
- supported task_suites: [xhumanoid, libero, etc.]
"""
if args_cli.task_suite is not None:
    from tac_manip.utils.task_configs import setup_task_objects
    from scripts.tools.replay.replay_utils import resolve_input_hdf5

    setup_task_objects(args_cli.task_suite, args_cli.task_id, customized_file_paths=True)
    if args_cli.task_suite.startswith("libero"):
        # 记录模式（dump_data=True）：始终使用 assembled_hdf5 作为「数据源」
        # assembled_hdf5 被视为所有数据的根源，replayed_demos 仅作为回放后重新录制的结果
        if args_cli.dump_data:
            dataset_file, desc = resolve_input_hdf5(
                task=args_cli.task,
                task_suite=args_cli.task_suite,
                task_id=args_cli.task_id,
                prefer='assembled',
            )
            args_cli.dataset_file = dataset_file
            print(f'📊 {desc}')

            # 输出文件（replayed_demos）：
            # - 用户指定 --output_file 最优先
            # - 否则必须设置 OUTPUT_REPLAYED_DEMOS_DIR，并沿用 assembled 的完整文件名（避免丢失 scene/指令信息）
            if args_cli.output_file is None:
                out_dir = os.environ.get("OUTPUT_REPLAYED_DEMOS_DIR", "").strip()
                if not out_dir:
                    raise ValueError(
                        "Missing required env var for recording output: OUTPUT_REPLAYED_DEMOS_DIR\n"
                        "Please set:\n"
                        "  export OUTPUT_REPLAYED_DEMOS_DIR=/path/to/output/replayed_demos"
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
                args_cli.output_file = str(out_dir_path / filename)
            print(f"💾 Output file path: {args_cli.output_file}")
        else:
            # 非记录模式（严格）：只允许从 REPLAYED_DEMOS_DIR 按 (task_suite, task_id) 解析输入
            dataset_file, desc = resolve_input_hdf5(
                task=args_cli.task,
                task_suite=args_cli.task_suite,
                task_id=args_cli.task_id,
                prefer='replayed',
            )
            args_cli.dataset_file = dataset_file
            print(f'📊 {desc}')
    else:
        # Non-libero/custom suites: resolve input HDF5 by (task_suite, task_id) from REPLAYED_DEMOS_DIR.
        # This supports the same UX as Libero for "re-collect with Isaac" workflows.
        dataset_file, desc = resolve_input_hdf5(
            task=args_cli.task,
            task_suite=args_cli.task_suite,
            task_id=args_cli.task_id,
            prefer='replayed',
        )
        args_cli.dataset_file = dataset_file
        print(f'📊 {desc}')

        # 输出文件：
        # - 用户指定 --output_file 最优先
        # - 否则优先使用 OUTPUT_REPLAYED_DEMOS_DIR 作为输出目录，并沿用输入 HDF5 的文件名
        # - 不允许回落到默认路径（严格）
        if args_cli.output_file is None:
            out_dir = os.environ.get("OUTPUT_REPLAYED_DEMOS_DIR", "").strip()
            if out_dir:
                out_dir_path = Path(out_dir).expanduser().resolve()
                out_dir_path.mkdir(parents=True, exist_ok=True)
                src_name = None
                if getattr(args_cli, "dataset_file", None):
                    try:
                        src_name = Path(args_cli.dataset_file).name
                    except Exception:
                        src_name = None
                filename = src_name or "replay_demos.hdf5"
                args_cli.output_file = str(out_dir_path / filename)
            else:
                raise ValueError(
                    "Missing required env var for recording output: OUTPUT_REPLAYED_DEMOS_DIR\n"
                    "Please set:\n"
                    "  export OUTPUT_REPLAYED_DEMOS_DIR=/path/to/output/replayed_demos\n"
                    "Or pass --output_file explicitly."
                )

        print(f"💾 Output file path: {args_cli.output_file}")
else:
    # Strict mode: require task_suite/task_id to resolve input HDF5 for replay/recording.
    # This avoids silently selecting a wrong data source via env fallbacks.
    raise ValueError(
        "Please specify --task_suite and --task_id for replay_libero.py "
        "(--demo_id is optional)."
    )

# Recording note:
# If you want to include finger/gelpad forces in recorded actions (13D), you must use 7dpf recorder.
# For tactile/contact-force replay envs, using 7dp/8dp/7d2/8d2 will record *no* Force(6) in actions.
if args_cli.dump_data and args_cli.task:
    if (
        ("Replay-Camera-ContactForce" in args_cli.task)
        or ("Replay-Camera-Tactile" in args_cli.task)
        or ("Hybrid-" in args_cli.task)
    ):
        if args_cli.recorder_type in ("7dp", "8dp", "7d2", "8d2") or args_cli.recorder_type is None:
            print(
                "⚠️  [Recorder] You are recording in a force-capable env, but recorder_type is not set to 7dpf.\n"
                "    To include current Force(6) (left/right 3D) in recorded actions, use: --recorder_type 7dpf."
            )

"""Rest everything follows."""

import contextlib

import gymnasium as gym
import torch
from isaaclab.devices import Se3Keyboard, Se3KeyboardCfg
from isaaclab.utils.datasets import EpisodeData, HDF5DatasetFileHandler
from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg
from benchmarks.common.metrics import compute_contact_force_metrics_from_lr_forces

if args_cli.enable_pinocchio:
    import isaaclab_tasks.manager_based.manipulation.pick_place  # noqa: F401
    import isaaclab_tasks.manager_based.locomanipulation.pick_place  # noqa: F401

from scripts.tools.common.camera_teardown import detach_camera_annotators
from scripts.tools.replay.replay_utils import (
    build_8d_actions_from_obs,
    compare_states,
    convert_eef_7d_to_8d,
    get_episode_map,
    display_action_info,
    process_failed_demo_videos,
    process_failed_tactile_videos,
    process_successful_demo_videos,
    process_successful_tactile_videos,
    save_camera_images,
    save_tactile_images,
    setup_replay_output_directories,
    write_failure_jsonl,
)
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
from tac_manip.core.recorders import (
    AbsEEFPoseAbsGripperActionStateRecorderManagerCfg,
    AbsEEFPoseAxisAngleAbsGripperActionStateRecorderManagerCfg,
    AbsEEFPoseAxisAngleAbsGripperWithForceActionStateRecorderManagerCfg,
    AbsEEFPoseAxisAngleBinaryGripperActionStateRecorderManagerCfg,
    AbsEEFPoseBinaryGripperActionStateRecorderManagerCfg,
)

is_paused = False


def play_cb():
    global is_paused
    is_paused = False


def pause_cb():
    global is_paused
    is_paused = True


def main():  # noqa: C901
    """Replay episodes loaded from a file."""
    global is_paused

    # Load dataset
    if not getattr(args_cli, "dataset_file", None):
        raise ValueError(
            "Input HDF5 is not set.\n"
            "Strict mode requires:\n"
            "  - For replay (non-dump): export REPLAYED_DEMOS_DIR=... and provide --task_suite/--task_id\n"
            "  - For recording (dump_data): export HDF5_TRAJ_SOURCE_DIR=... and export OUTPUT_REPLAYED_DEMOS_DIR=...\n"
        )
    if not os.path.exists(args_cli.dataset_file):
        raise FileNotFoundError(f"The dataset file {args_cli.dataset_file} does not exist.")

    dataset_file_handler = HDF5DatasetFileHandler()
    dataset_file_handler.open(args_cli.dataset_file)
    env_name = dataset_file_handler.get_env_name()
    episode_count = dataset_file_handler.get_num_episodes()

    if episode_count == 0:
        print("No episodes found in the dataset.")
        exit()

    # Get actual episode indices from episode_map (may be sparse, not necessarily 0,1,2,...)
    episode_map = get_episode_map(dataset_file_handler.get_episode_names())
    
    episode_indices_to_replay = [args_cli.demo_id] if args_cli.demo_id is not None else []
    if len(episode_indices_to_replay) == 0:
        # Get actual episode indices from the dataset instead of using range
        episode_map = get_episode_map(dataset_file_handler.get_episode_names())
        episode_indices_to_replay = sorted(episode_map.keys())
        print(f"Found {len(episode_indices_to_replay)} episodes in dataset:")
        print(f"Episode indices: {episode_indices_to_replay}")
        if len(episode_indices_to_replay) != episode_count:
            print(f"Warning: Duplicate episodes found in the dataset: {episode_indices_to_replay}")
    else:
        episode_map = get_episode_map(dataset_file_handler.get_episode_names())
        print(f"Selected demo_id to replay: {episode_indices_to_replay[0]}")
        # Validate that selected episodes exist in the dataset
        available_episodes = set(episode_map.keys())
        invalid_episodes = [ep for ep in episode_indices_to_replay if ep not in available_episodes]
        if invalid_episodes:
            print(f"Warning: The following selected episodes do not exist in the dataset: {invalid_episodes}")
            print(f"Available episodes: {sorted(available_episodes)}")
            episode_indices_to_replay = [ep for ep in episode_indices_to_replay if ep in available_episodes]

    if args_cli.task is not None:
        env_name = args_cli.task.split(":")[-1]
    if env_name is None:
        raise ValueError("Task/env name was not specified nor found in the dataset.")

    # 视频与触觉输出的根目录前缀（严格）：
    # - 如果启用 --video，则必须设置 OUTPUT_REPLAYED_VIDEOS_DIR
    replay_videos_root = ""
    if args_cli.video:
        replay_videos_root = os.environ.get("OUTPUT_REPLAYED_VIDEOS_DIR", "").strip()
        if not replay_videos_root:
            raise ValueError(
                "Missing required env var for video output: OUTPUT_REPLAYED_VIDEOS_DIR\n"
                "Please set:\n"
                "  export OUTPUT_REPLAYED_VIDEOS_DIR=/path/to/output/video_datasets"
    )

    if args_cli.video:
        video_save_dir, tactile_outputs_save_dir = setup_replay_output_directories(
            True,
            args_cli.tactile_sensor_list,
            args_cli.task_suite,
            args_cli.task_id,
            args_cli.task,
            root_dir_prefix=replay_videos_root,
        )

    num_envs = args_cli.num_envs

    env_cfg = parse_env_cfg(env_name, device=args_cli.device, num_envs=num_envs)

    if args_cli.dump_data:
        # get directory path and file name (without extension) from cli arguments
        if args_cli.output_file:
            output_dir = os.path.dirname(args_cli.output_file)
            output_file_name = os.path.splitext(os.path.basename(args_cli.output_file))[0]
        else:
            raise ValueError(
                "Missing output_file in dump_data mode.\n"
                "Strict mode requires either:\n"
                "  - pass --output_file\n"
                "  - or export OUTPUT_REPLAYED_DEMOS_DIR (the script will auto-derive a filename)"
            )

        # create directory if it does not exist
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

    # parse configuration
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=num_envs)
    env_cfg.env_name = args_cli.task

    # extract success checking function to invoke in the main loop
    success_term = None
    if hasattr(env_cfg.terminations, "success"):
        success_term = env_cfg.terminations.success
        env_cfg.terminations.success = None
    else:
        print(
            "No success termination term was found in the environment."
            " Will not be able to mark recorded demos as successful."
        )

    # modify configuration such that the environment runs indefinitely until
    # the goal is reached or other termination conditions are met
    env_cfg.terminations.time_out = None

    env_cfg.observations.policy.concatenate_terms = False

    if args_cli.dump_data:
        # Select recorder based on type
        if args_cli.recorder_type == "7d2":
            # 7D: Axis-angle (6D) + Binary Gripper (1D)
            env_cfg.recorders = AbsEEFPoseAxisAngleBinaryGripperActionStateRecorderManagerCfg()
        elif args_cli.recorder_type == "7dp":
            # 7D: Axis-angle (6D) + Abs Gripper (1D)
            env_cfg.recorders = AbsEEFPoseAxisAngleAbsGripperActionStateRecorderManagerCfg()
        elif args_cli.recorder_type == "8d2":
            # 8D: Quaternion (7D) + Binary Gripper (1D) - Default legacy custom recorder
            env_cfg.recorders = AbsEEFPoseBinaryGripperActionStateRecorderManagerCfg()
        elif args_cli.recorder_type == "8dp":
            # 8D: Quaternion (7D) + Abs Gripper (1D)
            env_cfg.recorders = AbsEEFPoseAbsGripperActionStateRecorderManagerCfg()
        elif args_cli.recorder_type == "7dpf":
            # 13D: Axis-angle (6D) + Abs Gripper (1D) + Force (6D)
            env_cfg.recorders = AbsEEFPoseAxisAngleAbsGripperWithForceActionStateRecorderManagerCfg()
        else:
            # Default
            env_cfg.recorders = ActionStateRecorderManagerCfg()

        env_cfg.recorders.dataset_export_dir_path = output_dir
        env_cfg.recorders.dataset_filename = output_file_name
        env_cfg.recorders.export_in_record_pre_reset = False

    # -- Setting physics option. -- #
    env_cfg.sim.physx.enable_ccd = True

    # create environment from loaded config
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped

    # 可选：为 Hybrid 环境开启力–位混合调试可视化
    force_viz = None
    if args_cli.viz_force_position and "Isaac-Libero-Franka-Hybrid-" in args_cli.task:
        # 延迟导入 matplotlib 相关依赖，只有真的需要可视化时才导入
        from scripts.tools.common.force_position_debug_viz import ForcePositionDebugVisualizer

        force_viz = ForcePositionDebugVisualizer()

    # 夹爪挤压力的 per-episode / per-task 统计（无论是否打开可视化，都统计）
    fsq_pred_sum = 0.0
    fsq_meas_sum = 0.0
    fsq_count = 0
    succ_squeeze_pred_sum = 0.0
    succ_squeeze_meas_sum = 0.0
    succ_squeeze_count = 0

    def _update_squeeze_stats(debug: dict):
        """在每个 step 更新本 episode 的挤压力统计."""
        nonlocal fsq_pred_sum, fsq_meas_sum, fsq_count
        if not debug:
            return
        f_pred = debug.get("f_sq_pred", None)
        f_meas = debug.get("f_sq_meas", None)
        if f_pred is None or f_meas is None:
            return
        try:
            fsq_pred_sum += float(f_pred)
            fsq_meas_sum += float(f_meas)
            fsq_count += 1
        except Exception:
            pass

    # 7dpf：逐步缓存左右指力，用于在每条成功 demo 后打印「平均夹持力/平均外力」
    # 说明：7dpf 录制到 actions 的 Force(6) 就来自 policy obs 的 gripper_net_force（见 tac_manip/core/recorders）。
    force_l_hist: dict[int, list[torch.Tensor]] = {}
    force_r_hist: dict[int, list[torch.Tensor]] = {}

    def _append_force_histories() -> None:
        """Append current finger forces (if available) into per-env histories."""
        if args_cli.recorder_type != '7dpf':
            return
        try:
            obs = env.obs_buf.get('policy', {})
            gnf = obs.get('gripper_net_force', None)
            if gnf is None:
                return
            # Shape: (N, history_len, 2, 3) -> take most recent index 0
            cur = gnf[:, 0, :, :]  # (N, 2, 3)
            for env_id in range(int(cur.shape[0])):
                force_l_hist.setdefault(env_id, []).append(cur[env_id, 0, :].detach().cpu())
                force_r_hist.setdefault(env_id, []).append(cur[env_id, 1, :].detach().cpu())
        except Exception:
            # force stats should never break replay/recording
            return

    teleop_interface = Se3Keyboard(Se3KeyboardCfg(pos_sensitivity=0.1, rot_sensitivity=0.1))
    teleop_interface.add_callback("N", play_cb)
    teleop_interface.add_callback("B", pause_cb)
    print('Press "B" to pause and "N" to resume the replayed actions.')

    # Determine if state validation should be conducted
    state_validation_enabled = False
    if args_cli.validate_states and num_envs == 1:
        state_validation_enabled = True
    elif args_cli.validate_states and num_envs > 1:
        print("Warning: State validation is only supported with a single environment. Skipping state validation.")

    # Get idle action (idle actions are applied to envs without next action)
    if hasattr(env_cfg, "idle_action"):
        idle_action = env_cfg.idle_action.repeat(num_envs, 1)
    else:
        idle_action = torch.zeros(env.action_space.shape)

        # For abs eef_space actions with quaternions, we need to initialize quaternion part to identity
        # Check if this is an eef_space action with quaternions
        action_dim = env.action_space.shape[-1]
        is_eef_space = "IK" in args_cli.task or "RmpFlow" in args_cli.task
        if is_eef_space and action_dim >= 8:  # Common Abs eef_space dimensions
            # Initialize quaternion part (indices 3:7) to identity quaternion [1, 0, 0, 0]
            idle_action[..., 3] = 1.0  # w component
            idle_action[..., 4:7] = 0.0  # x, y, z components

    # reset before starting
    env.reset()
    teleop_interface.reset()

    # simulate environment -- run everything in inference mode
    # episode_map already created earlier (line 229)
    replayed_episode_count = 0
    recorded_episode_count = 0

    # Track current episode indices for each environment
    current_episode_indices = [None] * num_envs

    # Track failed demo IDs
    failed_demo_ids = []

    with contextlib.suppress(KeyboardInterrupt) and torch.inference_mode():
        while simulation_app.is_running() and not simulation_app.is_exiting():
            env_episode_data_map = {index: EpisodeData() for index in range(num_envs)}
            first_loop = True
            has_next_action = True
            episode_ended = [False] * num_envs
            while has_next_action:
                # initialize actions with idle action so those without next action will not move
                actions = idle_action

                has_next_action = False
                for env_id in range(num_envs):
                    env_next_action = env_episode_data_map[env_id].get_next_action()
                    if env_next_action is None:
                        next_episode_index = None
                        if episode_indices_to_replay:
                            next_episode_index = episode_indices_to_replay.pop(0)
                            episode_ended[env_id] = False
                        else:
                            next_episode_index = None

                        # check if the episode is successful after the whole episode_data is evaluated, and episode not ended, which means we have next_episode to play for this env
                        if success_term is not None and current_episode_indices[env_id] is not None:
                            if (
                                bool(success_term.func(env, **success_term.params)[env_id])
                                and not episode_ended[env_id]
                            ):
                                recorded_episode_count += 1
                                plural_trailing_s = "s" if recorded_episode_count > 1 else ""
                                episode_ended[env_id] = True
                                if args_cli.dump_data:
                                    print(f"📝 Dumping data for env {env_id} (demo_id: {current_episode_indices[env_id]})...")

                                    # 标记 episode 成功并导出到 HDF5（replayed_demos）
                                    env.recorder_manager.set_success_to_episodes(
                                        [env_id], torch.tensor([[True]], dtype=torch.bool, device=env.device)
                                    )
                                    env.recorder_manager.export_episodes([env_id])
                                    env.recorder_manager.reset([env_id])

                                    # 计算并打印轨迹 HDF5 文件路径（与 REPLAYED_DEMOS_PATH / --output_file 一致）
                                    if args_cli.output_file:
                                        replay_hdf5_path = args_cli.output_file
                                    else:
                                        raise ValueError("Internal error: output_file must be set in dump_data mode.")

                                    print(
                                        f"💾 Replayed demos HDF5 saved at: {replay_hdf5_path} "
                                        f"(total dumped {recorded_episode_count} episode{plural_trailing_s})."
                                    )

                                    # 7dpf：在每条成功 demo 后打印平均夹持力/平均外力（基于 gripper_net_force）
                                    if args_cli.recorder_type == '7dpf':
                                        try:
                                            fL_list = force_l_hist.get(env_id, [])
                                            fR_list = force_r_hist.get(env_id, [])
                                            if fL_list and fR_list and len(fL_list) == len(fR_list):
                                                fL = torch.stack(fL_list, dim=0)  # (T, 3)
                                                fR = torch.stack(fR_list, dim=0)  # (T, 3)
                                                m = compute_contact_force_metrics_from_lr_forces(fL, fR)
                                                print(
                                                    f"[7dpf-Forces] Episode #{current_episode_indices[env_id]} "
                                                    f"squeeze_mean={m.squeeze_mean:.4f}, "
                                                    f"external_mean={m.external_norm_mean:.4f}"
                                                )
                                        except Exception:
                                            pass
                                        finally:
                                            force_l_hist[env_id] = []
                                            force_r_hist[env_id] = []
                                else:
                                    print(
                                        f"Successfully replayed {recorded_episode_count} episode{plural_trailing_s} out"
                                        f" of {replayed_episode_count} demos."
                                    )
                                    if args_cli.recorder_type == '7dpf':
                                        force_l_hist[env_id] = []
                                        force_r_hist[env_id] = []
                                # 仅在成功 episode 时，输出整集挤压力均值（env0）并累积到 task 级别
                                if env_id == 0 and current_episode_indices[env_id] is not None:
                                    if fsq_count > 0:
                                        avg_pred = fsq_pred_sum / fsq_count
                                        avg_meas = fsq_meas_sum / fsq_count
                                        succ_squeeze_pred_sum += avg_pred
                                        succ_squeeze_meas_sum += avg_meas
                                        succ_squeeze_count += 1
                                        print(
                                            f"[Hybrid] Episode #{current_episode_indices[env_id]} "
                                            f"avg squeeze_pred={avg_pred:.4f}, squeeze_meas={avg_meas:.4f}"
                                        )

                                    # 重置本 episode 统计
                                    fsq_pred_sum = fsq_meas_sum = 0.0
                                    fsq_count = 0
                                # 成功 episode 也重置可视化
                                if force_viz is not None and env_id == 0:
                                    try:
                                        force_viz.reset()
                                    except Exception:
                                        pass
                                # if video is enabled, encode image sequence to video to save space
                                if args_cli.video:
                                    process_successful_demo_videos(
                                        current_episode_indices[env_id],
                                        video_save_dir,
                                        True,
                                        args_cli.camera_view_list,
                                        save_depth=args_cli.save_depth,
                                        task_suite=args_cli.task_suite,
                                        task_id=args_cli.task_id,
                                        task=args_cli.task,
                                        root_dir_prefix=replay_videos_root,
                                    )
                                    process_successful_tactile_videos(
                                        current_episode_indices[env_id],
                                        tactile_outputs_save_dir,
                                        True,
                                        args_cli.tactile_sensor_list,
                                        tactile_output_type=args_cli.tactile_output_type,
                                        task_suite=args_cli.task_suite,
                                        task_id=args_cli.task_id,
                                        task=args_cli.task,
                                        root_dir_prefix=replay_videos_root,
                                    )
                            else:
                                # if not successful, add to failed demo IDs list
                                if current_episode_indices[env_id] is not None:
                                    failed_demo_ids.append(current_episode_indices[env_id])
                                    if args_cli.dump_data:
                                        print(f"⚠️  Replay failed for demo {current_episode_indices[env_id]}, skipping data dump.")
                                # 失败 episode：只重置 per-episode 统计与可视化，不打印均值
                                if env_id == 0:
                                    fsq_pred_sum = fsq_meas_sum = 0.0
                                    fsq_count = 0
                                    if force_viz is not None:
                                        try:
                                            force_viz.reset()
                                        except Exception:
                                            pass

                                # 失败时也清空 7dpf 力缓存
                                if args_cli.recorder_type == '7dpf':
                                    force_l_hist[env_id] = []
                                    force_r_hist[env_id] = []

                                # if not successful, rename the generated_images folder from demo_id to failed_id
                                if args_cli.video and not first_loop and current_episode_indices[env_id] is not None:
                                    process_failed_demo_videos(
                                        current_episode_indices[env_id],
                                        video_save_dir,
                                        True,
                                        args_cli.camera_view_list,
                                        save_depth=args_cli.save_depth,
                                        task_suite=args_cli.task_suite,
                                        task_id=args_cli.task_id,
                                        task=args_cli.task,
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
                                        task=args_cli.task,
                                        root_dir_prefix=replay_videos_root,
                                    )

                        if next_episode_index is not None:
                            replayed_episode_count += 1
                            current_episode_indices[env_id] = next_episode_index
                            print(f"{replayed_episode_count :4}: Loading #{next_episode_index} episode to env_{env_id}")
                            episode_data = dataset_file_handler.load_episode(
                                episode_map[next_episode_index], env.device
                            )
                            # xarm_umi IK + assembled: actions are joint-space; use obs (eef_pose + gripper_pos) → 8D
                            if args_cli.task == "Isaac-Libero-XarmUmi-IK-Camera-Tactile-v0":
                                actions_8d = build_8d_actions_from_obs(episode_data, env.device)
                                if actions_8d is not None:
                                    episode_data.data["actions"] = actions_8d
                                    if hasattr(episode_data, "next_action_index"):
                                        episode_data.next_action_index = 0
                            env_episode_data_map[env_id] = episode_data

                            # Display action information based on environment type and data source
                            display_action_info(
                                episode_data,
                                args_cli.task,
                                args_cli.dataset_file,
                                env.device,
                            )

                            # 每个新 episode 开始时重置力–位可视化的时间轴与曲线
                            if force_viz is not None and env_id == 0:
                                try:
                                    force_viz.reset()
                                except Exception:
                                    pass

                            # check if initial_state exists
                            if "initial_state" in episode_data.data:
                                # Set initial state for the new episode
                                initial_state = episode_data.get_initial_state()
                                env.reset_to(initial_state, torch.tensor([env_id], device=env.device), is_relative=True)

                            # Get the first action for the new episode
                            env_next_action = env_episode_data_map[env_id].get_next_action()
                            has_next_action = True
                        else:
                            continue
                    else:
                        has_next_action = True

                    # xarm_umi IK: env expects 8D. If still 7D (e.g. replayed 7D source), convert to 8D.
                    if (
                        args_cli.task == "Isaac-Libero-XarmUmi-IK-Camera-Tactile-v0"
                        and env_next_action is not None
                        and env_next_action.shape[-1] == 7
                    ):
                        env_next_action = convert_eef_7d_to_8d(env_next_action)
                    actions[env_id] = env_next_action

                if first_loop:
                    first_loop = False
                else:
                    while is_paused:
                        env.sim.render()
                        continue

                if has_next_action:  # Apply actions only if get value from hdf5 file
                    # -- save images during replay -- #
                    if args_cli.video:
                        for env_id in range(num_envs):
                            if current_episode_indices[env_id] is not None:
                                frame_index = env_episode_data_map[env_id].next_action_index - 1
                                # tactile frames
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
                                    task=args_cli.task,
                                    root_dir_prefix=replay_videos_root,
                                )
                                # camera frames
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
                                    task=args_cli.task,
                                    root_dir_prefix=replay_videos_root,
                                )

                    # apply actions
                    env.step(actions)

                    # 更新力–位混合调试可视化 / 统计挤压力（仅 Hybrid 的 arm_action 提供 debug_info）
                    try:
                        term = env.action_manager.get_term("arm_action")
                        debug = getattr(term, "debug_info", None)
                    except Exception:
                        debug = None

                    if debug:
                        _update_squeeze_stats(debug)
                        if force_viz is not None and num_envs == 1:
                            try:
                                force_viz.update(debug)
                            except Exception:
                                # 调试可视化不应影响正常重放流程
                                pass

                    # 7dpf：缓存当前 step 的左右指力（用于 episode 结束后打印均值）
                    _append_force_histories()

                if state_validation_enabled:
                    state_from_dataset = env_episode_data_map[0].get_next_state()
                    if state_from_dataset is not None:
                        print(
                            f"Validating states at action-index: {env_episode_data_map[0].next_state_index - 1 :4}",
                            end="",
                        )
                        current_runtime_state = env.scene.get_state(is_relative=True)
                        states_matched, comparison_log = compare_states(state_from_dataset, current_runtime_state, 0)
                        if states_matched:
                            print("\t- matched.")
                        else:
                            print("\t- mismatched.")
                            print(comparison_log)

            break

    # Write failed demo IDs to failure.json file
    if failed_demo_ids:
        if args_cli.task_suite is not None:
            key = f"{args_cli.task_suite}_task{args_cli.task_id}"
        else:
            key = args_cli.task
        write_failure_jsonl(args_cli.output_failure_record_file, key, failed_demo_ids)

    # Close environment after replay in complete
    plural_trailing_s = "s" if replayed_episode_count > 1 else ""
    print(f"Finished replaying {replayed_episode_count} episode{plural_trailing_s}.")

    # 输出 task 级（所有成功 episode）的平均挤压力，供 run_data_evaluations 解析使用
    if succ_squeeze_count > 0:
        task_avg_pred = succ_squeeze_pred_sum / succ_squeeze_count
        task_avg_meas = succ_squeeze_meas_sum / succ_squeeze_count
        print(
            f"[Hybrid] Task avg squeeze_pred={task_avg_pred:.4f}, "
            f"squeeze_meas={task_avg_meas:.4f} over {succ_squeeze_count} successes"
        )
    detach_camera_annotators(env)
    try:
        env.close()
    except Exception:
        pass

    if force_viz is not None:
        force_viz.close()

    # IsaacSim/Replicator 在退出清理阶段偶发崩溃（tiled_camera.__del__ -> weakref 失效）。
    # 若你只关心“数据已落盘”，可用该开关直接绕过清理阶段，避免 core dump。
    if os.environ.get("ISAAC_FAST_EXIT", "").strip().lower() in ("1", "true", "yes", "y", "on"):
        os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            simulation_app.close()
        except Exception:
            pass
