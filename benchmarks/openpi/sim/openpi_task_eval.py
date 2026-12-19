# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run batch OpenPI policy evaluations in Isaac Lab."""

import json
import math
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional, TextIO

import tyro

# 确保项目根目录在 sys.path 中，使得在不同运行方式下都能导入 `scripts.tools`。
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from benchmarks.common.metrics import compute_topk_mean, is_stable_closed_gripper
from benchmarks.common.tactile_image_layout import canonical_tactile_image_layout
from benchmarks.common.pick_and_place_force_alignment import FORCE_ALIGNMENT_PICK_AND_PLACE
from benchmarks.openpi import SIM_RESULTS_DIR


REALWORD_PROFILE = "realword"
LIBERO_PROFILE = "libero"
DEFAULT_OPENPI_SCRIPT = "benchmarks/openpi/sim/openpi_inference_client.py"
PICK_AND_PLACE_CONFIG = _PROJECT_ROOT / "benchmarks/datasets/realworld/config/pick_and_place.json"
with PICK_AND_PLACE_CONFIG.open(encoding="utf-8") as config_file:
    _pick_and_place_config = json.load(config_file)
REALWORLD_TASK_SUITE = _pick_and_place_config["task_suite_name"]
REALWORD_INSTRUCTIONS = {
    task["task_id"]: task["language_instruction"] for task in _pick_and_place_config["tasks"]
}
REALWORD_SCENE_TASK_IDS = {task_id: task_id for task_id in REALWORD_INSTRUCTIONS}


def _load_tabero_task_subset(workspace_root: Path) -> dict[str, list[int]]:
    """Load Tabero task subset mapping from JSON.

    Expected path:
      benchmarks/datasets/tabero/config/tabero_tasks.json
    """
    path = workspace_root / "benchmarks" / "datasets" / "tabero" / "config" / "tabero_tasks.json"
    if not path.exists():
        return {}
    try:
        with open(path, "r") as f:
            data = json.load(f)
        # Normalize values to list[int]
        out: dict[str, list[int]] = {}
        if isinstance(data, dict):
            for k, v in data.items():
                if isinstance(k, str) and isinstance(v, list):
                    out[k] = [int(x) for x in v]
        return out
    except Exception:
        return {}


def _has_task_hdf5(folder: Path, suite: str, task_id: int) -> bool:
    return any(file.is_file() for file in folder.glob(f"{suite}_task{task_id}_*_demo.hdf5"))


def get_task_suites_and_tasks(evaluation_profile: str = REALWORD_PROFILE) -> dict[str, list[int]]:
    """Get all available task suites and their task IDs."""
    if evaluation_profile == REALWORD_PROFILE:
        return {REALWORLD_TASK_SUITE: list(REALWORD_INSTRUCTIONS)}
    if evaluation_profile == LIBERO_PROFILE:
        return {
            "libero_10": list(range(10)),
            "libero_spatial": list(range(10)),
            "libero_object": list(range(10)),
            "libero_goal": list(range(10)),
        }
    raise ValueError(f"Unknown evaluation profile: {evaluation_profile}")


def get_task_name_and_instruction(
    task_suite: str,
    task_id: int,
    config_base_path: Path,
    evaluation_profile: str = REALWORD_PROFILE,
) -> tuple[str, str]:
    """Get task name and language instruction from config file."""
    if evaluation_profile == REALWORD_PROFILE:
        if task_suite != REALWORLD_TASK_SUITE or task_id not in REALWORD_INSTRUCTIONS:
            raise ValueError(f"Invalid realword semantic task id: {task_id}")
        return f"realword_task_{task_id}", REALWORD_INSTRUCTIONS[task_id]

    config_path = config_base_path / f"{task_suite}.json"
    if not config_path.exists():
        return f"task_{task_id}", f"Task {task_id}"

    with open(config_path) as f:
        config = json.load(f)

    for task in config["tasks"]:
        if task["task_id"] == task_id:
            return task["task_name"], task["language_instruction"]

    return f"task_{task_id}", f"Task {task_id}"


@dataclass
class EvaluationConfig:
    """Configuration for running task evaluations."""

    policy_model: str = "openpi"
    control_mode: Optional[str] = None
    # realword is the default. Pass --evaluation-profile libero for Libero suites.
    evaluation_profile: str = REALWORD_PROFILE
    # Profile-aware defaults: realword -> realworld; libero -> libero.
    task_domain: Optional[str] = None
    # OpenPI tactile 消融：透传到 openpi client 的 `--abs7d`
    # （tactile 观测/模型分支不变，但动作按绝对 7D 执行，补 0 到 13D，并关闭 pos_kp/squeeze_kp 修正）
    abs7d: bool = False
    # 任务环境 ID：
    # - 默认留空：由 `benchmarks/openpi/sim/openpi_inference_client.py` 根据 control_mode 自动选择：
    #   * diffik  -> Isaac-Libero-Franka-IK-v0
    #   * osc     -> Isaac-Libero-Franka-OscPose-v0
    #   * hybrid  -> Isaac-Libero-Franka-Hybrid-ContactForce-v0      (13D 力–位混合控制 + contact forces)
    #   * hybrid_tactile -> Isaac-Libero-Franka-Hybrid-Tactile-v0     (13D 力–位混合控制 + 触觉)
    # - 如需自定义环境，可通过 CLI 显式传入 `--task xxx`。
    task: str = ""

    server_host: str = "127.0.1.1"
    server_port: int = 8000

    # Omitted: 50 for the legacy Libero evaluator, 20 for realword.
    num_total_experiments: Optional[int] = None
    num_success_steps: int = 8
    max_inference_steps: int = 80
    replan_steps: int = 10
    # OpenPI simulation: same env-step budget, RPC runs in a background worker.
    inference_mode: str = "async"
    async_min_sim_steps: int = 5
    async_startup_timeout_sec: float = 600.0
    async_timeout_sec: float = 30.0

    camera_names: tuple[str, ...] = ("agentview_cam", "eye_in_hand_cam")
    target_image_size: tuple[int, int, int] = (224, 224, 3)
    num_steps_wait: int = 5

    task_suites: tuple[str, ...] = ()
    task_ids: tuple[int, ...] = ()

    hdf5_folder: Optional[Path] = None
    data_root: Optional[Path] = None
    hdf5_folder_path: Optional[str] = None
    config_path: Optional[Path] = None

    output_dir: Path = SIM_RESULTS_DIR / "batch"
    output_format: str = "both"

    headless: bool = True
    visualize: bool = False
    randomize_light: bool = False
    debug_mode: Optional[int] = None
    # Optional: override OpenPI client's debug output root (e.g., for debug_mode=6 captures).
    # If empty, the OpenPI client writes debug artifacts beside each task result.
    debug_path: str = ""
    seed: int = 11

    openpi_script: str = DEFAULT_OPENPI_SCRIPT
    gr00t_script: str = "benchmarks/gr00t/gr00t_inference_client.py"
    tactile_backend: str = field(default_factory=lambda: os.getenv("TACTILE_BACKEND", "xensim"))
    tactile_output_type: str = "tactile_rgb"
    tactile_image_layout: str = "mosaic_4x4"
    # Auto enables Pick and Place force alignment for OpenPI hybrid simulation.
    force_alignment: Optional[str] = "auto"

    # 是否使用 Tabero 任务子集（True: 只评估 Tabero 固定列表中的任务；False: 使用原版 Libero 全任务）
    use_tabero_tasks: bool = False

    # Tabero-style prompt rewrite (adverb augmentation). Passed through to OpenPI client.
    prompt_adverb: str = ""
    # 与 convert_libero_to_lerobot.py --profile tabero 保持一致：strong_adverbs=("firmly","tightly"), soft_adverbs=("gently","softly")
    # 这里作为评估侧的默认候选集合（OpenPI 侧会确定性选择其中一个并决定 prefix/suffix 风格）。
    prompt_adverbs: tuple[str, ...] = ("firmly", "tightly", "gently", "softly")
    prompt_seed: int = 0

    # If True, only evaluate tasks that have matching HDF5 files under hdf5_folder
    # (pattern: <suite>_task<id>_*_demo.hdf5). Useful when you must rely on assembled HDF5 for scene setup.
    require_hdf5: bool = False


def resolve_evaluation_config(config: EvaluationConfig) -> EvaluationConfig:
    """Fill profile-specific defaults while preserving explicit CLI values."""

    if config.evaluation_profile not in (REALWORD_PROFILE, LIBERO_PROFILE):
        raise ValueError(f"Unknown evaluation profile: {config.evaluation_profile}")
    if config.control_mode is None:
        config.control_mode = "hybrid_tactile" if config.evaluation_profile == REALWORD_PROFILE else "diffik"
    if config.task_domain is None:
        config.task_domain = "realworld" if config.evaluation_profile == REALWORD_PROFILE else "libero"
    if config.force_alignment == "auto":
        config.force_alignment = (
            FORCE_ALIGNMENT_PICK_AND_PLACE
            if config.evaluation_profile == REALWORD_PROFILE
            and config.task_domain == "realworld"
            and config.policy_model == "openpi"
            and config.control_mode in {"hybrid", "hybrid_tactile"}
            and not config.abs7d
            else None
        )
    elif config.force_alignment == "none":
        config.force_alignment = None
    if config.debug_mode is None:
        config.debug_mode = 6 if config.evaluation_profile == REALWORD_PROFILE else 0
    config.tactile_image_layout = canonical_tactile_image_layout(config.tactile_image_layout)
    return config


def get_effective_num_total_experiments(config: EvaluationConfig) -> int:
    """Resolve the profile-specific experiment count without changing legacy defaults."""
    if config.num_total_experiments is not None:
        return config.num_total_experiments
    return 20 if config.evaluation_profile == REALWORD_PROFILE else 50


def validate_evaluation_config(config: EvaluationConfig) -> None:
    """Validate profile constraints before any simulation child is launched."""
    resolve_evaluation_config(config)
    if get_effective_num_total_experiments(config) <= 0:
        raise ValueError("num_total_experiments must be positive")
    if config.policy_model == "openpi":
        if config.inference_mode not in {"sync", "async"}:
            raise ValueError("inference_mode must be sync or async")
        if config.replan_steps < 1 or config.max_inference_steps < 1:
            raise ValueError("replan_steps and max_inference_steps must be positive")
        if config.inference_mode == "async":
            if os.environ.get("USE_RELATIVE_MODE", "false").strip().lower() in {"true", "1"}:
                raise ValueError("Async simulation inference requires absolute pose control (USE_RELATIVE_MODE=False)")
            if config.async_min_sim_steps < 1:
                raise ValueError("async_min_sim_steps must be positive")
            for value in (config.async_startup_timeout_sec, config.async_timeout_sec):
                if not math.isfinite(value) or value <= 0:
                    raise ValueError("Async timeouts must be finite and positive")
    if config.force_alignment is not None:
        if config.force_alignment != FORCE_ALIGNMENT_PICK_AND_PLACE:
            raise ValueError(
                f"Unknown --force-alignment mode: {config.force_alignment!r}; "
                f"expected {FORCE_ALIGNMENT_PICK_AND_PLACE!r}"
            )
        if config.evaluation_profile != REALWORD_PROFILE or config.task_domain != "realworld":
            raise ValueError("--force-alignment requires the Pick and Place simulation profile")
        if config.policy_model != "openpi":
            raise ValueError("--force-alignment is only supported for policy_model='openpi'")
        if config.abs7d:
            raise ValueError("--force-alignment cannot be combined with --abs7d")
        if config.control_mode not in {"hybrid", "hybrid_tactile"}:
            raise ValueError("--force-alignment requires hybrid or hybrid_tactile control")


def should_collect_mode6_artifacts(config: EvaluationConfig) -> bool:
    """Return whether the selected effective debug mode produces mode 6 artifacts."""

    resolve_evaluation_config(config)
    return config.debug_mode == 6


def select_task_suites(config: EvaluationConfig) -> dict[str, list[int]]:
    """Apply suite and task-id filters while preserving legacy Libero selection."""
    all_task_suites = get_task_suites_and_tasks(config.evaluation_profile)
    if config.task_suites:
        task_suites = {key: value for key, value in all_task_suites.items() if key in config.task_suites}
    else:
        task_suites = {key: list(value) for key, value in all_task_suites.items()}

    if config.evaluation_profile == REALWORD_PROFILE and config.task_ids:
        invalid_ids = sorted(set(config.task_ids) - set(REALWORD_INSTRUCTIONS))
        if invalid_ids:
            raise ValueError(f"Invalid realword semantic task ids: {invalid_ids}")
    if config.task_ids:
        for suite in task_suites:
            task_suites[suite] = [task_id for task_id in task_suites[suite] if task_id in config.task_ids]
    return task_suites


def build_subprocess_env(
    config: EvaluationConfig,
    workspace_root: Path,
    base_env: Optional[dict[str, str]] = None,
) -> dict[str, str]:
    """Use this checkout and the selected tactile backend for RealWorld tasks."""
    env = dict(os.environ if base_env is None else base_env)
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("USE_RELATIVE_MODE", "False")
    resolve_evaluation_config(config)
    if config.task_domain == "realworld":
        env["TACTILE_BACKEND"] = config.tactile_backend
        checkout_source = str(workspace_root / "source" / "tac_manip")
        old_pythonpath = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = os.pathsep.join(part for part in (checkout_source, old_pythonpath) if part)
    return env


def build_command(
    config: EvaluationConfig,
    task_suite: str,
    task_id: int,
    *,
    run_timestamp: Optional[str] = None,
    result_path: Optional[Path] = None,
) -> list[str]:
    """Build command line arguments for subprocess."""
    validate_evaluation_config(config)
    realword_profile = config.evaluation_profile == REALWORD_PROFILE
    if realword_profile:
        if task_suite != REALWORLD_TASK_SUITE or task_id not in REALWORD_INSTRUCTIONS:
            raise ValueError(f"Invalid realword semantic task id: {task_id}")
    python_script = config.openpi_script if config.policy_model == "openpi" else config.gr00t_script
    # Per-suite inference step policy (user request):
    # - libero_10:      max_inference_steps = 80
    # - libero_goal/spatial/object: max_inference_steps = 50
    if task_suite == "libero_10":
        max_inference_steps = 50
    elif task_suite in ("libero_goal", "libero_spatial", "libero_object"):
        max_inference_steps = 30
    else:
        max_inference_steps = config.max_inference_steps

    cmd = [
        sys.executable, python_script,
        "--server_host", config.server_host,
        "--server_port", str(config.server_port),
        "--num_total_experiments", str(get_effective_num_total_experiments(config)),
        "--num_success_steps", str(config.num_success_steps),
        "--max_inference_steps", str(max_inference_steps),
        "--task_suite", task_suite,
        "--task_id", str(REALWORD_SCENE_TASK_IDS[task_id] if realword_profile else task_id),
        "--seed", str(config.seed),
    ]

    if config.policy_model == "openpi":
        if result_path is not None:
            cmd.extend(["--eval_result_path", str(result_path)])
        cmd.extend([
            "--control_mode", config.control_mode,
            "--replan_steps", str(config.replan_steps),
            "--inference_mode", config.inference_mode,
            "--async_min_sim_steps", str(config.async_min_sim_steps),
            "--async_startup_timeout_sec", str(config.async_startup_timeout_sec),
            "--async_timeout_sec", str(config.async_timeout_sec),
            "--camera_names"] + list(config.camera_names) + [
            "--target_image_size"] + [str(x) for x in config.target_image_size] + [
            "--num_steps_wait", str(config.num_steps_wait),
        ])
        cmd.extend(["--task_domain", config.task_domain])
        cmd.extend(["--tactile_output_type", config.tactile_output_type])
        cmd.extend(["--tactile_image_layout", config.tactile_image_layout])
        if config.randomize_light:
            cmd.append("--randomize_light")
        if config.abs7d:
            cmd.append("--abs7d")
        if config.task:
            cmd.extend(["--task", config.task])
        if realword_profile:
            cmd.extend(
                [
                    "--language_instruction", REALWORD_INSTRUCTIONS[task_id],
                ]
            )
            if config.force_alignment is not None:
                cmd.extend(
                    [
                        "--force_alignment",
                        config.force_alignment,
                        "--force_alignment_task_id",
                        str(task_id),
                    ]
                )
            else:
                cmd.extend(["--force_alignment", "none"])
        else:
            # Optional prompt rewrite knobs
            # Always pass prompt_seed explicitly (including 0) so prompt behavior is stable and traceable.
            cmd.extend(["--prompt_seed", str(config.prompt_seed)])
            if config.prompt_adverb:
                cmd.extend(["--prompt_adverb", str(config.prompt_adverb)])
            if config.prompt_adverbs:
                cmd.append("--prompt_adverbs")
                cmd.extend([str(x) for x in config.prompt_adverbs])

    if config.headless and not config.visualize:
        cmd.append("--headless")

    effective_debug_mode = int(config.debug_mode or 0)
    if effective_debug_mode > 0:
        cmd.extend(["--debug_mode", str(effective_debug_mode)])
        if realword_profile and (config.debug_path or result_path is None):
            debug_base = Path(config.debug_path) if config.debug_path else config.output_dir
            if effective_debug_mode == 6:
                batch_timestamp = run_timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
                task_debug_run_dir = debug_base / batch_timestamp / f"task_{task_id}"
                cmd.extend(
                    [
                        "--debug_path",
                        str(debug_base),
                        "--debug_run_dir",
                        str(task_debug_run_dir),
                    ]
                )
            else:
                task_debug_path = debug_base / f"task_{task_id}"
                cmd.extend(["--debug_path", str(task_debug_path)])
        elif config.debug_path:
            cmd.extend(["--debug_path", str(config.debug_path)])

    if config.hdf5_folder:
        cmd.extend(["--hdf5_folder", str(config.hdf5_folder)])
    elif config.data_root:
        cmd.extend(["--data_root", str(config.data_root)])
        if config.hdf5_folder_path:
            cmd.extend(["--hdf5_folder_path", config.hdf5_folder_path])

    return cmd


_AVG_PATTERN = re.compile(
    r"squeeze_pred=([+-]?(?:\d+\.?\d*|\d*\.?\d+))(?:[eE][+-]?\d+)?\s*,\s*"
    r"squeeze_pred_convert=([+-]?(?:\d+\.?\d*|\d*\.?\d+))(?:[eE][+-]?\d+)?\s*,\s*"
    r"squeeze_meas=([+-]?(?:\d+\.?\d*|\d*\.?\d+))(?:[eE][+-]?\d+)?"
)
_KEYVAL_PATTERN = re.compile(
    r"([a-zA-Z0-9_]+)\s*=\s*([+-]?(?:\d+\.?\d*|\d*\.?\d+))(?:[eE][+-]?\d+)?"
)

_FORCE_METRIC_ORDER = (
    "squeeze_avg_pred",
    "squeeze_avg_pred_convert",
    "squeeze_avg_meas",
    "squeeze_max_pred",
    "squeeze_max_pred_convert",
    "ap_max_pred",
    "ap_max_pred_convert",
    "ap_avg_pred",
    "ap_avg_pred_convert",
    "squeeze_max_meas",
    "ap_max_meas",
    "ap_avg_meas",
)


def parse_success_metrics(
    output_lines: list[str],
) -> tuple[
    Optional[float],
    Optional[int],
    Optional[int],
    Optional[float],
    Optional[float],
    Optional[float],
    Optional[float],
    Optional[float],
    Optional[float],
    Optional[float],
    Optional[float],
    Optional[float],
    Optional[float],
    Optional[float],
    Optional[float],
]:
    """Read legacy metrics from custom inference clients."""

    success_rate: Optional[float] = None
    successful_experiments: Optional[int] = None
    total_experiments: Optional[int] = None

    # 力 metrics 按字典暂存，最后统一取出。
    metrics: dict[str, float] = {}

    for line in output_lines:
        if "Success rate:" in line:
            # Success rate: 68.00%
            with suppress(Exception):
                success_rate = float(line.split("Success rate:", 1)[1].strip().replace("%", ""))
            continue

        if "Successful experiments:" in line:
            with suppress(Exception):
                successful_experiments = int(line.split("Successful experiments:", 1)[1].strip())
            continue

        if "Total experiments:" in line:
            with suppress(Exception):
                total_experiments = int(line.split("Total experiments:", 1)[1].strip())
            continue

        if "[Hybrid] Task avg squeeze_pred=" in line:
            # 例子：
            # [Hybrid] Task avg squeeze_pred=0.1234, squeeze_meas=0.5678 over 10 successes
            match = _AVG_PATTERN.search(line)
            if match:
                with suppress(Exception):
                    metrics["squeeze_avg_pred"] = float(match.group(1))
                with suppress(Exception):
                    metrics["squeeze_avg_pred_convert"] = float(match.group(2))
                with suppress(Exception):
                    metrics["squeeze_avg_meas"] = float(match.group(3))
            continue

        if "[Hybrid-Metrics] Task contact_metrics" in line:
            # 例子：
            # [Hybrid-Metrics] Task contact_metrics squeeze_max_mean=0.1, app_max_mean=0.2, ...
            for m in _KEYVAL_PATTERN.finditer(line):
                key, val = m.group(1), m.group(2)
                with suppress(Exception):
                    metrics[key] = float(val)

    return (
        success_rate,
        successful_experiments,
        total_experiments,
        *(metrics.get(name) for name in _FORCE_METRIC_ORDER),
    )


_MODE6_RUN_DIR_PREFIX = "[DebugMode 6] Run artifacts:"
_EXPERIMENT_METRIC_KEYS = (
    "squeeze_avg_pred",
    "squeeze_avg_pred_convert",
    "squeeze_avg_meas",
    "squeeze_max_pred",
    "squeeze_max_pred_convert",
    "squeeze_max_meas",
    "ap_avg_pred",
    "ap_avg_pred_convert",
    "ap_avg_meas",
    "ap_max_pred",
    "ap_max_pred_convert",
    "ap_max_meas",
)


def parse_debug_run_dir(output_lines: list[str]) -> Optional[Path]:
    """Return the final mode 6 run directory announced by the child process."""
    run_dir: Optional[Path] = None
    for line in output_lines:
        stripped = line.strip()
        if stripped.startswith(_MODE6_RUN_DIR_PREFIX):
            value = stripped[len(_MODE6_RUN_DIR_PREFIX) :].strip()
            if value:
                run_dir = Path(value)
    return run_dir


def _numeric_values(rows: list[dict], key: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = row.get(key)
        if value is None:
            continue
        with suppress(TypeError, ValueError):
            number = float(value)
            if math.isfinite(number):
                values.append(number)
    return values


def _mean_or_none(values: list[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def _topk_or_none(values: list[float]) -> Optional[float]:
    return compute_topk_mean(values, frac=0.05) if values else None


def _first_present(row: dict, *keys: str) -> object:
    for key in keys:
        value = row.get(key)
        if value is not None:
            return value
    return None


def summarize_force_rows(rows: list[dict]) -> dict[str, Optional[float]]:
    """Summarize one experiment using only stable closed-contact frames."""
    closed_rows = [
        row
        for row in rows
        if is_stable_closed_gripper(
            _first_present(row, "d_pred", "gripper_cmd"),
            _first_present(row, "d_actual", "gripper_meas"),
            squeeze_meas=row.get("squeeze_meas"),
            ap_meas=row.get("ap_meas"),
        )
    ]
    has_explicit_conversion = any(
        row.get("squeeze_pred_convert") is not None or row.get("ap_pred_convert") is not None
        for row in closed_rows
    )
    if has_explicit_conversion:
        squeeze_pred = _numeric_values(closed_rows, "squeeze_pred")
        squeeze_pred_convert = _numeric_values(closed_rows, "squeeze_pred_convert")
        ap_pred = _numeric_values(closed_rows, "ap_pred")
        ap_pred_convert = _numeric_values(closed_rows, "ap_pred_convert")
    else:
        # Before this schema, `*_pred` was already the converted controller force.
        squeeze_pred = []
        squeeze_pred_convert = _numeric_values(closed_rows, "squeeze_pred")
        ap_pred = []
        ap_pred_convert = _numeric_values(closed_rows, "ap_pred")
    squeeze_meas = _numeric_values(closed_rows, "squeeze_meas")
    ap_meas = _numeric_values(closed_rows, "ap_meas")
    gripper_errors: list[float] = []
    for row in rows:
        command = _first_present(row, "gripper_cmd_adjusted", "d_cmd", "gripper_cmd")
        measured = _first_present(row, "d_actual", "gripper_meas")
        if command is None or measured is None:
            continue
        with suppress(TypeError, ValueError):
            error = abs(float(command) - float(measured))
            if math.isfinite(error):
                gripper_errors.append(error)
    return {
        "closed_frame_count": len(closed_rows),
        "squeeze_avg_pred": _mean_or_none(squeeze_pred),
        "squeeze_avg_pred_convert": _mean_or_none(squeeze_pred_convert),
        "squeeze_avg_meas": _mean_or_none(squeeze_meas),
        "squeeze_max_pred": _topk_or_none(squeeze_pred),
        "squeeze_max_pred_convert": _topk_or_none(squeeze_pred_convert),
        "squeeze_max_meas": _topk_or_none(squeeze_meas),
        "ap_avg_pred": _mean_or_none(ap_pred),
        "ap_avg_pred_convert": _mean_or_none(ap_pred_convert),
        "ap_avg_meas": _mean_or_none(ap_meas),
        "ap_max_pred": _topk_or_none(ap_pred),
        "ap_max_pred_convert": _topk_or_none(ap_pred_convert),
        "ap_max_meas": _topk_or_none(ap_meas),
        "gripper_tracking_error_mean_abs": _mean_or_none(gripper_errors),
    }


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            value = json.loads(line)
            if isinstance(value, dict):
                rows.append(value)
    return rows


def load_experiment_details(run_dir: Path) -> list[dict]:
    """Load all completed mode 6 experiment directories from one task run."""
    if not run_dir.is_dir():
        raise FileNotFoundError(f"mode 6 run directory does not exist: {run_dir}")

    details: list[dict] = []
    for exp_dir in sorted(path for path in run_dir.glob("exp_*") if path.is_dir()):
        meta_path = exp_dir / "exp_meta.json"
        if not meta_path.is_file():
            continue
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        rows = _read_jsonl(exp_dir / "forces.jsonl")
        metrics = summarize_force_rows(rows)
        video_file = str(meta.get("video_file") or "preview.mp4")
        video_path = (exp_dir / video_file).resolve()
        detail = {
            "exp_idx": int(meta.get("exp_idx", len(details))),
            "success": bool(meta.get("success", False)),
            "end_reason": str(meta.get("end_reason") or "unknown"),
            "env_steps": int(meta.get("env_steps", meta.get("num_frames", len(rows)))),
            **metrics,
            "video_path": str(video_path),
            "video_complete": bool(meta.get("video_complete", False)) and video_path.is_file(),
        }
        details.append(detail)
    return details


_TASK_METRIC_FROM_EXPERIMENT = (
    ("avg_squeeze_pred", "squeeze_avg_pred"),
    ("avg_squeeze_pred_convert", "squeeze_avg_pred_convert"),
    ("avg_squeeze_meas", "squeeze_avg_meas"),
    ("task_squeeze_max_mean", "squeeze_max_pred"),
    ("task_squeeze_max_convert_mean", "squeeze_max_pred_convert"),
    ("task_squeeze_max_meas_mean", "squeeze_max_meas"),
    ("task_app_mean_mean", "ap_avg_pred"),
    ("task_app_mean_convert_mean", "ap_avg_pred_convert"),
    ("task_ap_mean_meas_mean", "ap_avg_meas"),
    ("task_app_max_mean", "ap_max_pred"),
    ("task_app_max_convert_mean", "ap_max_pred_convert"),
    ("task_ap_max_meas_mean", "ap_max_meas"),
)
_EXP_META_FORCE_KEYS = (
    "closed_frame_count",
    "squeeze_avg_pred",
    "squeeze_avg_pred_convert",
    "squeeze_avg_meas",
    "squeeze_max_pred",
    "squeeze_max_pred_convert",
    "squeeze_max_meas",
    "ap_avg_pred",
    "ap_avg_pred_convert",
    "ap_avg_meas",
    "ap_max_pred",
    "ap_max_pred_convert",
    "ap_max_meas",
    "gripper_tracking_error_mean_abs",
)


def aggregate_success_force_metrics(experiments: list[dict]) -> dict[str, Optional[float]]:
    """Average per-experiment force metrics over successful trials only."""

    successful = [row for row in experiments if row.get("success")]
    aggregated: dict[str, Optional[float]] = {}
    for task_key, experiment_key in _TASK_METRIC_FROM_EXPERIMENT:
        aggregated[task_key] = _mean_or_none(_numeric_values(successful, experiment_key))
    return aggregated


def rewrite_mode6_force_metrics(run_dir: Path) -> list[dict]:
    """Recompute jsonl gripper_closed flags and exp_meta force fields for one run."""

    if not run_dir.is_dir():
        raise FileNotFoundError(f"mode 6 run directory does not exist: {run_dir}")

    details: list[dict] = []
    for exp_dir in sorted(path for path in run_dir.glob("exp_*") if path.is_dir()):
        meta_path = exp_dir / "exp_meta.json"
        jsonl_path = exp_dir / "forces.jsonl"
        if not meta_path.is_file():
            continue
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        rows = _read_jsonl(jsonl_path)
        rewritten_rows: list[dict] = []
        for row in rows:
            updated = dict(row)
            updated["gripper_closed"] = is_stable_closed_gripper(
                _first_present(updated, "d_pred", "gripper_cmd"),
                _first_present(updated, "d_actual", "gripper_meas"),
                squeeze_meas=updated.get("squeeze_meas"),
                ap_meas=updated.get("ap_meas"),
            )
            rewritten_rows.append(updated)
        if jsonl_path.is_file():
            with open(jsonl_path, "w", encoding="utf-8") as f:
                for row in rewritten_rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        metrics = summarize_force_rows(rewritten_rows)
        meta.update({key: metrics.get(key) for key in _EXP_META_FORCE_KEYS})
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        video_file = str(meta.get("video_file") or "preview.mp4")
        video_path = (exp_dir / video_file).resolve()
        details.append(
            {
                "exp_idx": int(meta.get("exp_idx", len(details))),
                "success": bool(meta.get("success", False)),
                "end_reason": str(meta.get("end_reason") or "unknown"),
                "env_steps": int(meta.get("env_steps", meta.get("num_frames", len(rewritten_rows)))),
                **metrics,
                "video_path": str(video_path),
                "video_complete": bool(meta.get("video_complete", False)) and video_path.is_file(),
            }
        )
    return details


def _read_task_result(
    path: Path, *, task_suite: str, scene_task_id: int, seed: int, requested: int
) -> tuple[dict, dict[str, float]]:
    result = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "schema_version": 1,
        "task_suite": task_suite,
        "task_id": scene_task_id,
        "seed": seed,
        "requested_experiments": requested,
    }
    if not isinstance(result, dict) or any(result.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Task result identity does not match this run: {path}")

    total = result.get("total_experiments")
    successes = result.get("successful_experiments")
    rate = result.get("success_rate")
    force = result.get("force_metrics")
    debug_dir = result.get("debug_run_dir")
    if (
        type(total) is not int or type(successes) is not int
        or not 0 <= successes <= total <= requested
        or type(rate) not in (int, float) or not 0 <= rate <= 100
        or not math.isclose(rate, 100 * successes / requested, abs_tol=1e-9)
        or not isinstance(force, dict)
        or any(type(value) not in (int, float) or not math.isfinite(value) for value in force.values())
        or (debug_dir is not None and not isinstance(debug_dir, str))
    ):
        raise ValueError(f"Invalid metrics in task result: {path}")
    return result, force


def _stream_child_output(stream: TextIO, log: TextIO, *, capture_legacy: bool) -> list[str]:
    lines = []
    for line in stream:
        log.write(line)
        if capture_legacy:
            lines.append(line)
        if not line.strip().startswith((
            "[Hybrid-Metrics] Task contact_metrics", "[Hybrid] Task avg squeeze_pred=",
            "Evaluation Results:", "Total experiments:", "Successful experiments:", "Success rate:",
        )):
            print(line, end="")
    return lines


def run_single_evaluation(
    config: EvaluationConfig,
    task_suite: str,
    task_id: int,
    workspace_root: Path,
    run_timestamp: Optional[str] = None,
    run_output_dir: Optional[Path] = None,
) -> dict:
    """Run a single task evaluation and return results."""
    config_base_path = config.config_path or (workspace_root / "benchmarks/datasets/libero/config")
    task_name, language_instruction = get_task_name_and_instruction(
        task_suite,
        task_id,
        config_base_path,
        config.evaluation_profile,
    )

    print(f"\n{'='*80}")
    print(f"Running evaluation for {task_suite} - Task {task_id}")
    print(f"Task Name: {task_name}")
    print(f"Language Instruction: {language_instruction}")
    print(f"{'='*80}")

    # Keep the effective max_inference_steps in results for traceability.
    if task_suite == "libero_10":
        effective_max_inference_steps = 80
    elif task_suite in ("libero_goal", "libero_spatial", "libero_object"):
        effective_max_inference_steps = 50
    else:
        effective_max_inference_steps = config.max_inference_steps
    run_timestamp = run_timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_output_dir = run_output_dir or config.output_dir / run_timestamp
    task_dir = (run_output_dir / "tasks" / f"{task_suite}_task{task_id}").resolve()
    use_task_result = (
        config.policy_model == "openpi"
        and (workspace_root / config.openpi_script).resolve() == (workspace_root / DEFAULT_OPENPI_SCRIPT).resolve()
    )
    result_path = task_dir / "result.json" if use_task_result else None
    log_path = task_dir / "client.log"
    cmd = build_command(config, task_suite, task_id, run_timestamp=run_timestamp, result_path=result_path)
    env = build_subprocess_env(config, workspace_root)

    start_time = time.time()
    return_code = None
    try:
        task_dir.mkdir(parents=True, exist_ok=False)
        with log_path.open("w", encoding="utf-8", buffering=1) as log, subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=workspace_root,
            env=env,
        ) as process:
            assert process.stdout is not None
            with ThreadPoolExecutor(max_workers=1) as executor:
                output = executor.submit(
                    _stream_child_output, process.stdout, log, capture_legacy=not use_task_result
                )
                try:
                    return_code = process.wait(timeout=3600)
                except BaseException:
                    process.kill()
                    process.wait()
                    raise
                output_lines = output.result()

        end_time = time.time()
        requested = get_effective_num_total_experiments(config)
        scene_task_id = REALWORD_SCENE_TASK_IDS[task_id] if config.evaluation_profile == REALWORD_PROFILE else task_id
        if result_path is None:
            metrics = parse_success_metrics(output_lines)
            debug_run_dir = parse_debug_run_dir(output_lines) if should_collect_mode6_artifacts(config) else None
        else:
            task_result, force = _read_task_result(
                result_path, task_suite=task_suite, scene_task_id=scene_task_id,
                seed=config.seed, requested=requested,
            )
            metrics = (
                task_result["success_rate"],
                task_result["successful_experiments"],
                task_result["total_experiments"],
                *(force.get(name) for name in _FORCE_METRIC_ORDER),
            )
            debug_dir_value = task_result.get("debug_run_dir")
            debug_run_dir = Path(debug_dir_value) if debug_dir_value else None

        (
            success_rate,
            successful_experiments,
            total_experiments,
            avg_squeeze_pred,
            avg_squeeze_pred_convert,
            avg_squeeze_meas,
            task_squeeze_max_mean,
            task_squeeze_max_convert_mean,
            task_app_max_mean,
            task_app_max_convert_mean,
            task_app_mean_mean,
            task_app_mean_convert_mean,
            task_squeeze_max_meas_mean,
            task_ap_max_meas_mean,
            task_ap_mean_meas_mean,
        ) = metrics

        # Isaac Sim can exit nonzero during teardown after publishing complete results.
        complete = success_rate is not None and successful_experiments is not None and total_experiments == requested
        status = "completed" if complete or (result_path is None and return_code == 0) else "failed"
        artifact_fields: dict[str, object] = {}
        if config.evaluation_profile == REALWORD_PROFILE:
            artifact_fields = {
                "scene_task_id": REALWORD_SCENE_TASK_IDS[task_id],
                "force_alignment": config.force_alignment,
                "force_alignment_task_id": task_id
                if config.force_alignment is not None
                else None,
            }
        if should_collect_mode6_artifacts(config):
            artifact_fields.update(
                {
                    "debug_run_dir": None,
                    "experiments": [],
                }
            )
            if debug_run_dir is None:
                artifact_fields["artifact_error"] = "Mode 6 run directory is missing from the child result"
            else:
                resolved_run_dir = debug_run_dir.resolve()
                artifact_fields["debug_run_dir"] = str(resolved_run_dir)
                try:
                    artifact_fields["experiments"] = load_experiment_details(resolved_run_dir)
                except Exception as artifact_exception:
                    artifact_fields["artifact_error"] = str(artifact_exception)

        print(f"\n{'='*80}")
        print(f"TASK {status.upper()}: {task_suite} - Task {task_id}")
        print(f"{'='*80}")
        if success_rate is not None:
            print(f"✓ Success Rate: {success_rate:.2f}% ({successful_experiments}/{total_experiments} experiments)")
        else:
            print(f"✗ Failed to extract success rate (return code: {return_code})")
        print(f"Execution Time: {end_time - start_time:.1f}s")
        print(f"{'='*80}\n")

        result = {
            "task_suite": task_suite,
            "task_id": task_id,
            "task_name": task_name,
            "language_instruction": language_instruction,
            "success_rate": success_rate,
            "successful_experiments": successful_experiments,
            "total_experiments": total_experiments,
            "max_inference_steps": effective_max_inference_steps,
            "avg_squeeze_pred": avg_squeeze_pred,
            "avg_squeeze_pred_convert": avg_squeeze_pred_convert,
            "avg_squeeze_meas": avg_squeeze_meas,
            "task_squeeze_max_mean": task_squeeze_max_mean,
            "task_squeeze_max_convert_mean": task_squeeze_max_convert_mean,
            "task_app_max_mean": task_app_max_mean,
            "task_app_max_convert_mean": task_app_max_convert_mean,
            "task_app_mean_mean": task_app_mean_mean,
            "task_app_mean_convert_mean": task_app_mean_convert_mean,
            "task_squeeze_max_meas_mean": task_squeeze_max_meas_mean,
            "task_ap_max_meas_mean": task_ap_max_meas_mean,
            "task_ap_mean_meas_mean": task_ap_mean_meas_mean,
            "return_code": return_code,
            "client_log": str(log_path),
            "task_result_path": str(result_path) if result_path is not None else None,
            "execution_time": end_time - start_time,
            "status": status,
        }
        result.update(artifact_fields)
        experiments = artifact_fields.get("experiments")
        if isinstance(experiments, list) and experiments:
            result.update(aggregate_success_force_metrics(experiments))
        return result

    except subprocess.TimeoutExpired:
        print(f"\n{'='*80}")
        print(f"✗ TASK TIMEOUT: {task_suite} - Task {task_id}")
        print(f"{'='*80}\n")
        return {
            "task_suite": task_suite,
            "task_id": task_id,
            "task_name": task_name,
            "language_instruction": language_instruction,
            "success_rate": None,
            "successful_experiments": None,
            "total_experiments": None,
            "max_inference_steps": effective_max_inference_steps,
            "return_code": -1,
            "client_log": str(log_path),
            "execution_time": 3600,
            "status": "timeout",
        }
    except Exception as e:
        print(f"\n{'='*80}")
        print(f"✗ TASK ERROR: {task_suite} - Task {task_id}")
        print(f"Error: {e}")
        print(f"{'='*80}\n")
        return {
            "task_suite": task_suite,
            "task_id": task_id,
            "task_name": task_name,
            "language_instruction": language_instruction,
            "success_rate": None,
            "successful_experiments": None,
            "total_experiments": None,
            "max_inference_steps": effective_max_inference_steps,
            "return_code": return_code if return_code is not None else -1,
            "client_log": str(log_path),
            "task_result_path": str(result_path) if result_path is not None else None,
            "execution_time": time.time() - start_time,
            "status": "failed" if return_code else "error",
            "error": str(e),
        }


def save_success_rates_json(results: list[dict], output_file: Path, config: EvaluationConfig):
    """Save success rates to a JSON file."""
    if not results:
        return

    output_file.parent.mkdir(parents=True, exist_ok=True)

    output_data = {
        "metadata": {
            "policy_model": config.policy_model,
            "control_mode": config.control_mode if config.policy_model == "openpi" else "N/A",
            "abs7d": bool(config.abs7d) if config.policy_model == "openpi" else False,
            "inference_mode": config.inference_mode if config.policy_model == "openpi" else None,
            "async_min_sim_steps": config.async_min_sim_steps if config.policy_model == "openpi" else None,
            "task_environment": config.task if config.task else "auto",
            "num_total_experiments": get_effective_num_total_experiments(config),
            "num_success_steps": config.num_success_steps,
            # NOTE: max_inference_steps is enforced per task_suite when evaluating LIBERO suites:
            #   - libero_10: 80
            #   - libero_goal/libero_spatial/libero_object: 50
            # Other suites fall back to config.max_inference_steps.
            "max_inference_steps_policy": {
                "libero_10": 80,
                "libero_goal": 50,
                "libero_spatial": 50,
                "libero_object": 50,
                "default": config.max_inference_steps,
            },
            "evaluation_profile": config.evaluation_profile,
            "task_domain": config.task_domain,
            "debug_mode": config.debug_mode,
            "headless": config.headless,
            "randomize_light": config.randomize_light,
            "force_alignment": config.force_alignment,
            "scene_task_ids": sorted(set(REALWORD_SCENE_TASK_IDS.values()))
            if config.evaluation_profile == REALWORD_PROFILE
            else None,
            "scene_task_id_by_semantic_task": {
                str(task_id): scene_task_id
                for task_id, scene_task_id in REALWORD_SCENE_TASK_IDS.items()
            }
            if config.evaluation_profile == REALWORD_PROFILE
            else None,
            "tactile_backend": config.tactile_backend
            if config.evaluation_profile == REALWORD_PROFILE
            else None,
            "tactile_output_type": config.tactile_output_type
            if config.policy_model == "openpi"
            else None,
            "video_tactile_output_type": config.tactile_output_type
            if config.evaluation_profile == REALWORD_PROFILE
            else None,
            "invert_gripper_output": True
            if config.evaluation_profile == REALWORD_PROFILE
            else None,
            "smooth_action_chunks": True
            if config.evaluation_profile == REALWORD_PROFILE
            else None,
            "action_transition_steps": 3
            if config.evaluation_profile == REALWORD_PROFILE
            else None,
            "max_position_step_m": 0.012
            if config.evaluation_profile == REALWORD_PROFILE
            else None,
            "max_position_delta_change_m": 0.006
            if config.evaluation_profile == REALWORD_PROFILE
            else None,
            "max_orientation_step_deg": 2.0
            if config.evaluation_profile == REALWORD_PROFILE
            else None,
            "max_orientation_delta_change_deg": 1.5
            if config.evaluation_profile == REALWORD_PROFILE
            else None,
            "timestamp": datetime.now().isoformat(),
        },
        "results": {}
    }

    for result in results:
        task_key = f"{result['task_suite']}_task{result['task_id']}"
        task_output = {
            "task_suite": result["task_suite"],
            "task_id": result["task_id"],
            "task_name": result["task_name"],
            "language_instruction": result["language_instruction"],
            "success_rate": result["success_rate"],
            "successful_experiments": result["successful_experiments"],
            "total_experiments": result["total_experiments"],
            "execution_time": result["execution_time"],
            "status": result["status"],
            "return_code": result.get("return_code"),
            "client_log": result.get("client_log"),
            "task_result_path": result.get("task_result_path"),
            # Hybrid 下可选：成功 experiment 的平均挤压力（可能为 None）
            "avg_squeeze_pred": result.get("avg_squeeze_pred"),
            "avg_squeeze_pred_convert": result.get("avg_squeeze_pred_convert"),
            "avg_squeeze_meas": result.get("avg_squeeze_meas"),
            # Hybrid 下可选：task 级别的挤压力 / 加持力 metrics（可能为 None）
            "task_squeeze_max_mean": result.get("task_squeeze_max_mean"),
            "task_squeeze_max_convert_mean": result.get("task_squeeze_max_convert_mean"),
            "task_app_max_mean": result.get("task_app_max_mean"),
            "task_app_max_convert_mean": result.get("task_app_max_convert_mean"),
            "task_app_mean_mean": result.get("task_app_mean_mean"),
            "task_app_mean_convert_mean": result.get("task_app_mean_convert_mean"),
            # 新增：实测 Top5% 最大挤压力 / 加持力 & 实测加持力平均值
            "task_squeeze_max_meas_mean": result.get("task_squeeze_max_meas_mean"),
            "task_ap_max_meas_mean": result.get("task_ap_max_meas_mean"),
            "task_ap_mean_meas_mean": result.get("task_ap_mean_meas_mean"),
            "scene_task_id": result.get("scene_task_id"),
            "force_alignment": result.get("force_alignment"),
            "force_alignment_task_id": result.get("force_alignment_task_id"),
            "debug_run_dir": result.get("debug_run_dir"),
            "experiments": result.get("experiments", []),
        }
        if result.get("error"):
            task_output["error"] = result["error"]
        if result.get("artifact_error"):
            task_output["artifact_error"] = result["artifact_error"]
        output_data["results"][task_key] = task_output

    with open(output_file, "w") as f:
        json.dump(output_data, f, indent=2)

    print(f"Success rates saved to: {output_file}")


def save_success_rates_txt(results: list[dict], output_file: Path, config: EvaluationConfig):  # noqa: C901
    """Save success rates to a TXT file."""
    if not results:
        return

    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("POLICY EVALUATION SUMMARY\n")
        f.write("=" * 60 + "\n\n")

        f.write("Configuration:\n")
        f.write(f"  Policy Model: {config.policy_model}\n")
        if config.policy_model == "openpi":
            f.write(f"  Control Mode: {config.control_mode}\n")
            f.write(f"  abs7d: {config.abs7d}\n")
            f.write(f"  Inference mode: {config.inference_mode}\n")
            if config.inference_mode == "async":
                f.write(f"  Minimum request gap (simulation steps): {config.async_min_sim_steps}\n")
        f.write(f"  Experiments per task: {get_effective_num_total_experiments(config)}\n")
        f.write(f"  Success steps required: {config.num_success_steps}\n")
        f.write(f"  Max inference steps: {config.max_inference_steps}\n")
        if config.evaluation_profile:
            f.write(f"  Evaluation profile: {config.evaluation_profile}\n")
        if config.evaluation_profile == REALWORD_PROFILE:
            f.write(f"  Scene task mapping: {REALWORD_SCENE_TASK_IDS}\n")
            f.write(f"  Tactile backend: {config.tactile_backend}\n")
            f.write(f"  Model tactile output: {config.tactile_output_type}\n")
            f.write(f"  Video tactile output: {config.tactile_output_type}\n")
            f.write(f"  Force alignment: {config.force_alignment or 'disabled'}\n")
        f.write(f"  Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("\n" + "=" * 60 + "\n\n")

        suites = {}
        for result in results:
            suite = result["task_suite"]
            if suite not in suites:
                suites[suite] = []
            suites[suite].append(result)

        suite_averages = {}
        for suite, suite_results in suites.items():
            valid_results = [r for r in suite_results if r["status"] == "completed" and r["success_rate"] is not None]
            suite_averages[suite] = sum(r["success_rate"] for r in valid_results) / len(valid_results) if valid_results else None

        for suite, suite_results in sorted(suites.items()):
            f.write(f"{suite.upper()}:\n")
            f.write("-" * 40 + "\n")
            suite_results.sort(key=lambda x: x["task_id"])

            for result in suite_results:
                task_id = result["task_id"]
                task_name = result["task_name"]
                success_rate = result["success_rate"]
                successful = result["successful_experiments"]
                total = result["total_experiments"]
                status = result["status"]
                exec_time = result["execution_time"]
                avg_squeeze_pred = result.get("avg_squeeze_pred")
                avg_squeeze_pred_convert = result.get("avg_squeeze_pred_convert")
                avg_squeeze_meas = result.get("avg_squeeze_meas")
                task_squeeze_max_mean = result.get("task_squeeze_max_mean")
                task_squeeze_max_convert_mean = result.get("task_squeeze_max_convert_mean")
                task_app_max_mean = result.get("task_app_max_mean")
                task_app_max_convert_mean = result.get("task_app_max_convert_mean")
                task_app_mean_mean = result.get("task_app_mean_mean")
                task_app_mean_convert_mean = result.get("task_app_mean_convert_mean")
                task_squeeze_max_meas_mean = result.get("task_squeeze_max_meas_mean")
                task_ap_max_meas_mean = result.get("task_ap_max_meas_mean")
                task_ap_mean_meas_mean = result.get("task_ap_mean_meas_mean")

                if success_rate is not None:
                    f.write(f"  Task {task_id} ({task_name}): {success_rate:.2f}% ({successful}/{total}) [{exec_time:.1f}s]\n")
                    # Raw model prediction / converted execution prediction / measurement.
                    has_any_hf_metric = any(
                        v is not None
                        for v in [
                            avg_squeeze_pred,
                            avg_squeeze_pred_convert,
                            avg_squeeze_meas,
                            task_squeeze_max_mean,
                            task_squeeze_max_convert_mean,
                            task_squeeze_max_meas_mean,
                            task_app_mean_mean,
                            task_app_mean_convert_mean,
                            task_ap_mean_meas_mean,
                            task_app_max_mean,
                            task_app_max_convert_mean,
                            task_ap_max_meas_mean,
                        ]
                    )
                    if has_any_hf_metric:
                        f.write("    Hybrid metrics (success only, task-level mean over experiments):\n")
                        if any(
                            value is not None
                            for value in (
                                avg_squeeze_pred,
                                avg_squeeze_pred_convert,
                                avg_squeeze_meas,
                            )
                        ):
                            f.write("      ")
                            if avg_squeeze_pred is not None:
                                f.write(f"squeeze_avg_pred={avg_squeeze_pred:.4f} ")
                            else:
                                f.write("squeeze_avg_pred=N/A ")
                            if avg_squeeze_pred_convert is not None:
                                f.write(
                                    f"squeeze_avg_pred_convert={avg_squeeze_pred_convert:.4f} "
                                )
                            else:
                                f.write("squeeze_avg_pred_convert=N/A ")
                            if avg_squeeze_meas is not None:
                                f.write(f"squeeze_avg_meas={avg_squeeze_meas:.4f}")
                            else:
                                f.write("squeeze_avg_meas=N/A")
                            f.write("\n")

                        if any(
                            value is not None
                            for value in (
                                task_squeeze_max_mean,
                                task_squeeze_max_convert_mean,
                                task_squeeze_max_meas_mean,
                            )
                        ):
                            f.write("      ")
                            if task_squeeze_max_mean is not None:
                                f.write(f"squeeze_max_pred={task_squeeze_max_mean:.4f} ")
                            else:
                                f.write("squeeze_max_pred=N/A ")
                            if task_squeeze_max_convert_mean is not None:
                                f.write(
                                    "squeeze_max_pred_convert="
                                    f"{task_squeeze_max_convert_mean:.4f} "
                                )
                            else:
                                f.write("squeeze_max_pred_convert=N/A ")
                            if task_squeeze_max_meas_mean is not None:
                                f.write(f"squeeze_max_meas={task_squeeze_max_meas_mean:.4f}")
                            else:
                                f.write("squeeze_max_meas=N/A")
                            f.write("\n")

                        if any(
                            value is not None
                            for value in (
                                task_app_mean_mean,
                                task_app_mean_convert_mean,
                                task_ap_mean_meas_mean,
                            )
                        ):
                            f.write("      ")
                            if task_app_mean_mean is not None:
                                f.write(f"ap_avg_pred={task_app_mean_mean:.4f} ")
                            else:
                                f.write("ap_avg_pred=N/A ")
                            if task_app_mean_convert_mean is not None:
                                f.write(
                                    f"ap_avg_pred_convert={task_app_mean_convert_mean:.4f} "
                                )
                            else:
                                f.write("ap_avg_pred_convert=N/A ")
                            if task_ap_mean_meas_mean is not None:
                                f.write(f"ap_avg_meas={task_ap_mean_meas_mean:.4f}")
                            else:
                                f.write("ap_avg_meas=N/A")
                            f.write("\n")

                        if any(
                            value is not None
                            for value in (
                                task_app_max_mean,
                                task_app_max_convert_mean,
                                task_ap_max_meas_mean,
                            )
                        ):
                            f.write("      ")
                            if task_app_max_mean is not None:
                                f.write(f"ap_max_pred={task_app_max_mean:.4f} ")
                            else:
                                f.write("ap_max_pred=N/A ")
                            if task_app_max_convert_mean is not None:
                                f.write(
                                    f"ap_max_pred_convert={task_app_max_convert_mean:.4f} "
                                )
                            else:
                                f.write("ap_max_pred_convert=N/A ")
                            if task_ap_max_meas_mean is not None:
                                f.write(f"ap_max_meas={task_ap_max_meas_mean:.4f}")
                            else:
                                f.write("ap_max_meas=N/A")
                            f.write("\n")
                else:
                    f.write(f"  Task {task_id} ({task_name}): N/A ({status})\n")

            avg_sr = suite_averages[suite]
            if avg_sr is not None:
                completed_count = len([r for r in suite_results if r["status"] == "completed"])
                f.write(f"\n  Suite Average: {avg_sr:.2f}% ({completed_count}/{len(suite_results)} tasks completed)\n")
            else:
                f.write("\n  Suite Average: N/A (no completed tasks)\n")
            f.write("\n")

        f.write("=" * 60 + "\n")
        f.write("OVERALL SUMMARY\n")
        f.write("=" * 60 + "\n")

        for suite, avg_sr in sorted(suite_averages.items()):
            f.write(f"  {suite}: {avg_sr:.2f}%\n" if avg_sr is not None else f"  {suite}: N/A\n")

        valid_averages = [sr for sr in suite_averages.values() if sr is not None]
        if valid_averages:
            overall_avg = sum(valid_averages) / len(valid_averages)
            f.write(f"\n  Overall Average: {overall_avg:.2f}% ({len(valid_averages)}/{len(suite_averages)} suites)\n")
        else:
            f.write("\n  Overall Average: N/A\n")

        f.write("=" * 60 + "\n")

        # 在 TXT 文件最后附上「所有任务」的大表（与终端 print_metrics_ascii_table 一致）
        # 构造行数据
        rows: list[list[str]] = []
        for result in results:
            if result.get("status") != "completed":
                continue

            task_suite = result.get("task_suite", "")
            task_id = result.get("task_id", -1)
            success_rate_val = result.get("success_rate")  # 百分比
            avg_squeeze_pred = result.get("avg_squeeze_pred")
            avg_squeeze_pred_convert = result.get("avg_squeeze_pred_convert")
            avg_squeeze_meas = result.get("avg_squeeze_meas")
            task_squeeze_max_mean = result.get("task_squeeze_max_mean")
            task_squeeze_max_convert_mean = result.get("task_squeeze_max_convert_mean")
            task_squeeze_max_meas_mean = result.get("task_squeeze_max_meas_mean")
            # NOTE: result dict uses "task_app_mean_mean" (double 'p') as the canonical key.
            # Older code mistakenly looked up "task_ap_mean_mean", which caused ap_avg_pred to be N/A
            # in the final TXT metrics table (even though per-task Hybrid metrics were present).
            task_ap_mean_mean = result.get("task_app_mean_mean")
            task_ap_mean_convert_mean = result.get("task_app_mean_convert_mean")
            task_ap_mean_meas_mean = result.get("task_ap_mean_meas_mean")
            task_app_max_mean = result.get("task_app_max_mean")
            task_app_max_convert_mean = result.get("task_app_max_convert_mean")
            task_ap_max_meas_mean = result.get("task_ap_max_meas_mean")

            if isinstance(task_suite, str) and task_suite.startswith("libero_"):
                suite_short = task_suite.split("libero_")[1]
            else:
                suite_short = task_suite
            task_label = f"{suite_short} {task_id}"

            def _fmt(value: Optional[float], digits: int) -> str:
                if value is None:
                    return "N/A"
                return f"{value:.{digits}f}"

            # success_rate 以 0.x 形式展示
            if success_rate_val is not None:
                sr_display = success_rate_val / 100.0
            else:
                sr_display = None

            rows.append(
                [
                    task_label,
                    _fmt(sr_display, 2),
                    _fmt(avg_squeeze_pred, 4),
                    _fmt(avg_squeeze_pred_convert, 4),
                    _fmt(avg_squeeze_meas, 4),
                    _fmt(task_squeeze_max_mean, 4),
                    _fmt(task_squeeze_max_convert_mean, 4),
                    _fmt(task_squeeze_max_meas_mean, 4),
                    _fmt(task_ap_mean_mean, 4),
                    _fmt(task_ap_mean_convert_mean, 4),
                    _fmt(task_ap_mean_meas_mean, 4),
                    _fmt(task_app_max_mean, 4),
                    _fmt(task_app_max_convert_mean, 4),
                    _fmt(task_ap_max_meas_mean, 4),
                ]
            )

        if rows:
            headers = [
                "task id",
                "success_rate",
                "squeeze_avg_pred",
                "squeeze_avg_pred_convert",
                "squeeze_avg_meas",
                "squeeze_max_pred",
                "squeeze_max_pred_convert",
                "squeeze_max_meas",
                "ap_avg_pred",
                "ap_avg_pred_convert",
                "ap_avg_meas",
                "ap_max_pred",
                "ap_max_pred_convert",
                "ap_max_meas",
            ]

            cols = list(zip(headers, *rows))
            col_widths = [max(len(str(cell)) for cell in col) + 2 for col in cols]

            def _hline() -> str:
                return "+" + "+".join("-" * w for w in col_widths) + "+"

            def _format_row(cells: list[str]) -> str:
                padded: list[str] = []
                for cell, width in zip(cells, col_widths):
                    cell_str = str(cell)
                    space = width - len(cell_str)
                    left = space // 2
                    right = space - left
                    padded.append(" " * left + cell_str + " " * right)
                return "|" + "|".join(padded) + "|"

            f.write("\n=== metric (all tasks) ===\n\n")
            f.write(_hline() + "\n")
            f.write(_format_row(headers) + "\n")
            f.write(_hline() + "\n")
            for row in rows:
                f.write(_format_row(row) + "\n")
            f.write(_hline() + "\n")

        experiment_headers = [
            "task id",
            "exp id",
            "success",
            "end_reason",
            "env_steps",
            *_EXPERIMENT_METRIC_KEYS,
            "gripper_mae",
            "video_path",
        ]
        experiment_rows: list[list[str]] = []
        for result in results:
            task_label = f"{result.get('task_suite', '')} {result.get('task_id', -1)}"
            for experiment in result.get("experiments", []):
                def _detail_value(key: str) -> str:
                    value = experiment.get(key)
                    return "N/A" if value is None else (f"{value:.4f}" if isinstance(value, float) else str(value))

                experiment_rows.append(
                    [
                        task_label,
                        str(experiment.get("exp_idx", "N/A")),
                        str(experiment.get("success", False)),
                        str(experiment.get("end_reason", "unknown")),
                        str(experiment.get("env_steps", "N/A")),
                        *[_detail_value(key) for key in _EXPERIMENT_METRIC_KEYS],
                        _detail_value("gripper_tracking_error_mean_abs"),
                        str(experiment.get("video_path") or "N/A"),
                    ]
                )

        if experiment_rows:
            experiment_columns = list(zip(experiment_headers, *experiment_rows))
            experiment_widths = [max(len(str(cell)) for cell in column) + 2 for column in experiment_columns]

            def _experiment_hline() -> str:
                return "+" + "+".join("-" * width for width in experiment_widths) + "+"

            def _experiment_row(cells: list[str]) -> str:
                return "|" + "|".join(
                    f" {str(cell).ljust(width - 2)} " for cell, width in zip(cells, experiment_widths)
                ) + "|"

            f.write("\n=== experiment details ===\n\n")
            f.write(_experiment_hline() + "\n")
            f.write(_experiment_row(experiment_headers) + "\n")
            f.write(_experiment_hline() + "\n")
            for row in experiment_rows:
                f.write(_experiment_row(row) + "\n")
            f.write(_experiment_hline() + "\n")

    print(f"Success rates saved to: {output_file}")


def print_summary(results: list[dict]):
    """Print a summary to console."""
    if not results:
        return

    suites = {}
    for result in results:
        suite = result["task_suite"]
        if suite not in suites:
            suites[suite] = []
        suites[suite].append(result)

    completed_results = [r for r in results if r["status"] == "completed" and r["success_rate"] is not None]

    print(f"\n{'='*60}")
    print("EVALUATION SUMMARY")
    print(f"{'='*60}")
    print(f"Total tasks: {len(results)}")
    print(f"Completed tasks: {len(completed_results)}")
    print(f"Failed tasks: {len([r for r in results if r['status'] == 'failed'])}")
    print(f"Timeout tasks: {len([r for r in results if r['status'] == 'timeout'])}")

    if completed_results:
        success_rates = [r["success_rate"] for r in completed_results]
        avg_success_rate = sum(success_rates) / len(success_rates)
        min_success_rate = min(success_rates)
        max_success_rate = max(success_rates)
        print(f"\nOverall average success rate: {avg_success_rate:.2f}%")
        print(f"Success rate range: {min_success_rate:.2f}% - {max_success_rate:.2f}%")

    print(f"\n{'='*60}")
    print("SUITE AVERAGES")
    print(f"{'='*60}")

    for suite, suite_results in sorted(suites.items()):
        valid_results = [r for r in suite_results if r["status"] == "completed" and r["success_rate"] is not None]
        if valid_results:
            suite_avg = sum(r["success_rate"] for r in valid_results) / len(valid_results)
            print(f"{suite}: {suite_avg:.2f}% ({len(valid_results)}/{len(suite_results)} tasks)")
        else:
            print(f"{suite}: N/A ({len(suite_results)} tasks, none completed)")

    print(f"{'='*60}\n")


def print_metrics_ascii_table(results: list[dict]):
    """打印符合用户模板的整体 metrics 表."""
    if not results:
        return

    # 收集已完成任务的核心指标
    rows: list[list[str]] = []
    for result in results:
        if result.get("status") != "completed":
            continue

        task_suite = result.get("task_suite", "")
        task_id = result.get("task_id", -1)
        success_rate = result.get("success_rate")  # 单位：百分比
        avg_squeeze_pred = result.get("avg_squeeze_pred")
        avg_squeeze_pred_convert = result.get("avg_squeeze_pred_convert")
        avg_squeeze_meas = result.get("avg_squeeze_meas")
        task_squeeze_max_mean = result.get("task_squeeze_max_mean")
        task_squeeze_max_convert_mean = result.get("task_squeeze_max_convert_mean")
        task_squeeze_max_meas_mean = result.get("task_squeeze_max_meas_mean")
        # 注意：结果字典中统一使用 "task_app_mean_mean" / "task_app_max_mean" 作为 key
        # 这里读取后赋值给 task_ap_* 变量，仅用于表格展示字段名（ap_*）
        task_ap_mean_mean = result.get("task_app_mean_mean")
        task_ap_mean_convert_mean = result.get("task_app_mean_convert_mean")
        task_ap_mean_meas_mean = result.get("task_ap_mean_meas_mean")
        task_ap_max_mean = result.get("task_app_max_mean")
        task_ap_max_convert_mean = result.get("task_app_max_convert_mean")
        task_ap_max_meas_mean = result.get("task_ap_max_meas_mean")

        # 任务标签：如 libero_goal -> goal 0
        if isinstance(task_suite, str) and task_suite.startswith("libero_"):
            suite_short = task_suite.split("libero_")[1]
        else:
            suite_short = task_suite
        task_label = f"{suite_short} {task_id}"

        def _fmt(value: Optional[float], digits: int) -> str:
            if value is None:
                return "N/A"
            return f"{value:.{digits}f}"

        # 成功率按 0.x 形式展示：success_rate 本身是百分比
        if success_rate is not None:
            sr_display = success_rate / 100.0
        else:
            sr_display = None

        rows.append(
            [
                task_label,
                _fmt(sr_display, 2),
                _fmt(avg_squeeze_pred, 4),
                _fmt(avg_squeeze_pred_convert, 4),
                _fmt(avg_squeeze_meas, 4),
                _fmt(task_squeeze_max_mean, 4),
                _fmt(task_squeeze_max_convert_mean, 4),
                _fmt(task_squeeze_max_meas_mean, 4),
                _fmt(task_ap_mean_mean, 4),
                _fmt(task_ap_mean_convert_mean, 4),
                _fmt(task_ap_mean_meas_mean, 4),
                _fmt(task_ap_max_mean, 4),
                _fmt(task_ap_max_convert_mean, 4),
                _fmt(task_ap_max_meas_mean, 4),
            ]
        )

    if not rows:
        return

    headers = [
        "task id",
        "success_rate",
        "squeeze_avg_pred",
        "squeeze_avg_pred_convert",
        "squeeze_avg_meas",
        "squeeze_max_pred",
        "squeeze_max_pred_convert",
        "squeeze_max_meas",
        "ap_avg_pred",
        "ap_avg_pred_convert",
        "ap_avg_meas",
        "ap_max_pred",
        "ap_max_pred_convert",
        "ap_max_meas",
    ]

    # 计算每一列宽度
    cols = list(zip(headers, *rows))
    col_widths = [max(len(str(cell)) for cell in col) + 2 for col in cols]  # 两侧各空 1 格

    def _hline() -> str:
        return "+" + "+".join("-" * w for w in col_widths) + "+"

    def _format_row(cells: list[str]) -> str:
        padded = []
        for cell, width in zip(cells, col_widths):
            cell_str = str(cell)
            space = width - len(cell_str)
            left = space // 2
            right = space - left
            padded.append(" " * left + cell_str + " " * right)
        return "|" + "|".join(padded) + "|"

    print("\n=== metric ===\n")
    print(_hline())
    print(_format_row(headers))
    print(_hline())
    for row in rows:
        print(_format_row(row))
    print(_hline())


def _fmt_float(value: Optional[float], precision: int = 3) -> str:
    """Format float value for pretty table output."""
    if value is None:
        return "   N/A   "
    return f"{value:.{precision}f}".rjust(9)


def print_live_force_table_header():
    """Print table header for per-task Hybrid metrics."""
    header = [
        "Task",
        "Succ(%)",
        "SqPred",
        "SqPredConv",
        "SqMeas",
        "SqMaxPred",
        "SqMaxConv",
        "SqMaxMeas",
        "ApPred",
        "ApPredConv",
        "ApMeas",
        "ApMaxPred",
        "ApMaxConv",
        "ApMaxMeas",
    ]
    line = " | ".join(h.center(12) for h in header)
    print("\n" + "=" * len(line))
    print(line)
    print("-" * len(line))


def print_live_force_table_row(result: dict):
    """Print one row of Hybrid metrics for a single task.

    列约定（从左到右）：
    - Task: 任务名（形如 "goal task 0"）
    - Succ(%): 成功率
    - Pred / PredConv / Meas: 原始预测 / 坐标转换后预测 / 实测。
    - SqMaxPred: 预测最大挤压力（单条 demo 内 Top5% 帧均值，再在 task 级取平均）
    - SqMaxMeas: 实测最大挤压力（同样的 Top5% 规则）
    - ApPred: 预测加持力平均值（task 级别）
    - ApMeas: 实测加持力平均值（task 级别）
    - ApMaxPred: 预测最大加持力（单条 demo 内 Top5% 帧均值，再在 task 级取平均）
    - ApMaxMeas: 实测最大加持力（同样的 Top5% 规则）
    """
    task_suite = result.get("task_suite", "")
    task_id = result.get("task_id", -1)

    # 任务标签：优先使用 Libero 风格的简写（例如 "goal task 0"）
    if isinstance(task_suite, str) and task_suite.startswith("libero_"):
        suite_short = task_suite.split("libero_")[1]
    else:
        suite_short = task_suite
    task_label = f"{suite_short} task {task_id}"

    success_rate = result.get("success_rate")
    avg_squeeze_pred = result.get("avg_squeeze_pred")
    avg_squeeze_pred_convert = result.get("avg_squeeze_pred_convert")
    avg_squeeze_meas = result.get("avg_squeeze_meas")
    task_squeeze_max_mean = result.get("task_squeeze_max_mean")
    task_squeeze_max_convert_mean = result.get("task_squeeze_max_convert_mean")
    task_squeeze_max_meas_mean = result.get("task_squeeze_max_meas_mean")
    task_ap_mean_mean = result.get("task_app_mean_mean")
    task_ap_mean_convert_mean = result.get("task_app_mean_convert_mean")
    task_ap_mean_meas_mean = result.get("task_ap_mean_meas_mean")
    task_ap_max_mean = result.get("task_app_max_mean")
    task_ap_max_convert_mean = result.get("task_app_max_convert_mean")
    task_ap_max_meas_mean = result.get("task_ap_max_meas_mean")

    cols = [
        task_label.ljust(12),
        _fmt_float(success_rate, precision=2),
        _fmt_float(avg_squeeze_pred, precision=4),
        _fmt_float(avg_squeeze_pred_convert, precision=4),
        _fmt_float(avg_squeeze_meas, precision=4),
        _fmt_float(task_squeeze_max_mean, precision=4),
        _fmt_float(task_squeeze_max_convert_mean, precision=4),
        _fmt_float(task_squeeze_max_meas_mean, precision=4),
        _fmt_float(task_ap_mean_mean, precision=4),
        _fmt_float(task_ap_mean_convert_mean, precision=4),
        _fmt_float(task_ap_mean_meas_mean, precision=4),
        _fmt_float(task_ap_max_mean, precision=4),
        _fmt_float(task_ap_max_convert_mean, precision=4),
        _fmt_float(task_ap_max_meas_mean, precision=4),
    ]

    print(" | ".join(cols))


def main():
    """Main entry point."""
    config = tyro.cli(EvaluationConfig)
    validate_evaluation_config(config)

    workspace_root = _PROJECT_ROOT
    config.output_dir = config.output_dir.expanduser().resolve()
    if config.debug_path:
        config.debug_path = str(Path(config.debug_path).expanduser().resolve())
    config.output_dir.mkdir(parents=True, exist_ok=True)

    # 如果用户没有显式传 --hdf5_folder，则尝试从 set_replay_env.sh 导出的 HDF5_TRAJ_SOURCE_DIR 读取
    # （该路径指向 libero assembled_hdf5，用于场景 setup / initial_state reset）。
    if config.hdf5_folder is None:
        env_hdf5 = os.environ.get("HDF5_TRAJ_SOURCE_DIR", "").strip()
        if env_hdf5:
            config.hdf5_folder = Path(env_hdf5)

    started_at = datetime.now()
    timestamp = started_at.strftime("%Y%m%d_%H%M%S")
    run_output_dir = config.output_dir / timestamp
    try:
        run_output_dir.mkdir()
    except FileExistsError:
        timestamp = started_at.strftime("%Y%m%d_%H%M%S_%f")
        run_output_dir = config.output_dir / timestamp
        run_output_dir.mkdir()
    if config.policy_model == "openpi":
        model_name = f"{config.policy_model}_{config.control_mode}"
        if config.abs7d:
            model_name += "_abs7d"
    else:
        model_name = config.policy_model

    all_task_suites = get_task_suites_and_tasks(config.evaluation_profile)

    # 1) 先按 task_suites 过滤 suite
    task_suites = select_task_suites(config)
    if not task_suites:
        print(f"Error: No valid task suites found in {config.task_suites}")
        print(f"Available task suites: {list(all_task_suites.keys())}")
        return
    # 2) Tabero 子集（默认：只要数据路径是 tabero/tabero_force，就启用；也可用 --use_tabero_tasks 强制启用）
    subset_map = _load_tabero_task_subset(workspace_root)
    auto_tabero = False
    with suppress(Exception):
        p = str(config.hdf5_folder) if config.hdf5_folder is not None else ""
        env_p = os.environ.get("REPLAYED_DEMOS_DIR", "")
        lower = (p + " " + env_p).lower()
        auto_tabero = ("tabero_force" in lower) or ("tabero" in lower)

    if config.use_tabero_tasks or auto_tabero:
        if not subset_map:
            print("⚠️  [openpi_task_eval] Tabero subset enabled but tabero_tasks.json not found or invalid.")
        for suite, tasks in list(task_suites.items()):
            if suite in subset_map:
                task_suites[suite] = [tid for tid in subset_map[suite] if tid in tasks]
            else:
                task_suites[suite] = tasks

    total_task_count = sum(len(tasks) for tasks in task_suites.values())
    print(f"\n{'='*60}")
    print(f"Starting evaluation with {config.policy_model.upper()}")
    if config.policy_model == "openpi":
        print(f"Control mode: {config.control_mode}")
        if config.abs7d:
            print("abs7d: True")
    print(f"{'='*60}")
    print(f"Will evaluate {total_task_count} tasks across {len(task_suites)} task suites")
    print(f"Task suites: {list(task_suites.keys())}")
    print(f"Experiments per task: {get_effective_num_total_experiments(config)}")
    print(f"{'='*60}\n")

    # 4) 可选：按 assembled HDF5 实际存在的任务文件过滤（避免无 HDF5 时退化为默认 reset）
    if config.require_hdf5:
        if config.hdf5_folder is None:
            print("Error: --require_hdf5 requires --hdf5_folder to be set.")
            return
        hdf5_root = Path(config.hdf5_folder)
        if not hdf5_root.exists():
            print(f"Error: hdf5_folder does not exist: {hdf5_root}")
            return
        for suite in list(task_suites.keys()):
            keep: list[int] = []
            for tid in task_suites[suite]:
                if _has_task_hdf5(hdf5_root, suite, tid):
                    keep.append(tid)
            task_suites[suite] = keep
        total_task_count = sum(len(tasks) for tasks in task_suites.values())
        print(f"[require_hdf5] After filtering: {total_task_count} tasks\n")

    results = []
    completed_tasks = 0

    for task_suite, task_ids in sorted(task_suites.items()):
        for task_id in task_ids:
            result = run_single_evaluation(
                config,
                task_suite,
                task_id,
                workspace_root,
                run_timestamp=timestamp,
                run_output_dir=run_output_dir,
            )
            results.append(result)
            completed_tasks += 1

            # 每个 task 完成后打印一次只包含当前 task 的小表
            print_metrics_ascii_table([result])

            print(f"\nProgress: {completed_tasks}/{total_task_count} tasks completed")

    if config.output_format in ["json", "both"]:
        json_file = run_output_dir / f"success_rates_{model_name}_{timestamp}.json"
        save_success_rates_json(results, json_file, config)

    if config.output_format in ["txt", "both"]:
        txt_file = run_output_dir / f"success_rates_{model_name}_{timestamp}.txt"
        save_success_rates_txt(results, txt_file, config)

    print_summary(results)

    # 所有 task 完成后，再额外打印一次「包含全部任务」的 metrics 总览表
    print_metrics_ascii_table(results)


if __name__ == "__main__":
    main()
