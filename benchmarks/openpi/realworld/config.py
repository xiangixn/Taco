# SPDX-License-Identifier: BSD-3-Clause

"""Configuration, command-line options and task prompts for physical robot inference."""

from __future__ import annotations

import argparse
import json
import math
import yaml
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from benchmarks.common.tactile_image_layout import (
    TACTILE_IMAGE_LAYOUT_ALIASES,
    TACTILE_IMAGE_LAYOUT_CURRENT_LR,
    canonical_tactile_image_layout,
)

from .force_control import (
    DEFAULT_APPLIED_FORCE_CONTACT_TO_EEF_ROTVEC_RAD,
    DEFAULT_APPLIED_FORCE_MAX_POSITION_CORRECTION_M,
    DEFAULT_APPLIED_FORCE_POS_KP_M_PER_N,
    FORCE_GRIPPER_FF_K_LOAD_Z,
    FORCE_GRIPPER_SQUEEZE_KP_UNIT,
)
from .force_diagnostics import _tcp_force_finger_rotations
from .robot import XARM_UMI_EEF_OFFSET_FROM_LINK7_M
from .ros import TABERO_MARKER_POINTS_PER_SENSOR
from .video_recorder import VIDEO_SAVE_MODES

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_TASK_CONFIG_DIR = _PROJECT_ROOT / "benchmarks/datasets/realworld/config"
_TASK_SUITES = ("pick_and_place", "real_plus")


def _load_yaml_config(path: str | Path) -> dict[str, Any]:
    cfg_path = Path(path).expanduser()
    try:
        with cfg_path.open(encoding="utf-8") as config_file:
            return yaml.safe_load(config_file) or {}
    except FileNotFoundError:
        return {}


@dataclass
class OpenpiClientArguments:
    """Configuration for one real-robot inference run."""

    server_host: str = "127.0.1.1"
    server_port: int = 8000
    model_name: str = ""
    run_output_root: Path = _PROJECT_ROOT / "evaluation_results/real_robot_runs"
    task_suite: str = "pick_and_place"
    task_index: int = 5
    language_instruction: str = ""
    enable_prompt_hotkeys: bool = False

    # Base action targets use 20 Hz. Four intermediate points give a 100 Hz command stream.
    control_hz: float = 20.0
    interpolation_points: int = 4
    observation_hz: float = 20.0
    alignment_warn_ms: float = 50.0
    observation_age_warn_ms: float = 0.0
    # Legacy timing options accepted by older launch scripts.
    max_observation_age_sec: float = 0.0  # Legacy CLI compatibility; no age limit.
    max_alignment_skew_sec: float = 0.10
    max_wrist_skew_sec: float = 0.02
    inference_timeout_sec: float = 1.0
    action_hold_timeout_sec: float = 2.0
    startup_timeout_sec: float = 10.0
    max_control_gap_sec: float = 0.10
    initial_control_gap_sec: float = 0.25

    max_inference_steps: int = 0
    replan_steps: int = 15
    save_aligned_videos: bool = True
    video_save_mode: Literal["combined", "separate", "both"] = "both"
    save_action_log: bool = False
    enable_realworld_run_logging: bool = True

    record_tcp_force: bool = False
    squeeze_method: Literal["min", "sum"] = "min"
    # Tune squeeze Kp and feedforward per task using observed grip behavior.
    squeeze_kp: float = FORCE_GRIPPER_SQUEEZE_KP_UNIT
    squeeze_feedforward: float = FORCE_GRIPPER_FF_K_LOAD_Z
    # Select resultant or legacy force feedback using the measured contact response.
    tcp_force_mode: Literal["legacy", "resultant"] = "resultant"
    tcp_force_contact_rotvec: tuple[float, float, float] = DEFAULT_APPLIED_FORCE_CONTACT_TO_EEF_ROTVEC_RAD
    tcp_force_left_rotvec: tuple[float, float, float] | None = None
    tcp_force_right_rotvec: tuple[float, float, float] | None = None

    tactile_umi_config: str = "/home/hkust/tactile_umi/config/config.yaml"
    robot_ip: str = "192.168.1.244"
    third_camera_topic: str = "/third_camera/rgb/image_raw"
    wrist_camera_topic: str = "/wrist_camera/rgb/image_raw"
    # The motor topic mirrors replay commands. The servo topic drives the physical gripper.
    gripper_topic: str = "/umi/motor_position"
    gripper_state_topic: str = "/gripper/position"
    servo_topic: str = "/umi/servo_position"
    publish_gripper_motor_topic: bool = False
    publish_servo_topic: bool = True

    tactile_topic_prefix: str = "/xense"
    tactile_image_layout: str = TACTILE_IMAGE_LAYOUT_CURRENT_LR
    tactile_marker_points_per_sensor: int = TABERO_MARKER_POINTS_PER_SENSOR
    enable_causal_force_filter: bool = False

    enable_gripper: bool = True
    # Physical motor endpoints in radians; the hardware YAML can override these.
    gripper_open_value: float = 0.0
    gripper_close_value: float = 2.95
    # Raw gripper coordinates of the training dataset.
    gripper_train_open_value: float = 0.0
    gripper_train_close_value: float = -4.8
    gripper_target_open: float = 0.0
    gripper_target_close: float = 2.8
    servo_input_min: float = 2753.0
    servo_input_max: float = 2808.0
    enable_force_kp_gripper: bool = False
    enable_applied_force_admittance: bool = False
    # Tune the XYZ position gains per task using measured end-effector behavior.
    applied_force_pos_kp_m_per_n: tuple[float, float, float] = DEFAULT_APPLIED_FORCE_POS_KP_M_PER_N
    applied_force_contact_to_eef_rotvec_rad: tuple[float, float, float] = (
        DEFAULT_APPLIED_FORCE_CONTACT_TO_EEF_ROTVEC_RAD
    )
    # Maximum norm of the position correction in metres. Zero disables clipping.
    applied_force_max_position_correction_m: float = DEFAULT_APPLIED_FORCE_MAX_POSITION_CORRECTION_M
    save_force_plot: bool = True
    show_force_plot: bool = False
    force_plot_show_raw_z: bool = False

    cartesian_speed: float = 40.0
    cartesian_mvacc: float = 300.0
    cartesian_motion_wait: bool = False
    cartesian_wait_timeout_sec: float | None = 10.0
    enable_workspace_clip: bool = False
    # Workspace bounds in the SDK base frame, in metres.
    workspace_x_m: tuple[float, float] = (0.27, 0.39)
    workspace_y_m: tuple[float, float] = (-0.14, 0.09)
    workspace_z_m: tuple[float, float] = (0.19, 0.30)

    # Translation from link 7 to the training tool point, in body-frame metres.
    eef_offset_body_m: tuple[float, float, float] = (
        float(XARM_UMI_EEF_OFFSET_FROM_LINK7_M[0]),
        float(XARM_UMI_EEF_OFFSET_FROM_LINK7_M[1]),
        float(XARM_UMI_EEF_OFFSET_FROM_LINK7_M[2]),
    )
    # joint uses SDK joint angles; eef uses SDK mm/deg; eef-remap uses Tabero metres/rotvec.
    control_mode: str = "eef-remap"
    state_mode: str = "eef"
    state_gripper_map_to_unit: bool = True
    action_units: str = "deg"
    action_mode: str = "absolute"
    gripper_input_mode: str = "auto"


def apply_hardware_config(args: OpenpiClientArguments) -> None:
    cfg = _load_yaml_config(args.tactile_umi_config)
    cam = cfg.get("camera_settings", {})
    args.third_camera_topic = cam.get("third_camera_topic", args.third_camera_topic)
    args.wrist_camera_topic = cam.get("wrist_camera_topic", args.wrist_camera_topic)

    arm = cfg.get("arm_settings", {})
    args.robot_ip = arm.get("ip", args.robot_ip)

    tactile = cfg.get("tactile_settings", {})
    if tactile.get("topic_prefix") is not None:
        args.tactile_topic_prefix = str(tactile["topic_prefix"])

    grip = cfg.get("gripper_settings", {})
    motor_min = float(grip.get("motor_position_min", args.gripper_close_value))
    motor_max = float(grip.get("motor_position_max", args.gripper_open_value))
    args.gripper_close_value = motor_min
    args.gripper_open_value = motor_max
    if grip.get("servo_input_min") is not None:
        args.servo_input_min = float(grip["servo_input_min"])
    if grip.get("servo_input_max") is not None:
        args.servo_input_max = float(grip["servo_input_max"])
    if grip.get("umi_motor_topic") is not None:
        args.gripper_topic = str(grip["umi_motor_topic"])
    if grip.get("umi_servo_topic") is not None:
        args.servo_topic = str(grip["umi_servo_topic"])
    if grip.get("actual_gripper_topic") is not None:
        args.gripper_state_topic = str(grip["actual_gripper_topic"])
    elif grip.get("gripper_topic") is not None:
        args.gripper_state_topic = str(grip["gripper_topic"])


def resolve_task_prompt(task_suite: str, task_index: int, language_instruction: str) -> str:
    if prompt := language_instruction.strip():
        return prompt
    if task_suite not in _TASK_SUITES:
        raise ValueError(f"Unsupported realworld task suite: {task_suite!r}")

    config_path = _TASK_CONFIG_DIR / f"{task_suite}.json"
    try:
        with config_path.open(encoding="utf-8") as config_file:
            config = json.load(config_file)
        prompts = {task["task_id"]: task["language_instruction"] for task in config["tasks"]}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"Cannot load realworld task prompts from {config_path}: {exc}") from exc

    if task_index not in prompts:
        raise ValueError(f"No task {task_index} in {task_suite}; pass --language-instruction to set its prompt")
    prompt = prompts[task_index]
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"Task {task_index} in {config_path} has no language instruction")
    return prompt.strip()


def parse_cli(argv, defaults: OpenpiClientArguments):
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument(
        "--squeeze-method",
        choices=("min", "sum"),
        default=defaults.squeeze_method,
        help="Gripper squeeze scalar: min = 2*min(|Lz|, |Rz|); sum = |Lz| + |Rz|.",
    )
    parser.add_argument(
        "--squeeze-kp",
        type=float,
        default=defaults.squeeze_kp,
        help="Gripper squeeze gain in normalized opening units per N. Tune per task based on grip behavior.",
    )
    parser.add_argument(
        "--squeeze-feedforward",
        type=float,
        default=defaults.squeeze_feedforward,
        help=(
            "Boost the squeeze target after contact by multiplying it by (1 + boost). "
            "Tune per task based on grip behavior."
        ),
    )
    parser.add_argument(
        "--tcp-force-mode",
        choices=("legacy", "resultant"),
        default=defaults.tcp_force_mode,
        help=(
            "Position feedback and diagnostics: legacy applied force or per-finger TCP vector sum projected to base "
            "(default: %(default)s). Choose based on the observed contact behavior."
        ),
    )
    parser.add_argument(
        "--tcp-frame-info",
        action="store_true",
        help="Print the selected force-frame configuration without connecting to hardware.",
    )
    tcp_mode = parser.add_mutually_exclusive_group()
    record_flags = ("--record-tcp-force",)
    convert_flags = ("--convert-tcp-force",)
    if defaults.tcp_force_mode == "resultant":
        record_flags += ("--record-base-force",)
        convert_flags += ("--convert-base-force",)
    tcp_mode.add_argument(
        *record_flags, action="store_true", help="Record a force JSONL and 3x3 plot using the selected TCP force mode."
    )
    tcp_mode.add_argument(
        *convert_flags,
        type=Path,
        metavar="TASK_DIR_RUN_DIR_OR_JSONL",
        help=(
            "Offline only: convert forces.jsonl, a run directory, or all immediate task*_run* directories in a task; no"
            " hardware/policy connection."
        ),
    )
    parser.add_argument(
        "--tcp-force-skip-existing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Offline: skip complete outputs for the selected mode (default on). Disable to regenerate those outputs.",
    )
    parser.add_argument(
        "--tcp-force-output-dir",
        type=Path,
        help=(
            "Offline TCP output directory (default: source directory); task batches use one subdirectory per run. Use"
            " --no-tcp-force-skip-existing to overwrite TCP outputs."
        ),
    )
    parser.add_argument(
        "--tcp-force-contact-rotvec",
        type=float,
        nargs=3,
        metavar=("RX", "RY", "RZ"),
        help="Shared contact-to-TCP rotation (rad), used when a finger rotation inherits it.",
    )
    for side in ("left", "right"):
        parser.add_argument(
            f"--tcp-force-{side}-rotvec",
            type=float,
            nargs=3,
            metavar=("RX", "RY", "RZ"),
            help=(
                f"{side.capitalize()} finger mounting rotation (rad). Legacy mode inherits the contact rotation;"
                " resultant mode uses its per-finger default."
            ),
        )
    parser.add_argument(
        "--save-aligned-videos",
        action=argparse.BooleanOptionalAction,
        default=defaults.save_aligned_videos,
        help="Enable the independent camera/tactile recorder (default on).",
    )
    parser.add_argument(
        "--video-save-mode",
        choices=VIDEO_SAVE_MODES,
        default=defaults.video_save_mode,
        help="combined: one 720p/20 FPS four-panel MP4; separate: four timestamped MP4s; both: all five (default).",
    )
    parser.add_argument(
        "--save-action-log",
        action="store_true",
        default=defaults.save_action_log,
        help="Save per-action state, command and control diagnostics as JSONL (default off).",
    )
    parser.add_argument(
        "--enable-realworld-run-logging",
        dest="enable_realworld_run_logging",
        action="store_true",
        default=defaults.enable_realworld_run_logging,
        help=(
            "Write aligned force/gripper samples to forces.jsonl and add force metrics "
            "to summary.txt (enabled by default; this flag is optional)."
        ),
    )
    parser.add_argument(
        "--enable-force-kp-gripper",
        action="store_true",
        default=False,
        help=(
            "Adjust gripper opening/closing from predicted vs measured squeeze force "
            "using the configured squeeze calculation, gain and feedforward (default off)."
        ),
    )
    parser.add_argument(
        "--enable-causal-force-filter",
        action="store_true",
        default=False,
        help=(
            "Enable causal XYZ force spike filtering (default off). Online: filter sensor measurements; offline TCP"
            " conversion: filter each finger's logged raw force before rotation for plotting. Predicted forces are"
            " unchanged."
        ),
    )
    parser.add_argument(
        "--enable-applied-force-admittance",
        action="store_true",
        default=False,
        help="Enable Tabero-style applied-force position admittance in eef-remap mode (default off).",
    )
    parser.add_argument(
        "--applied-force-pos-kp",
        type=float,
        nargs=3,
        metavar=("KX", "KY", "KZ"),
        default=defaults.applied_force_pos_kp_m_per_n,
        help=(
            "XYZ position gain Kp in m/N (default: -1e-4 -1e-4 -1e-4). "
            "Tune per task based on contact and end-effector motion."
        ),
    )
    parser.add_argument(
        "--applied-force-contact-to-eef-rotvec",
        type=float,
        nargs=3,
        metavar=("RX", "RY", "RZ"),
        help="Contact-to-EEF rotation (rad) for legacy position feedback or shared resultant fallback.",
    )
    parser.add_argument(
        "--applied-force-max-position-correction-m",
        type=float,
        default=defaults.applied_force_max_position_correction_m,
        help=(
            "Maximum norm of one admittance position correction in metres; 0 disables clipping (default: %(default)g)."
        ),
    )
    parser.add_argument(
        "--save-force-plot",
        action=argparse.BooleanOptionalAction,
        default=defaults.save_force_plot,
        help="Save the full-run force plot image when program exits (default on).",
    )
    parser.add_argument(
        "--show-force-plot",
        action="store_true",
        default=defaults.show_force_plot,
        help="Opt in to the live force GUI; default collects values and renders once after stop.",
    )
    parser.add_argument(
        "--show-force-plot-raw-z",
        dest="force_plot_show_raw_z",
        action="store_true",
        default=defaults.force_plot_show_raw_z,
        help="Compare raw vs causal-filtered measured Z-force curves (default off).",
    )
    parser.add_argument(
        "--tactile-image-layout",
        type=str,
        choices=sorted(TACTILE_IMAGE_LAYOUT_ALIASES),
        default=defaults.tactile_image_layout,
        help=(
            "Tactile image layout matching the served checkpoint (default: %(default)s). "
            "current_lr/current uses the aligned current left/right images. "
            "mosaic_4x4/history uses eight frames per finger."
        ),
    )
    parser.add_argument(
        "--model-name",
        type=str,
        help=(
            "Required for online inference. Model/checkpoint label below the run output root, for example "
            "pi05_lora_tacfield_realworld_task820_nostate_step29999."
        ),
    )
    parser.add_argument(
        "--run-output-root",
        type=Path,
        default=defaults.run_output_root,
        help="Save all run artifacts under ROOT/<model>/task_<id>/<run>/ (default: %(default)s).",
    )
    parser.add_argument(
        "--task-suite",
        choices=_TASK_SUITES,
        default=defaults.task_suite,
        help="Select the realworld task JSON used to resolve prompts (default: %(default)s).",
    )
    parser.add_argument(
        "--task-index",
        type=int,
        default=defaults.task_index,
        help="Nonnegative task_id in the selected suite; custom ids require --language-instruction.",
    )
    parser.add_argument(
        "--language-instruction",
        type=str,
        default=defaults.language_instruction,
        help="Override the preset task prompt sent to OpenPI.",
    )
    parser.add_argument(
        "--enable-prompt-hotkeys",
        action="store_true",
        help="Press g for Gently or f for Firmly without Enter; preserve the rest of the prompt.",
    )
    parser.add_argument(
        "--control-mode",
        type=str,
        choices=("joint", "eef", "eef-remap"),
        default=defaults.control_mode,
        help=(
            f"Arm/action control mode (default: {defaults.control_mode}): joint=[7 joints,gripper], "
            "eef=direct SDK mm/deg EEF, eef-remap=Tabero m/rotvec(rad) EEF reverse offset."
        ),
    )
    parser.add_argument(
        "--enable-workspace-clip",
        action="store_true",
        default=defaults.enable_workspace_clip,
        help="Clip inverse-mapped SDK XYZ to the configured workspace bounds (default off).",
    )
    parser.add_argument(
        "--state-mode",
        type=str,
        choices=("joint", "eef"),
        default=None,
        help=(
            "State source for inference: 'joint' (joint angles+gripper) or 'eef' (EEF pose+gripper); defaults to match"
            " control mode."
        ),
    )
    parser.add_argument(
        "--state-gripper-map",
        action="store_true",
        default=defaults.state_gripper_map_to_unit,
        help="When using --state-mode=eef, map gripper raw motor->[0,1] for model input.",
    )
    parser.add_argument(
        "--action-units",
        type=str,
        choices=("deg", "rad", "auto"),
        default=defaults.action_units,
        help="Interpret joint policy action values: deg direct, rad converted to deg, or legacy auto-detect.",
    )
    parser.add_argument(
        "--action-mode",
        type=str,
        choices=("absolute",),
        default=defaults.action_mode,
        help="Absolute targets are required for timestamp-aligned asynchronous ensembling.",
    )
    parser.add_argument(
        "--gripper-input-mode",
        type=str,
        choices=("auto", "raw", "unit", "neg1-zero", "binary"),
        default=defaults.gripper_input_mode,
        help=(
            "Interpret policy gripper scalar before raw->target mapping. "
            "auto uses unit for eef-remap and raw for joint/eef."
        ),
    )
    parser.add_argument(
        "--gripper-target-open",
        type=float,
        default=defaults.gripper_target_open,
        help="Final gripper command corresponding to raw open value (default 0.0).",
    )
    parser.add_argument(
        "--gripper-target-close",
        type=float,
        default=defaults.gripper_target_close,
        help="Final gripper command corresponding to raw close value (default 2.8).",
    )
    parser.add_argument(
        "--gripper-train-open",
        type=float,
        default=defaults.gripper_train_open_value,
        help="Raw model training-space gripper open value (default 0.0). Used with --gripper-input-mode raw.",
    )
    parser.add_argument(
        "--gripper-train-close",
        type=float,
        default=defaults.gripper_train_close_value,
        help="Raw model training-space gripper close value (default -4.8). Used with --gripper-input-mode raw.",
    )
    parser.add_argument(
        "--observation-hz",
        type=float,
        default=defaults.observation_hz,
        help="Observation clock rate anchored to the first submitted camera frame (default: %(default)s Hz).",
    )
    parser.add_argument(
        "--alignment-warn-ms",
        type=float,
        help=f"Warn above this timestamp skew (default: {defaults.alignment_warn_ms:g} ms).",
    )
    parser.add_argument(
        "--observation-age-warn-ms",
        type=float,
        help=(
            "Third-camera frame age threshold in ms; 0 disables this warning (default:"
            f" {defaults.observation_age_warn_ms:g})."
        ),
    )
    parser.add_argument(
        "--observation-warn-ms",
        type=float,
        help="Legacy option that sets both thresholds unless a specific threshold is provided.",
    )
    parser.add_argument(
        "--max-observation-age-sec",
        type=float,
        default=defaults.max_observation_age_sec,
        help=(
            "Deprecated compatibility option; ignored. The latest available aligned observation is used without an age"
            " limit."
        ),
    )
    parser.add_argument(
        "--max-alignment-skew-sec",
        type=float,
        default=defaults.max_alignment_skew_sec,
        help="Deprecated compatibility option; ignored. State/tactile inputs use the closest queued sample.",
    )
    parser.add_argument(
        "--max-wrist-skew-sec",
        type=float,
        default=defaults.max_wrist_skew_sec,
        help="Deprecated compatibility option; ignored. Wrist input uses the closest queued sample.",
    )
    parser.add_argument(
        "--inference-timeout-sec",
        type=float,
        default=defaults.inference_timeout_sec,
        help="Seconds to wait for a WebSocket reply after sending a request (default: %(default)g).",
    )
    parser.add_argument(
        "--action-hold-timeout-sec",
        type=float,
        default=defaults.action_hold_timeout_sec,
        help="Seconds to hold the last target while no future action is available (default: %(default)g).",
    )
    cli = parser.parse_args(argv)
    for flag, value in (("--squeeze-kp", cli.squeeze_kp), ("--squeeze-feedforward", cli.squeeze_feedforward)):
        if not math.isfinite(value) or value < 0.0:
            parser.error(f"{flag} must be finite and nonnegative")
    resultant = cli.tcp_force_mode == "resultant"
    if cli.tcp_force_contact_rotvec is None:
        cli.tcp_force_contact_rotvec = (
            cli.applied_force_contact_to_eef_rotvec
            if resultant and cli.applied_force_contact_to_eef_rotvec is not None
            else defaults.tcp_force_contact_rotvec
        )
    if cli.applied_force_contact_to_eef_rotvec is None:
        cli.applied_force_contact_to_eef_rotvec = defaults.applied_force_contact_to_eef_rotvec_rad
    cli.tcp_force_left_rotvec, cli.tcp_force_right_rotvec = _tcp_force_finger_rotations(
        cli.tcp_force_mode, cli.tcp_force_left_rotvec, cli.tcp_force_right_rotvec
    )
    return parser, cli


def online_arguments(parser, cli, defaults: OpenpiClientArguments) -> OpenpiClientArguments:
    if not cli.model_name or not cli.model_name.strip():
        parser.error("--model-name is required for online inference")
    if cli.task_index < 0:
        parser.error("--task-index must be nonnegative")
    try:
        prompt = resolve_task_prompt(cli.task_suite, cli.task_index, cli.language_instruction)
    except ValueError as exc:
        parser.error(str(exc))

    def warning_threshold(explicit, default):
        if explicit is not None:
            return explicit
        return default if cli.observation_warn_ms is None else cli.observation_warn_ms

    state_mode = cli.state_mode if cli.state_mode is not None else ("joint" if cli.control_mode == "joint" else "eef")
    return replace(
        defaults,
        alignment_warn_ms=warning_threshold(cli.alignment_warn_ms, defaults.alignment_warn_ms),
        observation_age_warn_ms=warning_threshold(cli.observation_age_warn_ms, defaults.observation_age_warn_ms),
        record_tcp_force=bool(cli.record_tcp_force),
        squeeze_method=cli.squeeze_method,
        squeeze_kp=cli.squeeze_kp,
        squeeze_feedforward=cli.squeeze_feedforward,
        tcp_force_mode=cli.tcp_force_mode,
        tcp_force_contact_rotvec=tuple(cli.tcp_force_contact_rotvec),
        tcp_force_left_rotvec=None if cli.tcp_force_left_rotvec is None else tuple(cli.tcp_force_left_rotvec),
        tcp_force_right_rotvec=None if cli.tcp_force_right_rotvec is None else tuple(cli.tcp_force_right_rotvec),
        observation_hz=cli.observation_hz,
        max_observation_age_sec=cli.max_observation_age_sec,
        max_alignment_skew_sec=cli.max_alignment_skew_sec,
        max_wrist_skew_sec=cli.max_wrist_skew_sec,
        inference_timeout_sec=cli.inference_timeout_sec,
        action_hold_timeout_sec=cli.action_hold_timeout_sec,
        save_aligned_videos=bool(cli.save_aligned_videos),
        video_save_mode=cli.video_save_mode,
        save_action_log=bool(cli.save_action_log),
        enable_realworld_run_logging=bool(cli.enable_realworld_run_logging),
        enable_force_kp_gripper=bool(cli.enable_force_kp_gripper),
        enable_causal_force_filter=bool(cli.enable_causal_force_filter),
        enable_applied_force_admittance=bool(cli.enable_applied_force_admittance),
        applied_force_pos_kp_m_per_n=tuple(float(value) for value in cli.applied_force_pos_kp),
        applied_force_contact_to_eef_rotvec_rad=tuple(
            float(value) for value in cli.applied_force_contact_to_eef_rotvec
        ),
        applied_force_max_position_correction_m=float(cli.applied_force_max_position_correction_m),
        save_force_plot=bool(cli.save_force_plot),
        show_force_plot=bool(cli.show_force_plot),
        force_plot_show_raw_z=bool(cli.force_plot_show_raw_z),
        tactile_image_layout=canonical_tactile_image_layout(cli.tactile_image_layout),
        model_name=str(cli.model_name),
        run_output_root=cli.run_output_root.expanduser().resolve(),
        task_suite=cli.task_suite,
        task_index=int(cli.task_index),
        language_instruction=prompt,
        enable_prompt_hotkeys=bool(cli.enable_prompt_hotkeys),
        control_mode=str(cli.control_mode),
        enable_workspace_clip=bool(cli.enable_workspace_clip),
        state_mode=str(state_mode),
        state_gripper_map_to_unit=bool(cli.state_gripper_map),
        action_units=str(cli.action_units),
        action_mode=str(cli.action_mode),
        gripper_input_mode=str(cli.gripper_input_mode),
        gripper_train_open_value=float(cli.gripper_train_open),
        gripper_train_close_value=float(cli.gripper_train_close),
        gripper_target_open=float(cli.gripper_target_open),
        gripper_target_close=float(cli.gripper_target_close),
    )
