#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause

"""OpenPI / Tabero 真机推理入口。运行参数和离线力转换说明见上一级 README。"""

from __future__ import annotations

import json
import numpy as np
import os
import queue
import select
import shutil
import sys
import termios
import time
import tty
from dataclasses import dataclass
from pathlib import Path
from scipy.spatial.transform import Rotation as R
from typing import Any, TextIO

import cv2

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from benchmarks.common.tactile_image_layout import canonical_tactile_image_layout
from benchmarks.openpi.realworld.config import (
    OpenpiClientArguments,
    apply_hardware_config,
    online_arguments,
    parse_cli,
    resolve_task_prompt,
)
from benchmarks.openpi.realworld.force_control import (
    FORCE_GRIPPER_MEAS_FILTER_ALPHA,
    FORCE_GRIPPER_SQUEEZE_DEADZONE,
    AppliedForceAdmittanceController,
    ResultantForceAdmittanceController,
)
from benchmarks.openpi.realworld.force_diagnostics import (
    TcpForceRecorder,
    _create_force_plot,
    _update_force_plot,
    _write_async_event,
    convert_tcp_force_path,
)
from benchmarks.openpi.realworld.observation import CameraObservationSource, Ros2TactileAdapter
from benchmarks.openpi.realworld.robot import XArmController
from benchmarks.openpi.realworld.ros import TABERO_MARKER_POINTS_PER_SENSOR, Ros2IO
from benchmarks.openpi.realworld.run_logger import (
    RealworldRunInfo,
    RealworldRunLogger,
    create_realworld_run_dir,
    normalize_realworld_model_name,
    write_realworld_run_result,
)
from benchmarks.openpi.realworld.runtime import _AsyncPolicyRuntime, _prompt_with_grasp_mode
from benchmarks.openpi.realworld.video_recorder import ProcessVideoRecorder
from benchmarks.openpi.temporal_action_buffer import TemporalActionBuffer

_OPENPI_CLIENT_SRC = _PROJECT_ROOT / "benchmarks" / "openpi" / "openpi-client" / "src"
if str(_OPENPI_CLIENT_SRC) not in sys.path:
    sys.path.insert(0, str(_OPENPI_CLIENT_SRC))


class _EndRunRequested(Exception):
    pass


class _RunEndKey:
    """Read run hotkeys without Enter; restore settings before the result prompt."""

    def __init__(self, on_prompt_mode=None):
        self._fd = None
        self._settings = None
        self.requested = False
        self.on_prompt_mode = on_prompt_mode

    def start(self):
        if sys.stdin is not None and sys.stdin.isatty():
            self._fd = sys.stdin.fileno()
            self._settings = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)

    def on_plot_key(self, event):
        self._handle_key(event.key)

    def _handle_key(self, key):
        if self.requested:
            return
        if key in ("e", "E"):
            self.requested = True
        elif self.on_prompt_mode is not None and key in ("f", "F", "g", "G"):
            self.on_prompt_mode("gentle" if key.lower() == "g" else "firm")

    def check(self):
        if self._fd is not None:
            while select.select([self._fd], [], [], 0)[0]:
                key = os.read(self._fd, 1)
                if not key:
                    break
                self._handle_key(key.decode("ascii", errors="ignore"))
        if self.requested:
            raise _EndRunRequested()

    def close(self):
        if self._settings is not None:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._settings)
            self._settings = None
        self._fd = None


def _slugify_task_name(task_name: str) -> str:
    cleaned = "".join(ch.lower() if ch.isalnum() else "_" for ch in task_name.strip())
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    cleaned = cleaned.strip("_")
    return cleaned or "task"


def _prompt_manual_run_result() -> str | None:
    if sys.stdin is None or not sys.stdin.isatty():
        print("[OpenPI-Real] 无交互终端，本次结果保留为未标注。")
        return None
    while True:
        try:
            answer = input("本次任务结果：输入 s=成功 / f=失败 / d=删除本次记录，然后按 Enter：").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\n[OpenPI-Real] 未输入结果，本次保留为未标注。")
            return None
        if answer == "s":
            return "success"
        if answer == "f":
            return "failure"
        if answer == "d":
            return "delete"
        print("请输入 s、f 或 d；Ctrl+C 可跳过标注。")


def _finalize_manual_run_result(run_info: RealworldRunInfo, *, finish_reason: str) -> bool:
    """Label this run; return True only when its records were deleted."""
    manual_result = _prompt_manual_run_result()
    if manual_result == "delete":
        shutil.rmtree(run_info.run_dir)
        print(f"[OpenPI-Real] 已删除本次运行的全部记录：{run_info.run_dir}")
        return True
    elif manual_result is not None:
        summary_path = write_realworld_run_result(run_info, finish_reason=finish_reason, manual_result=manual_result)
        result_label = "成功" if manual_result == "success" else "失败"
        print(f"[OpenPI-Real] 已记录人工结果：{result_label}，保存至 {summary_path}")
    return False


def _validate_run_settings(args: OpenpiClientArguments) -> None:
    if args.control_hz != 20.0 or args.replan_steps != 15 or args.interpolation_points != 4:
        raise ValueError(
            "This runtime uses 20 Hz actions, first 15 steps/chunk, and 4 interpolation points (100 Hz sends)."
        )
    if args.action_mode != "absolute":
        raise ValueError(
            "Temporal ensembling requires --action-mode absolute; delta chunks have no shared absolute target."
        )
    if args.cartesian_motion_wait:
        raise ValueError("Asynchronous realworld execution requires cartesian_motion_wait=False.")
    for name in (
        "inference_timeout_sec",
        "action_hold_timeout_sec",
        "startup_timeout_sec",
        "max_control_gap_sec",
        "initial_control_gap_sec",
        "observation_hz",
        "alignment_warn_ms",
    ):
        value = getattr(args, name)
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")
    if not np.isfinite(args.observation_age_warn_ms) or args.observation_age_warn_ms < 0:
        raise ValueError("observation_age_warn_ms must be finite and nonnegative (0 disables it)")
    if args.initial_control_gap_sec < args.max_control_gap_sec:
        raise ValueError("initial_control_gap_sec must be >= max_control_gap_sec")
    if args.save_aligned_videos:
        for binary in ("ffmpeg", "ffprobe"):
            if shutil.which(binary) is None:
                raise RuntimeError(f"{binary} is required for video recording; install it before starting")


def _make_force_controller(args: OpenpiClientArguments):
    if not args.enable_applied_force_admittance:
        return None
    resultant = args.tcp_force_mode == "resultant"
    controller_type = ResultantForceAdmittanceController if resultant else AppliedForceAdmittanceController
    finger_rotations = (
        {"left_rotvec": args.tcp_force_left_rotvec, "right_rotvec": args.tcp_force_right_rotvec} if resultant else {}
    )
    if resultant:
        args.record_tcp_force = True
    return controller_type(
        pos_kp_m_per_n=tuple(args.applied_force_pos_kp_m_per_n),
        contact_to_eef_rotvec_rad=(
            args.tcp_force_contact_rotvec if resultant else args.applied_force_contact_to_eef_rotvec_rad
        ),
        max_position_correction_m=float(args.applied_force_max_position_correction_m),
        **finger_rotations,
    )


def _print_run_settings(args, model_name, prompt, control_mode, state_mode, applied_force_controller):
    force_action_start = 8 if control_mode == "joint" else 7
    action_min_dim = force_action_start + (6 if args.enable_applied_force_admittance else 0)
    print(
        f"[OpenPI-Real] model_name={model_name}, task_suite={args.task_suite}, "
        f"task_index={args.task_index}, prompt='{prompt}'"
    )
    print(f"[OpenPI-Real] server={args.server_host}:{args.server_port}, hz={args.control_hz}")
    print(f"[OpenPI-Real] cameras: third={args.third_camera_topic}, wrist={args.wrist_camera_topic}")
    print(f"[OpenPI-Real] tactile_image_layout={args.tactile_image_layout}")
    print(
        f"[OpenPI-Real] xArm ip={args.robot_ip}, tactile=ros prefix={args.tactile_topic_prefix!r},"
        f" enable_gripper={args.enable_gripper}"
    )
    if control_mode == "joint":
        layout_msg = (
            "state=(8,) xArm joint_deg[:7]+gripper_raw; "
            "action[:7] -> xArm set_servo_angle_j deg direct or rad->deg, action[7] -> gripper."
        )
    elif control_mode == "eef":
        layout_msg = (
            "state=(7,) raw SDK eef mm/deg+gripper; "
            "action[:6] -> xArm set_position directly as mm/deg, action[6] -> gripper."
        )
    else:
        layout_msg = (
            "state=(7,) Tabero eef m/rotvec(rad)+gripper; "
            "action[:6] m/rotvec(rad) reverse offset -> SDK mm/deg, action[6] unit -> raw gripper."
        )
    print(f"[OpenPI-Real] control_mode={control_mode}: {layout_msg}")
    if control_mode == "eef-remap":
        if args.enable_workspace_clip:
            print(
                "[OpenPI-Real] workspace clip enabled (SDK metres): "
                f"x={tuple(args.workspace_x_m)}, y={tuple(args.workspace_y_m)}, "
                f"z={tuple(args.workspace_z_m)}"
            )
        else:
            print("[OpenPI-Real] workspace clip disabled; inverse-mapped SDK XYZ is sent unchanged.")
    print(
        f"[OpenPI-Real] gripper: policy -> raw [{args.gripper_open_value:g}, {args.gripper_close_value:g}] "
        f"-> target [{args.gripper_target_open:g}, {args.gripper_target_close:g}] "
        f"(input_mode={args.gripper_input_mode})."
    )
    arm_cmd_name = "set_servo_angle_j" if control_mode == "joint" else "set_position"
    if control_mode == "joint":
        print(
            f"[OpenPI-Real] execute_arm=True：策略动作会下发 xArm {arm_cmd_name}；joint 固定使用 servo_j / mode=1 流式控制。"
        )
    else:
        print(
            f"[OpenPI-Real] execute_arm=True：策略动作会下发 xArm {arm_cmd_name}；"
            f" cartesian_motion_wait={args.cartesian_motion_wait}"
            + (
                f", timeout={args.cartesian_wait_timeout_sec}s"
                if args.cartesian_motion_wait and args.cartesian_wait_timeout_sec is not None
                else ""
            )
            + "，mode=7 在线重规划，不等待到位。"
        )
    inf_msg = (
        f"max_inference_steps={args.max_inference_steps}"
        if args.max_inference_steps > 0
        else "max_inference_steps<=0 (unbounded; Ctrl+C to stop)"
    )
    age_warning = f"{args.observation_age_warn_ms:g}ms" if args.observation_age_warn_ms else "off"
    print(
        f"[OpenPI-Real] async: observation={args.observation_hz:g}Hz, "
        f"alignment warning={args.alignment_warn_ms:g}ms, "
        f"observation age warning={age_warning}; "
        f"infer when ready; first {args.replan_steps} steps/chunk, "
        f"action={args.control_hz:g}Hz, send={args.control_hz * (args.interpolation_points + 1):g}Hz, "
        f"tactile_history=one sample after each {args.control_hz:g}Hz base action step, "
        "first chunk starts at receipt, later chunks align to camera time; "
        "arm/force/gripper use RTC ensemble; "
        f"dispatch gap limits: initial={args.initial_control_gap_sec * 1000:g}ms, "
        f"steady={args.max_control_gap_sec * 1000:g}ms; "
        f"WebSocket reply timeout={args.inference_timeout_sec:g}s, "
        f"temporary horizon gaps hold the last target for at most {args.action_hold_timeout_sec:g}s ({inf_msg})."
    )
    state_shape = "(8,)" if state_mode == "joint" else "(7,)"
    print(
        f"[OpenPI-Real] Tabero shapes: image=(224,224,3), state={state_shape}, "
        f"action=(>={action_min_dim},), optional force action dims start at {force_action_start}, "
        "tactile_force=(8,6), tactile_marker=(9,440,2)"
    )
    if args.enable_force_kp_gripper:
        print(
            "[OpenPI-Real] force KP gripper enabled: "
            f"squeeze_method={args.squeeze_method}, squeeze_kp_unit={args.squeeze_kp:.4f}, "
            f"squeeze_deadzone={FORCE_GRIPPER_SQUEEZE_DEADZONE:.3f}, "
            f"meas_alpha={FORCE_GRIPPER_MEAS_FILTER_ALPHA:.2f}, "
            f"target_boost_gain={args.squeeze_feedforward:.2f}."
        )
    if applied_force_controller is not None:
        print(
            "[OpenPI-Real] applied-force admittance enabled: "
            f"pos_kp_m_per_n={tuple(args.applied_force_pos_kp_m_per_n)}, "
            f"contact_to_eef_rotvec_rad={tuple(args.applied_force_contact_to_eef_rotvec_rad)}, "
            f"max_position_correction_m={args.applied_force_max_position_correction_m:g}."
        )


def _wait_for_sensors(args, ros_io, xarm, tactile, tactile_prefix):
    t0 = time.time()
    while time.time() - t0 < 10.0:
        cameras_ready = ros_io.third_buf.latest() is not None and ros_io.wrist_buf.latest() is not None
        xarm_ready = xarm.feedback_ready()
        tactile_ready = tactile.ready()
        gripper_ready = (not args.enable_gripper) or (ros_io.gripper_state_buf.latest() is not None)
        if cameras_ready and xarm_ready and tactile_ready and gripper_ready:
            break
        time.sleep(0.02)
    if ros_io.third_buf.latest() is None:
        raise RuntimeError("No third-camera ROS frames within timeout.")
    if ros_io.wrist_buf.latest() is None:
        raise RuntimeError("No wrist-camera ROS frames within timeout.")
    if not xarm.feedback_ready():
        raise RuntimeError("No xArm realtime feedback or SDK status report within timeout.")
    if not tactile.ready():
        raise RuntimeError(
            f"No valid Xense frame from both sides of {tactile_prefix}/{{left,right}}/frame within timeout."
        )
    if args.enable_gripper and ros_io.gripper_state_buf.latest() is None:
        raise RuntimeError(
            "No real gripper state within timeout. "
            "Check --gripper-state-topic, or gripper_settings.actual_gripper_topic / gripper_topic in YAML."
        )


@dataclass
class _RunLogs:
    args: OpenpiClientArguments
    run_info: RealworldRunInfo
    inference_file: TextIO | None = None
    action_file: TextIO | None = None
    logger: RealworldRunLogger | None = None
    tcp_recorder: TcpForceRecorder | None = None
    plot: dict[str, Any] | None = None

    def open(self, run_output_dir: Path) -> None:
        run_output_dir.mkdir(parents=True, exist_ok=True)
        if self.args.record_tcp_force:
            self.tcp_recorder = TcpForceRecorder(
                run_output_dir,
                contact_rotvec=self.args.tcp_force_contact_rotvec,
                left_rotvec=self.args.tcp_force_left_rotvec,
                right_rotvec=self.args.tcp_force_right_rotvec,
                enable_causal_force_filter=self.args.enable_causal_force_filter,
                measurement_already_filtered=True,
                mode=self.args.tcp_force_mode,
            )
            print(
                f"[OpenPI-Real] TCP force diagnostics: {self.tcp_recorder.jsonl_path}; "
                "fixed rotations are stored in the metadata record"
            )
        inference_log_path = run_output_dir / "openpi_realworld_inference_log.jsonl"
        self.inference_file = inference_log_path.open("a", encoding="utf-8")
        print(f"[OpenPI-Real] writing per-chunk inference timing to {inference_log_path}")
        if self.args.enable_realworld_run_logging:
            self.logger = RealworldRunLogger(self.run_info)
            print(f"[OpenPI-Real] writing aligned force/gripper samples to {self.logger.jsonl_path}")
        if self.args.save_action_log:
            action_log_path = run_output_dir / "openpi_realworld_action_log.jsonl"
            self.action_file = action_log_path.open("a", encoding="utf-8")
            print(f"[OpenPI-Real] writing action debug log to {action_log_path}")

    def write(self, kind, event) -> None:
        _write_async_event(
            kind,
            event,
            self.args,
            self.action_file,
            self.inference_file,
            self.plot,
            self.logger,
            self.tcp_recorder,
        )

    def close_logs(self, finish_reason: str) -> None:
        if self.logger is not None:
            try:
                self.logger.close(finish_reason=finish_reason)
                print(f"[OpenPI-Real] saved realworld run summary to {self.logger.summary_path}")
            except Exception as exc:
                print(f"[OpenPI-Real] failed to save realworld run summary: {exc}")
        for name, stream in (("inference timing", self.inference_file), ("action debug", self.action_file)):
            if stream is not None:
                try:
                    stream.close()
                except Exception as exc:
                    print(f"[OpenPI-Real] failed to close {name} log: {exc}")

    def finish_plots(self, finish_reason: str) -> None:
        if self.tcp_recorder is not None:
            try:
                self.tcp_recorder.close(finish_reason=finish_reason)
                print(f"[OpenPI-Real] saved TCP force plot to {self.tcp_recorder.plot_path}")
            except Exception as exc:
                print(f"[OpenPI-Real] failed to finalize TCP force diagnostics: {exc}")
        if self.plot is not None:
            try:
                if self.args.save_force_plot:
                    _update_force_plot(self.plot, window_size=None)
                    save_path = Path(self.plot["save_path"])
                    save_path.parent.mkdir(parents=True, exist_ok=True)
                    self.plot["fig"].savefig(save_path, dpi=180, bbox_inches="tight")
                    print(f"[OpenPI-Real] saved full-run force plot to {save_path}")
            except Exception as exc:
                print(f"[OpenPI-Real] failed to save realtime force plot: {exc}")
            try:
                self.plot["plt"].ioff()
                self.plot["plt"].close(self.plot["fig"])
            except Exception:
                pass


def _consume_run_events(runtime, end_key, logs, ros_io, video_recorder):
    next_status = time.monotonic()
    next_plot = time.monotonic()
    while True:
        end_key.check()
        runtime.raise_if_failed()
        try:
            kind, event = runtime.events.get(timeout=0.01)
        except queue.Empty:
            if runtime.stop_event.is_set():
                runtime.raise_if_failed()
                break
            continue
        logs.write(kind, event)
        if logs.args.show_force_plot and logs.plot is not None and time.monotonic() >= next_plot:
            _update_force_plot(logs.plot)
            logs.plot["fig"].canvas.draw_idle()
            logs.plot["plt"].pause(0.001)
            next_plot = time.monotonic() + 0.2
        if time.monotonic() >= next_status:
            if video_recorder is not None:
                video_recorder.report_health()
            input_lag = ros_io.receive_lag_latest()
            lag_text = ", ".join(
                f"{name}={lag_ms:.1f}"
                for name, lag_ms in input_lag.items()
                if name in ("third", "wrist", "left_frame", "right_frame")
            )
            print(
                f"[OpenPI-Real] sent={runtime.sent_count}, "
                f"skipped_send_ticks={runtime.skipped_send_ticks}, "
                f"held_sends={runtime.held_send_count}, "
                f"max_action_hold_ms={runtime.max_action_hold_sec_observed * 1000.0:.1f}"
                + (f", ROS latest receive lag ms: {lag_text}" if lag_text else "")
            )
            next_status = time.monotonic() + 1.0


def _close_workers(runtime, client, logs, finish_reason):
    if runtime is None:
        try:
            client.close()
        except Exception as exc:
            print(f"[OpenPI-Real] policy client shutdown error: {exc}")
        return finish_reason
    try:
        runtime.close()
    except Exception as exc:
        finish_reason = "error"
        print(f"[OpenPI-Real] async shutdown error: {exc}")
    while not runtime.events.empty():
        kind, event = runtime.events.get_nowait()
        try:
            logs.write(kind, event)
        except Exception as exc:
            print(f"[OpenPI-Real] failed to drain telemetry: {exc}")
            return "error"
    return finish_reason


def _save_run_result(run_info, finish_reason, ros_io, video_recorder, run_started) -> bool:
    summary_path = write_realworld_run_result(run_info, finish_reason=finish_reason)
    receive_lag = ros_io.receive_lag_summary()
    if video_recorder is not None or receive_lag:
        with summary_path.open("a", encoding="utf-8") as summary_file:
            if video_recorder is not None:
                summary_file.write(
                    "\n[video_alignment]\n" + json.dumps(video_recorder.alignment_stats(), ensure_ascii=False) + "\n"
                )
            if receive_lag:
                summary_file.write(
                    "\n[ros_receive_lag_ms]\n" + json.dumps(receive_lag, ensure_ascii=False, sort_keys=True) + "\n"
                )
    print(f"[OpenPI-Real] 运行已结束，结果文件：{summary_path}")
    return run_started and _finalize_manual_run_result(run_info, finish_reason=finish_reason)


def run_closed_loop_policy(args: OpenpiClientArguments) -> None:
    _validate_run_settings(args)
    # Avoid nested OpenCV worker pools competing with ROS/control callbacks.
    cv2.setNumThreads(1)
    try:
        from openpi_client import websocket_client_policy
    except ImportError as exc:
        raise ImportError(
            "OpenPI websocket client dependency is missing. "
            "Install the openpi-client runtime deps in this environment, especially `websockets`."
        ) from exc

    apply_hardware_config(args)
    args.tactile_image_layout = canonical_tactile_image_layout(args.tactile_image_layout)
    prompt = resolve_task_prompt(args.task_suite, args.task_index, args.language_instruction)
    if args.enable_prompt_hotkeys:
        _prompt_with_grasp_mode(prompt, "gentle")
    model_name = normalize_realworld_model_name(args.model_name)
    control_mode = str(args.control_mode).lower()
    if control_mode not in {"joint", "eef", "eef-remap"}:
        raise ValueError(f"Unknown control_mode={args.control_mode!r}; expected joint, eef, or eef-remap.")
    state_mode = str(args.state_mode).lower()
    if state_mode not in {"joint", "eef"}:
        raise ValueError(f"Unknown state_mode={args.state_mode!r}; expected joint or eef.")
    if args.enable_applied_force_admittance and control_mode != "eef-remap":
        raise ValueError("--enable-applied-force-admittance requires --control-mode eef-remap")
    applied_force_controller = _make_force_controller(args)

    if args.tactile_marker_points_per_sensor != TABERO_MARKER_POINTS_PER_SENSOR:
        print(
            "[OpenPI-Real] warning: this dataset meta expects 220 markers per sensor "
            f"(440 total), got {args.tactile_marker_points_per_sensor}."
        )

    tac_prefix: str | None = str(args.tactile_topic_prefix).strip() or None

    ros_io = Ros2IO(
        args.third_camera_topic,
        args.wrist_camera_topic,
        args.gripper_topic,
        gripper_state_topic=args.gripper_state_topic,
        enable_gripper=args.enable_gripper,
        servo_topic=args.servo_topic,
        publish_gripper_motor_topic=args.publish_gripper_motor_topic,
        publish_servo_topic=args.publish_servo_topic,
        tactile_topic_prefix=tac_prefix,
        tactile_marker_points_per_sensor=args.tactile_marker_points_per_sensor,
        enable_causal_force_filter=args.enable_causal_force_filter,
    )
    xarm = XArmController(args.robot_ip)
    tactile = Ros2TactileAdapter(
        ros_io,
        marker_points_per_sensor=args.tactile_marker_points_per_sensor,
        tactile_image_layout=args.tactile_image_layout,
    )
    client = websocket_client_policy.WebsocketClientPolicy(
        args.server_host, args.server_port, inference_timeout=args.inference_timeout_sec
    )
    runtime: _AsyncPolicyRuntime | None = None
    video_recorder: ProcessVideoRecorder | None = None
    finish_reason = "completed"
    run_error: Exception | None = None
    run_deleted = False
    run_started = False
    end_key = _RunEndKey()
    task_slug = _slugify_task_name(prompt)
    run_info = create_realworld_run_dir(
        args.run_output_root.expanduser(),
        int(args.task_index),
        model_name,
    )
    run_output_dir = run_info.run_dir.resolve()
    logs = _RunLogs(args, run_info)

    try:
        logs.open(run_output_dir)
        ros_io.start()
        xarm.start()

        _print_run_settings(args, model_name, prompt, control_mode, state_mode, applied_force_controller)
        logs.plot = _create_force_plot(
            args,
            prompt,
            run_output_dir,
            show_applied_force_admittance=applied_force_controller is not None,
        )
        _wait_for_sensors(args, ros_io, xarm, tactile, tac_prefix)
        if args.save_aligned_videos:
            video_recorder = ProcessVideoRecorder(
                run_output_dir,
                task_slug,
                third_topic=args.third_camera_topic,
                wrist_topic=args.wrist_camera_topic,
                tactile_prefix=tac_prefix,
                save_mode=args.video_save_mode,
            )
            video_recorder.start()
            print(f"[OpenPI-Real] independent capture: save mode {args.video_save_mode}, encoded after stop")

        source = CameraObservationSource(args, ros_io, xarm, tactile, prompt)
        trajectory = TemporalActionBuffer(
            action_dt=1.0 / args.control_hz,
            max_chunk_steps=args.replan_steps,
            latest_chunk_only_index=None,
            rotation_mode={"joint": None, "eef": "euler_deg", "eef-remap": "rotvec"}[control_mode],
        )
        if control_mode == "joint":
            xarm.ensure_joint_ready()
        else:
            xarm.ensure_cartesian_ready()
        runtime = _AsyncPolicyRuntime(
            args, client, source, xarm, ros_io, trajectory, applied_force_controller, video_recorder
        )
        if args.enable_prompt_hotkeys:
            end_key.on_prompt_mode = runtime.switch_prompt_mode
            print("[OpenPI-Real] Prompt 热键：g → Gently，f → Firmly（无需回车；仅替换首词）。")
        run_started = True
        end_key.start()
        if logs.plot is not None:
            logs.plot["fig"].canvas.mpl_connect("key_press_event", end_key.on_plot_key)
        print(
            "[OpenPI-Real] 异步运行：按 e 停止、自动复位并保存；Ctrl+C 只停止并保存；结束后输入 s/f 标注结果，或 d"
            " 删除本次记录。"
        )
        runtime.start()
        _consume_run_events(runtime, end_key, logs, ros_io, video_recorder)
        print("[OpenPI-Real] done.")
    except _EndRunRequested:
        finish_reason = "keyboard_end"
        print("[OpenPI-Real] 收到 e，停止运行并保存结果。")
    except KeyboardInterrupt:
        finish_reason = "keyboard_interrupt"
        print("[OpenPI-Real] KeyboardInterrupt received; stopping xArm and shutting down.")
    except Exception as exc:
        finish_reason = "error"
        run_error = exc
        print(f"[OpenPI-Real] 运行异常，停止并收尾：{exc}")
    finally:
        if video_recorder is not None:
            video_recorder.mark_end(runtime.camera_time() if runtime is not None else time.time(), finish_reason)
        finish_reason = _close_workers(runtime, client, logs, finish_reason)
        try:
            xarm.stop_motion()
        except Exception as exc:
            print(f"[OpenPI-Real] failed to send early xArm stop: {exc}")
        try:
            end_key.close()
        except Exception as exc:
            print(f"[OpenPI-Real] failed to restore terminal settings: {exc}")
        if finish_reason == "keyboard_end" and run_started:
            try:
                print(
                    "[OpenPI-Real] e-key stop complete; resetting xArm with "
                    "tactile_umi/xArm-Python-SDK/control/control_joint.py pose."
                )
                xarm.reset_after_keyboard_end()
            except Exception as exc:
                print(f"[OpenPI-Real] automatic xArm reset after e failed: {exc}")
        logs.close_logs(finish_reason)
        if video_recorder is not None:
            try:
                video_recorder.finish_capture()
            except KeyboardInterrupt:
                finish_reason = "keyboard_interrupt"
                print("[OpenPI-Real] video capture drain interrupted; continuing cleanup.")
            except Exception as exc:
                print(f"[OpenPI-Real] failed to finish video capture: {exc}")
        # Stop the devices before encoding video and saving plots.
        for name, stop_fn in (
            ("xArm", xarm.stop),
            ("ROS2 IO", ros_io.stop),
        ):
            try:
                stop_fn()
            except Exception as exc:
                print(f"[OpenPI-Real] failed to stop {name}: {exc}")
        if video_recorder is not None:
            try:
                video_recorder.close()
            except KeyboardInterrupt:
                finish_reason = "keyboard_interrupt"
                print("[OpenPI-Real] video finalization interrupted; continuing hardware/ROS cleanup.")
            except Exception as exc:
                print(f"[OpenPI-Real] failed to close synced video recorder: {exc}")
        logs.finish_plots(finish_reason)
        try:
            run_deleted = _save_run_result(run_info, finish_reason, ros_io, video_recorder, run_started)
        except Exception as exc:
            print(f"[OpenPI-Real] failed to finalize run records: {exc}")
    if run_error is not None and not run_deleted:
        raise run_error


def main(argv=None, *, defaults=None):
    defaults = OpenpiClientArguments(**(defaults or {}))
    parser, cli = parse_cli(argv, defaults)
    if cli.tcp_frame_info:
        contact = cli.tcp_force_contact_rotvec
        left = contact if cli.tcp_force_left_rotvec is None else cli.tcp_force_left_rotvec
        right = contact if cli.tcp_force_right_rotvec is None else cli.tcp_force_right_rotvec
        print(
            json.dumps(
                {
                    "tcp_force_mode": cli.tcp_force_mode,
                    "presentation_frame": "base" if cli.tcp_force_mode == "resultant" else "tcp",
                    "left_to_tcp_matrix": R.from_rotvec(left).as_matrix().round(10).tolist(),
                    "right_to_tcp_matrix": R.from_rotvec(right).as_matrix().round(10).tolist(),
                    "hardware_connected": False,
                },
                indent=2,
            )
        )
        return 0
    if cli.tcp_force_output_dir is not None and cli.convert_tcp_force is None:
        parser.error("--tcp-force-output-dir requires --convert-tcp-force")
    if cli.convert_tcp_force is not None:
        tcp_results = convert_tcp_force_path(
            cli.convert_tcp_force,
            output_dir=cli.tcp_force_output_dir,
            skip_existing=cli.tcp_force_skip_existing,
            contact_rotvec=cli.tcp_force_contact_rotvec,
            left_rotvec=cli.tcp_force_left_rotvec,
            right_rotvec=cli.tcp_force_right_rotvec,
            enable_causal_force_filter=cli.enable_causal_force_filter,
            mode=cli.tcp_force_mode,
        )
        return 1 if tcp_results["failed"] else 0
    args = online_arguments(parser, cli, defaults)
    print("args", args)
    run_closed_loop_policy(args)
    return None


if __name__ == "__main__":
    raise SystemExit(main())
