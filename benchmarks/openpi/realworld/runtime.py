# SPDX-License-Identifier: BSD-3-Clause

"""Concurrent observation, policy inference, and timed robot command dispatch."""

from __future__ import annotations

import math
import numpy as np
import queue
import re
import threading
import time
from collections import deque
from scipy.spatial.transform import Rotation as R
from typing import Any

from benchmarks.common.tabero_eef_pose import TABERO_EEF_ROTVEC_REFERENCE, nearest_equivalent_rotvec

from .force_control import _apply_force_kp_to_gripper_raw, _jsonable_float, _jsonable_float_array
from .observation import _validate_observation_timestamps
from .robot import (
    DEFAULT_JOINT_MVACC,
    DEFAULT_JOINT_SPEED_DEG,
    _offset_body_m_array,
    _policy_gripper_to_motor_raw,
    map_motor_raw_to_replay_target,
    map_motor_raw_to_servo_input,
    map_motor_raw_to_tabero_unit,
    map_tabero_unit_to_motor_raw,
    robot_sdk_position_from_tabero,
    tabero_position_from_robot_sdk,
)

# Gripper, force control and metrics share a separate 20 Hz clock.
AUXILIARY_CONTROL_HZ = 20.0
_AUXILIARY_DT = 1.0 / AUXILIARY_CONTROL_HZ


def _prompt_with_grasp_mode(prompt: str, mode: str) -> str:
    """Change only the leading trained grasp adjective, preserving the task text."""
    word = {"firm": "Firmly", "gentle": "Gently"}[mode]
    updated, count = re.subn(r"^(?:Firmly|Gently)\b", word, prompt, count=1, flags=re.IGNORECASE)
    if count != 1:
        raise ValueError("Prompt hotkeys require a prompt starting with Firmly or Gently.")
    return updated


def _plain_metadata(value):
    """Copy immutable observation metadata into JSON-serializable containers."""
    if hasattr(value, "items"):
        return {key: _plain_metadata(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_metadata(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


class _AsyncPolicyRuntime:
    """Run observation, inference and command dispatch on separate workers.

    Camera timestamps place predictions on the action grid. The first chunk
    starts at admission; monotonic deadlines pace the command sender.
    """

    def __init__(
        self, args, client, source, xarm, ros_io, trajectory, applied_force_controller=None, video_recorder=None
    ):
        self.args, self.client, self.source = args, client, source
        self.xarm, self.ros_io, self.trajectory = xarm, ros_io, trajectory
        self.applied_force_controller = applied_force_controller
        self.video_recorder = video_recorder
        self.events = queue.Queue(maxsize=4096)
        self.stop_event = threading.Event()
        self.inference_done = threading.Event()
        self._execution_started = threading.Event()
        self._execution_started_ts: float | None = None
        self._first_chunk_admitted = False
        self._error = None
        self._error_lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._threads = []
        self._clock_offset = time.time() - time.monotonic()
        self._started_at = time.monotonic()
        self._force_ema = None
        self._force_master_ts = None
        self._grip_delta = 0.0
        self._grip_debug = None
        self._admittance_delta = np.zeros(3, dtype=np.float32)
        self._admittance_debug = None
        self._last_gripper_raw = None
        self._last_gripper_servo = None
        self._last_gripper_motor = float("nan")
        self._sent_history = deque()
        self._metric_origin = None
        self._last_metric_tick = -1
        self.sent_count = 0
        self.skipped_send_ticks = 0
        self.held_send_count = 0
        self.hold_events = 0
        self.max_action_hold_sec_observed = 0.0
        self._inference_started_mono: float | None = None
        self._mode = str(args.control_mode)
        self._force_start = 8 if self._mode == "joint" else 7
        self._prompt = str(source.prompt)
        self._prompt_version = 0
        self._prompt_switch_ts = -math.inf

    def switch_prompt_mode(self, mode):
        # Serialize the switch with admission and actual dispatch, so a command
        # sampled before this keypress cannot slip through after the switch.
        with self._send_lock:
            if self.stop_event.is_set():
                return
            prompt = _prompt_with_grasp_mode(self._prompt, mode)
            if prompt == self._prompt:
                return
            previous = self._prompt
            self._prompt = prompt
            self._prompt_version += 1
            self._prompt_switch_ts = self.camera_time()
            self.trajectory.clear_pending()
            if not self._execution_started.is_set():
                self._first_chunk_admitted = False
            self._emit(
                "prompt_change",
                {
                    "event_type": "prompt_change",
                    "wall_time": self._prompt_switch_ts,
                    "prompt_version": self._prompt_version,
                    "previous_prompt": previous,
                    "prompt": prompt,
                    "sent_count": self.sent_count,
                },
            )
        print(f"[OpenPI-Real] prompt 切换为：{prompt}（等待该 prompt 的新动作）")

    def _emit(self, kind, event):
        try:
            self.events.put_nowait((kind, event))
        except queue.Full as exc:
            raise RuntimeError("Telemetry consumer stalled; stopping before unbounded log accumulation.") from exc

    def camera_time(self):
        return time.monotonic() + self._clock_offset

    def start(self):
        for name, fn in (
            ("observation", self._observe_loop),
            ("inference", self._infer_loop),
            ("execute", self._execute_loop),
        ):
            thread = threading.Thread(target=self._guarded, args=(fn,), name="openpi-" + name, daemon=True)
            self._threads.append(thread)
            thread.start()

    def _guarded(self, fn):
        try:
            fn()
        except Exception as exc:
            if not self.stop_event.is_set():
                self._fail(exc)

    def _fail(self, exc):
        if self.video_recorder is not None:
            self.video_recorder.mark_end(self.camera_time(), "error")
        with self._error_lock:
            if self._error is None:
                self._error = exc
        self.stop_event.set()
        self.trajectory.stop()
        # Stop motion here, independently of the UI/file-consumer thread.
        with self._send_lock:
            self.xarm.stop_motion()

    def raise_if_failed(self):
        with self._error_lock:
            error = self._error
        if error is not None:
            raise RuntimeError(f"Asynchronous realworld runtime failed: {error}") from error

    def close(self):
        self.stop_event.set()
        self.trajectory.stop()
        with self._send_lock:
            self.xarm.stop_motion()
        close = getattr(self.client, "close", None)
        if close is not None:
            close()
        for thread in self._threads:
            if thread is not threading.current_thread():
                thread.join(timeout=self.args.inference_timeout_sec + 1.0)
        alive = [thread.name for thread in self._threads if thread.is_alive()]
        if alive:
            raise RuntimeError(f"Workers did not stop: {alive}")

    def _observe_loop(self):
        next_warning_check = time.monotonic()
        while not self.stop_event.is_set():
            now = time.monotonic()
            if abs((time.time() - now) - self._clock_offset) > 0.05:
                raise RuntimeError("System/camera clock changed; refusing to retime queued actions.")
            self.source.refresh()
            if now >= next_warning_check:
                self.source.warn_if_delayed()
                next_warning_check = now + 0.05
            self.stop_event.wait(0.002)

    def _fresh_packet(self):
        packet = self.source.latest()
        if packet is None:
            return None
        _validate_observation_timestamps(packet, self.camera_time())
        return packet

    def _infer_loop(self):
        chunk_id = 0
        last_submitted_master_ts = -math.inf
        while not self.stop_event.is_set():
            # Replan from an observation taken after the first successful dispatch.
            if self._first_chunk_admitted and not self._execution_started.is_set():
                self.stop_event.wait(0.002)
                continue
            packet = self._fresh_packet()
            minimum_master_ts = last_submitted_master_ts
            if self._execution_started_ts is not None:
                minimum_master_ts = max(minimum_master_ts, self._execution_started_ts)
            if packet is None or packet.master_ts <= minimum_master_ts:
                self.stop_event.wait(0.002)
                continue
            with self._send_lock:
                prompt, prompt_version = self._prompt, self._prompt_version
                after_switch = packet.master_ts > self._prompt_switch_ts
            if not after_switch:
                self.stop_event.wait(0.002)
                continue
            last_submitted_master_ts = packet.master_ts
            started = time.monotonic()
            self._inference_started_mono = started
            try:
                element = dict(packet.element)
                element["prompt"] = element[b"prompt"] = prompt
                packet = self.source.anchor_observation_grid(packet)
                response = self.client.infer(element)
                finished = time.monotonic()
            finally:
                self._inference_started_mono = None
            if self.stop_event.is_set():
                return
            actions = self._prepare_actions(response["actions"])
            admitted_at = self.camera_time()
            with self._send_lock:
                superseded = prompt_version != self._prompt_version
                first_chunk_rebased = not self._first_chunk_admitted
                execution_origin_ts = admitted_at if first_chunk_rebased else packet.master_ts
                admitted = (
                    not superseded
                    and not self.stop_event.is_set()
                    and self.trajectory.add_chunk(
                        actions,
                        master_ts=packet.master_ts,
                        chunk_id=chunk_id,
                        admitted_at=admitted_at,
                        execution_origin_ts=execution_origin_ts,
                    )
                )
                if admitted and first_chunk_rebased:
                    self._first_chunk_admitted = True
                    if self.video_recorder is not None:
                        self.video_recorder.mark_start(admitted_at)
            first_target_ts = execution_origin_ts + self.trajectory.action_dt
            last_target_ts = execution_origin_ts + len(actions) * self.trajectory.action_dt
            self._emit(
                "inference",
                {
                    "wall_time": started + self._clock_offset,
                    "exp_idx": 0,
                    "step_idx": chunk_id,
                    "master_ts": packet.master_ts,
                    "observation_grid_ts": packet.observation_grid_ts,
                    "third_grid_skew_ms": (packet.master_ts - packet.observation_grid_ts) * 1000.0,
                    "execution_origin_ts": execution_origin_ts,
                    "first_chunk_rebased": bool(first_chunk_rebased and admitted),
                    "source_timestamps": _plain_metadata(packet.source_timestamps),
                    "source_skews": _plain_metadata(packet.source_skews),
                    "action_chunk_shape": list(np.asarray(response["actions"]).shape),
                    "used_action_shape": list(actions.shape),
                    "used_action_steps": len(actions),
                    "configured_action_steps": self.args.replan_steps,
                    "action_dt": self.trajectory.action_dt,
                    "first_target_ts": first_target_ts,
                    "last_target_ts": last_target_ts,
                    "received_ts": admitted_at,
                    "admitted": bool(admitted),
                    "prompt": prompt,
                    "prompt_version": prompt_version,
                    "discard_reason": "prompt_changed" if superseded else None,
                    "observation_age_at_receive_ms": (admitted_at - packet.master_ts) * 1000,
                    "nominal_remaining_horizon_ms": (last_target_ts - admitted_at) * 1000,
                    "client_roundtrip_ms": (finished - started) * 1000,
                    "server_infer_ms": response.get("server_timing", {}).get("infer_ms"),
                    "policy_infer_ms": response.get("policy_timing", {}).get("infer_ms"),
                    "ros_receive_lag_ms": self.ros_io.receive_lag_summary(),
                },
            )
            chunk_id += 1
            if 0 < self.args.max_inference_steps <= chunk_id:
                self.inference_done.set()
                return

    def _prepare_actions(self, raw_actions) -> np.ndarray:
        """Copy the executable prefix and convert joint targets to SDK degrees."""
        actions = np.asarray(raw_actions, dtype=np.float32)
        if actions.ndim == 1:
            actions = actions[None, :]
        if actions.ndim != 2 or actions.shape[0] < self.args.replan_steps:
            raise RuntimeError(f"Expected at least {self.args.replan_steps} policy steps, got {actions.shape}")
        if actions.shape[1] < self._force_start:
            raise RuntimeError(f"Policy action dimension is too small: {actions.shape}")
        used_dim = min(actions.shape[1], self._force_start + 6)
        if (
            self.args.enable_force_kp_gripper or self.args.enable_applied_force_admittance
        ) and used_dim < self._force_start + 6:
            raise RuntimeError("Enabled force control requires six predicted force components.")
        actions = actions[: self.args.replan_steps, :used_dim].copy()
        if not np.all(np.isfinite(actions)):
            raise RuntimeError("Non-finite values in the policy action sequence.")
        if self._mode == "joint":
            units = self.args.action_units
            if units == "rad" or (units == "auto" and np.all(np.abs(actions[:, :7]) <= 2 * math.pi)):
                actions[:, :7] = np.rad2deg(actions[:, :7])
        return actions

    def _initial_action(self, packet, dimensions):
        action = np.zeros(dimensions, dtype=np.float32)
        if self._mode == "joint":
            action[:7] = packet.joint_values[:7]
        elif self._mode == "eef":
            action[:6] = packet.pose_sdk[:6]
        else:
            rotation = R.from_euler("xyz", packet.pose[3:6])
            rotvec = nearest_equivalent_rotvec(rotation, TABERO_EEF_ROTVEC_REFERENCE)
            action[:3] = tabero_position_from_robot_sdk(packet.pose[:3], rotvec, _offset_body_m_array(self.args))
            action[3:6] = rotvec
        unit = map_motor_raw_to_tabero_unit(
            packet.gripper_raw, self.args.gripper_open_value, self.args.gripper_close_value
        )
        mode = self.args.gripper_input_mode
        if mode == "auto":
            mode = "unit" if self._mode == "eef-remap" else "raw"
        if mode == "unit":
            grip = unit
        elif mode == "binary":
            grip = 0.0 if unit >= 0.5 else -2.0
        elif mode == "neg1-zero":
            grip = unit - 1.0
        else:
            grip = map_tabero_unit_to_motor_raw(
                unit, self.args.gripper_train_open_value, self.args.gripper_train_close_value
            )
        action[self._force_start - 1] = grip
        if dimensions >= self._force_start + 6:
            action[self._force_start : self._force_start + 6] = packet.force6
        return action

    def _update_force_controls(self, action, packet):
        # Update the measurement filter only when a new pair of force samples arrives.
        force_stamp = (
            packet.source_timestamps.get("left_force", packet.master_ts),
            packet.source_timestamps.get("right_force", packet.master_ts),
        )
        update_measurement = force_stamp != self._force_master_ts
        self._force_master_ts = force_stamp
        if self.applied_force_controller is not None:
            result = self.applied_force_controller.correct_position(
                position_pred_base_m=action[:3],
                rotation_base_eef=R.from_euler("xyz", packet.pose[3:6]).as_matrix(),
                target_force6_local_n=action[self._force_start : self._force_start + 6],
                measured_force6_local_n=packet.force6,
            )
            self._admittance_delta = result.position_delta_base_m.copy()
            self._admittance_debug = result.debug_dict()
        if self.args.enable_force_kp_gripper:
            policy_raw = self._policy_grip_raw(action)
            adjusted, self._force_ema, self._grip_debug = _apply_force_kp_to_gripper_raw(
                gripper_raw_policy=policy_raw,
                pred_force6=action[self._force_start : self._force_start + 6],
                meas_force6=packet.force6,
                open_value=self.args.gripper_open_value,
                close_value=self.args.gripper_close_value,
                meas_squeeze_ema=self._force_ema,
                update_measurement=update_measurement,
                squeeze_method=self.args.squeeze_method,
                squeeze_kp=self.args.squeeze_kp,
                squeeze_feedforward=self.args.squeeze_feedforward,
            )
            self._grip_delta = adjusted - policy_raw

    def _policy_grip_raw(self, action):
        return _policy_gripper_to_motor_raw(
            float(action[self._force_start - 1]),
            control_mode=self._mode,
            input_mode=self.args.gripper_input_mode,
            open_value=self.args.gripper_open_value,
            close_value=self.args.gripper_close_value,
            train_open_value=self.args.gripper_train_open_value,
            train_close_value=self.args.gripper_train_close_value,
        )

    def _dispatch(self, action, update_gripper):
        arm_started = time.monotonic()
        if self._mode == "joint":
            target = action[:7].copy()
            ret = self.xarm.command_absolute_joints(
                target, speed=DEFAULT_JOINT_SPEED_DEG, mvacc=DEFAULT_JOINT_MVACC, is_radian=False
            )
        elif self._mode == "eef":
            target = action[:6].copy()
            ret = self.xarm.command_absolute_pose_raw_sdk(
                target,
                speed=self.args.cartesian_speed,
                mvacc=self.args.cartesian_mvacc,
                orientation_is_radian=False,
                motion_wait=False,
            )
        else:
            position = action[:3] + self._admittance_delta
            sdk_position = robot_sdk_position_from_tabero(position, action[3:6], _offset_body_m_array(self.args))
            if self.args.enable_workspace_clip:
                bounds = np.asarray([self.args.workspace_x_m, self.args.workspace_y_m, self.args.workspace_z_m])
                sdk_position = np.clip(sdk_position, bounds[:, 0], bounds[:, 1])
            target = np.concatenate([sdk_position, action[3:6]])
            ret = self.xarm.command_absolute_pose(
                sdk_position,
                action[3:6],
                enable_workspace_clip=False,
                workspace_x_m=self.args.workspace_x_m,
                workspace_y_m=self.args.workspace_y_m,
                workspace_z_m=self.args.workspace_z_m,
                speed=self.args.cartesian_speed,
                mvacc=self.args.cartesian_mvacc,
                motion_wait=False,
            )
        arm_finished = time.monotonic()
        if ret != 0:
            raise RuntimeError(f"xArm rejected streaming command: ret={ret}")
        policy_raw = self._policy_grip_raw(action)
        ros_started = time.monotonic()
        if update_gripper and self.args.enable_gripper and not self.stop_event.is_set():
            limits = sorted((self.args.gripper_open_value, self.args.gripper_close_value))
            grip_raw = float(np.clip(policy_raw + self._grip_delta, *limits))
            motor = map_motor_raw_to_replay_target(
                grip_raw,
                self.args.gripper_open_value,
                self.args.gripper_close_value,
                self.args.gripper_target_open,
                self.args.gripper_target_close,
            )
            servo = map_motor_raw_to_servo_input(
                grip_raw,
                self.args.servo_input_min,
                self.args.servo_input_max,
                self.args.gripper_close_value,
                self.args.gripper_open_value,
            )
            self.ros_io.publish_gripper_position(motor)
            if self.args.publish_servo_topic:
                self.ros_io.publish_servo_position(servo)
            self._last_gripper_raw, self._last_gripper_motor = grip_raw, motor
            self._last_gripper_servo = servo if self.args.publish_servo_topic else None
        ros_finished = time.monotonic()
        return (
            target,
            policy_raw,
            {
                "xarm_ms": (arm_finished - arm_started) * 1000.0,
                "gripper_ros_ms": (ros_finished - ros_started) * 1000.0,
            },
        )

    def _latest_observation_age_ms(self) -> float:
        packet = self.source.latest()
        return (self.camera_time() - packet.master_ts) * 1000.0 if packet is not None else math.nan

    def _check_dispatch_duration(self, dispatch_elapsed, dispatch_timing):
        initial_dispatch = self.sent_count == 0
        dispatch_limit = self.args.initial_control_gap_sec if initial_dispatch else self.args.max_control_gap_sec
        if dispatch_elapsed > dispatch_limit:
            raise RuntimeError(
                "Control dispatch exceeded the configured gap: "
                f"phase={'initial' if initial_dispatch else 'steady'}, "
                f"total_ms={dispatch_elapsed * 1000.0:.1f}, "
                f"xarm_ms={dispatch_timing['xarm_ms']:.1f}, "
                f"gripper_ros_ms={dispatch_timing['gripper_ros_ms']:.1f}, "
                f"limit_ms={dispatch_limit * 1000.0:.1f}."
            )
        if initial_dispatch and dispatch_elapsed > self.args.max_control_gap_sec:
            print(
                "[OpenPI-Real] initial control dispatch exceeded the steady-state gap "
                f"but is allowed: total_ms={dispatch_elapsed * 1000.0:.1f}, "
                f"xarm_ms={dispatch_timing['xarm_ms']:.1f}, "
                f"gripper_ros_ms={dispatch_timing['gripper_ros_ms']:.1f}, "
                f"initial_limit_ms={self.args.initial_control_gap_sec * 1000.0:.1f}, "
                f"steady_limit_ms={self.args.max_control_gap_sec * 1000.0:.1f}."
            )

    def _execute_loop(self):
        send_hz = self.args.control_hz * (self.args.interpolation_points + 1)
        send_dt = 1.0 / send_hz
        next_deadline = time.monotonic()
        next_aux = next_deadline
        initialized = False
        last_send_mono = None
        hold_started_mono = None
        while not self.stop_event.is_set():
            remaining = next_deadline - time.monotonic()
            if remaining > 0 and self.stop_event.wait(remaining):
                return
            now_mono = time.monotonic()
            # Advance by whole missed slots; never burst-send old deadlines.
            missed = max(0, int((now_mono - next_deadline) / send_dt))
            self.skipped_send_ticks += missed
            next_deadline += (missed + 1) * send_dt
            if last_send_mono is not None and now_mono - last_send_mono > self.args.max_control_gap_sec:
                raise RuntimeError(f"{send_hz:g} Hz command stream stalled beyond the configured control gap.")
            packet = self._fresh_packet()
            if packet is None:
                if now_mono - self._started_at > self.args.startup_timeout_sec:
                    raise RuntimeError(f"No complete aligned observation: {self.source.last_rejection}")
                continue
            now = now_mono + self._clock_offset
            with self._send_lock:
                sample_prompt_version = self._prompt_version
                sample_prompt = self._prompt
                sample = self.trajectory.sample(now)
            if not initialized and self.trajectory.wait_list():
                dimensions = self.trajectory.action_dim
                if dimensions is not None:
                    self.trajectory.record_sent(now, self._initial_action(packet, dimensions))
                    sample = self.trajectory.sample(now)
                    initialized = sample.status == "active"
            if sample.status != "active" and not initialized:
                if now_mono - self._started_at > self.args.startup_timeout_sec:
                    horizon_sec = self.args.replan_steps * self.trajectory.action_dt
                    raise RuntimeError(
                        f"No usable prediction within startup timeout (each chunk covers {horizon_sec:g} s)."
                    )
                continue

            holding_action = sample.status == "hold"
            if holding_action:
                if self.inference_done.is_set():
                    if self.video_recorder is not None:
                        self.video_recorder.mark_end(self.camera_time(), "completed")
                    self.stop_event.set()
                    with self._send_lock:
                        self.xarm.stop_motion()
                    return
                if hold_started_mono is None:
                    hold_started_mono = now_mono
                    self.hold_events += 1
                    print(
                        "[OpenPI-Real] action horizon temporarily empty; "
                        "holding the last transmitted target while waiting for a new chunk."
                    )
                hold_elapsed = now_mono - hold_started_mono
                self.max_action_hold_sec_observed = max(self.max_action_hold_sec_observed, hold_elapsed)
                if hold_elapsed > self.args.action_hold_timeout_sec:
                    packet_age_ms = self._latest_observation_age_ms()
                    started = self._inference_started_mono
                    inference_ms = 0.0 if started is None else (time.monotonic() - started) * 1000.0
                    raise RuntimeError(
                        "No future action became available before the hold timeout: "
                        f"hold_ms={hold_elapsed * 1000.0:.1f}, "
                        f"latest_complete_observation_age_ms={packet_age_ms:.1f}, "
                        f"inference_in_flight={started is not None}, "
                        f"inference_in_flight_ms={inference_ms:.1f}, "
                        f"observation_status={self.source.last_rejection or 'no newer complete observation'}"
                    )
                if sample.action is None:
                    raise RuntimeError("RTC hold did not retain the last transmitted target.")
            elif sample.status == "active":
                if hold_started_mono is not None:
                    hold_elapsed = now_mono - hold_started_mono
                    self.max_action_hold_sec_observed = max(self.max_action_hold_sec_observed, hold_elapsed)
                    print(f"[OpenPI-Real] new action chunk available after holding {hold_elapsed * 1000.0:.1f} ms.")
                    hold_started_mono = None
            else:
                packet_age_ms = self._latest_observation_age_ms()
                raise RuntimeError(
                    "No unexpired future action remains; stopping instead of replaying old targets. "
                    f"latest_complete_observation_age_ms={packet_age_ms:.1f}; "
                    f"observation_status={self.source.last_rejection or 'no newer complete observation'}"
                )
            action = sample.action
            update_aux = now_mono >= next_aux
            if update_aux:
                next_aux += (max(0, int((now_mono - next_aux) / _AUXILIARY_DT)) + 1) * _AUXILIARY_DT
            with self._send_lock:
                if self.stop_event.is_set():
                    return
                if sample_prompt_version != self._prompt_version:
                    continue
                if update_aux and not holding_action:
                    self._update_force_controls(action, packet)
                target, policy_raw, dispatch_timing = self._dispatch(action, update_aux)
                # Anchor interpolation in policy space, before the force correction.
                sent_action = action.copy()
                if self._mode == "eef-remap":
                    sent_action[:3] = (
                        tabero_position_from_robot_sdk(target[:3], action[3:6], _offset_body_m_array(self.args))
                        - self._admittance_delta
                    )
                self.trajectory.record_sent(now, sent_action)
                last_send_mono = time.monotonic()
                self._check_dispatch_duration(last_send_mono - now_mono, dispatch_timing)
                self.sent_count += 1
                if holding_action:
                    self.held_send_count += 1
            accepted_ts = last_send_mono + self._clock_offset
            grid_origin = self.trajectory.grid_origin
            if grid_origin is None:
                raise RuntimeError("RTC grid origin is unavailable after an active action send")
            self.source.note_action_progress(
                accepted_ts,
                grid_origin=grid_origin,
                action_dt=self.trajectory.action_dt,
                held=holding_action,
            )
            if self.video_recorder is not None:
                self.video_recorder.record_after_action(accepted_ts)
            if not self._execution_started.is_set():
                # Later replans use images captured after this first successful send.
                self._execution_started_ts = accepted_ts
                self._execution_started.set()
            self._record_dispatch(
                packet,
                sample,
                target=target,
                policy_raw=policy_raw,
                accepted_ts=accepted_ts,
                send_monotonic=now_mono,
                update_aux=update_aux,
                prompt=sample_prompt,
                prompt_version=sample_prompt_version,
            )

    def _action_log_record(self, packet, action, target, policy_raw) -> dict[str, Any]:
        arm_target = np.asarray(target, dtype=np.float32).reshape(-1)
        joints = packet.joint_values if self._mode == "joint" else None
        joint_delta = None
        if joints is not None:
            current = np.asarray(joints, dtype=np.float32).reshape(-1)
            if current.shape == arm_target.shape:
                joint_delta = arm_target - current
        return {
            "wall_time": _jsonable_float(time.time()),
            "control_mode": self._mode,
            "exp_idx": 0,
            "step_idx": self.sent_count - 1,
            "chunk_i": -1,  # A fused command can belong to several chunks.
            "master_ts": _jsonable_float(packet.master_ts, decimals=9),
            "action_chunk_shape": [1, len(action)],
            "action_raw_first13": _jsonable_float_array(action[:13]),
            "state": _jsonable_float_array(packet.state_vector),
            "arm_target": _jsonable_float_array(arm_target),
            "joint_current_deg": None if joints is None else _jsonable_float_array(joints),
            "joint_delta_deg": None if joint_delta is None else _jsonable_float_array(joint_delta),
            "xarm_ret": 0,
            "xarm_warn_code": getattr(self.xarm.arm, "warn_code", None),
            "xarm_error_code": getattr(self.xarm.arm, "error_code", None),
            "gripper_current": _jsonable_float(packet.gripper_raw),
            "gripper_action": _jsonable_float(action[self._force_start - 1]),
            "gripper_policy_raw": _jsonable_float(policy_raw),
            "gripper_raw": _jsonable_float(self._last_gripper_raw),
            "gripper_after": _jsonable_float(self._last_gripper_motor),
            "gripper_feedback_ts": _jsonable_float(packet.source_timestamps.get("gripper"), decimals=9),
            "gripper_servo_direct": _jsonable_float(self._last_gripper_servo),
            "force_gripper": self._grip_debug,
            "applied_force_admittance": self._admittance_debug,
        }

    def _record_dispatch(
        self,
        packet,
        sample,
        *,
        target,
        policy_raw,
        accepted_ts,
        send_monotonic,
        update_aux,
        prompt,
        prompt_version,
    ):
        """Match each metric observation with the last command accepted before its exposure."""
        action = sample.action
        self._sent_history.append(
            dict(
                accepted_ts=accepted_ts,
                action=action.copy(),
                policy_raw=policy_raw,
                motor=self._last_gripper_motor,
                force_debug=_plain_metadata(self._grip_debug),
                admittance_debug=_plain_metadata(self._admittance_debug),
            )
        )
        while self._sent_history and self._sent_history[0]["accepted_ts"] < accepted_ts - 1.0:
            self._sent_history.popleft()
        if self._metric_origin is None:
            self._metric_origin = packet.master_ts
        metric_tick = int(math.floor((packet.master_ts - self._metric_origin) / _AUXILIARY_DT + 1e-6))
        matched = next((item for item in reversed(self._sent_history) if item["accepted_ts"] <= packet.master_ts), None)
        metric_due = update_aux and matched is not None and metric_tick > self._last_metric_tick
        if metric_due:
            self._last_metric_tick = metric_tick
        if not metric_due and not self.args.save_action_log:
            return
        metric_action = matched["action"] if matched is not None else None
        force = (
            metric_action[self._force_start : self._force_start + 6].copy()
            if metric_action is not None and len(metric_action) >= self._force_start + 6
            else np.full(6, np.nan)
        )
        record = self._action_log_record(packet, action, target, policy_raw)
        record.update(
            send_ts=sample.send_ts,
            send_monotonic=send_monotonic,
            prompt=prompt,
            prompt_version=prompt_version,
            send_finished_ts=accepted_ts,
            source_timestamps=_plain_metadata(packet.source_timestamps),
            source_skews=_plain_metadata(packet.source_skews),
            target_ts=sample.target_ts,
            interpolation=sample.metadata,
            nominal_anchor=_plain_metadata(sample.anchor_action),
            contributions=sample.contributions,
            metric_alignment=(
                dict(
                    master_ts=packet.master_ts,
                    accepted_command_ts=matched["accepted_ts"],
                    command_lag_sec=packet.master_ts - matched["accepted_ts"],
                )
                if metric_due
                else None
            ),
            skipped_send_ticks=self.skipped_send_ticks,
        )
        if self.args.tcp_force_mode == "resultant":
            record.update(
                position_model_base_m=action[:3].tolist() if self._mode == "eef-remap" else None,
                position_correction_base_m=self._admittance_delta.tolist() if self._mode == "eef-remap" else None,
                position_command_base_m=(
                    (action[:3] + self._admittance_delta).tolist() if self._mode == "eef-remap" else None
                ),
                rotation_base_tcp=R.from_euler("xyz", packet.pose[3:6]).as_matrix().tolist(),
                rotation_feedback_ts=packet.source_timestamps.get("pose"),
            )
        self._emit(
            "action",
            dict(
                record=record,
                auxiliary=metric_due,
                pred_force6=force,
                raw_meas_force6=packet.raw_force6,
                meas_force6=packet.force6,
                current_gripper_motor=packet.gripper_raw,
                gripper_raw_policy=matched["policy_raw"] if matched is not None else policy_raw,
                gripper_motor=matched["motor"] if matched is not None else self._last_gripper_motor,
                force_gripper_debug=matched["force_debug"] if matched is not None else None,
                applied_force_admittance_debug=matched["admittance_debug"] if matched is not None else None,
            ),
        )
