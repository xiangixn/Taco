# SPDX-License-Identifier: BSD-3-Clause

"""Third-camera-aligned observations and Tabero policy inputs."""

from __future__ import annotations

import math
import numpy as np
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, replace
from scipy.spatial.transform import Rotation as R
from types import MappingProxyType
from typing import Any

import cv2

from benchmarks.common.tabero_eef_pose import continuous_rotvec_sequence, nearest_equivalent_rotvec
from benchmarks.common.tactile_image_layout import TACTILE_IMAGE_LAYOUT_CURRENT_LR, canonical_tactile_image_layout
from benchmarks.openpi.temporal_action_buffer import _time_tolerance

from .robot import (
    XArmController,
    _offset_body_m_array,
    map_motor_raw_to_tabero_unit,
    map_tabero_unit_to_motor_raw,
    tabero_position_from_robot_sdk,
)
from .ros import TABERO_MARKER_POINTS_PER_SENSOR, Ros2IO, TimedBuffer, _nearest_aligned_sample

TARGET_IMAGE_HW = (224, 224)
OBSERVATION_WARNING_INTERVAL_SEC = 1.0
THIRD_CAMERA_LOOKAHEAD_SEC = 0.05


TABERO_FORCE_HISTORY_LEN = 8
TABERO_MARKER_HISTORY_LEN = 8


TABERO_MARKER_DIM_2M = 2 * TABERO_MARKER_POINTS_PER_SENSOR


def _to_uint8_rgb(img: np.ndarray) -> np.ndarray:
    out = np.asarray(img)
    if out.dtype in (np.float32, np.float64):
        out = np.clip(out * 255.0, 0, 255).astype(np.uint8)
    elif out.dtype != np.uint8:
        out = out.astype(np.uint8)
    return out


def _resize_tabero_image(rgb: np.ndarray, target_hw: tuple[int, int] = TARGET_IMAGE_HW) -> np.ndarray:
    """真实数据转换脚本直接 resize 到 224x224；线上推理也保持同一分布。"""
    rgb = _to_uint8_rgb(rgb)
    return cv2.resize(rgb, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_AREA)


def _pad_front(items: list[Any], target_len: int) -> list[Any]:
    if len(items) >= target_len:
        return items[-target_len:]
    if not items:
        raise ValueError("Cannot pad empty history.")
    return [items[0]] * (target_len - len(items)) + items


def _build_tactile_mosaic(left_hist: list[np.ndarray], right_hist: list[np.ndarray]) -> np.ndarray:
    """与 convert_realword_to_tabero.py 的 4x4 tactile mosaic 布局一致。"""
    h_out, w_out = TARGET_IMAGE_HW
    cell_h, cell_w = h_out // 4, w_out // 4
    canvas = np.zeros((h_out, w_out, 3), dtype=np.uint8)
    for k in range(TABERO_FORCE_HISTORY_LEN):
        r, c = divmod(k, 2)
        y0, y1 = r * cell_h, (r + 1) * cell_h
        x0, x1 = c * cell_w, (c + 1) * cell_w
        canvas[y0:y1, x0:x1] = cv2.resize(left_hist[k], (cell_w, cell_h), interpolation=cv2.INTER_AREA)
        x0, x1 = (c + 2) * cell_w, (c + 3) * cell_w
        canvas[y0:y1, x0:x1] = cv2.resize(right_hist[k], (cell_w, cell_h), interpolation=cv2.INTER_AREA)
    return canvas


def _build_tactile_current_lr(left_frame: np.ndarray, right_frame: np.ndarray) -> np.ndarray:
    """Match the converter's current left/right side-by-side 224x224 image."""
    h_out, w_out = TARGET_IMAGE_HW
    half_w = w_out // 2
    canvas = np.zeros((h_out, w_out, 3), dtype=np.uint8)
    canvas[:, :half_w] = cv2.resize(
        left_frame,
        (half_w, h_out),
        interpolation=cv2.INTER_AREA,
    )
    canvas[:, half_w:] = cv2.resize(
        right_frame,
        (w_out - half_w, h_out),
        interpolation=cv2.INTER_AREA,
    )
    return canvas


class Ros2TactileAdapter:
    """Maintain one third-camera-aligned tactile record per executed base action step."""

    def __init__(
        self,
        ros_io: Ros2IO,
        *,
        marker_points_per_sensor: int,
        tactile_image_layout: str = TACTILE_IMAGE_LAYOUT_CURRENT_LR,
    ):
        self.ros_io = ros_io
        self.marker_points_per_sensor = int(marker_points_per_sensor)
        self.tactile_image_layout = canonical_tactile_image_layout(tactile_image_layout)
        self._history_lock = threading.Lock()
        self._initial_record: dict[str, Any] | None = None
        self._executed_history: deque[dict[str, Any]] = deque(maxlen=TABERO_FORCE_HISTORY_LEN)
        self._pending_step_targets: deque[float] = deque()
        self._history_grid_origin: float | None = None
        self._last_completed_step_index = 0

    def ready(self) -> bool:
        sides = self.ros_io.tactile_sides
        return all(side in sides and sides[side].frame_buf.latest() is not None for side in ("left", "right"))

    def note_action_progress(self, accepted_ts: float, *, grid_origin: float, action_dt: float, held: bool) -> None:
        """Advance the 20 Hz history grid and queue only executed policy steps."""
        tolerance = _time_tolerance(accepted_ts, grid_origin)
        completed_index = int(math.floor((accepted_ts - grid_origin + tolerance) / action_dt))
        if completed_index < 1:
            return
        with self._history_lock:
            if self._history_grid_origin is None:
                self._history_grid_origin = grid_origin
            elif abs(self._history_grid_origin - grid_origin) > _time_tolerance(self._history_grid_origin, grid_origin):
                raise RuntimeError("RTC action grid origin changed during one tactile-history episode")
            if not held:
                self._pending_step_targets.extend(
                    grid_origin + index * action_dt
                    for index in range(self._last_completed_step_index + 1, completed_index + 1)
                )
            self._last_completed_step_index = max(self._last_completed_step_index, completed_index)

    def _master_aligned_records(self, master_ts: float) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        now = time.time()
        current = {"master_ts": master_ts}
        for side in ("left", "right"):
            streams = self.ros_io.tactile_sides.get(side)
            if streams is None:
                raise RuntimeError(f"No ROS tactile buffers for {side}")
            stamp, frame = _nearest_aligned_sample(streams.frame_buf, master_ts, now=now, name=f"{side} Xense frame")
            current[side] = (stamp, frame)
            current[f"{side}_image"] = (stamp, frame.image)
            current[f"{side}_marker"] = (stamp, frame.marker)

        with self._history_lock:
            if self._initial_record is None:
                self._initial_record = current
            tolerance = _time_tolerance(master_ts)
            while self._pending_step_targets and self._pending_step_targets[0] <= master_ts + tolerance:
                step_target = self._pending_step_targets.popleft()
                # One observation can cover several completed action steps.
                self._executed_history.append({**current, "master_ts": float(step_target)})
            records = [self._initial_record, *self._executed_history]
            history = _pad_front(records, TABERO_FORCE_HISTORY_LEN)
        return history, current

    def aligned_snapshot(
        self, master_ts: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]], dict[str, Any]]:
        records, current = self._master_aligned_records(master_ts)
        pairs = [(row["left"][1], row["right"][1]) for row in records]

        if self.tactile_image_layout == TACTILE_IMAGE_LAYOUT_CURRENT_LR:
            tactile_image = _build_tactile_current_lr(
                current["left_image"][1],
                current["right_image"][1],
            )
        else:
            tactile_image = _build_tactile_mosaic(
                [row["left_image"][1] for row in records],
                [row["right_image"][1] for row in records],
            )
        tactile_force = np.stack(
            [np.concatenate([left.force6[:3], right.force6[:3]], axis=0) for left, right in pairs],
            axis=0,
        ).astype(np.float32)

        references = []
        for side in ("left", "right"):
            reference = self.ros_io.tactile_sides[side].marker_reference
            references.append(records[0][f"{side}_marker"][1] if reference is None else reference[1])

        tactile_marker = np.zeros(
            (1 + TABERO_MARKER_HISTORY_LEN, 2 * self.marker_points_per_sensor, 2),
            dtype=np.float32,
        )
        tactile_marker[0] = np.concatenate(references, axis=0)
        for i, row in enumerate(records, start=1):
            tactile_marker[i] = np.concatenate([row["left_marker"][1], row["right_marker"][1]], axis=0)
        return tactile_image, tactile_force, tactile_marker, records, current


def _build_tabero_element(
    *,
    image: np.ndarray,
    wrist_image: np.ndarray,
    tactile_image: np.ndarray,
    state: np.ndarray,
    tactile_force: np.ndarray,
    tactile_marker: np.ndarray,
    prompt: str,
) -> dict[str | bytes, Any]:
    observation = {
        "image": image,
        "wrist_image": wrist_image,
        "tactile_image": tactile_image,
        "state": state,
        "tactile_gripper_force": tactile_force,
        "tactile_marker_motion": tactile_marker,
    }
    element: dict[str | bytes, Any] = {
        **observation,
        **{f"observation/{name}": value for name, value in observation.items()},
        "prompt": prompt,
    }
    element.update({name.encode("utf-8"): value for name, value in element.items()})
    return element


@dataclass(frozen=True)
class AlignedObservation:
    """An immutable snapshot anchored to an actual third-camera acquisition."""

    master_ts: float
    element: Any
    state_vector: np.ndarray
    joint_values: np.ndarray
    pose: np.ndarray
    pose_sdk: np.ndarray
    gripper_raw: float
    raw_force6: np.ndarray
    force6: np.ndarray
    source_timestamps: Any
    source_skews: Any
    observation_grid_ts: float | None = None


def _validate_observation_timestamps(packet: AlignedObservation, now: float) -> None:
    """Check the clock domain of current measurements; the marker reference is historical."""
    timestamps = {"third": packet.master_ts}
    timestamps.update(
        {
            name: ts
            for name, ts in packet.source_timestamps.items()
            if name != "tactile_history" and not name.startswith("initial_")
        }
    )
    for name, ts in timestamps.items():
        age = now - float(ts)
        if not math.isfinite(age) or age < -0.01:
            raise RuntimeError(f"Aligned observation {name} has an invalid or future timestamp: age={age:.6f}s")


class CameraObservationSource:
    """Publish immutable snapshots on the first submitted camera frame's time grid."""

    def __init__(self, args: Any, ros_io: Ros2IO, xarm: XArmController, tactile: Ros2TactileAdapter, prompt: str):
        self.args = args
        self.ros_io = ros_io
        self.xarm = xarm
        self.tactile = tactile
        self.prompt = str(prompt)
        self._lock = threading.Lock()
        self._packet: AlignedObservation | None = None
        self._previous_model_rotvec: np.ndarray | None = None
        self._last_timing_warning: dict[str, float] = {}
        self._grid_period = 1.0 / args.observation_hz
        self._grid_origin: float | None = None
        self._next_grid_index = 1
        self.last_rejection = "Waiting for the first complete third-camera observation"

    @staticmethod
    def _freeze(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            result = value.copy()
            result.setflags(write=False)
            return result
        if isinstance(value, dict):
            return MappingProxyType({key: CameraObservationSource._freeze(item) for key, item in value.items()})
        if isinstance(value, (list, tuple)):
            return tuple(CameraObservationSource._freeze(item) for item in value)
        return value

    def latest(self) -> AlignedObservation | None:
        with self._lock:
            return self._packet

    def note_action_progress(self, accepted_ts: float, *, grid_origin: float, action_dt: float, held: bool) -> None:
        self.tactile.note_action_progress(
            accepted_ts,
            grid_origin=grid_origin,
            action_dt=action_dt,
            held=held,
        )

    def _select(self, name: str, buffer: TimedBuffer, master_ts: float) -> tuple[float, Any]:
        return _nearest_aligned_sample(
            buffer,
            master_ts,
            now=time.time(),
            name=name,
        )

    def anchor_observation_grid(self, packet: AlignedObservation) -> AlignedObservation:
        """Set the observation clock from the first packet submitted for inference."""
        with self._lock:
            if self._grid_origin is None:
                self._grid_origin = packet.master_ts
                packet = replace(packet, observation_grid_ts=packet.master_ts)
                self._packet = packet
        return packet

    def warn_if_delayed(self) -> None:
        packet = self.latest()
        if packet is None:
            return

        delays_ms = {
            "wrist_skew": packet.source_skews["wrist"] * 1000.0,
            "gripper_skew": packet.source_skews["gripper"] * 1000.0,
            "left_xense_skew": packet.source_skews["left"] * 1000.0,
            "right_xense_skew": packet.source_skews["right"] * 1000.0,
            "xarm_skew": packet.source_skews["pose"] * 1000.0,
        }
        if packet.observation_grid_ts is not None:
            delays_ms["third_grid_skew"] = (packet.master_ts - packet.observation_grid_ts) * 1000.0
        if self.args.observation_age_warn_ms > 0:
            delays_ms["third_age"] = (time.time() - packet.master_ts) * 1000.0
        now = time.monotonic()
        warnings = []
        for name, delay_ms in delays_ms.items():
            threshold_ms = self.args.observation_age_warn_ms if name == "third_age" else self.args.alignment_warn_ms
            last_warning = self._last_timing_warning.get(name, -math.inf)
            if abs(delay_ms) > threshold_ms and now - last_warning >= OBSERVATION_WARNING_INTERVAL_SEC:
                self._last_timing_warning[name] = now
                warnings.append(f"{name}={delay_ms:+.1f} ms (limit {threshold_ms:g} ms)")
        if warnings:
            print(
                f"\x1b[33m[WARN] Observation timing: {', '.join(warnings)}\x1b[0m",
                file=sys.stderr,
                flush=True,
            )

    def _reject(self, reason: str) -> None:
        counts = self.ros_io.timestamp_diagnostics()
        self.last_rejection = reason + (f"; invalid acquisition timestamp counts={counts}" if counts else "")

    def refresh(self) -> AlignedObservation | None:
        """Try to publish one new observation from the first-send camera clock."""
        now = time.time()
        with self._lock:
            previous = self._packet
            origin = self._grid_origin
        last_ts = previous.master_ts if previous is not None else -math.inf

        if origin is None:
            frame = self.ros_io.third_buf.latest()
            if frame is None:
                self._reject("No third-camera frame with a valid acquisition timestamp")
                return None
            if frame[0] > now:
                self._reject(f"Third-camera acquisition timestamp is in the future by {frame[0] - now:.6f}s")
            candidates = reversed(self.ros_io.third_buf.items_not_newer_than(now, 32))
            grid_ts = None
        else:
            # Skip elapsed slots rather than publishing a burst of historical data.
            due_index = math.floor((now - origin + _time_tolerance(now, origin)) / self._grid_period)
            if due_index < self._next_grid_index:
                return None
            grid_ts = origin + due_index * self._grid_period
            if now < grid_ts:
                return None
            self._next_grid_index = due_index

            # Give the first frame after the grid time a chance to arrive.
            latest_frame = self.ros_io.third_buf.nearest(now, max_ts=now)
            waiting_until = grid_ts + min(THIRD_CAMERA_LOOKAHEAD_SEC, self._grid_period)
            if (latest_frame is None or latest_frame[0] < grid_ts) and now < waiting_until:
                return None
            nearest = self.ros_io.third_buf.nearest(grid_ts, max_ts=now)
            if nearest is None or nearest[0] <= last_ts:
                self._next_grid_index += 1
                self._reject("No new third-camera frame for the observation grid slot")
                return None
            candidates = (nearest,)

        for master_ts, master_rgb in candidates:
            if master_ts <= last_ts:
                break
            if not math.isfinite(master_ts):
                self._reject("Third-camera frame has an invalid timestamp")
                continue
            try:
                packet, next_rotvec = self._build_packet(float(master_ts), master_rgb)
                _validate_observation_timestamps(packet, time.time())
            except RuntimeError as exc:
                self._reject(str(exc))
                continue
            if grid_ts is not None:
                packet = replace(packet, observation_grid_ts=grid_ts)
            with self._lock:
                if self._grid_origin != origin:
                    return None
                self._packet = packet
                self._previous_model_rotvec = next_rotvec
                if grid_ts is not None:
                    self._next_grid_index += 1
            self.last_rejection = ""
            if previous is None:
                print(
                    f"[OpenPI-Real] FIRST STATE: state_mode={self.args.state_mode}, "
                    f"control_mode={self.args.control_mode}, camera_ts={master_ts:.6f}, "
                    f"state={np.round(packet.state_vector, 5).tolist()}"
                )
            return packet
        return None

    def _model_state(self, joints, pose, pose_sdk, gripper_raw) -> tuple[np.ndarray, np.ndarray | None]:
        args = self.args
        control_mode = str(args.control_mode).lower()
        state_mode = str(args.state_mode).lower()
        next_rotvec = self._previous_model_rotvec
        if state_mode == "joint":
            arm_state = np.deg2rad(joints).astype(np.float32) if str(args.action_units).lower() == "rad" else joints
            gripper_unit = map_motor_raw_to_tabero_unit(gripper_raw, args.gripper_open_value, args.gripper_close_value)
            gripper_mode = str(args.gripper_input_mode).lower().replace("_", "-")
            if gripper_mode == "auto":
                gripper_mode = "unit" if control_mode == "eef-remap" else "raw"
            gripper_state = (
                gripper_unit
                if gripper_mode == "unit"
                else map_tabero_unit_to_motor_raw(
                    gripper_unit,
                    args.gripper_train_open_value,
                    args.gripper_train_close_value,
                )
            )
        elif state_mode == "eef":
            if control_mode == "eef-remap":
                rotation = R.from_euler("xyz", pose[3:6], degrees=False)
                next_rotvec = (
                    continuous_rotvec_sequence(rotation, warning_context="realworld EEF state")[0]
                    if next_rotvec is None
                    else nearest_equivalent_rotvec(rotation, next_rotvec)
                )
                position = tabero_position_from_robot_sdk(pose[:3], next_rotvec, _offset_body_m_array(args))
                arm_state = np.concatenate([position, next_rotvec]).astype(np.float32)
            else:
                arm_state = pose_sdk.astype(np.float32)
            gripper_state = (
                map_motor_raw_to_tabero_unit(gripper_raw, args.gripper_open_value, args.gripper_close_value)
                if args.state_gripper_map_to_unit
                else gripper_raw
            )
        else:
            raise ValueError(f"Unknown state_mode: {args.state_mode!r}")
        state_vector = np.concatenate([arm_state, [gripper_state]]).astype(np.float32)
        if not np.isfinite(state_vector).all():
            raise RuntimeError("Nonfinite model state in aligned observation")
        return state_vector, next_rotvec

    def _build_packet(self, master_ts: float, master_rgb: np.ndarray) -> tuple[AlignedObservation, np.ndarray | None]:
        xarm_ts, xarm_feedback = self._select("xArm feedback", self.xarm.feedback_buf, master_ts)
        wrist_ts, wrist_rgb = self._select("wrist image", self.ros_io.wrist_buf, master_ts)
        gripper_ts, gripper_position = self._select("gripper feedback", self.ros_io.gripper_state_buf, master_ts)
        tactile_image, tactile_force, tactile_marker, history, current = self.tactile.aligned_snapshot(master_ts)
        _validate_tabero_shapes(tactile_force, tactile_marker)
        joints = xarm_feedback.joints_deg
        pose_sdk = xarm_feedback.pose_sdk.astype(np.float64)
        pose = np.concatenate([pose_sdk[:3] / 1000.0, np.deg2rad(pose_sdk[3:])])
        gripper_raw = float(gripper_position)
        if not all(np.isfinite(value).all() for value in (joints, pose, pose_sdk, [gripper_raw])):
            raise RuntimeError("Nonfinite xArm/gripper feedback in aligned observation")
        state_vector, next_rotvec = self._model_state(joints, pose, pose_sdk, gripper_raw)

        left, right = current["left"][1], current["right"][1]
        raw_force6 = np.concatenate([left.raw_force6[:3], right.raw_force6[:3]]).astype(np.float32)
        current_force6 = np.concatenate([left.force6[:3], right.force6[:3]]).astype(np.float32)
        source_ts = {"third": master_ts, "wrist": float(wrist_ts), "gripper": float(gripper_ts)}
        source_ts.update({"joints": xarm_ts, "pose": xarm_ts, "pose_sdk": xarm_ts})
        source_ts.update(
            {
                "left": float(current["left_image"][0]),
                "right": float(current["right_image"][0]),
                "left_force": float(current["left"][0]),
                "right_force": float(current["right"][0]),
                "left_marker": float(current["left_marker"][0]),
                "right_marker": float(current["right_marker"][0]),
            }
        )
        # The first marker plane keeps its own reference acquisition time.
        for side in ("left", "right"):
            reference = self.ros_io.tactile_sides[side].marker_reference
            source_ts[f"initial_{side}_marker"] = history[0][f"{side}_marker"][0] if reference is None else reference[0]
        source_skews = {name: float(ts - master_ts) for name, ts in source_ts.items()}
        source_ts["tactile_history"] = [
            {
                "master_ts": row["master_ts"],
                "left_force": float(row["left"][0]),
                "right_force": float(row["right"][0]),
                "left_marker": float(row["left_marker"][0]),
                "right_marker": float(row["right_marker"][0]),
                "left": float(row["left_image"][0]),
                "right": float(row["right_image"][0]),
            }
            for row in history
        ]
        source_skews["tactile_history"] = [
            {name: ts - row["master_ts"] for name, ts in row.items() if name != "master_ts"}
            for row in source_ts["tactile_history"]
        ]
        element = _build_tabero_element(
            image=_resize_tabero_image(master_rgb),
            wrist_image=_resize_tabero_image(wrist_rgb),
            tactile_image=tactile_image,
            state=state_vector,
            tactile_force=tactile_force,
            tactile_marker=tactile_marker,
            prompt=self.prompt,
        )
        return (
            AlignedObservation(
                master_ts=master_ts,
                element=self._freeze(element),
                state_vector=self._freeze(state_vector),
                joint_values=self._freeze(joints),
                pose=self._freeze(pose),
                pose_sdk=self._freeze(pose_sdk),
                gripper_raw=gripper_raw,
                raw_force6=self._freeze(raw_force6),
                force6=self._freeze(current_force6),
                source_timestamps=self._freeze(source_ts),
                source_skews=self._freeze(source_skews),
            ),
            next_rotvec,
        )


def _validate_tabero_shapes(tactile_force: np.ndarray, tactile_marker: np.ndarray) -> None:
    if tactile_force.shape != (TABERO_FORCE_HISTORY_LEN, 6):
        raise ValueError(f"tactile_gripper_force shape mismatch: {tactile_force.shape}, expected (8, 6)")
    expected_marker_shape = (1 + TABERO_MARKER_HISTORY_LEN, TABERO_MARKER_DIM_2M, 2)
    if tactile_marker.shape != expected_marker_shape:
        raise ValueError(
            f"tactile_marker_motion shape mismatch: {tactile_marker.shape}, expected {expected_marker_shape}"
        )
