# SPDX-License-Identifier: BSD-3-Clause

"""xArm feedback, motion commands, and real-world pose and gripper mappings."""

from __future__ import annotations

import math
import numpy as np
import socket
import struct
import sys
import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from scipy.spatial.transform import Rotation as R
from typing import TYPE_CHECKING, Any

from benchmarks.common.tabero_eef_pose import TABERO_EEF_OFFSET_BODY_M, rotvec_to_euler_xyz_degrees

from .ros import TimedBuffer

if TYPE_CHECKING:
    from .config import OpenpiClientArguments


DEFAULT_JOINT_SPEED_DEG = 20.0
DEFAULT_JOINT_MVACC = 50.0
XARM_REALTIME_REPORT_PORT = 30003
XARM_REPORT_TIMEOUT_SEC = 0.5
XARM_STATUS_TIMEOUT_SEC = 1.0
# Task-ready joint pose from tactile_umi/xArm-Python-SDK/control/control_joint.py.
KEYBOARD_END_RESET_JOINTS_DEG = np.array(
    [-0.900002, -23.600017, 0.20002, 3.399989, -180.00002, 62.699975, 180.00002],
    dtype=np.float32,
)
KEYBOARD_END_RESET_SPEED_DEG = 20.0

# Training poses include this body-frame offset from link 7 to the UMI tool.
XARM_UMI_EEF_OFFSET_FROM_LINK7_M = TABERO_EEF_OFFSET_BODY_M.copy()


@dataclass(frozen=True)
class XArmFeedback:
    """One controller report in SDK units: XYZ in mm, Euler and joint angles in degrees."""

    pose_sdk: np.ndarray
    joints_deg: np.ndarray


class XArmController:
    """xArm SDK motion commands and a separate native 100 Hz feedback stream."""

    def __init__(self, ip: str):
        self.ip = ip
        self.arm = None
        self.feedback_buf = TimedBuffer()
        self._stop = threading.Event()
        self._feedback_socket: socket.socket | None = None
        self._feedback_thread: threading.Thread | None = None
        self._last_status_at: float | None = None
        self._motion_lock = threading.RLock()
        self._ready_mode: int | None = None
        self._stop_sent = False
        self._feedback_error: Exception | None = None
        self._max_pending_commands = 512

    def start(self) -> None:
        # Use the same SDK checkout as the local tactile_umi hardware stack.
        sdk_root = Path("/home/hkust/tactile_umi/xArm-Python-SDK")
        if sdk_root.is_dir():
            sdk_path = str(sdk_root)
            if sdk_path in sys.path:
                sys.path.remove(sdk_path)
            sys.path.insert(0, sdk_path)
        from xarm.wrapper import XArmAPI

        with self._motion_lock:
            if self._stop.is_set():
                raise RuntimeError("Cannot restart a stopped xArm controller.")
            if self.arm is not None:
                return
            sdk_module = sys.modules.get(XArmAPI.__module__)
            sdk_file = getattr(sdk_module, "__file__", None)
            if sdk_root.is_dir() and (
                sdk_file is None or not Path(sdk_file).resolve().is_relative_to(sdk_root.resolve())
            ):
                raise RuntimeError(f"xArm was already imported from {sdk_file!r}; expected SDK checkout {sdk_root}.")
            # SDK decorators otherwise wait indefinitely on pause/queue pressure,
            # including wait=False calls. Check those conditions explicitly below.
            self.arm = XArmAPI(
                self.ip,
                enable_report=True,
                report_type="rich",
                max_callback_thread_count=0,
                check_is_pause=False,
                check_cmdnum_limit=False,
                max_cmdnum=self._max_pending_commands,
            )
            # The SDK's rich report supplies error codes for command checks.
            # Port 30003 sends pose and joints without polling the command socket.
            try:
                if not self.arm.register_report_location_callback(
                    self._on_status_report,
                    report_cartesian=False,
                    report_joints=False,
                ):
                    raise RuntimeError("Failed to register the xArm SDK status callback.")
                feedback_socket = socket.create_connection(
                    (self.ip, XARM_REALTIME_REPORT_PORT),
                    timeout=XARM_REPORT_TIMEOUT_SEC,
                )
            except (OSError, RuntimeError):
                self.arm.disconnect()
                self.arm = None
                raise
            self._feedback_socket = feedback_socket
            self._feedback_thread = threading.Thread(
                target=self._receive_feedback,
                args=(feedback_socket,),
                name="xarm-feedback",
                daemon=True,
            )
            try:
                self._feedback_thread.start()
            except RuntimeError:
                feedback_socket.close()
                self._feedback_socket = None
                self._feedback_thread = None
                self.arm.disconnect()
                self.arm = None
                raise
            print(f"[OpenPI-Real] xArm feedback: native 100 Hz reports on TCP {XARM_REALTIME_REPORT_PORT}.")

    def _check_result(self, name: str, result: Any) -> int:
        code = int(result)
        if code != 0:
            self._stop.set()
            warn = getattr(self.arm, "warn_code", None)
            error = getattr(self.arm, "error_code", None)
            raise RuntimeError(f"xArm {name} failed: ret={code}, warn_code={warn}, error_code={error}")
        return code

    def _check_motion_allowed(self, required_mode: int) -> None:
        if self._feedback_error is not None:
            raise RuntimeError("xArm realtime feedback stopped.") from self._feedback_error
        if self._stop.is_set():
            raise RuntimeError("xArm motion has been stopped; refusing a late command.")
        if self.arm is None or not self.arm.connected:
            self._stop.set()
            raise RuntimeError("xArm is disconnected.")
        self._require_fresh_status()
        if self._ready_mode != required_mode:
            self._stop.set()
            raise RuntimeError(f"xArm mode {required_mode} has not been initialized.")
        state = int(self.arm.state)
        mode = int(self.arm.mode)
        error = int(self.arm.error_code)
        pending = int(self.arm.cmd_num)
        if mode != required_mode or state >= 3 or error != 0 or pending >= self._max_pending_commands:
            self._stop.set()
            raise RuntimeError(
                f"xArm cannot accept motion: mode={mode}, state={state}, error_code={error}, cmd_num={pending}. "
                "The controller will not automatically resume."
            )

    def _ensure_ready(self, mode: int) -> None:
        with self._motion_lock:
            if self._stop.is_set():
                raise RuntimeError("Cannot resume a stopped xArm controller.")
            if self.arm is None or not self.arm.connected:
                raise RuntimeError("Connect xArm before preparing motion.")
            if self._ready_mode is not None:
                self._check_motion_allowed(mode)
                return
            try:
                self._require_fresh_status()
                if int(self.arm.error_code) != 0:
                    raise RuntimeError(f"xArm has an existing error: {self.arm.error_code}")
                if mode == 7:
                    code, version = self.arm.get_version()
                    self._check_result("get_version", code)
                    version_number = tuple(int(part) for part in self.arm.version_number)
                    if len(version_number) != 3 or version_number < (1, 11, 0):
                        raise RuntimeError(
                            "Cartesian online replanning requires xArm firmware >= 1.11.0; "
                            f"reported {version!r} ({version_number})."
                        )
                for name, fn in (
                    ("motion_enable", lambda: self.arm.motion_enable(enable=True)),
                    (f"set_mode({mode})", lambda: self.arm.set_mode(mode)),
                    ("set_state(0)", lambda: self.arm.set_state(0)),
                ):
                    if self._stop.is_set():
                        raise RuntimeError("xArm stopped while preparing motion.")
                    self._check_result(name, fn())
                # set_mode reports its acknowledgement before the cached mode
                # necessarily updates. Confirm the controller report once here.
                mode_deadline = time.monotonic() + 1.0
                while int(self.arm.mode) != mode:
                    if time.monotonic() >= mode_deadline or self._stop.wait(0.01):
                        raise RuntimeError(f"xArm did not confirm motion mode {mode}.")
                self._ready_mode = mode
            except Exception:
                self._stop.set()
                raise

    def ensure_cartesian_ready(self) -> None:
        """一次初始化 mode=7；新笛卡尔目标在线替换旧目标，不等待运动结束。"""
        self._ensure_ready(7)

    def ensure_joint_ready(self) -> None:
        """一次初始化 mode=1，后续只发送 joint servo 目标。"""
        self._ensure_ready(1)

    def _on_status_report(self, _report: Any) -> None:
        self._last_status_at = time.monotonic()

    def _require_fresh_status(self) -> None:
        last_status_at = self._last_status_at
        if last_status_at is None or time.monotonic() - last_status_at > XARM_STATUS_TIMEOUT_SEC:
            self._stop.set()
            raise RuntimeError("xArm SDK status reports are missing or stale.")

    def feedback_ready(self) -> bool:
        if self._feedback_error is not None:
            raise RuntimeError("xArm realtime feedback stopped.") from self._feedback_error
        return self._last_status_at is not None and self.feedback_buf.latest() is not None

    def _receive_feedback(self, feedback_socket: socket.socket) -> None:
        """Read length-prefixed UFACTORY DEVELOP reports without sending commands."""
        try:
            with feedback_socket, feedback_socket.makefile("rb") as reader:
                while not self._stop.is_set():
                    header = reader.read(4)
                    if len(header) != 4:
                        raise EOFError("xArm closed the realtime report socket.")
                    (size,) = struct.unpack(">I", header)
                    if not 87 <= size <= 1024:
                        raise ValueError(f"Invalid xArm realtime report size: {size} bytes.")
                    payload = reader.read(size - len(header))
                    received_at = time.time()
                    if len(payload) != size - len(header):
                        raise EOFError("Incomplete xArm realtime report.")
                    # After the length, one byte of state/mode and two of cmdnum
                    # precede seven joint angles and six pose coordinates.
                    values = np.asarray(struct.unpack_from("<13f", payload, 3), dtype=np.float32)
                    if not np.all(np.isfinite(values)):
                        raise ValueError("xArm realtime report contained non-finite pose or joints.")
                    joints_deg = np.rad2deg(values[:7])
                    pose_sdk = values[7:]
                    pose_sdk[3:] = np.rad2deg(pose_sdk[3:])
                    self.feedback_buf.push(received_at, XArmFeedback(pose_sdk, joints_deg))
        except Exception as exc:
            if not self._stop.is_set():
                self._feedback_error = exc
                self._stop.set()

    def command_absolute_pose(
        self,
        target_pos_m: np.ndarray,
        target_rotvec: np.ndarray,
        *,
        enable_workspace_clip: bool,
        workspace_x_m: tuple[float, float],
        workspace_y_m: tuple[float, float],
        workspace_z_m: tuple[float, float],
        speed: float,
        mvacc: float,
        motion_wait: bool = False,
        motion_timeout_sec: float | None = None,
    ) -> int:
        if not self.feedback_ready():
            raise RuntimeError("Cannot command xArm without pose feedback.")

        target_pos = np.asarray(target_pos_m, dtype=np.float32).reshape(-1).copy()
        target_rotation = np.asarray(target_rotvec, dtype=np.float64).reshape(-1)
        if target_pos.shape != (3,) or target_rotation.shape != (3,):
            raise RuntimeError("Expected three position values and a three-value rotation vector.")
        if not np.all(np.isfinite(target_pos)) or not np.all(np.isfinite(target_rotation)):
            raise RuntimeError("Cannot command a non-finite xArm pose.")
        if enable_workspace_clip:
            target_pos[0] = np.clip(target_pos[0], *workspace_x_m)
            target_pos[1] = np.clip(target_pos[1], *workspace_y_m)
            target_pos[2] = np.clip(target_pos[2], *workspace_z_m)

        euler_deg = rotvec_to_euler_xyz_degrees(target_rotation).astype(np.float32)
        return self.command_absolute_pose_raw_sdk(
            np.concatenate([target_pos * 1000.0, euler_deg]),
            speed=speed,
            mvacc=mvacc,
            orientation_is_radian=False,
            motion_wait=False,
        )

    def command_absolute_pose_raw_sdk(
        self,
        target_pose_sdk: np.ndarray,
        *,
        speed: float,
        mvacc: float,
        orientation_is_radian: bool = False,
        motion_wait: bool = False,
        motion_timeout_sec: float | None = None,
    ) -> int:
        """Online Cartesian target replacement; legacy wait arguments are ignored."""
        target = np.asarray(target_pose_sdk, dtype=np.float32).reshape(-1)
        if target.shape[0] < 6:
            raise RuntimeError(f"Expected raw SDK EEF pose with >=6 values, got shape={target.shape}")
        target = target[:6]
        if not np.all(np.isfinite(target)):
            raise RuntimeError(f"Unsafe raw SDK EEF action: non-finite target={target.tolist()}")

        with self._motion_lock:
            self._check_motion_allowed(7)
            try:
                ret = self.arm.set_position(
                    x=float(target[0]),
                    y=float(target[1]),
                    z=float(target[2]),
                    roll=float(target[3]),
                    pitch=float(target[4]),
                    yaw=float(target[5]),
                    speed=float(speed),
                    mvacc=float(mvacc),
                    is_radian=bool(orientation_is_radian),
                    relative=False,
                    wait=False,
                    timeout=None,
                )
                return self._check_result("set_position", ret)
            except Exception:
                self._stop.set()
                raise

    def command_absolute_joints(
        self,
        target_joints: np.ndarray,
        *,
        speed: float,
        mvacc: float,
        is_radian: bool = False,
    ) -> int:
        target = np.asarray(target_joints, dtype=np.float32).reshape(-1)
        if target.shape[0] not in (6, 7):
            raise RuntimeError(f"Expected 6 or 7 arm joints, got shape={target.shape}")
        if not np.all(np.isfinite(target)):
            raise RuntimeError(f"Unsafe joint action: non-finite target={target.tolist()}")

        with self._motion_lock:
            self._check_motion_allowed(1)
            try:
                angle_list = target.tolist()
                if len(angle_list) == 6:
                    joint_item = self.feedback_buf.latest()
                    if joint_item is None:
                        raise RuntimeError("A six-joint target requires feedback for the seventh joint.")
                    angle7 = float(joint_item[1].joints_deg[6])
                    if is_radian:
                        angle7 = float(np.deg2rad(angle7))
                    angle_list.append(angle7)
                ret = self.arm.set_servo_angle_j(
                    angles=angle_list,
                    speed=float(speed),
                    mvacc=float(mvacc),
                    is_radian=bool(is_radian),
                )
                return self._check_result("set_servo_angle_j", ret)
            except Exception:
                self._stop.set()
                raise

    def stop_motion(self) -> None:
        # Latch before taking the lock so queued senders see the stop.
        self._stop.set()
        with self._motion_lock:
            if self.arm is None or self._stop_sent:
                return
            try:
                self._check_result("set_state(4)", self.arm.set_state(4))
                self._stop_sent = True
                print("[OpenPI-Real] xArm stop state sent.")
            except Exception as exc:
                print(f"[OpenPI-Real] failed to stop xArm motion: {exc}")

    def reset_after_keyboard_end(self) -> None:
        """Move to the task-ready joint pose after the operator ends a run with the E key."""
        target = KEYBOARD_END_RESET_JOINTS_DEG.copy()
        if target.shape != (7,) or not np.all(np.isfinite(target)):
            raise RuntimeError(f"Invalid keyboard-end reset joints: {target.tolist()}")

        with self._motion_lock:
            if self.arm is None or not self.arm.connected:
                raise RuntimeError("Cannot reset a disconnected xArm.")

            if int(self.arm.warn_code) != 0:
                self._check_result("clean_warn", self.arm.clean_warn())
            if int(self.arm.error_code) != 0:
                self._check_result("clean_error", self.arm.clean_error())

            for name, fn in (
                ("motion_enable", lambda: self.arm.motion_enable(enable=True)),
                ("set_mode(0)", lambda: self.arm.set_mode(0)),
                ("set_state(0)", lambda: self.arm.set_state(0)),
            ):
                self._check_result(name, fn())

            # The controller has been deliberately re-armed for this one
            # blocking reset move.  Let stop() send state 4 again afterwards.
            self._ready_mode = 0
            self._stop_sent = False
            self._check_result(
                "keyboard-end joint reset",
                self.arm.set_servo_angle(
                    angle=target.tolist(),
                    speed=KEYBOARD_END_RESET_SPEED_DEG,
                    is_radian=False,
                    wait=True,
                ),
            )
            code, actual = self.arm.get_servo_angle(is_radian=False)
            self._check_result("get_servo_angle after reset", code)
            print(f"[OpenPI-Real] e-key xArm reset complete; joint angles (degrees): {actual}")

    def stop(self) -> None:
        self.stop_motion()
        if self._feedback_socket is not None:
            with suppress(OSError):
                self._feedback_socket.shutdown(socket.SHUT_RDWR)
            self._feedback_socket = None
        if self._feedback_thread is not None:
            self._feedback_thread.join(timeout=XARM_REPORT_TIMEOUT_SEC + 0.1)
            self._feedback_thread = None
        if self.arm is not None:
            with self._motion_lock:
                try:
                    try:
                        self.arm.release_report_location_callback(self._on_status_report)
                    finally:
                        self.arm.disconnect()
                except Exception as exc:
                    print(f"[OpenPI-Real] failed to disconnect xArm: {exc}")


def map_motor_raw_to_tabero_unit(gripper_raw: float, open_value: float, close_value: float) -> float:
    """与 ``tactile_umi/data_collection/new_convert._map_gripper_open_close_to_unit`` 一致：原始电机行程 → [0,1]（0 闭 1 开）。"""
    denom = float(close_value - open_value)
    if abs(denom) < 1e-8:
        return 0.0
    return float(np.clip((float(close_value) - float(gripper_raw)) / denom, 0.0, 1.0))


def map_tabero_unit_to_motor_raw(unit01: float, open_value: float, close_value: float) -> float:
    """Map normalized gripper opening (0 closed, 1 open) to calibrated motor position."""
    u = float(np.clip(float(unit01), 0.0, 1.0))
    return float(close_value + u * (open_value - close_value))


def map_motor_raw_to_replay_target(
    gripper_raw: float,
    raw_open: float,
    raw_close: float,
    target_open: float,
    target_close: float,
) -> float:
    """与 ``replay_hdf5_unified.map_gripper_positions`` 一致：raw 0~-4.8 → target 0~2.8。"""
    denom = float(raw_close) - float(raw_open)
    if abs(denom) < 1e-9:
        raise ValueError("gripper raw open/close values must be different")
    mapped = (
        float(target_open) + (float(gripper_raw) - float(raw_open)) * (float(target_close) - float(target_open)) / denom
    )
    lower = min(float(target_open), float(target_close))
    upper = max(float(target_open), float(target_close))
    return float(np.clip(mapped, lower, upper))


def map_motor_raw_to_servo_input(
    motor_position: float,
    servo_input_min: float,
    servo_input_max: float,
    motor_position_min: float,
    motor_position_max: float,
) -> float:
    """``gripper_sub_ros2.normalize_value`` 的逆：电机行程 → 舵机原始（仅 ``--publish-servo-topic`` 时使用）。"""
    m_lo = min(float(motor_position_min), float(motor_position_max))
    m_hi = max(float(motor_position_min), float(motor_position_max))
    m = float(np.clip(float(motor_position), m_lo, m_hi))
    d_out = float(motor_position_max - motor_position_min)
    if abs(d_out) < 1e-12:
        return float(servo_input_min)
    t = (m - float(motor_position_min)) / d_out
    raw = t * (float(servo_input_max) - float(servo_input_min)) + float(servo_input_min)
    return float(np.clip(raw, float(servo_input_min), float(servo_input_max)))


def _policy_gripper_to_motor_raw(
    g_policy: float,
    *,
    control_mode: str,
    input_mode: str,
    open_value: float,
    close_value: float,
    train_open_value: float = 0.0,
    train_close_value: float = -4.8,
) -> float:
    """Map the configured policy gripper convention to the calibrated motor range."""
    mode = str(input_mode).lower().replace("_", "-")
    control = str(control_mode).lower()
    g = float(g_policy)
    if not math.isfinite(g):
        raise RuntimeError(f"Unsafe gripper action: non-finite value {g_policy!r}")

    if mode == "auto":
        mode = "unit" if control == "eef-remap" else "raw"

    if mode == "unit":
        return map_tabero_unit_to_motor_raw(g, open_value, close_value)
    if mode in {"neg1-zero", "minus1-zero"}:
        t = float(np.clip((g + 1.0), 0.0, 1.0))
        return float(close_value + t * (open_value - close_value))
    if mode == "binary":
        return float(close_value if g < -1.0 else open_value)
    if mode == "raw":
        unit = map_motor_raw_to_tabero_unit(g, train_open_value, train_close_value)
        return map_tabero_unit_to_motor_raw(unit, open_value, close_value)
    raise ValueError(f"Unknown gripper_input_mode={input_mode!r}; expected auto, raw, unit, neg1-zero, or binary.")


def _offset_body_m_array(args: OpenpiClientArguments) -> np.ndarray:
    return np.asarray(args.eef_offset_body_m, dtype=np.float64).reshape(3)


def tabero_position_from_robot_sdk(
    pos_m: np.ndarray,
    rotvec: np.ndarray,
    offset_body_m: np.ndarray,
) -> np.ndarray:
    """SDK 位姿 → 与训练 parquet 一致的位置：p_tabero = p_sdk + R @ offset。"""
    Rm = R.from_rotvec(np.asarray(rotvec, dtype=np.float64).reshape(3)).as_matrix()
    off = np.asarray(offset_body_m, dtype=np.float64).reshape(3)
    return (np.asarray(pos_m, dtype=np.float64) + Rm @ off).astype(np.float32)


def robot_sdk_position_from_tabero(
    pos_tabero_m: np.ndarray,
    rotvec: np.ndarray,
    offset_body_m: np.ndarray,
) -> np.ndarray:
    """策略输出的训练系位置 → xArm 指令：p_sdk = p_tabero - R @ offset。"""
    Rm = R.from_rotvec(np.asarray(rotvec, dtype=np.float64).reshape(3)).as_matrix()
    off = np.asarray(offset_body_m, dtype=np.float64).reshape(3)
    return (np.asarray(pos_tabero_m, dtype=np.float64) - Rm @ off).astype(np.float32)
