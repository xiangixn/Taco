# SPDX-License-Identifier: BSD-3-Clause

"""ROS 2 subscriptions and timestamped sensor buffers."""

from __future__ import annotations

import json
import math
import numpy as np
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import cv2

from benchmarks.common.tactile_force_filter import PICK_AND_PLACE_FORCE_FILTER_CONFIG, CausalForceFilter

TABERO_MARKER_POINTS_PER_SENSOR = 20 * 11


SENSOR_BUFFER_RETENTION_SEC = 5.0


class TimedBuffer:
    """Keep the last five seconds of arrivals, preserving source timestamps for alignment."""

    def __init__(self):
        self._items: deque[tuple[float, tuple[float, Any]]] = deque()
        self._lock = threading.Lock()

    def _discard_expired_locked(self, now: float) -> None:
        cutoff = now - SENSOR_BUFFER_RETENTION_SEC
        while self._items and self._items[0][0] <= cutoff:
            self._items.popleft()

    def _recent_items_locked(self) -> Iterator[tuple[float, Any]]:
        self._discard_expired_locked(time.monotonic())
        return (item for _, item in self._items)

    def push(self, ts: float, value: Any) -> None:
        with self._lock:
            received_at = time.monotonic()
            self._discard_expired_locked(received_at)
            self._items.append((received_at, (float(ts), value)))

    def latest(self) -> tuple[float, Any] | None:
        with self._lock:
            return max(self._recent_items_locked(), key=lambda item: item[0], default=None)

    def nearest(self, ts: float, *, max_ts: float) -> tuple[float, Any] | None:
        """Return the closest sample at or before max_ts, preferring earlier ties."""
        with self._lock:
            return min(
                (item for item in self._recent_items_locked() if math.isfinite(item[0]) and item[0] <= max_ts),
                key=lambda item: (abs(item[0] - ts), item[0]),
                default=None,
            )

    def items_not_newer_than(self, ts: float, max_items: int) -> list[tuple[float, Any]]:
        if max_items <= 0:
            return []
        with self._lock:
            selected = [item for item in self._recent_items_locked() if item[0] <= ts]
            selected.sort(key=lambda item: item[0])
            return selected[-max_items:]


def _nearest_aligned_sample(buffer: TimedBuffer, target_ts: float, *, now: float, name: str) -> tuple[float, Any]:
    """Return the closest queued sample without rejecting it for timestamp skew."""
    item = buffer.nearest(target_ts, max_ts=now)
    if item is None:
        raise RuntimeError(f"No queued {name} sample is available for third-camera timestamp {target_ts:.6f}")
    return item


def _import_ros2_modules() -> tuple[Any, Any, Any, Any]:
    try:
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import Image
        from std_msgs.msg import Float64MultiArray
    except ImportError as exc:
        raise ImportError(
            "ROS2 rclpy import failed. ROS Humble on this machine is built for Python 3.10, "
            f"but the current interpreter is Python {sys.version.split()[0]}. "
            "Run this real-world client from a Python 3.10 ROS/Humble environment, for example "
            "`conda activate tactile_umi` then `source /opt/ros/humble/setup.bash`, not `isaac5` Python 3.11."
        ) from exc
    return rclpy, Node, Image, Float64MultiArray


def _import_tactile_frame_type() -> type:
    try:
        from tactile_umi_msgs.msg import TactileFrame

        type_support = type(TactileFrame)
        type_support.__import_type_support__()
        if type_support._TYPE_SUPPORT is None:
            raise ImportError("missing ROS 2 type support for TactileFrame")
        return TactileFrame
    except ImportError as exc:
        raise ImportError(
            "Xense frame input requires tactile_umi_msgs. Source the built tactile overlay "
            "(on this host: /home/hkust/tactile_umi/tactile/ros2_ws/install/setup.bash) "
            "in the shell that starts the true-robot client."
        ) from exc


def _stamp_to_time(stamp: Any) -> float | None:
    """Read a valid ROS acquisition timestamp."""
    try:
        sec, nanosec = int(stamp.sec), int(stamp.nanosec)
        time_sec = sec + nanosec * 1e-9
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None
    if sec < 0 or not 0 <= nanosec < 1_000_000_000:
        return None
    return time_sec if time_sec > 0 else None


def _image_msg_to_rgb(msg: Any) -> np.ndarray:
    frame = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)[..., :3]
    if msg.encoding == "rgb8":
        return frame.copy()
    if frame.shape[-1] < 3:
        raise ValueError(f"Unsupported image encoding: {msg.encoding}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


@dataclass
class TactileSample:
    force6: np.ndarray
    raw_force6: np.ndarray
    image: np.ndarray
    marker: np.ndarray


class _Ros2TactileSide:
    """Store each Xense acquisition as one timestamped observation."""

    def __init__(
        self,
        side: str,
        marker_points_per_sensor: int,
        record_receive_lag: Callable[[str, float | None, float], None],
        *,
        enable_causal_force_filter: bool,
    ):
        self.side = side
        self.marker_points_per_sensor = marker_points_per_sensor
        self.record_receive_lag = record_receive_lag
        self.frame_buf = TimedBuffer()
        self.force_filter = CausalForceFilter(PICK_AND_PLACE_FORCE_FILTER_CONFIG) if enable_causal_force_filter else None
        self.marker_reference: tuple[float, np.ndarray] | None = None
        self.last_stamp = 0.0
        self.drop_counts = {"invalid_frame_stamp": 0, "nonincreasing_frame_stamp": 0, "invalid_frame_payload": 0}

    def on_frame(self, msg: Any) -> None:
        received_at = time.time()
        stamp = _stamp_to_time(msg.header.stamp)
        if stamp is None:
            self.drop_counts["invalid_frame_stamp"] += 1
            return
        # A restarted publisher may reset frame_seq, while capture time still advances.
        if stamp <= self.last_stamp:
            self.drop_counts["nonincreasing_frame_stamp"] += 1
            return
        try:
            height, width, step = int(msg.height), int(msg.width), int(msg.step)
            if height < 1 or width < 1 or step < width * 3 or msg.encoding not in {"bgr8", "rgb8"}:
                raise ValueError("Invalid Xense image dimensions, stride or encoding")
            pixels = np.frombuffer(msg.image_data, dtype=np.uint8).reshape(height, step)
            image = pixels[:, : width * 3].reshape(height, width, 3)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if msg.encoding == "bgr8" else image.copy()
            marker = np.asarray(msg.marker_xy, dtype=np.float32).reshape(self.marker_points_per_sensor, 2)
            raw_force6 = np.asarray(msg.wrench, dtype=np.float32).reshape(6)
            if not np.isfinite(marker).all() or not np.isfinite(raw_force6).all():
                raise ValueError("Non-finite Xense marker or wrench")
        except (AttributeError, TypeError, ValueError, OverflowError, cv2.error):
            self.drop_counts["invalid_frame_payload"] += 1
            return
        force6 = self.force_filter.update(raw_force6) if self.force_filter is not None else raw_force6
        if self.marker_reference is None:
            self.marker_reference = stamp, marker.copy()
        self.last_stamp = stamp
        self.frame_buf.push(stamp, TactileSample(force6, raw_force6, image, marker))
        self.record_receive_lag(f"{self.side}_frame", stamp, received_at)


class Ros2IO:
    """ROS2 相机输入；可选夹爪命令（电机 / 舵机 ``Float64MultiArray``）；可选订阅 Xense 触觉。

    与 ``teleop/gripper/ros2/gripper_sub_ros2.py`` 对齐：该节点订阅 ``umi_motor_topic`` / ``umi_servo_topic``，
    并在 ``gripper_settings.gripper_topic`` 上发布 ``[t, motor_pos]`` 反馈。
    """

    def __init__(
        self,
        third_camera_topic: str,
        wrist_camera_topic: str,
        gripper_topic: str,
        *,
        gripper_state_topic: str | None = None,
        enable_gripper: bool = True,
        servo_topic: str = "/umi/servo_position",
        publish_gripper_motor_topic: bool = True,
        publish_servo_topic: bool = False,
        tactile_topic_prefix: str | None = None,
        tactile_marker_points_per_sensor: int = TABERO_MARKER_POINTS_PER_SENSOR,
        enable_causal_force_filter: bool = False,
    ):
        self.third_camera_topic = third_camera_topic
        self.wrist_camera_topic = wrist_camera_topic
        self.gripper_topic = gripper_topic
        self.gripper_state_topic = (gripper_state_topic or "").strip() or None
        self.servo_topic = str(servo_topic)
        self.publish_gripper_motor_topic = bool(publish_gripper_motor_topic)
        self.publish_servo_topic = bool(publish_servo_topic)
        self.enable_gripper = bool(enable_gripper)
        self.tactile_topic_prefix = (tactile_topic_prefix or "").strip() or None
        self._tactile_marker_pts = int(tactile_marker_points_per_sensor)
        self.enable_causal_force_filter = bool(enable_causal_force_filter)
        self.third_buf = TimedBuffer()
        self.wrist_buf = TimedBuffer()
        self.gripper_state_buf = TimedBuffer()
        self.tactile_sides: dict[str, _Ros2TactileSide] = {}
        self._rclpy = None
        self._Float64MultiArray = None
        self._node: Any | None = None
        self._executor: Any | None = None
        self._spin_thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._gripper_pub = None
        self._servo_pub = None
        self._invalid_timestamp_counts = {"third": 0, "wrist": 0, "gripper": 0}
        self._receive_lag_lock = threading.Lock()
        self._receive_lag_stats: dict[str, dict[str, float | int]] = {}
        self._callback_groups: list[Any] = []

    def _record_receive_lag(self, name: str, source_ts: float | None, received_at: float) -> None:
        """Track callback-entry time minus sensor acquisition time without changing samples."""
        if source_ts is None:
            return
        lag_ms = (float(received_at) - float(source_ts)) * 1000.0
        if not math.isfinite(lag_ms):
            return
        with self._receive_lag_lock:
            stats = self._receive_lag_stats.get(name)
            if stats is None:
                self._receive_lag_stats[name] = {
                    "count": 1,
                    "latest_ms": lag_ms,
                    "mean_ms": lag_ms,
                    "max_ms": lag_ms,
                }
                return
            count = int(stats["count"]) + 1
            stats["count"] = count
            stats["latest_ms"] = lag_ms
            stats["mean_ms"] = float(stats["mean_ms"]) + (lag_ms - float(stats["mean_ms"])) / count
            stats["max_ms"] = max(float(stats["max_ms"]), lag_ms)

    def receive_lag_summary(self) -> dict[str, dict[str, float | int]]:
        with self._receive_lag_lock:
            return {
                name: {
                    "count": int(stats["count"]),
                    "latest_ms": round(float(stats["latest_ms"]), 3),
                    "mean_ms": round(float(stats["mean_ms"]), 3),
                    "max_ms": round(float(stats["max_ms"]), 3),
                }
                for name, stats in self._receive_lag_stats.items()
            }

    def receive_lag_latest(self) -> dict[str, float]:
        with self._receive_lag_lock:
            return {name: round(float(stats["latest_ms"]), 3) for name, stats in self._receive_lag_stats.items()}

    def start(self) -> None:
        rclpy, Node, Image, Float64MultiArray = _import_ros2_modules()
        from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

        if self.tactile_topic_prefix:
            if self._tactile_marker_pts != TABERO_MARKER_POINTS_PER_SENSOR:
                raise ValueError(f"TactileFrame provides {TABERO_MARKER_POINTS_PER_SENSOR} aligned markers per sensor.")
            tactile_frame_type = _import_tactile_frame_type()
        self._rclpy = rclpy
        self._Float64MultiArray = Float64MultiArray
        if not rclpy.ok():
            rclpy.init(args=None)
        self._node = Node("openpi_tabero_realworld_io")
        self._executor = MultiThreadedExecutor(num_threads=8)
        self._executor.add_node(self._node)
        # Serialize each sensor's callbacks so its force filter follows capture order.
        self._callback_groups = [MutuallyExclusiveCallbackGroup() for _ in range(5)]
        third_group, wrist_group, gripper_group, left_group, right_group = self._callback_groups
        latest_sensor_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._node.create_subscription(
            Image,
            self.third_camera_topic,
            self._on_third_cam,
            latest_sensor_qos,
            callback_group=third_group,
        )
        self._node.create_subscription(
            Image,
            self.wrist_camera_topic,
            self._on_wrist_cam,
            latest_sensor_qos,
            callback_group=wrist_group,
        )
        if self.gripper_state_topic:
            self._node.create_subscription(
                Float64MultiArray,
                self.gripper_state_topic,
                self._on_gripper_state,
                30,
                callback_group=gripper_group,
            )
            print(f"[OpenPI-Real] gripper: subscribing actual state from {self.gripper_state_topic!r}")
        if self.tactile_topic_prefix:
            pfx = self.tactile_topic_prefix.rstrip("/")
            for side, group in (("left", left_group), ("right", right_group)):
                receiver = _Ros2TactileSide(
                    side,
                    self._tactile_marker_pts,
                    self._record_receive_lag,
                    enable_causal_force_filter=self.enable_causal_force_filter,
                )
                self.tactile_sides[side] = receiver
                self._node.create_subscription(
                    tactile_frame_type,
                    f"{pfx}/{side}/frame",
                    receiver.on_frame,
                    latest_sensor_qos,
                    callback_group=group,
                )
            print(
                f"[OpenPI-Real] ROS tactile: {pfx}/{{left,right}}/frame (TactileFrame); "
                f"causal_force_filter={self.enable_causal_force_filter}"
            )
        print("[OpenPI-Real] ROS input: 8-thread executor; camera/Xense frames KEEP_LAST=1 BEST_EFFORT.")
        if self.enable_gripper:
            self._gripper_pub = (
                self._node.create_publisher(Float64MultiArray, self.gripper_topic, 10)
                if self.publish_gripper_motor_topic
                else None
            )
            self._servo_pub = (
                self._node.create_publisher(Float64MultiArray, self.servo_topic, 10)
                if self.publish_servo_topic
                else None
            )
            if self._gripper_pub is None and self._servo_pub is None:
                print(
                    "[OpenPI-Real] warning: enable_gripper=True but both publish_gripper_motor_topic "
                    "and publish_servo_topic are False; no gripper commands will be published."
                )
            if self._servo_pub is not None:
                print(f"[OpenPI-Real] gripper: publishing servo cmds to {self.servo_topic!r} (gripper_sub_ros2)")
            if self._gripper_pub is not None:
                print(f"[OpenPI-Real] gripper: publishing mapped target cmds to {self.gripper_topic!r}")
        else:
            self._gripper_pub = None
            self._servo_pub = None
        self._spin_thread = threading.Thread(target=self._spin_loop, daemon=True)
        self._spin_thread.start()

    def _spin_loop(self) -> None:
        assert self._rclpy is not None
        assert self._executor is not None
        while not self._stop.is_set() and self._rclpy.ok():
            try:
                self._executor.spin_once(timeout_sec=0.01)
            except Exception as exc:
                if self._stop.is_set() or exc.__class__.__name__ == "ExternalShutdownException":
                    break
                print(f"[OpenPI-Real] ROS2 spin stopped: {exc}")
                break

    def _on_third_cam(self, msg: Any) -> None:
        self._on_camera(msg, "third", self.third_buf)

    def _on_wrist_cam(self, msg: Any) -> None:
        self._on_camera(msg, "wrist", self.wrist_buf)

    def _on_camera(self, msg: Any, name: str, buffer: TimedBuffer) -> None:
        stamp = _stamp_to_time(msg.header.stamp)
        self._record_receive_lag(name, stamp, time.time())
        if stamp is None:
            self._invalid_timestamp_counts[name] += 1
            return
        buffer.push(stamp, _image_msg_to_rgb(msg))

    def _on_gripper_state(self, msg: Any) -> None:
        if not hasattr(msg, "data") or len(msg.data) < 2:
            return
        try:
            ts = float(msg.data[0])
        except (TypeError, ValueError, OverflowError):
            ts = math.nan
        if not math.isfinite(ts) or ts <= 0.0:
            self._invalid_timestamp_counts["gripper"] += 1
            return
        self._record_receive_lag("gripper", ts, time.time())
        gripper_motor = float(msg.data[1])
        self.gripper_state_buf.push(ts, gripper_motor)

    def timestamp_diagnostics(self) -> dict[str, int]:
        counts = dict(self._invalid_timestamp_counts)
        for side, receiver in self.tactile_sides.items():
            counts.update({f"{side}_{name}": count for name, count in receiver.drop_counts.items()})
        return {name: count for name, count in counts.items() if count}

    def publish_gripper_position(self, motor_position: float) -> None:
        self._publish_position(self._gripper_pub, motor_position)

    def publish_servo_position(self, servo_position: float) -> None:
        self._publish_position(self._servo_pub, servo_position)

    def _publish_position(self, publisher, position: float) -> None:
        if publisher is None:
            return
        msg = self._Float64MultiArray()
        msg.data = [float(time.time()), float(position)]
        publisher.publish(msg)

    def stop(self) -> None:
        self._stop.set()
        if self._executor is not None:
            self._executor.wake()
        if self._spin_thread is not None:
            self._spin_thread.join(timeout=1.0)
            if self._spin_thread.is_alive():
                raise RuntimeError("ROS input worker did not stop; refusing to destroy its active node")
        if self._executor is not None:
            if not self._executor.shutdown(timeout_sec=1.0):
                raise RuntimeError("ROS input executor did not stop; refusing to destroy its active node")
            if self._node is not None:
                self._executor.remove_node(self._node)
            self._executor = None
        if self._node is not None:
            self._node.destroy_node()
        if self._rclpy is not None and self._rclpy.ok():
            self._rclpy.shutdown()
        timestamp_counts = self.timestamp_diagnostics()
        if timestamp_counts:
            print(f"[OpenPI-Real] dropped sensor messages: {timestamp_counts}")
        receive_lag = self.receive_lag_summary()
        if receive_lag:
            print(
                "[OpenPI-Real] ROS receive lag ms (callback-entry - acquisition):"
                f" {json.dumps(receive_lag, sort_keys=True)}"
            )
        for side, receiver in self.tactile_sides.items():
            if receiver.force_filter is not None:
                stats = receiver.force_filter.stats
                print(
                    f"[OpenPI-Real] force-filter {side}: "
                    f"held={stats['held_samples'].tolist()} "
                    f"spike={stats['transient_spikes'].tolist()} "
                    f"invalid={stats['invalid_samples'].tolist()} "
                    f"step={stats['confirmed_plateaus'].tolist()}"
                )
