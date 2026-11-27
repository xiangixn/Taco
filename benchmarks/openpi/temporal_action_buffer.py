"""Timestamp-aligned policy chunk fusion, independent of ROS and Isaac."""

from __future__ import annotations

import math
import threading
from dataclasses import asdict, dataclass
from typing import Any, Optional

import numpy as np
from scipy.spatial.transform import Rotation as R


def _time_tolerance(*values: float) -> float:
    return max(1e-9, *(8.0 * math.ulp(float(value)) for value in values))


@dataclass(frozen=True)
class ChunkContribution:
    chunk_id: Any
    master_ts: float
    execution_origin_ts: float
    admission_ts: float
    admission_anchor_ts: float
    weight: float
    source_indices: tuple[int, int]
    source_fraction: float


@dataclass(frozen=True)
class FusedTarget:
    target_ts: float
    action: np.ndarray
    contributions: tuple[ChunkContribution, ...]
    generation: int


@dataclass(frozen=True)
class TrajectorySample:
    action: Optional[np.ndarray]
    status: str
    send_ts: float
    target_ts: Optional[float]
    anchor_ts: Optional[float]
    anchor_action: Optional[np.ndarray]
    interpolation_fraction: float
    # These weights describe the temporally ensembled endpoint coordinates,
    # not the complete outgoing command. A latest-chunk-only coordinate (the
    # gripper) comes from the final contribution instead. Reproduce the sent
    # command using anchor_action and the fraction.
    contributions: list[dict]
    generation: int

    @property
    def metadata(self) -> dict:
        return {
            "status": self.status,
            "send_ts": self.send_ts,
            "target_ts": self.target_ts,
            "anchor_ts": self.anchor_ts,
            "interpolation_fraction": self.interpolation_fraction,
            "version": self.generation,
            "contributions": self.contributions,
        }


@dataclass
class _ActionChunk:
    chunk_id: Any
    master_ts: float
    execution_origin_ts: float
    admission_ts: float
    admission_anchor_ts: float
    actions: np.ndarray


class TemporalActionBuffer:
    """Immediately fuse overlapping chunks and resample from confirmed sends.

    add_chunk() may run in the inference thread while sample()/record_sent()
    run in the executor. There is no fixed wait-list capacity: raw candidates
    and grid targets expire by time. Full original chunks participate by default.
    Every distinct master_ts remains a candidate while
    valid; a repeated master_ts replaces its raw actions without restarting its
    original admission anchor.

    grid_origin fixes the shared action grid (20 Hz by default); None chooses the first
    accepted chunk's execution_origin_ts. master_ts always preserves the third-camera
    observation identity, while execution_origin_ts may rebase the first chunk after
    an idle startup inference. All timestamps must use the same clock. Rotation coordinates may be
    rotvec radians or intrinsic-free scipy "xyz" Euler angles in degrees.
    All other coordinates interpolate linearly in time. During cross-chunk
    fusion, ``latest_chunk_only_index`` can bypass temporal ensembling for one
    explicitly selected coordinate.
    rotation_slice is a (start, stop) pair containing 3 coordinates.
    """

    def __init__(
        self,
        *,
        action_dt: float = 0.05,
        max_chunk_steps: int | None = None,
        grid_origin: Optional[float] = None,
        rotation_mode: Optional[str] = "rotvec",
        rotation_slice: tuple[int, int] = (3, 6),
        alpha_start: float = 0.2,
        alpha_end: float = 0.8,
        transition_steps: float = 3.0,
        latest_chunk_only_index: int | None = None,
    ) -> None:
        if not math.isfinite(action_dt) or action_dt <= 0:
            raise ValueError("action_dt must be positive and finite")
        if max_chunk_steps is not None and (not isinstance(max_chunk_steps, int) or max_chunk_steps < 1):
            raise ValueError("max_chunk_steps must be None or a positive integer")
        if grid_origin is not None and not math.isfinite(grid_origin):
            raise ValueError("grid_origin must be finite")
        if rotation_mode not in (None, "rotvec", "euler_deg"):
            raise ValueError("rotation_mode must be rotvec, euler_deg or None")
        if len(rotation_slice) != 2 or rotation_slice[0] < 0 or rotation_slice[1] - rotation_slice[0] != 3:
            raise ValueError("rotation_slice must identify exactly 3 coordinates")
        if not (0.0 <= alpha_start <= alpha_end <= 1.0):
            raise ValueError("alpha values must satisfy 0 <= start <= end <= 1")
        if not math.isfinite(transition_steps) or transition_steps <= 0:
            raise ValueError("transition_steps must be positive and finite")
        if latest_chunk_only_index is not None and (
            isinstance(latest_chunk_only_index, bool)
            or not isinstance(latest_chunk_only_index, (int, np.integer))
            or latest_chunk_only_index < 0
        ):
            raise ValueError("latest_chunk_only_index must be None or a nonnegative integer")
        self.action_dt = float(action_dt)
        self.max_chunk_steps = max_chunk_steps
        self.grid_origin = None if grid_origin is None else float(grid_origin)
        self.rotation_mode = rotation_mode
        self.rotation_slice = slice(*rotation_slice)
        self.alpha_start = float(alpha_start)
        self.alpha_end = float(alpha_end)
        self.transition_duration = float(transition_steps) * self.action_dt
        self.latest_chunk_only_index = (
            None if latest_chunk_only_index is None else int(latest_chunk_only_index)
        )
        self._lock = threading.RLock()
        self._chunks: dict[float, _ActionChunk] = {}
        self._targets: dict[int, FusedTarget] = {}
        self._action_dim: Optional[int] = None
        self._last_sent_ts: Optional[float] = None
        self._last_sent_action: Optional[np.ndarray] = None
        self._generation = 0
        self._stopped = False
        self._last_rejection: Optional[str] = None

    def _grid_time(self, index: int) -> float:
        assert self.grid_origin is not None
        return self.grid_origin + index * self.action_dt

    def _grid_at_or_after(self, ts: float) -> int:
        assert self.grid_origin is not None
        ratio = (ts - self.grid_origin) / self.action_dt
        nearest = int(round(ratio))
        nearby_ts = self._grid_time(nearest)
        if abs(nearby_ts - ts) <= _time_tolerance(ts, nearby_ts):
            return nearest
        return int(math.ceil(ratio))

    def _grid_after(self, ts: float) -> int:
        index = self._grid_at_or_after(ts)
        if self._grid_time(index) <= ts + _time_tolerance(ts):
            index += 1
        return index

    def _validate_action_shape(self, action_dim: int) -> None:
        if self._action_dim is not None and action_dim != self._action_dim:
            raise ValueError(f"action dimension changed from {self._action_dim} to {action_dim}")
        if action_dim < 1:
            raise ValueError("actions must contain at least one coordinate")
        if self.rotation_mode is not None and self.rotation_slice.stop > action_dim:
            raise ValueError("rotation_slice exceeds action dimension")
        if self.latest_chunk_only_index is not None and self.latest_chunk_only_index >= action_dim:
            raise ValueError("latest_chunk_only_index exceeds action dimension")

    def _interpolate(self, start: np.ndarray, end: np.ndarray, fraction: float) -> np.ndarray:
        fraction = float(np.clip(fraction, 0.0, 1.0))
        if fraction == 0.0:
            return start.copy()
        if fraction == 1.0:
            return end.copy()
        result = start + fraction * (end - start)
        if self.rotation_mode is not None:
            start_rotation = start[self.rotation_slice]
            end_rotation = end[self.rotation_slice]
            if self.rotation_mode == "rotvec":
                r0 = R.from_rotvec(start_rotation)
                r1 = R.from_rotvec(end_rotation)
            else:
                r0 = R.from_euler("xyz", start_rotation, degrees=True)
                r1 = R.from_euler("xyz", end_rotation, degrees=True)
            rotation = r0 * R.from_rotvec(fraction * (r0.inv() * r1).as_rotvec())
            result[self.rotation_slice] = (
                rotation.as_rotvec()
                if self.rotation_mode == "rotvec"
                else rotation.as_euler("xyz", degrees=True)
            )
        return result

    def _chunk_end(self, chunk: _ActionChunk) -> float:
        return chunk.execution_origin_ts + len(chunk.actions) * self.action_dt

    def _sample_chunk(
        self, chunk: _ActionChunk, target_ts: float
    ) -> Optional[tuple[np.ndarray, tuple[int, int], float]]:
        first_ts = chunk.execution_origin_ts + self.action_dt
        last_ts = self._chunk_end(chunk)
        tolerance = _time_tolerance(first_ts, last_ts, target_ts)
        if target_ts < first_ts - tolerance or target_ts > last_ts + tolerance:
            return None
        coordinate = (target_ts - first_ts) / self.action_dt
        coordinate = float(np.clip(coordinate, 0.0, len(chunk.actions) - 1))
        nearest = int(round(coordinate))
        if abs(coordinate - nearest) <= tolerance / self.action_dt:
            return chunk.actions[nearest].copy(), (nearest, nearest), 0.0
        lower = int(math.floor(coordinate))
        upper = lower + 1
        fraction = coordinate - lower
        return self._interpolate(chunk.actions[lower], chunk.actions[upper], fraction), (lower, upper), fraction

    def _prune_locked(self, now: float) -> None:
        cutoff = now if self._last_sent_ts is None else max(now, self._last_sent_ts)
        tolerance = _time_tolerance(cutoff)
        self._chunks = {
            master_ts: chunk
            for master_ts, chunk in self._chunks.items()
            if self._chunk_end(chunk) >= cutoff - tolerance
        }
        self._targets = {
            index: target
            for index, target in self._targets.items()
            if target.target_ts >= now - tolerance
            and (self._last_sent_ts is None or target.target_ts > self._last_sent_ts + tolerance)
        }

    def _rebuild_locked(self, now: float) -> None:
        """Rebuild from raw candidates, never from previously fused targets."""
        self._prune_locked(now)
        self._targets.clear()
        chunks = sorted(self._chunks.values(), key=lambda chunk: chunk.master_ts)
        if not chunks:
            return
        first_index = self._grid_at_or_after(now)
        if self._last_sent_ts is not None:
            first_index = max(first_index, self._grid_after(self._last_sent_ts))
        last_index = self._grid_at_or_after(max(self._chunk_end(chunk) for chunk in chunks))
        for index in range(first_index, last_index + 1):
            target_ts = self._grid_time(index)
            fused = None
            sources: list[tuple[_ActionChunk, tuple[int, int], float]] = []
            weights: list[float] = []
            for chunk in chunks:
                sampled = self._sample_chunk(chunk, target_ts)
                if sampled is None:
                    continue
                action, source_indices, source_fraction = sampled
                if fused is None:
                    fused = action
                    weights.append(1.0)
                else:
                    progress = float(np.clip((target_ts - chunk.admission_anchor_ts) / self.transition_duration, 0.0, 1.0))
                    alpha = self.alpha_start + (self.alpha_end - self.alpha_start) * progress
                    fused = self._interpolate(fused, action, alpha)
                    if self.latest_chunk_only_index is not None:
                        # chunks are ordered by master_ts, so the newest chunk
                        # covering this target owns the discrete gripper value.
                        fused[self.latest_chunk_only_index] = action[self.latest_chunk_only_index]
                    weights = [weight * (1.0 - alpha) for weight in weights]
                    weights.append(alpha)
                sources.append((chunk, source_indices, source_fraction))
            if fused is not None:
                contributions = tuple(
                    ChunkContribution(
                        chunk_id=chunk.chunk_id,
                        master_ts=chunk.master_ts,
                        execution_origin_ts=chunk.execution_origin_ts,
                        admission_ts=chunk.admission_ts,
                        admission_anchor_ts=chunk.admission_anchor_ts,
                        weight=float(weight),
                        source_indices=source_indices,
                        source_fraction=float(source_fraction),
                    )
                    for (chunk, source_indices, source_fraction), weight in zip(sources, weights)
                )
                self._targets[index] = FusedTarget(target_ts, fused, contributions, self._generation)

    def add_chunk(
        self,
        actions: np.ndarray,
        *,
        master_ts: float,
        chunk_id: Any,
        admitted_at: float,
        execution_origin_ts: float | None = None,
    ) -> bool:
        """Publish and immediately fuse a result; False means stopped/expired.

        Input validation raises ValueError. Source indices always refer to the
        original chunk, even after old steps expire. Data are copied before
        acquiring the lock so callers cannot mutate stored raw predictions.
        """
        master_ts, admitted_at = float(master_ts), float(admitted_at)
        execution_origin_ts = master_ts if execution_origin_ts is None else float(execution_origin_ts)
        if not all(math.isfinite(value) for value in (master_ts, admitted_at, execution_origin_ts)):
            raise ValueError("timestamps must be finite")
        raw = np.asarray(actions, dtype=float)
        if raw.ndim != 2 or raw.shape[0] == 0:
            raise ValueError("actions must be a nonempty [steps, coordinates] array")
        raw = raw.copy() if self.max_chunk_steps is None else raw[: self.max_chunk_steps].copy()
        if not np.isfinite(raw).all():
            raise ValueError("retained actions must be finite")
        if isinstance(chunk_id, np.integer):
            chunk_id = int(chunk_id)
        elif not isinstance(chunk_id, (str, int)):
            chunk_id = str(chunk_id)
        with self._lock:
            if self._stopped:
                self._last_rejection = "stopped"
                return False
            self._validate_action_shape(raw.shape[1])
            self._prune_locked(admitted_at)
            previous = self._chunks.get(master_ts)
            if previous is not None:
                # Replacing the same observation must not move its action timeline.
                execution_origin_ts = previous.execution_origin_ts
            old_origin = self.grid_origin
            if self.grid_origin is None:
                self.grid_origin = execution_origin_ts
            first_index = self._grid_at_or_after(max(admitted_at, execution_origin_ts + self.action_dt))
            if self._last_sent_ts is not None:
                first_index = max(first_index, self._grid_after(self._last_sent_ts))
            first_editable_ts = self._grid_time(first_index)
            end_ts = execution_origin_ts + len(raw) * self.action_dt
            if admitted_at >= end_ts - _time_tolerance(admitted_at, end_ts) or first_editable_ts > end_ts + _time_tolerance(first_editable_ts, end_ts):
                self.grid_origin = old_origin
                self._last_rejection = "expired"
                return False
            self._action_dim = raw.shape[1]
            self._chunks[master_ts] = _ActionChunk(
                chunk_id=chunk_id,
                master_ts=master_ts,
                execution_origin_ts=execution_origin_ts,
                admission_ts=admitted_at if previous is None else previous.admission_ts,
                admission_anchor_ts=first_editable_ts if previous is None else previous.admission_anchor_ts,
                actions=raw,
            )
            self._generation += 1
            self._last_rejection = None
            self._rebuild_locked(admitted_at)
            return True

    def record_sent(self, send_ts: float, action: np.ndarray) -> bool:
        """Advance the continuity anchor only after a successful actual send.

        Also call this with the current safe/measured target when initializing
        the executor. A skipped or failed command must not advance this anchor.
        """
        send_ts = float(send_ts)
        raw = np.asarray(action, dtype=float).copy()
        if not math.isfinite(send_ts) or raw.ndim != 1 or not np.isfinite(raw).all():
            raise ValueError("sent timestamp and one-dimensional action must be finite")
        with self._lock:
            if self._stopped:
                return False
            self._validate_action_shape(len(raw))
            if self._last_sent_ts is not None and send_ts < self._last_sent_ts:
                raise ValueError("send timestamps must be nondecreasing")
            self._action_dim = len(raw)
            self._last_sent_ts = send_ts
            self._last_sent_action = raw
            self._prune_locked(send_ts)
            return True

    def sample(self, send_ts: float) -> TrajectorySample:
        """Propose the next command without changing the sent-command anchor.

        Every call uses the latest fused endpoint, including additions within
        the current base-action interval. Its starting point is the last confirmed
        command. No entire base-action segment is frozen. Only the next grid target
        may be used: a missing immediate target returns hold, even if a later
        grid target exists. There is no gap bridging or source extrapolation.
        The caller decides whether hold should stop the realworld executor.
        """
        send_ts = float(send_ts)
        if not math.isfinite(send_ts):
            raise ValueError("send_ts must be finite")
        with self._lock:
            self._prune_locked(send_ts)
            anchor_action = None if self._last_sent_action is None else self._last_sent_action.copy()
            common = dict(
                send_ts=send_ts,
                anchor_ts=self._last_sent_ts,
                anchor_action=anchor_action,
                generation=self._generation,
            )
            if self._stopped or anchor_action is None:
                return TrajectorySample(
                    action=None, status="stopped" if self._stopped else "uninitialized",
                    target_ts=None, interpolation_fraction=0.0, contributions=[], **common,
                )
            if send_ts < self._last_sent_ts:
                raise ValueError("sample timestamp precedes the last confirmed send")
            if self.grid_origin is None:
                target = None
            else:
                target_index = max(self._grid_at_or_after(send_ts), self._grid_after(self._last_sent_ts))
                target = self._targets.get(target_index)
            if target is None:
                return TrajectorySample(
                    action=anchor_action.copy(), status="hold", target_ts=None,
                    interpolation_fraction=0.0, contributions=[], **common,
                )
            duration = target.target_ts - self._last_sent_ts
            fraction = float(np.clip((send_ts - self._last_sent_ts) / duration, 0.0, 1.0))
            action = self._interpolate(anchor_action, target.action, fraction)
            return TrajectorySample(
                action=action, status="active", target_ts=target.target_ts,
                interpolation_fraction=fraction, contributions=[asdict(item) for item in target.contributions], **common,
            )

    def wait_list(self) -> tuple[FusedTarget, ...]:
        """Return a detached snapshot for logging outside the lock."""
        with self._lock:
            return tuple(
                FusedTarget(target.target_ts, target.action.copy(), target.contributions, target.generation)
                for target in sorted(self._targets.values(), key=lambda item: item.target_ts)
            )

    @property
    def action_dim(self) -> Optional[int]:
        with self._lock:
            return self._action_dim

    @property
    def candidate_count(self) -> int:
        with self._lock:
            return len(self._chunks)

    @property
    def last_rejection(self) -> Optional[str]:
        with self._lock:
            return self._last_rejection

    def stop(self) -> None:
        with self._lock:
            self._stopped = True
            self._chunks.clear()
            self._targets.clear()

    def clear_pending(self) -> None:
        """Discard predictions while keeping the confirmed-send continuity anchor."""
        with self._lock:
            self._chunks.clear()
            self._targets.clear()
            self._generation += 1
