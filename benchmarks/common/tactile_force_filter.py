"""Shared causal tactile-force spike filtering for conversion and live inference."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ForceFilterConfig:
    """Parameters for three independent XYZ force-channel filters."""

    window_size: int = 5
    mad_multiplier: float = 6.0
    min_delta_xyz: tuple[float, float, float] = (4.0, 10.0, 4.0)
    confirm_samples: int = 4
    max_abs_xyz: tuple[float, float, float] = (60.0, 60.0, 60.0)

    def __post_init__(self) -> None:
        if self.window_size < 3:
            raise ValueError("window_size must be at least 3")
        if self.mad_multiplier <= 0:
            raise ValueError("mad_multiplier must be positive")
        if self.confirm_samples < 2:
            raise ValueError("confirm_samples must be at least 2")
        if len(self.min_delta_xyz) != 3 or any(x <= 0 for x in self.min_delta_xyz):
            raise ValueError("min_delta_xyz must contain three positive values")
        if len(self.max_abs_xyz) != 3 or any(x <= 0 for x in self.max_abs_xyz):
            raise ValueError("max_abs_xyz must contain three positive values")


PICK_AND_PLACE_FORCE_FILTER_CONFIG = ForceFilterConfig()


class CausalForceFilter:
    """Filter force XYZ sequentially while leaving torque XYZ untouched."""

    _MIN_BASELINE_SAMPLES = 3

    def __init__(self, config: ForceFilterConfig = PICK_AND_PLACE_FORCE_FILTER_CONFIG):
        self.config = config
        self.reset()

    def reset(self) -> None:
        self._accepted = [deque(maxlen=self.config.window_size) for _ in range(3)]
        self._pending: list[list[float]] = [[] for _ in range(3)]
        self._stats = {
            "held_samples": np.zeros(3, dtype=np.int64),
            "transient_spikes": np.zeros(3, dtype=np.int64),
            "invalid_samples": np.zeros(3, dtype=np.int64),
            "confirmed_plateaus": np.zeros(3, dtype=np.int64),
        }

    @property
    def stats(self) -> dict[str, np.ndarray]:
        return {key: value.copy() for key, value in self._stats.items()}

    def _clear_pending_as_transient(self, axis: int) -> None:
        pending = self._pending[axis]
        if pending:
            self._stats["transient_spikes"][axis] += len(pending)
            pending.clear()

    def update(self, force6: np.ndarray) -> np.ndarray:
        value = np.asarray(force6, dtype=np.float32)
        if value.shape != (6,):
            raise ValueError(f"force sample must have shape (6,), got {value.shape}")

        out = value.copy()
        for axis in range(3):
            sample = float(value[axis])
            accepted = self._accepted[axis]

            if not np.isfinite(sample) or abs(sample) > float(self.config.max_abs_xyz[axis]):
                self._clear_pending_as_transient(axis)
                self._stats["invalid_samples"][axis] += 1
                out[axis] = np.float32(accepted[-1] if accepted else 0.0)
                continue

            if len(accepted) < self._MIN_BASELINE_SAMPLES:
                self._clear_pending_as_transient(axis)
                accepted.append(sample)
                out[axis] = np.float32(sample)
                continue

            accepted_values = np.asarray(accepted, dtype=np.float64)
            baseline = float(np.median(accepted_values))
            mad = float(np.median(np.abs(accepted_values - baseline)))
            noise = 1.4826 * mad
            threshold = max(
                float(self.config.min_delta_xyz[axis]),
                float(self.config.mad_multiplier) * noise,
            )

            if abs(sample - baseline) <= threshold:
                self._clear_pending_as_transient(axis)
                accepted.append(sample)
                out[axis] = np.float32(sample)
                continue

            pending = self._pending[axis]
            if pending and abs(sample - float(np.median(pending))) > threshold:
                self._clear_pending_as_transient(axis)
                pending = self._pending[axis]
            pending.append(sample)

            if len(pending) >= self.config.confirm_samples:
                accepted.extend(pending)
                pending.clear()
                self._stats["confirmed_plateaus"][axis] += 1
                out[axis] = np.float32(sample)
            else:
                self._stats["held_samples"][axis] += 1
                out[axis] = np.float32(accepted[-1])

        return out


def filter_force_sequence(
    force6: np.ndarray,
    config: ForceFilterConfig = PICK_AND_PLACE_FORCE_FILTER_CONFIG,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Run the streaming filter over an ordered ``(T, 6)`` force sequence."""

    values = np.asarray(force6, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != 6:
        raise ValueError(f"force sequence must have shape (T, 6), got {values.shape}")
    force_filter = CausalForceFilter(config)
    filtered = np.empty_like(values)
    for index, sample in enumerate(values):
        filtered[index] = force_filter.update(sample)
    return filtered, force_filter.stats
