"""Action-coordinate mappings shared by OpenPI XArm UMI simulation entrypoints."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from benchmarks.common.pick_and_place_force_alignment import restore_pick_and_place_force_to_replay_sim


XARM_SIM_GRIPPER_TRAVEL_M = 0.045


def select_model_action_chunk(
    action_chunk: object,
    *,
    replan_steps: int,
    action_dim: int,
) -> np.ndarray:
    """Validate a server action chunk and copy the executable model-space prefix."""

    if replan_steps <= 0 or action_dim <= 0:
        raise ValueError(
            f"replan_steps and action_dim must be positive, got {replan_steps} and {action_dim}"
        )
    chunk = np.asarray(action_chunk, dtype=np.float32)
    if chunk.ndim != 2:
        raise ValueError(f"server actions must be a 2D array, got {chunk.shape}")
    if chunk.shape[0] < replan_steps or chunk.shape[1] < action_dim:
        raise ValueError(
            f"server actions must contain at least ({replan_steps}, {action_dim}), got {chunk.shape}"
        )
    selected = chunk[:replan_steps, :action_dim].copy()
    if not np.all(np.isfinite(selected)):
        raise ValueError("selected server actions must be finite")
    return selected


def map_xarm_sim_gripper_observation_to_model(gripper_position: object) -> np.ndarray:
    """Map signed replay joint feedback to model units ``0=closed, 1=open``."""

    position = np.asarray(gripper_position, dtype=np.float32)
    closing_fraction = np.clip(
        np.abs(position) / np.float32(XARM_SIM_GRIPPER_TRAVEL_M), 0.0, 1.0
    )
    return (1.0 - closing_fraction).astype(np.float32)


def map_gripper_observation_to_model(
    gripper_position: object,
    *,
    task_domain: str,
) -> np.ndarray:
    """Apply the XArm mapping only for realworld; preserve Libero coordinates."""

    domain = str(task_domain).lower().strip()
    if domain == "realworld":
        return map_xarm_sim_gripper_observation_to_model(gripper_position)
    if domain == "libero":
        return np.asarray(gripper_position, dtype=np.float32).copy()
    raise ValueError(f"Unsupported task_domain for gripper mapping: {task_domain!r}")


def map_model_gripper_unit_to_xarm_sim(gripper_unit: object) -> np.ndarray:
    """Map model units ``0=closed, 1=open`` to XArm target ``0=open, .045=close``."""

    unit = np.asarray(gripper_unit, dtype=np.float32)
    return (
        (1.0 - np.clip(unit, 0.0, 1.0)) * np.float32(XARM_SIM_GRIPPER_TRAVEL_M)
    ).astype(np.float32)


def map_model_actions_to_xarm_sim(actions: object, *, gripper_index: int = 6) -> np.ndarray:
    """Copy actions and restore model gripper units to XArm simulation coordinates."""

    mapped = np.asarray(actions, dtype=np.float32).copy()
    if mapped.ndim != 2 or not 0 <= gripper_index < mapped.shape[1]:
        raise ValueError(
            f"actions must be a 2D array containing gripper index {gripper_index}, got {mapped.shape}"
        )
    mapped[:, gripper_index] = map_model_gripper_unit_to_xarm_sim(mapped[:, gripper_index])
    return mapped


class PickAndPlaceForceAlignmentActionMapper:
    """Compose an action mapper with pick_and_place replay-force restoration."""

    def __init__(
        self,
        *,
        task_id: int,
        base_mapper: Callable[..., np.ndarray] = map_model_actions_to_xarm_sim,
    ) -> None:
        # Validate the semantic task at construction rather than during control.
        restore_pick_and_place_force_to_replay_sim(
            np.zeros((1, 13), dtype=np.float32), task_id=task_id
        )
        self._task_id = int(task_id)
        self._base_mapper = base_mapper

    def __call__(self, actions: object, *, gripper_index: int = 6) -> np.ndarray:
        mapped = self._base_mapper(actions, gripper_index=gripper_index)
        return restore_pick_and_place_force_to_replay_sim(mapped, task_id=self._task_id)

    def map_step(self, action: np.ndarray, *, new_trajectory: bool) -> tuple[np.ndarray, np.ndarray]:
        """Apply the existing force conversion after filtering one fused target."""
        if hasattr(self._base_mapper, "map_step"):
            model, mapped = self._base_mapper.map_step(action, new_trajectory=new_trajectory)
        else:
            model = np.asarray(action, dtype=np.float32).copy()
            mapped = self._base_mapper(model[None])[0]
        restored = restore_pick_and_place_force_to_replay_sim(mapped[None], task_id=self._task_id)
        return model, restored[0]

    def reset(self, anchor_action: object) -> None:
        """Forward an episode anchor to a stateful base mapper when supported."""
        reset_base_mapper = getattr(self._base_mapper, "reset", None)
        if callable(reset_base_mapper):
            reset_base_mapper(anchor_action)


class XarmSimActionChunkFilter:
    """Map gripper units and limit absolute-pose discontinuities across action chunks."""

    def __init__(
        self,
        *,
        episode_step_getter: Callable[[], int] | None = None,
        executed_steps: int | None = None,
        transition_steps: int = 3,
        max_position_step_m: float = 0.012,
        max_position_delta_change_m: float = 0.006,
        max_orientation_step_deg: float = 2.0,
        max_orientation_delta_change_deg: float = 1.5,
    ) -> None:
        if transition_steps < 0:
            raise ValueError(f"transition_steps must be non-negative, got {transition_steps}")
        if executed_steps is not None and executed_steps <= 0:
            raise ValueError(f"executed_steps must be positive when set, got {executed_steps}")
        if max_position_step_m <= 0.0:
            raise ValueError(f"max_position_step_m must be positive, got {max_position_step_m}")
        if max_position_delta_change_m <= 0.0:
            raise ValueError(
                "max_position_delta_change_m must be positive, "
                f"got {max_position_delta_change_m}"
            )
        if max_orientation_step_deg <= 0.0:
            raise ValueError(
                f"max_orientation_step_deg must be positive, got {max_orientation_step_deg}"
            )
        if max_orientation_delta_change_deg <= 0.0:
            raise ValueError(
                "max_orientation_delta_change_deg must be positive, "
                f"got {max_orientation_delta_change_deg}"
            )
        self._episode_step_getter = episode_step_getter
        self._executed_steps = None if executed_steps is None else int(executed_steps)
        self._transition_steps = int(transition_steps)
        self._max_position_step_m = float(max_position_step_m)
        self._max_position_delta_change_m = float(max_position_delta_change_m)
        self._max_orientation_step_rad = float(np.deg2rad(max_orientation_step_deg))
        self._max_orientation_delta_change_rad = float(
            np.deg2rad(max_orientation_delta_change_deg)
        )
        self._last_episode_step: int | None = None
        self._last_action: np.ndarray | None = None
        self._last_position_delta: np.ndarray | None = None
        self._last_orientation_delta: np.ndarray | None = None
        self._trajectory_step = 0
        self._trajectory_anchor: np.ndarray | None = None

    def reset(self, anchor_action: object) -> None:
        """Reset episode history and anchor the first filtered action to measured state."""
        anchor = np.asarray(anchor_action, dtype=np.float32).copy()
        if anchor.ndim != 1 or anchor.shape[0] < 6:
            raise ValueError(f"anchor_action must be a 1D array with at least 6 values, got {anchor.shape}")
        self._last_episode_step = None
        self._last_action = anchor
        self._last_position_delta = np.zeros(3, dtype=np.float32)
        self._last_orientation_delta = np.zeros(3, dtype=np.float64)
        self._trajectory_step = 0
        self._trajectory_anchor = None

    @staticmethod
    def _rotvec_to_quat(rotation_vector: np.ndarray) -> np.ndarray:
        angle = float(np.linalg.norm(rotation_vector))
        if angle < 1e-12:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        half_angle = 0.5 * angle
        return np.concatenate(
            ([np.cos(half_angle)], rotation_vector / angle * np.sin(half_angle))
        )

    @staticmethod
    def _quat_to_rotvec(quaternion: np.ndarray) -> np.ndarray:
        quaternion = np.asarray(quaternion, dtype=np.float64)
        quaternion = quaternion / np.linalg.norm(quaternion)
        if quaternion[0] < 0.0:
            quaternion = -quaternion
        sin_half_angle = float(np.linalg.norm(quaternion[1:]))
        if sin_half_angle < 1e-12:
            return np.zeros(3, dtype=np.float64)
        angle = 2.0 * np.arctan2(sin_half_angle, float(quaternion[0]))
        return quaternion[1:] / sin_half_angle * angle

    @staticmethod
    def _quat_multiply(first: np.ndarray, second: np.ndarray) -> np.ndarray:
        first = np.asarray(first, dtype=np.float64)
        second = np.asarray(second, dtype=np.float64)
        return np.concatenate(
            (
                [first[0] * second[0] - np.dot(first[1:], second[1:])],
                first[0] * second[1:]
                + second[0] * first[1:]
                + np.cross(first[1:], second[1:]),
            )
        )

    @staticmethod
    def _quat_inverse(quaternion: np.ndarray) -> np.ndarray:
        quaternion = np.asarray(quaternion, dtype=np.float64)
        return np.concatenate(([quaternion[0]], -quaternion[1:])) / np.dot(
            quaternion, quaternion
        )

    @classmethod
    def _quat_to_nearest_rotvec(
        cls,
        quaternion: np.ndarray,
        reference: np.ndarray,
    ) -> np.ndarray:
        canonical = cls._quat_to_rotvec(quaternion)
        angle = float(np.linalg.norm(canonical))
        if angle < 1e-12:
            return canonical
        axis = canonical / angle
        reference_turn = (float(np.dot(reference, axis)) - angle) / (2.0 * np.pi)
        center = int(np.rint(reference_turn))
        candidates = [canonical + (center + offset) * 2.0 * np.pi * axis for offset in (-1, 0, 1)]
        return min(candidates, key=lambda value: float(np.linalg.norm(value - reference)))

    @staticmethod
    def _shortest_slerp(first: np.ndarray, second: np.ndarray, fraction: float) -> np.ndarray:
        first = np.asarray(first, dtype=np.float64)
        second = np.asarray(second, dtype=np.float64)
        dot = float(np.dot(first, second))
        if dot < 0.0:
            second = -second
            dot = -dot
        dot = float(np.clip(dot, -1.0, 1.0))
        fraction = float(np.clip(fraction, 0.0, 1.0))
        if dot > 0.9995:
            result = first + fraction * (second - first)
            return result / np.linalg.norm(result)
        angle = float(np.arccos(dot))
        sin_angle = float(np.sin(angle))
        return (
            np.sin((1.0 - fraction) * angle) / sin_angle * first
            + np.sin(fraction * angle) / sin_angle * second
        )

    def filter_model_actions(
        self, actions: object, *, transition_offset: int = 0,
        transition_anchor: np.ndarray | None = None,
    ) -> np.ndarray:
        """Filter model-space poses without changing gripper or force coordinates."""

        filtered = np.asarray(actions, dtype=np.float32).copy()
        if filtered.ndim != 2 or filtered.shape[0] < 1 or filtered.shape[1] < 6:
            raise ValueError(
                f"pose filtering requires a non-empty 2D array with at least 6 columns, got {filtered.shape}"
            )

        if self._episode_step_getter is not None:
            episode_step = int(self._episode_step_getter())
            if self._last_episode_step is not None and episode_step <= self._last_episode_step:
                self._last_action = None
                self._last_position_delta = None
                self._last_orientation_delta = None
            self._last_episode_step = episode_step

        previous = None if self._last_action is None else self._last_action.copy()
        chunk_anchor = previous if transition_anchor is None else transition_anchor
        previous_position_delta = (
            None if self._last_position_delta is None else self._last_position_delta.copy()
        )
        previous_orientation_delta = (
            None if self._last_orientation_delta is None else self._last_orientation_delta.copy()
        )
        start_index = 0
        if previous is None:
            previous = filtered[0].copy()
            previous_position_delta = None
            previous_orientation_delta = None
            start_index = 1

        filtered_length = len(filtered)
        if self._executed_steps is not None:
            filtered_length = min(filtered_length, self._executed_steps)

        for action_index in range(start_index, filtered_length):
            candidate = filtered[action_index].copy()
            if chunk_anchor is not None and action_index + transition_offset < self._transition_steps:
                fraction = (action_index + transition_offset + 1) / self._transition_steps
                candidate[:3] = chunk_anchor[:3] + fraction * (
                    candidate[:3] - chunk_anchor[:3]
                )
                anchor_quat = self._rotvec_to_quat(chunk_anchor[3:6])
                candidate_quat = self._rotvec_to_quat(candidate[3:6])
                candidate[3:6] = self._quat_to_rotvec(
                    self._shortest_slerp(anchor_quat, candidate_quat, fraction)
                )

            position_delta = candidate[:3] - previous[:3]
            position_distance = float(np.linalg.norm(position_delta))
            if position_distance > self._max_position_step_m:
                position_delta *= self._max_position_step_m / position_distance
            if previous_position_delta is not None:
                position_delta_change = position_delta - previous_position_delta
                position_delta_change_norm = float(np.linalg.norm(position_delta_change))
                if position_delta_change_norm > self._max_position_delta_change_m:
                    position_delta = previous_position_delta + position_delta_change * (
                        self._max_position_delta_change_m / position_delta_change_norm
                    )
                position_distance = float(np.linalg.norm(position_delta))
                if position_distance > self._max_position_step_m:
                    position_delta *= self._max_position_step_m / position_distance
            candidate[:3] = previous[:3] + position_delta

            previous_quat = self._rotvec_to_quat(previous[3:6])
            candidate_quat = self._rotvec_to_quat(candidate[3:6])
            orientation_delta_quat = self._quat_multiply(
                candidate_quat,
                self._quat_inverse(previous_quat),
            )
            orientation_delta = self._quat_to_rotvec(orientation_delta_quat)
            orientation_distance = float(np.linalg.norm(orientation_delta))
            if orientation_distance > self._max_orientation_step_rad:
                orientation_delta *= self._max_orientation_step_rad / orientation_distance
            if previous_orientation_delta is not None:
                orientation_delta_change = orientation_delta - previous_orientation_delta
                orientation_delta_change_norm = float(np.linalg.norm(orientation_delta_change))
                if orientation_delta_change_norm > self._max_orientation_delta_change_rad:
                    orientation_delta = previous_orientation_delta + orientation_delta_change * (
                        self._max_orientation_delta_change_rad / orientation_delta_change_norm
                    )
                orientation_distance = float(np.linalg.norm(orientation_delta))
                if orientation_distance > self._max_orientation_step_rad:
                    orientation_delta *= self._max_orientation_step_rad / orientation_distance
            candidate_quat = self._quat_multiply(
                self._rotvec_to_quat(orientation_delta),
                previous_quat,
            )
            candidate[3:6] = self._quat_to_nearest_rotvec(
                candidate_quat,
                previous[3:6],
            )
            filtered[action_index, :6] = candidate[:6]
            previous_position_delta = filtered[action_index, :3] - previous[:3]
            previous_orientation_delta = orientation_delta
            previous = filtered[action_index].copy()

        self._last_action = filtered[filtered_length - 1].copy()
        self._last_position_delta = previous_position_delta
        self._last_orientation_delta = previous_orientation_delta
        return filtered

    def __call__(self, actions: object, *, gripper_index: int = 6) -> np.ndarray:
        filtered = self.filter_model_actions(actions)
        return map_model_actions_to_xarm_sim(filtered, gripper_index=gripper_index)

    def map_step(self, action: np.ndarray, *, new_trajectory: bool) -> tuple[np.ndarray, np.ndarray]:
        """Filter only the target about to execute; advance by actual control steps."""
        if new_trajectory:
            self._trajectory_step = 0
            self._trajectory_anchor = None if self._last_action is None else self._last_action.copy()
        filtered = self.filter_model_actions(
            np.asarray(action)[None], transition_offset=self._trajectory_step,
            transition_anchor=self._trajectory_anchor,
        )
        self._trajectory_step += 1
        return filtered[0].copy(), map_model_actions_to_xarm_sim(filtered)[0]
