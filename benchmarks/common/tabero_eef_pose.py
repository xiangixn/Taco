from __future__ import annotations

import warnings

import numpy as np
from scipy.spatial.transform import Rotation as R


TABERO_EEF_OFFSET_BODY_M = np.array([0.0, 0.0, 0.232], dtype=np.float64)
TABERO_EEF_ROTVEC_REFERENCE = np.array(
    [np.pi / np.sqrt(2.0), 0.0, np.pi / np.sqrt(2.0)],
    dtype=np.float64,
)
TABERO_EEF_REFERENCE_WARNING_RAD = float(np.deg2rad(30.0))


class OnlineWxyzRotvecTracker:
    """Track the Pick and Place rotation-vector convention for online WXYZ quaternions."""

    def __init__(
        self,
        initial_reference: np.ndarray = TABERO_EEF_ROTVEC_REFERENCE,
    ) -> None:
        self._initial_reference = np.asarray(initial_reference, dtype=np.float64).reshape(3).copy()
        if not np.all(np.isfinite(self._initial_reference)):
            raise ValueError("initial_reference must be finite")
        self.reset()

    def reset(self) -> None:
        self._reference = self._initial_reference.copy()
        self._current: np.ndarray | None = None

    def update(self, quaternion_wxyz: np.ndarray) -> np.ndarray:
        quaternion = np.asarray(quaternion_wxyz, dtype=np.float64).reshape(4)
        if not np.all(np.isfinite(quaternion)):
            raise ValueError("quaternion_wxyz must be finite")
        self._current = nearest_equivalent_rotvec(
            R.from_quat(quaternion[[1, 2, 3, 0]]),
            self._reference,
        )
        self._reference = self._current.copy()
        return self._current.copy()

    @property
    def current(self) -> np.ndarray:
        if self._current is None:
            raise RuntimeError("rotvec tracker has not been seeded")
        return self._current.copy()


def nearest_equivalent_rotvec(rotation: R, reference_rotvec: np.ndarray) -> np.ndarray:
    """Return the rotation-vector branch nearest to ``reference_rotvec``."""

    canonical = np.asarray(rotation.as_rotvec(), dtype=np.float64)
    if canonical.shape != (3,):
        raise ValueError(f"rotation must contain exactly one orientation, got rotvec shape {canonical.shape}")
    reference = np.asarray(reference_rotvec, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(reference)):
        raise ValueError("reference_rotvec must be finite")

    angle = float(np.linalg.norm(canonical))
    two_pi = 2.0 * np.pi
    if angle < 1e-12:
        reference_norm = float(np.linalg.norm(reference))
        if reference_norm < 1e-12:
            return np.zeros(3, dtype=np.float64)
        turns = int(np.rint(reference_norm / two_pi))
        return reference / reference_norm * (turns * two_pi)

    axis = canonical / angle
    nearest_turn = int(np.rint((float(np.dot(reference, axis)) - angle) / two_pi))
    candidates = [canonical + (nearest_turn + delta) * two_pi * axis for delta in (-1, 0, 1)]
    return min(candidates, key=lambda candidate: float(np.linalg.norm(candidate - reference))).copy()


def continuous_rotvec_sequence(
    rotations: R,
    *,
    initial_reference: np.ndarray = TABERO_EEF_ROTVEC_REFERENCE,
    warning_context: str = "rotation sequence",
) -> np.ndarray:
    """Use the fixed Tabero branch for frame zero and unwrap later frames continuously."""

    quaternions = np.asarray(rotations.as_quat(), dtype=np.float64)
    if quaternions.ndim == 1:
        quaternions = quaternions[None, :]
    if quaternions.ndim != 2 or quaternions.shape[1] != 4:
        raise ValueError(f"rotations must produce quaternion shape (T,4), got {quaternions.shape}")
    if quaternions.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)

    reference = np.asarray(initial_reference, dtype=np.float64).reshape(3)
    reference_rotation = R.from_rotvec(reference)
    first_rotation = R.from_quat(quaternions[0])
    first_distance = float((reference_rotation.inv() * first_rotation).magnitude())
    if first_distance > TABERO_EEF_REFERENCE_WARNING_RAD:
        warnings.warn(
            f"{warning_context} starts {np.rad2deg(first_distance):.3f} deg from the fixed Tabero EEF reference",
            RuntimeWarning,
            stacklevel=2,
        )

    continuous = np.empty((quaternions.shape[0], 3), dtype=np.float64)
    continuous[0] = nearest_equivalent_rotvec(first_rotation, reference)
    for index in range(1, quaternions.shape[0]):
        continuous[index] = nearest_equivalent_rotvec(
            R.from_quat(quaternions[index]),
            continuous[index - 1],
        )
    return continuous


def rotvec_to_euler_xyz_degrees(rotvec: np.ndarray) -> np.ndarray:
    """Convert a model-facing rotvec to the XYZ Euler degrees required by xArm SDK."""

    value = np.asarray(rotvec, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(value)):
        raise ValueError("rotvec must be finite")
    return R.from_rotvec(value).as_euler("xyz", degrees=True).astype(np.float64)
