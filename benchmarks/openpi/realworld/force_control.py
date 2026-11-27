# SPDX-License-Identifier: BSD-3-Clause

"""Applied and resultant force position feedback and gripper squeeze control."""

from __future__ import annotations

import math
import numpy as np
from dataclasses import dataclass
from scipy.spatial.transform import Rotation as R
from typing import Any

from .robot import map_motor_raw_to_tabero_unit, map_tabero_unit_to_motor_raw

DEFAULT_APPLIED_FORCE_POS_KP_M_PER_N = (-0.0001, -0.0001, -0.0001)
DEFAULT_APPLIED_FORCE_CONTACT_TO_EEF_ROTVEC_RAD = (
    1.2091995761561452,
    1.2091995761561452,
    -1.2091995761561452,
)
DEFAULT_APPLIED_FORCE_MAX_POSITION_CORRECTION_M = 0.002


def split_squeeze_and_applied_from_lr_local(force6_lr: np.ndarray) -> tuple[float, np.ndarray]:
    """Match ``ForcePositionAction._split_squeeze_and_applied_from_lr_local``.

    The input layout is ``[Lx, Ly, Lz, Rx, Ry, Rz]``. Both fingertip force
    vectors must already use the aligned Tabero contact-frame convention.
    """

    force = np.asarray(force6_lr, dtype=np.float64).reshape(-1)
    if force.size < 6:
        raise ValueError(f"expected at least 6 fingertip-force values, got shape={force.shape}")
    force = force[:6]
    if not np.all(np.isfinite(force)):
        raise ValueError(f"fingertip-force values must be finite, got {force.tolist()}")

    f_left = force[:3]
    f_right = force[3:6]
    common_z = min(abs(float(f_left[2])), abs(float(f_right[2])))
    squeeze = 2.0 * common_z
    applied_local = np.array(
        [
            float(f_left[0] + f_right[0]),
            float(f_left[1] + f_right[1]),
            float(f_left[2] + f_right[2] - common_z * (np.sign(f_left[2]) + np.sign(f_right[2]))),
        ],
        dtype=np.float64,
    )
    return squeeze, applied_local


@dataclass(frozen=True)
class AppliedForceAdmittanceResult:
    position_pred_base_m: np.ndarray
    position_cmd_base_m: np.ndarray
    position_delta_base_m: np.ndarray
    position_delta_unclipped_base_m: np.ndarray
    target_applied_contact_n: np.ndarray
    measured_applied_contact_n: np.ndarray
    target_applied_base_n: np.ndarray
    measured_applied_base_n: np.ndarray
    force_error_base_n: np.ndarray
    correction_clipped: bool

    def debug_dict(self) -> dict[str, object]:
        """Return JSON-friendly controller diagnostics."""

        def values(array: np.ndarray) -> list[float]:
            return np.asarray(array, dtype=np.float64).round(8).tolist()

        return {
            "enabled": True,
            "position_pred_base_m": values(self.position_pred_base_m),
            "position_cmd_base_m": values(self.position_cmd_base_m),
            "position_delta_base_m": values(self.position_delta_base_m),
            "position_delta_unclipped_base_m": values(self.position_delta_unclipped_base_m),
            "target_applied_contact_n": values(self.target_applied_contact_n),
            "measured_applied_contact_n": values(self.measured_applied_contact_n),
            "target_applied_base_n": values(self.target_applied_base_n),
            "measured_applied_base_n": values(self.measured_applied_base_n),
            "force_error_base_n": values(self.force_error_base_n),
            "correction_clipped": bool(self.correction_clipped),
        }


class AppliedForceAdmittanceController:
    r"""Apply the Tabero position outer loop to a real-world EEF target.

    The implemented law is

    ``p_cmd^B = p_pred^B + K_pos * (R_C^B F_target^C - R_C^B F_measured^C)``.

    ``R_C^B`` is built from the current EEF orientation and a fixed contact-to-
    EEF extrinsic rotation. The default is the project's fixed axis mapping
    ``(Fx, Fy, Fz)_EEF = (Fy, -Fz, -Fx)_contact``; the mounting rotation can be
    overridden with a calibrated value.
    """

    def __init__(
        self,
        *,
        pos_kp_m_per_n: tuple[float, float, float] = DEFAULT_APPLIED_FORCE_POS_KP_M_PER_N,
        contact_to_eef_rotvec_rad: tuple[float, float, float] = DEFAULT_APPLIED_FORCE_CONTACT_TO_EEF_ROTVEC_RAD,
        max_position_correction_m: float = DEFAULT_APPLIED_FORCE_MAX_POSITION_CORRECTION_M,
    ) -> None:
        self._pos_kp = self._finite_vector(pos_kp_m_per_n, "pos_kp_m_per_n")
        contact_rotvec = self._finite_vector(contact_to_eef_rotvec_rad, "contact_to_eef_rotvec_rad")
        self._rotation_eef_contact = R.from_rotvec(contact_rotvec).as_matrix()
        self._max_position_correction_m = float(max_position_correction_m)
        if not np.isfinite(self._max_position_correction_m) or self._max_position_correction_m < 0.0:
            raise ValueError("max_position_correction_m must be finite and >= 0")

    @staticmethod
    def _finite_vector(value: object, name: str) -> np.ndarray:
        vector = np.asarray(value, dtype=np.float64).reshape(-1)
        if vector.shape != (3,) or not np.all(np.isfinite(vector)):
            raise ValueError(f"{name} must contain exactly three finite values, got {vector.tolist()}")
        return vector

    @staticmethod
    def _rotation_matrix(value: object) -> np.ndarray:
        matrix = np.asarray(value, dtype=np.float64)
        if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
            raise ValueError(f"rotation_base_eef must be a finite 3x3 matrix, got shape={matrix.shape}")
        if not np.allclose(matrix.T @ matrix, np.eye(3), atol=1.0e-5) or not np.isclose(
            np.linalg.det(matrix), 1.0, atol=1.0e-5
        ):
            raise ValueError("rotation_base_eef must be a proper rotation matrix")
        return matrix

    def correct_position(
        self,
        *,
        position_pred_base_m: np.ndarray,
        rotation_base_eef: np.ndarray,
        target_force6_local_n: np.ndarray,
        measured_force6_local_n: np.ndarray,
    ) -> AppliedForceAdmittanceResult:
        position_pred = self._finite_vector(position_pred_base_m, "position_pred_base_m")
        rotation_base_eef_matrix = self._rotation_matrix(rotation_base_eef)
        _, target_applied_contact = split_squeeze_and_applied_from_lr_local(target_force6_local_n)
        _, measured_applied_contact = split_squeeze_and_applied_from_lr_local(measured_force6_local_n)

        rotation_base_contact = rotation_base_eef_matrix @ self._rotation_eef_contact
        target_applied_base = rotation_base_contact @ target_applied_contact
        measured_applied_base = rotation_base_contact @ measured_applied_contact
        force_error_base = target_applied_base - measured_applied_base
        position_delta, position_delta_unclipped, correction_clipped = self._position_correction(force_error_base)

        return AppliedForceAdmittanceResult(
            position_pred_base_m=position_pred.astype(np.float32),
            position_cmd_base_m=(position_pred + position_delta).astype(np.float32),
            position_delta_base_m=position_delta.astype(np.float32),
            position_delta_unclipped_base_m=position_delta_unclipped.astype(np.float32),
            target_applied_contact_n=target_applied_contact.astype(np.float32),
            measured_applied_contact_n=measured_applied_contact.astype(np.float32),
            target_applied_base_n=target_applied_base.astype(np.float32),
            measured_applied_base_n=measured_applied_base.astype(np.float32),
            force_error_base_n=force_error_base.astype(np.float32),
            correction_clipped=correction_clipped,
        )

    def _position_correction(self, force_error: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
        unclipped = self._pos_kp * force_error
        limit = self._max_position_correction_m
        magnitude = float(np.linalg.norm(unclipped))
        clipped = 0.0 < limit < magnitude
        delta = unclipped * (limit / magnitude) if clipped else unclipped
        return delta, unclipped, clipped


# Calibrated fingertip-to-TCP mounting rotations.
# Left: -x -> TCP +X, +y -> TCP +Z, +z -> TCP +Y.
# Right: +x -> TCP +X, -z -> TCP +Y, +y -> TCP +Z.
DEFAULT_LEFT_FORCE_TO_TCP_ROTVEC_RAD = tuple(
    R.from_matrix(np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])).as_rotvec()
)
DEFAULT_RIGHT_FORCE_TO_TCP_ROTVEC_RAD = tuple(
    R.from_matrix(np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])).as_rotvec()
)


@dataclass(frozen=True)
class _ResultantForceAdmittanceResult(AppliedForceAdmittanceResult):
    target_resultant_tcp_n: np.ndarray
    measured_resultant_tcp_n: np.ndarray
    rotation_base_tcp: np.ndarray

    def debug_dict(self) -> dict[str, object]:
        data = super().debug_dict()
        # Resultant mode reports the sum in TCP and base coordinates.
        del data["target_applied_contact_n"], data["measured_applied_contact_n"]
        data.update(
            force_definition=(
                "R_base_tcp @ (R_tcp_left @ F_left + R_tcp_right @ F_right); no squeeze subtraction; no overall sign"
                " reversal"
            ),
            target_resultant_tcp_n=self.target_resultant_tcp_n.astype(float).tolist(),
            measured_resultant_tcp_n=self.measured_resultant_tcp_n.astype(float).tolist(),
            target_resultant_base_n=data["target_applied_base_n"],
            measured_resultant_base_n=data["measured_applied_base_n"],
            rotation_base_tcp=self.rotation_base_tcp.astype(float).tolist(),
            position_frame="base",
        )
        return data


class ResultantForceAdmittanceController(AppliedForceAdmittanceController):
    """Sum the two fingertip forces in TCP coordinates and correct position in the base frame."""

    def __init__(
        self,
        *,
        pos_kp_m_per_n=DEFAULT_APPLIED_FORCE_POS_KP_M_PER_N,
        contact_to_eef_rotvec_rad=DEFAULT_APPLIED_FORCE_CONTACT_TO_EEF_ROTVEC_RAD,
        max_position_correction_m=DEFAULT_APPLIED_FORCE_MAX_POSITION_CORRECTION_M,
        left_rotvec=DEFAULT_LEFT_FORCE_TO_TCP_ROTVEC_RAD,
        right_rotvec=DEFAULT_RIGHT_FORCE_TO_TCP_ROTVEC_RAD,
    ):
        super().__init__(
            pos_kp_m_per_n=pos_kp_m_per_n,
            contact_to_eef_rotvec_rad=contact_to_eef_rotvec_rad,
            max_position_correction_m=max_position_correction_m,
        )
        self._finger_rotations = tuple(
            R.from_rotvec(
                self._finite_vector(contact_to_eef_rotvec_rad if value is None else value, "finger mounting rotation")
            ).as_matrix()
            for value in (left_rotvec, right_rotvec)
        )

    def correct_position(
        self, *, position_pred_base_m, rotation_base_eef, target_force6_local_n, measured_force6_local_n
    ):
        position = self._finite_vector(position_pred_base_m, "position_pred_base_m")
        rotation = self._rotation_matrix(rotation_base_eef)
        source_forces = []
        tcp_forces = []
        for name, value in (("target", target_force6_local_n), ("measured", measured_force6_local_n)):
            force = np.asarray(value, dtype=np.float64)
            if force.shape != (6,) or not np.all(np.isfinite(force)):
                raise ValueError(f"{name} fingertip forces must contain six finite Newton values")
            source_forces.append(force)
            tcp_forces.append(self._finger_rotations[0] @ force[:3] + self._finger_rotations[1] @ force[3:6])
        target_tcp, measured_tcp = tcp_forces
        target_base, measured_base = rotation @ target_tcp, rotation @ measured_tcp
        error = target_base - measured_base
        delta, unclipped, clipped = self._position_correction(error)
        return _ResultantForceAdmittanceResult(
            position_pred_base_m=position.astype(np.float32),
            position_cmd_base_m=(position + delta).astype(np.float32),
            position_delta_base_m=delta.astype(np.float32),
            position_delta_unclipped_base_m=unclipped.astype(np.float32),
            # Only inherited dataclass storage; these source sums are omitted
            # from debug output because independent mounting frames may differ.
            target_applied_contact_n=source_forces[0][:3] + source_forces[0][3:],
            measured_applied_contact_n=source_forces[1][:3] + source_forces[1][3:],
            target_applied_base_n=target_base.astype(np.float32),
            measured_applied_base_n=measured_base.astype(np.float32),
            force_error_base_n=error.astype(np.float32),
            correction_clipped=bool(clipped),
            target_resultant_tcp_n=target_tcp.astype(np.float32),
            measured_resultant_tcp_n=measured_tcp.astype(np.float32),
            rotation_base_tcp=rotation.copy(),
        )


# Gripper Kp and feedforward are calibrated per task.
FORCE_GRIPPER_OPEN_RANGE_M = 0.04
FORCE_GRIPPER_SQUEEZE_KP_UNIT = 0.00044 / FORCE_GRIPPER_OPEN_RANGE_M  # 0.011 unit/N
FORCE_GRIPPER_SQUEEZE_DEADZONE = 0.5
FORCE_GRIPPER_MEAS_FILTER_ALPHA = 1.0
FORCE_GRIPPER_FF_K_LOAD_Z = 1.1
FORCE_GRIPPER_FF_CONTACT_THRESHOLD_N = 1.0


def _squeeze_force_from_force6_lr(force6_lr: np.ndarray, method: str = "min") -> float:
    """Combine the magnitudes of the two fingertip normal forces."""
    f = np.asarray(force6_lr, dtype=np.float32).reshape(-1)
    if f.size < 6 or not np.all(np.isfinite(f[:6])):
        return float("nan")
    left, right = abs(float(f[2])), abs(float(f[5]))
    if method == "sum":
        return left + right
    if method == "min":
        return 2.0 * min(left, right)
    raise ValueError(f"Unknown squeeze method: {method!r}")


def _apply_force_kp_to_gripper_raw(
    *,
    gripper_raw_policy: float,
    pred_force6: np.ndarray,
    meas_force6: np.ndarray,
    open_value: float,
    close_value: float,
    meas_squeeze_ema: float | None,
    update_measurement: bool = True,
    squeeze_method: str = "min",
    squeeze_kp: float = FORCE_GRIPPER_SQUEEZE_KP_UNIT,
    squeeze_feedforward: float = FORCE_GRIPPER_FF_K_LOAD_Z,
) -> tuple[float, float | None, dict[str, Any]]:
    """Apply squeeze feedback in normalized gripper space. Positive force error closes the gripper."""
    debug: dict[str, Any] = {
        "enabled": True,
        "active": False,
        "reason": "",
    }
    f_sq_target = _squeeze_force_from_force6_lr(pred_force6, squeeze_method)
    f_sq_meas_raw = _squeeze_force_from_force6_lr(meas_force6, squeeze_method)
    debug["f_sq_target"] = _jsonable_float(f_sq_target, decimals=6)
    debug["f_sq_meas_raw"] = _jsonable_float(f_sq_meas_raw, decimals=6)

    if not (math.isfinite(f_sq_target) and math.isfinite(f_sq_meas_raw)):
        debug["reason"] = "missing_or_nonfinite_force"
        return float(gripper_raw_policy), meas_squeeze_ema, debug

    alpha = float(FORCE_GRIPPER_MEAS_FILTER_ALPHA)
    if 0.0 < alpha < 1.0:
        if meas_squeeze_ema is None or not math.isfinite(meas_squeeze_ema):
            meas_squeeze_ema = f_sq_meas_raw
        elif update_measurement:
            meas_squeeze_ema = (1.0 - alpha) * float(meas_squeeze_ema) + alpha * f_sq_meas_raw
        f_sq_meas = float(meas_squeeze_ema)
    else:
        f_sq_meas = f_sq_meas_raw
        meas_squeeze_ema = f_sq_meas_raw

    f_sq_target_eff = f_sq_target
    if squeeze_feedforward != 0.0:
        contact_ok = (
            f_sq_meas_raw >= float(FORCE_GRIPPER_FF_CONTACT_THRESHOLD_N)
            if FORCE_GRIPPER_FF_CONTACT_THRESHOLD_N > 0.0
            else True
        )
        if contact_ok:
            f_sq_target_eff = f_sq_target + squeeze_feedforward * abs(f_sq_target)

    d_pred_unit = map_motor_raw_to_tabero_unit(gripper_raw_policy, open_value, close_value)
    delta_f_sq = 0.5 * (f_sq_target_eff - f_sq_meas)
    delta_unit = squeeze_kp * delta_f_sq
    dz_unit = abs(squeeze_kp) * float(FORCE_GRIPPER_SQUEEZE_DEADZONE)
    use_correction = abs(delta_unit) >= dz_unit
    d_cmd_unit = float(np.clip(d_pred_unit - delta_unit, 0.0, 1.0)) if use_correction else d_pred_unit
    gripper_raw_cmd = map_tabero_unit_to_motor_raw(d_cmd_unit, open_value, close_value)

    debug.update(
        {
            "active": bool(use_correction),
            "reason": "applied" if use_correction else "deadzone",
            "f_sq_meas": _jsonable_float(f_sq_meas, decimals=6),
            "f_sq_target_eff": _jsonable_float(f_sq_target_eff, decimals=6),
            "measurement_filter_alpha": alpha,
            "target_boost_gain": squeeze_feedforward,
            "delta_f_sq": _jsonable_float(delta_f_sq, decimals=6),
            "delta_unit": _jsonable_float(delta_unit, decimals=6),
            "deadzone_unit": _jsonable_float(dz_unit, decimals=6),
            "d_pred_unit": _jsonable_float(d_pred_unit, decimals=6),
            "d_cmd_unit": _jsonable_float(d_cmd_unit, decimals=6),
            "gripper_raw_policy": _jsonable_float(gripper_raw_policy, decimals=6),
            "gripper_raw_cmd": _jsonable_float(gripper_raw_cmd, decimals=6),
        }
    )
    return float(gripper_raw_cmd), meas_squeeze_ema, debug


def _jsonable_float(value: Any, *, decimals: int = 6) -> float | None:
    try:
        v = float(value)
    except Exception:
        return None
    if not math.isfinite(v):
        return None
    return round(v, int(decimals))


def _jsonable_float_array(value: Any, *, decimals: int = 6) -> list[float | None]:
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    return [_jsonable_float(v, decimals=decimals) for v in arr]
