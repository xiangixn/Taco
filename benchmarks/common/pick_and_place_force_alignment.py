"""Align Pick and Place replay forces to real-world training coordinates."""

from __future__ import annotations

import numpy as np


FORCE_ALIGNMENT_PICK_AND_PLACE = "pick_and_place"

# Empirical replay-to-real projection derived from Pick and Place stable-contact
# distributions. Each coefficient is the median real force direction times
# (real force-norm P95 / replay abs(Fz) P95). Replay compression is +Fz on the
# left and -Fz on the right.
PICK_AND_PLACE_FORCE_PROJECTION_BY_TASK_ID: dict[
    int,
    tuple[tuple[float, float, float], tuple[float, float, float]],
] = {
    0: ((-0.6056, 1.2779, -0.8104), (0.0621, 1.0267, -0.8270)),
    1: ((-0.7145, 0.1936, -0.8840), (-0.4359, 0.7533, -0.3734)),
    2: ((-0.4555, 1.3799, -0.2969), (-0.3517, 1.4983, -0.2230)),
    3: ((-0.2886, 0.3964, -0.4634), (-0.9021, 0.9626, -0.1690)),
    4: ((-0.9168, 0.8764, -0.8792), (-0.5077, 1.3791, -0.7285)),
    5: ((-0.7757, 0.2154, -0.6345), (-0.6008, 0.8107, -0.3991)),
}


PICK_AND_PLACE_TANH_WIDTH = 0.45
PICK_AND_PLACE_DIRECTION_CAP = 0.15

# Offline-derived fixed constants for the approved norm-preserving directional
# residual. Runtime conversion reads only these constants and the current episode.
PICK_AND_PLACE_SCALE_BY_TASK_ID: dict[
    int,
    tuple[tuple[float, float], tuple[float, float]],
] = {
    0: ((0.8582402229309082, 0.29421615600585926), (0.7736180305480957, 1.2769958496093747)),
    1: ((0.36935158967971776, 0.1409629344940185), (0.3504491090774536, 0.5854541301727295)),
    2: ((0.6112120628356934, 0.2607372283935548), (0.595185661315918, 0.4779537200927738)),
    3: ((0.33683860301971436, 0.08270645141601562), (0.31227409839630127, 0.4616539478302002)),
    4: ((0.4069603443145752, 0.22209148406982418), (0.5461091518402099, 0.18661670684814452)),
    5: ((0.2978561520576477, 0.06052827835083008), (0.2995297312736511, 0.07080411911010742)),
}

PICK_AND_PLACE_MAPPING_BY_TASK_ID: dict[
    int,
    tuple[
        tuple[tuple[float, float, float], tuple[float, float, float]],
        tuple[tuple[float, float, float], tuple[float, float, float]],
    ],
] = {
    0: (
        ((15.000190558722043, -2.6788489018901647, -15.433633284905616), (-40.4066911518856, -46.738646627268224, -43.50570627270995)),
        ((14.698396379203047, 12.438439762172203, 16.545727350629637), (-11.65122791471092, 11.704904538037425, 13.656450103626938)),
    ),
    1: (
        ((14.25707641120776, 13.296109368630937, -8.611486789639136), (22.16943511548169, -44.423875380103816, -27.647651203167158)),
        ((-20.733530656671658, -10.264501877130943, 3.496241963579101), (-8.943241324751805, -11.314062238812085, -12.384906778355194)),
    ),
    2: (
        ((26.720435524652746, 9.741609782367684, 4.281875908419808), (5.19173823693463, -3.2546166399481926, -23.09155361531908)),
        ((21.43102623515021, 6.246609418331361, 8.170416881540579), (-9.760274195289403, 2.7956415708127005, 34.17667354274418)),
    ),
    3: (
        ((18.640138918656483, 5.4529307291936435, -6.944329630711914), (27.899627998381145, -56.85020529037734, -66.00615886369955)),
        ((-6.644399935570189, -4.828761537240241, 7.9630019297657535), (5.022612188866807, 6.551210548123366, 10.504714899685233)),
    ),
    4: (
        ((30.06089858599972, -7.100518259412668, -38.4243926594561), (-16.40239166483609, -82.29171729726657, -64.92578294017596)),
        ((-28.793735662379554, 0.6683998247021439, 21.3320106987465), (10.919279157111884, 37.54413404761031, 63.463825994500574)),
    ),
    5: (
        ((18.10155834408384, -6.6198277284628135, -24.377131127213126), (63.530745707780824, 119.38175482749772, -37.14100781037443)),
        ((16.864822545241086, 18.320316335083117, 11.826346949814681), (138.32950558291176, 92.88320655494293, -19.56389726915851)),
    ),
}


def _force_projection_coefficients(task_id: int) -> np.ndarray:
    task = int(task_id)
    try:
        coefficients = PICK_AND_PLACE_FORCE_PROJECTION_BY_TASK_ID[task]
    except KeyError as exc:
        known = ", ".join(
            str(value) for value in sorted(PICK_AND_PLACE_FORCE_PROJECTION_BY_TASK_ID)
        )
        raise ValueError(
            f"No Pick and Place force coefficients for task_id={task}; expected one of: {known}"
        ) from exc
    return np.asarray(coefficients, dtype=np.float64)


def restore_pick_and_place_force_to_replay_sim(actions: object, *, task_id: int) -> np.ndarray:
    """Restore aligned Pick and Place XYZ force to replay ``left +Fz/right -Fz``.

    ``pick_and_place`` preserves each finger's norm after its directional
    residual, so the original replay compression magnitude is the aligned
    XYZ norm divided by the corresponding base-projection coefficient norm.
    """

    restored = np.asarray(actions, dtype=np.float32).copy()
    if restored.ndim != 2 or restored.shape[1] < 13:
        raise ValueError(
            "Pick and Place force restoration requires actions with shape "
            f"(N, >=13), got {restored.shape}"
        )

    coefficient_norms = np.linalg.norm(_force_projection_coefficients(task_id), axis=1)
    aligned = restored[:, 7:13].astype(np.float64).reshape(-1, 2, 3)
    replay_magnitudes = np.linalg.norm(aligned, axis=2) / coefficient_norms[None, :]

    restored[:, 7:13] = 0.0
    restored[:, 9] = replay_magnitudes[:, 0].astype(np.float32)
    restored[:, 12] = -replay_magnitudes[:, 1].astype(np.float32)
    return restored


def align_pick_and_place_force_to_model(
    force6: object,
    *,
    task_id: int,
    open_force_baseline: object | None = None,
) -> np.ndarray:
    """Map replay force (N,6) into the training pick_and_place XYZ coordinates.

    The offline converter supplies its stable open-phase median. Online callers
    supply a causal pre-contact baseline; the physical controller keeps raw force.
    """
    force = np.asarray(force6, dtype=np.float64)
    if force.ndim != 2 or force.shape[1] != 6:
        raise ValueError(f"force6 expected (N,6), got {force.shape}")
    if not np.isfinite(force).all():
        raise ValueError("force6 must contain finite values")
    coefficients = _force_projection_coefficients(task_id).astype(np.float32)
    baseline = (
        np.zeros(6) if open_force_baseline is None
        else np.asarray(open_force_baseline, dtype=np.float64)
    )
    if baseline.shape != (6,) or not np.isfinite(baseline).all():
        raise ValueError("open_force_baseline must contain six finite values")
    task = int(task_id)
    raw32 = force.astype(np.float32).reshape(-1, 2, 3)
    base32 = np.zeros_like(raw32)
    base32[:, 0, :] = np.maximum(raw32[:, 0, 2], 0.0)[:, None] * coefficients[None, 0, :]
    base32[:, 1, :] = np.maximum(-raw32[:, 1, 2], 0.0)[:, None] * coefficients[None, 1, :]
    base = base32.astype(np.float64)
    delta = force - baseline[None, :]
    result = np.zeros_like(base)
    width = float(PICK_AND_PLACE_TANH_WIDTH)
    cap = float(PICK_AND_PLACE_DIRECTION_CAP)
    for side in range(2):
        scale = np.asarray(PICK_AND_PLACE_SCALE_BY_TASK_ID[task][side], dtype=np.float64)
        mapping = np.asarray(PICK_AND_PLACE_MAPPING_BY_TASK_ID[task][side], dtype=np.float64)
        raw_xy = delta[:, 3 * side : 3 * side + 2]
        feature = scale[None, :] * width * np.tanh(raw_xy / scale[None, :] / width)
        residual = feature @ mapping
        base_side = base[:, side, :]
        base_norm = np.linalg.norm(base_side, axis=1)
        base_unit = np.divide(
            base_side, base_norm[:, None], out=np.zeros_like(base_side),
            where=base_norm[:, None] > 1e-12,
        )
        orthogonal = residual - np.sum(residual * base_unit, axis=1)[:, None] * base_unit
        residual_norm = np.linalg.norm(orthogonal, axis=1)
        limit = cap * base_norm
        multiplier = np.minimum(
            1.0, np.divide(limit, residual_norm, out=np.zeros_like(limit), where=residual_norm > 1e-12)
        )
        rotated = base_side + orthogonal * multiplier[:, None]
        rotated_norm = np.linalg.norm(rotated, axis=1)
        result[:, side, :] = np.divide(
            rotated * base_norm[:, None], rotated_norm[:, None], out=np.zeros_like(rotated),
            where=rotated_norm[:, None] > 1e-12,
        )
    return result.reshape(-1, 6).astype(np.float32)
