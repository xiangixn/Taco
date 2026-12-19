"""Xense estimation of SDK-equivalent force from 20 Hz commands and physical pad forces."""
from pathlib import Path

import numpy as np

MODEL_BY_LABEL = {"coca_cola": "cola", "milk": "milk", "cookie": "cookie", "tube": "tube"}


def model_path(calibration: str) -> Path:
    """Resolve the same coefficients for inference and recorded model metadata."""
    if calibration not in MODEL_BY_LABEL.values():
        raise ValueError(f"Unsupported Xense force calibration: {calibration!r}")
    return Path(__file__).resolve().parent / "models" / "xense_force" / f"{calibration}.npz"


def _features(a, f, tube, grip, age):
    """Features for one 20 Hz command and its two pad reactions."""
    closed = a[:, 7] < -0.5
    w, x, y, z = grip[:, 3:7].T
    # Y axis of tool and pitch of its optical axis. Quaternion sign invariant.
    pose = np.column_stack(
        (grip[:, :3], 2 * (x * y - w * z), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y))
    )
    normal = np.maximum(f[:, :, 2] * np.array([1.0, -1.0]), 0.0)
    ref = 4.55 if tube else 25.5
    ratio = normal / ref
    # Soft saturation. The output filter permits up to two frames of decay.
    activation = np.minimum(ratio / 0.35, 1.0) ** 0.8 * np.clip(ratio, 0.35, 1.3) ** 0.26
    activation *= closed[:, None]
    travel = a[:, :3] - grip[:, :3]
    lift = np.clip(travel[:, 2] / 0.022, 0.0, 1.0)
    spread = np.linalg.norm(travel[:, :2], axis=1)
    prelift = (1.0 - lift) * np.clip(1 - spread / 0.04, 0.0, 1.0)
    shear = np.clip(f[:, :, :2].reshape(len(f), 4) / ref, -1, 1)
    dyn = np.column_stack(
        (prelift, prelift * np.exp(-age / 7.0), np.clip((ratio - 1.0), -0.6, 0.5), shear)
    )
    if tube:
        # Downward stroke after lateral transport to the rack. This is only a
        # feature for a loaded pad, never a source of contact.
        rack = np.clip((spread - 0.07) / 0.05, 0.0, 1.0)
        insert = rack * np.clip((0.118 - a[:, 2]) / 0.042, 0.0, 1.0)
        # Direction relative to the closing pose, expressed as lateral sweep
        # in metres and change of tool inclination across insertion.
        qw, qx, qy, qz = a[:, 3:7].T
        bend = np.column_stack(
            [
                2 * (qx * qy - qw * qz) - pose[:, 3],
                2 * (qy * qz + qw * qx) - pose[:, 4],
                1 - 2 * (qx * qx + qy * qy) - pose[:, 5],
            ]
        )
        sweep = np.column_stack([travel[:, 0] - 0.02, travel[:, 1] - 0.16]) / 0.015
        press = np.clip(np.column_stack([sweep, bend / 0.10]), -2, 2)
        dyn = np.column_stack(
            (dyn, press * insert[:, None], insert, rack * np.clip((0.093 - a[:, 2]) / 0.025, 0.0, 1.0))
        )
    return pose, dyn, activation, closed


PROJECTION = np.random.default_rng(37).standard_normal((6, 192)) / 1.3


def _basis(x):
    # Random Fourier features of a smooth Gaussian kernel over closing pose.
    z = x @ PROJECTION
    return np.column_stack([x, 2 * np.sin(z) / np.sqrt(192), 2 * np.cos(z) / np.sqrt(192)])


def _estimate(pose, dyn, activation, params):
    p = np.clip((pose - params["center"]) / params["scale"], -2.8, 2.8)
    features = _basis(p)
    y = params["intercept"] + features @ params["slopes"] + dyn @ params["dynamic"]
    if params["tube"]:
        y += dyn[:, [-2]] * (features @ params["extra"])
    y = np.clip(y, params["low"], params["high"]).reshape(-1, 2, 3)
    y[:, :, 2] = np.minimum(y[:, :, 2], 0)
    y *= activation[..., None]
    return y


def _filter_step(state, idle, y, activation, closed):
    touch = activation > 0.01
    idle = np.where(touch, 0, idle + 1)
    alpha = np.where(touch, 0.52, 0.28 if closed else 0.85)
    state += alpha[:, None] * (y - state)
    state[idle >= 3] = 0
    return state, idle


class XenseForceEstimator:
    """One gripper's filter state. Fork before sharing coefficients across environments."""

    def __init__(self, scene: str):
        with np.load(model_path(scene), allow_pickle=False) as model:
            self.params = dict(model)
        self.reset()

    def fork(self):
        """Additional environment with shared read-only calibration and clean state."""
        sibling = object.__new__(type(self))
        sibling.params = self.params
        sibling.reset()
        return sibling

    def reset(self):
        self.grip = None
        self.age = 0
        self.state = np.zeros((2, 3))
        self.idle = np.zeros(2, dtype=int)

    def step(self, command, pad_force):
        """One 8D EEF command [xyz,wxyz,close] and two local reactions in N at the same instant."""
        a = np.asarray(command, dtype=float)
        f = np.asarray(pad_force, dtype=float)
        if a.shape != (8,) or f.shape != (2, 3) or not (np.isfinite(a).all() and np.isfinite(f).all()):
            raise ValueError("invalid step inputs")
        if a[7] < -0.5:
            if self.grip is None:
                self.grip = a[:7].copy()
                self.age = 0
            else:
                self.age += 1
        else:
            self.grip = None
            self.age = 0
        pose, dyn, gates, closed = _features(
            a[None],
            f[None],
            self.params["tube"],
            a[None, :7] if self.grip is None else self.grip[None],
            np.array([self.age]),
        )
        y = _estimate(pose, dyn, gates, self.params)
        self.state, self.idle = _filter_step(self.state, self.idle, y[0], gates[0], closed[0])
        return self.state.astype("f4")
