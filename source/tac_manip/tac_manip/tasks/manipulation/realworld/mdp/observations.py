from __future__ import annotations

from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
import numpy as np
import torch
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.sensors import FrameTransformer

from tac_manip.core.sensors.tacex.xense_force import XenseForceEstimator as _XenseForceEstimator

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def contact_force_in_gripper_frame(
    env: ManagerBasedRLEnv,
    contact_sensor_name: str = "contact_gripper",
    history_length: int = 1,
    left_gripper_frame_cfg: SceneEntityCfg = SceneEntityCfg("left_gripper_frame"),
    right_gripper_frame_cfg: SceneEntityCfg = SceneEntityCfg("right_gripper_frame"),
) -> torch.Tensor:
    """Convert finger contact force from world frame to gripper-local frames."""
    left_gripper_frame: FrameTransformer = env.scene[left_gripper_frame_cfg.name]
    right_gripper_frame: FrameTransformer = env.scene[right_gripper_frame_cfg.name]

    if contact_sensor_name in env.scene.keys() and env.scene[contact_sensor_name] is not None:
        contact_force_history = env.scene[contact_sensor_name].data.net_forces_w_history
        contact_force_history = contact_force_history[:, :history_length, :, :]
        hist = contact_force_history.shape[1]
        left_contact_w = contact_force_history[:, :, 0, :]
        right_contact_w = contact_force_history[:, :, 1, :]

        left_gripper_quat_w = left_gripper_frame.data.target_quat_w[:, 0, :]
        right_gripper_quat_w = right_gripper_frame.data.target_quat_w[:, 0, :]
        left_gripper_quat_inv = math_utils.quat_inv(left_gripper_quat_w)
        right_gripper_quat_inv = math_utils.quat_inv(right_gripper_quat_w)

        left_quat_expanded = left_gripper_quat_inv[:, None, :].expand(-1, hist, -1)
        right_quat_expanded = right_gripper_quat_inv[:, None, :].expand(-1, hist, -1)

        left_contact_local = math_utils.quat_apply(
            left_quat_expanded.reshape(-1, 4),
            left_contact_w.reshape(-1, 3),
        ).reshape(-1, hist, 3)

        right_contact_local = math_utils.quat_apply(
            right_quat_expanded.reshape(-1, 4),
            right_contact_w.reshape(-1, 3),
        ).reshape(-1, hist, 3)

        return torch.stack([left_contact_local, right_contact_local], dim=2)

    return torch.zeros((env.num_envs, history_length, 2, 3), device=env.device)


def _sum_pad_friction(buffer, counts, offsets, capacity):
    """Sum PhysX's variable number of friction anchors per (pad, target) pair."""
    count = counts.reshape(-1, 1).long()
    start = offsets.reshape(-1, 1).long()
    valid = (count >= 0) & (count <= capacity) & (
        (count == 0) | ((start >= 0) & (start + count <= buffer.shape[0]))
    )
    torch._assert_async(valid.all(), "Invalid PhysX friction contact ranges")
    j = torch.arange(capacity, device=buffer.device)[None, :]
    active = j < count
    row = torch.where(active, start + j, 0)
    return buffer[row].masked_fill(~active[..., None], 0).sum(dim=1)


def target_force_in_pad_frame(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Instantaneous contact plus static/sliding friction at the camera sample.

    Shape (env,1,left/right,XYZ). The local +Z axes point the same way on
    both pads. Compression is +Fz on the left and -Fz on the right.
    """
    total = []
    for side in ("left", "right"):
        sensor = env.scene["target_contact_" + side]
        view = sensor.contact_physx_view
        if sensor.body_names != [side + "_tactile_pad"] or view.filter_count != 1:
            raise RuntimeError(f"Expected one {side} pad and one contact target, got {sensor.body_names}, {view.filter_count}")
        normal = view.get_contact_force_matrix(dt=env.physics_dt).reshape(env.num_envs, 3)
        friction, _, count, start = view.get_friction_data(dt=env.physics_dt)
        shear = _sum_pad_friction(friction, count, start, sensor.cfg.max_contact_data_count_per_prim)
        # FrameTransformer target is the pad origin, with identity rotation offset.
        q = env.scene[side + "_gripper_frame"].data.target_quat_w[:, 0]
        total.append(math_utils.quat_apply_inverse(q, normal + shear))
    return torch.stack(total, dim=1)[:, None]


class XenseForceObservation(ManagerTermBase):
    """One filter per environment. Repeated recorder reads must not advance it."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if not np.isclose(env.step_dt, 0.05):
            raise ValueError("Xense force calibration requires 20 Hz EEF actions.")
        # Share immutable model coefficients, never filter state.
        first = _XenseForceEstimator(cfg.params["calibration"])
        self._observers = [first] + [first.fork() for _ in range(1, env.num_envs)]
        self._value = torch.zeros((env.num_envs, 1, 2, 3), device=env.device)
        self._step = None

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        if isinstance(env_ids, slice):
            indices = range(len(self._observers))[env_ids]
        else:
            indices = env_ids.tolist() if isinstance(env_ids, torch.Tensor) else env_ids
        for i in indices:
            self._observers[i].reset()
        self._value[env_ids] = 0

    def __call__(self, env, calibration):
        step = env.common_step_counter
        if not step or step == self._step:
            return self._value
        command = env.action_manager.action
        if command.shape != (env.num_envs, 8):
            raise ValueError("Xense force estimation expects [xyz, quaternion wxyz, close].")
        force = target_force_in_pad_frame(env)[:, 0]
        inputs = torch.cat((command, force.flatten(1)), dim=1).detach().cpu().numpy()
        values = np.stack([
            observer.step(row[:8], row[8:].reshape(2, 3))
            for observer, row in zip(self._observers, inputs)
        ])
        self._value[:, 0].copy_(torch.from_numpy(values))
        self._step = step
        return self._value


def xarm_arm_joint_pos(env: "ManagerBasedRLEnv") -> torch.Tensor:
    """Return first 7 DoFs as xarm arm joint state."""
    robot = env.scene["robot"]
    return robot.data.joint_pos[:, :7]


def gripper_marker_motion_data(
    env: ManagerBasedRLEnv,
    sensor_name_list: list[str] = ["xense_left", "xense_right"],
) -> torch.Tensor:
    """Get marker motion tensor stacked by sensor. Shape: (N, S, 2, M, 2)."""
    tensors: list[torch.Tensor] = []
    for name in sensor_name_list:
        if name not in env.scene.sensors or env.scene[name] is None:
            raise ValueError(f"Sensor {name} not found in scene")
        sensor = env.scene[name]
        data = sensor.data.output.get("marker_motion")
        if data is None:
            tensors.append(torch.zeros((env.num_envs, 2, 0, 2), device=env.device))
        else:
            tensors.append(data)
    return torch.stack(tensors, dim=1)


def xensim_net_force_data(
    env: ManagerBasedRLEnv,
    sensor_name_list: list[str] = ['xense_left', 'xense_right'],
    history_length: int = 1,
) -> torch.Tensor:
    """Aggregate XenSim per-node forces into the existing gripper force shape.

    Output shape matches ``contact_force_in_gripper_frame``: (N, H, S, 3), where
    H is ``history_length`` and S is the number of tactile fingers.
    """
    tensors: list[torch.Tensor] = []
    for name in sensor_name_list:
        if name not in env.scene.sensors or env.scene[name] is None:
            raise ValueError(f'Sensor {name} not found in scene')
        sensor = env.scene[name]
        data = sensor.data.output.get('xensim_force')
        if data is None:
            tensors.append(torch.zeros((env.num_envs, 3), device=env.device))
        else:
            tensors.append(data.sum(dim=1))
    force = torch.stack(tensors, dim=1)  # (N, S, 3)
    return force[:, None, :, :].repeat(1, history_length, 1, 1)
