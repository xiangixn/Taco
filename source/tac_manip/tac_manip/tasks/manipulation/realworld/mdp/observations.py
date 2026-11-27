from __future__ import annotations

from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformer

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
