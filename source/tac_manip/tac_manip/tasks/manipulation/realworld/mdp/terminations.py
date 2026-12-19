from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from isaaclab.assets import RigidObject
from isaaclab.utils.math import quat_apply, quat_apply_inverse
from tac_manip.utils.decorators import subtask_termination

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _relationship_xy_satisfied(pos_diff: torch.Tensor, goal: dict) -> torch.Tensor:
    if "xy_box_threshold" in goal:
        xy_box = torch.as_tensor(goal["xy_box_threshold"], device=pos_diff.device, dtype=pos_diff.dtype)
        if xy_box.numel() != 2:
            raise ValueError("'xy_box_threshold' must contain [x_threshold, y_threshold].")
        return torch.logical_and(torch.abs(pos_diff[:, 0]) < xy_box[0], torch.abs(pos_diff[:, 1]) < xy_box[1])

    xy_dist = torch.linalg.vector_norm(pos_diff[:, :2], dim=1)
    return xy_dist < goal["xy_threshold"]


def _relationship_goal_satisfied(
    env: "ManagerBasedRLEnv", goal: dict, objects: dict | None = None
) -> torch.Tensor:
    obj_name = goal["ref_obj"]
    target_name = goal["target"]
    if goal["relationship"] == "inserted":
        # Both origins are at the bottom centre. Test the axis at the rack
        # surface, not just the footprint, since the tube can lean.
        rack = env.scene[target_name].data
        tube = env.scene[obj_name].data
        base = quat_apply_inverse(rack.root_quat_w, tube.root_pos_w - rack.root_pos_w)
        z = torch.zeros_like(base)
        z[:, 2] = 1.0
        axis = quat_apply_inverse(rack.root_quat_w, quat_apply(tube.root_quat_w, z))
        dz = goal["rack_height"] - base[:, 2:3]
        cross = base[:, :2] + axis[:, :2] * dz / axis[:, 2:3].clamp_min(1e-4)
        err = torch.linalg.vector_norm(cross - base.new_tensor(goal["hole_xy"]), dim=1)
        seated = (base[:, 2] - goal["floor"]).abs() <= 0.003
        upright = axis[:, 2] >= 0.9659258  # within 15 degrees of vertical
        return seated & upright & (err <= goal["clearance"] + 0.0005)

    height_threshold = goal["height_threshold"]
    height_diff = goal["height_diff"]
    ignore_height = goal.get("ignore_height", "False") == "True"
    enable_force_threshold = goal.get("enable_force_threshold", "False")

    target: RigidObject = env.scene[target_name]
    obj: RigidObject = env.scene[obj_name]
    pos_diff = obj.data.root_pos_w - target.data.root_pos_w
    height_dist = torch.linalg.vector_norm(pos_diff[:, 2:], dim=1)
    if goal["relationship"] == "inside":
        target_config = (objects or {}).get(target_name, {})
        bounds = target_config.get("placement_xy_bounds")
        if bounds is None:
            raise ValueError(f"Inside goal for '{target_name}' requires placement_xy_bounds.")
        lower, upper = pos_diff.new_tensor(bounds).unbind(dim=0)
        local_xy = quat_apply_inverse(target.data.root_quat_w, pos_diff)[:, :2]
        xy_success = ((local_xy > lower) & (local_xy < upper)).all(dim=1)
    else:
        xy_success = _relationship_xy_satisfied(pos_diff, goal)
    if ignore_height:
        success = xy_success
    else:
        success = torch.logical_and(xy_success, (height_dist - height_diff) < height_threshold)

    if enable_force_threshold == "True":
        sensor_name = f"contact_{target_name}_{obj_name}"
        if sensor_name in env.scene.keys() and env.scene[sensor_name] is not None:
            contact_force_object = env.scene[sensor_name].data.force_matrix_w
            contact_force_norm = torch.linalg.vector_norm(contact_force_object.squeeze(2).squeeze(1), dim=1)
            success = torch.logical_and(success.clone().detach(), contact_force_norm > goal["force_threshold"])
    return success


def _pose_range_midpoint(pose_range: dict, key: str) -> float:
    value_range = pose_range.get(key)
    if not isinstance(value_range, (list, tuple)) or len(value_range) != 2:
        raise ValueError(f"Initial pose range '{key}' must contain [low, high].")
    return 0.5 * (float(value_range[0]) + float(value_range[1]))


def _quaternion_from_euler_xyz(
    roll: float,
    pitch: float,
    yaw: float,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    half_angles = 0.5 * torch.tensor([roll, pitch, yaw], device=device, dtype=dtype)
    sin_roll, sin_pitch, sin_yaw = torch.sin(half_angles).unbind()
    cos_roll, cos_pitch, cos_yaw = torch.cos(half_angles).unbind()
    return torch.stack(
        (
            cos_roll * cos_pitch * cos_yaw + sin_roll * sin_pitch * sin_yaw,
            sin_roll * cos_pitch * cos_yaw - cos_roll * sin_pitch * sin_yaw,
            cos_roll * sin_pitch * cos_yaw + sin_roll * cos_pitch * sin_yaw,
            cos_roll * cos_pitch * sin_yaw - sin_roll * sin_pitch * cos_yaw,
        )
    )


def _unchanged_objects_satisfied(
    env: "ManagerBasedRLEnv",
    goal: dict,
    objects: dict | None,
    regions: dict | None,
) -> torch.Tensor:
    object_names = goal.get("unchanged_objects") or []
    unchanged = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    if len(object_names) == 0:
        return unchanged
    if objects is None or regions is None:
        raise ValueError("'unchanged_objects' requires task object and region mappings.")

    position_tolerance = float(goal["position_tolerance"])
    orientation_tolerance = float(goal["orientation_tolerance"])
    for object_name in object_names:
        try:
            initial_region_name = objects[object_name]["initial_region"]
            pose_range = regions[initial_region_name]["pose_range"]
        except KeyError as exc:
            raise ValueError(f"Missing configured initial pose for unchanged object '{object_name}'.") from exc

        initial_position = torch.tensor(
            [_pose_range_midpoint(pose_range, axis) for axis in ("x", "y", "z")],
            device=env.device,
            dtype=env.scene[object_name].data.root_pos_w.dtype,
        )
        current_position = env.scene[object_name].data.root_pos_w - env.scene.env_origins
        position_error = torch.linalg.vector_norm(current_position - initial_position, dim=1)
        unchanged = torch.logical_and(unchanged, position_error <= position_tolerance)

        current_orientation = env.scene[object_name].data.root_quat_w
        initial_orientation = _quaternion_from_euler_xyz(
            *[_pose_range_midpoint(pose_range, axis) for axis in ("roll", "pitch", "yaw")],
            device=env.device,
            dtype=current_orientation.dtype,
        ).expand_as(current_orientation)
        orientation_similarity = torch.sum(current_orientation * initial_orientation, dim=1)
        orientation_similarity = orientation_similarity / (
            torch.linalg.vector_norm(current_orientation, dim=1)
            * torch.linalg.vector_norm(initial_orientation, dim=1)
        ).clamp_min(torch.finfo(current_orientation.dtype).eps)
        orientation_error = 2.0 * torch.acos(torch.abs(orientation_similarity).clamp(max=1.0))
        unchanged = torch.logical_and(unchanged, orientation_error <= orientation_tolerance)

    return unchanged


def _goal_satisfied(
    env: "ManagerBasedRLEnv",
    goal: dict,
    objects: dict | None = None,
    regions: dict | None = None,
) -> torch.Tensor:
    if "any_of" in goal:
        alternatives = goal.get("any_of") or []
        if len(alternatives) == 0:
            raise ValueError("'any_of' goal must contain at least one sub-goal.")
        any_success = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        for sub_goal in alternatives:
            any_success = torch.logical_or(any_success, _goal_satisfied(env, sub_goal, objects, regions))
        return any_success

    if "relationship" in goal:
        relationship_satisfied = _relationship_goal_satisfied(env, goal, objects)
        unchanged_objects_satisfied = _unchanged_objects_satisfied(env, goal, objects, regions)
        return torch.logical_and(relationship_satisfied, unchanged_objects_satisfied)

    raise ValueError(f"Unsupported realworld goal format: {goal}")


@subtask_termination
def realworld_goals_reached(
    env: "ManagerBasedRLEnv",
    goals: list[dict] | None = None,
    objects: dict | None = None,
    regions: dict | None = None,
):
    """Evaluate relationship goals for the realworld suite."""
    goals = goals or []
    # IMPORTANT:
    # If no goals are configured, this term must be False.
    # Otherwise the env would terminate successfully at every step and keep auto-resetting.
    if len(goals) == 0:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    success = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    for goal in goals:
        success = torch.logical_and(success, _goal_satisfied(env, goal, objects, regions))

    return success


class TubePlacement:
    """Require a two-finger lift, release and stable insertion into a stationary rack."""

    def __init__(self, env, goal):
        self.goal = goal
        self.window = round(0.30 / env.step_dt) + 1
        self.frames = [[] for _ in range(env.num_envs)]
        self.joints = env.scene["robot"].find_joints(["right_gripper_joint", "left_gripper_joint"])[0]

    def update(self, env, actions, force, indices):
        scene = env.scene
        poses = []
        for name in ("tube", "rack", "rack_deck"):
            if name in scene.rigid_objects:
                body = scene[name].data
                poses.extend([body.root_pos_w - scene.env_origins, body.root_quat_w])
        fingers = scene["robot"].data.joint_pos[:, self.joints]
        loads = torch.linalg.vector_norm(force.reshape(env.num_envs, 2, 3), dim=2)
        frame = torch.cat([actions[:, -1:], fingers, loads, *poses], dim=1)
        for i, idx in enumerate(indices):
            if idx is not None:
                self.frames[i].append(frame[i])

    def finish(self, index):
        from scipy.spatial.transform import Rotation

        frames, self.frames[index] = self.frames[index], []
        if len(frames) < self.window:
            return False
        data = torch.stack(frames).cpu().numpy()
        goal, end = self.goal, slice(-self.window, None)
        closed = data[:, 0] < 0
        if closed[end].any() or not (np.abs(data[end, 1:3]) < 0.008).all():
            return False
        tube, rack, deck = data[:, 5:12], data[:, 12:19], data[:, 19:]
        grasp = closed & (data[:, 3:5].min(axis=1) > 0.02)

        def rotation(state):
            return Rotation.from_quat(state[:, [4, 5, 6, 3]])

        def relative_to(body):
            inv = rotation(body).inv()
            pos = inv.apply(tube[:, :3] - body[:, :3])
            axis = (inv * rotation(tube)).as_matrix()[:, :, 2]
            dz = goal["rack_height"] - pos[end, 2:3]
            cross = pos[end, :2] + axis[end, :2] * dz / axis[end, 2:3].clip(0.001)
            error = np.linalg.norm(cross - goal["hole_xy"], axis=1)
            return pos, axis, (error <= goal["clearance"] + 0.0005).all()

        pos, axis, seated = relative_to(rack)
        inv = rotation(rack).inv()
        return bool(
            seated and (not deck.size or relative_to(deck)[2])
            and (grasp & (pos[:, 2] > goal["rack_height"])).sum() >= 2
            and (np.abs(pos[end, 2] - goal["floor"]) <= 0.003).all()
            and (axis[end, 2] >= np.cos(np.pi / 12)).all()
            and np.linalg.norm(pos[end] - pos[-1], axis=1).max() < 0.002
            and np.linalg.norm(rack[:, :3] - rack[0, :3], axis=1).max() <= goal["position_tolerance"]
            and (inv * inv[0].inv()).magnitude().max() <= goal["orientation_tolerance"]
            and np.abs(rack[:, 2] - rack[0, 2]).max() <= 0.0001
        )
