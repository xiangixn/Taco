# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared trajectory loading, action conversion, and media export for replay."""
import contextlib
import json
import math
import os
import shutil
import subprocess
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch


def _resolve_single_hdf5_from_dir(
    *,
    env_var: str,
    env_label: str,
    task_suite: str,
    task_id: int,
    pattern: str,
) -> str:
    """Resolve a single per-task HDF5 from a directory env var with strict, unambiguous matching."""

    dir_str = os.environ.get(env_var, '').strip()
    if not dir_str:
        raise ValueError(f'Missing env var: {env_var}')

    base_dir = Path(dir_str).expanduser().resolve()
    if not base_dir.exists():
        raise FileNotFoundError(f'{env_label} does not exist: {base_dir}')

    matches: list[Path] = sorted(base_dir.glob(pattern))

    # de-dup while preserving order
    dedup: list[Path] = []
    seen: set[str] = set()
    for m in matches:
        s = str(m)
        if s not in seen:
            seen.add(s)
            dedup.append(m)

    if not dedup:
        raise FileNotFoundError(f'No HDF5 matched pattern {pattern} under {env_var}={base_dir}')
    if len(dedup) > 1:
        raise ValueError(
            f'Ambiguous HDF5 matches for {task_suite} task{int(task_id)} under {env_var}={base_dir}:\n'
            + '\n'.join([f'  - {p}' for p in dedup])
        )
    return str(dedup[0])


def axisangle2quat(axisangle: np.ndarray) -> np.ndarray:
    """
    Converts axis-angle format to quaternion.
    
    Args:
        axisangle: (ax, ay, az) axis-angle exponential coordinates
    
    Returns:
        (w, x, y, z) quaternion
    """
    angle = np.linalg.norm(axisangle)
    if math.isclose(angle, 0.0):
        # Zero rotation quaternion
        return np.array([1.0, 0.0, 0.0, 0.0])
    axis = axisangle / angle
    half_angle = angle / 2.0
    w = math.cos(half_angle)
    xyz = axis * math.sin(half_angle)
    return np.array([w, xyz[0], xyz[1], xyz[2]])


def convert_action_axisangle_to_quat(action: torch.Tensor) -> torch.Tensor:
    """
    Convert 7D action (position + axis-angle + gripper) to 8D action (position + quaternion + gripper).
    
    Args:
        action: 7D action tensor (x, y, z, ax, ay, az, gripper)
    
    Returns:
        8D action tensor (x, y, z, qw, qx, qy, qz, gripper)
    """
    # Extract position, axis-angle, and gripper
    pos = action[:3]
    axisangle = action[3:6]
    gripper = action[6:7]
    
    # Convert axis-angle to quaternion
    quat = axisangle2quat(axisangle.cpu().numpy())
    quat_tensor = torch.tensor(quat, device=action.device, dtype=action.dtype)
    
    # Combine as 8D: (x, y, z, qw, qx, qy, qz, gripper)
    return torch.cat([pos, quat_tensor, gripper])


def convert_eef_7d_to_8d(actions: torch.Tensor) -> torch.Tensor:
    """
    Convert 7D EEF+gripper (pos 3 + axis_angle 3 + gripper 1) to 8D (pos 3 + quat 4 + gripper 1).
    Used when xarm_umi IK env (8D) replays from assembled HDF5 that stores 7D.
    """
    if actions.dim() == 1:
        actions = actions.unsqueeze(0)
    n = actions.shape[0]
    pos = actions[:, 0:3]
    axis_angle = actions[:, 3:6]
    gripper = actions[:, 6:7]
    quats = np.stack([axisangle2quat(axis_angle[i].cpu().numpy()) for i in range(n)])
    quat = torch.tensor(quats, device=actions.device, dtype=actions.dtype)
    return torch.cat([pos, quat, gripper], dim=-1)


def convert_eef_7d_euler_to_8d(actions: torch.Tensor) -> torch.Tensor:
    """
    Convert 7D EEF+gripper (pos 3 + euler_xyz 3 + gripper 1) to
    8D (pos 3 + quat_wxyz 4 + gripper 1).
    """
    if actions.dim() == 1:
        actions = actions.unsqueeze(0)
    if actions.shape[-1] != 7:
        raise ValueError(f"Expected 7D actions, got shape={tuple(actions.shape)}")

    pos = actions[:, 0:3]
    roll = actions[:, 3]
    pitch = actions[:, 4]
    yaw = actions[:, 5]
    gripper = actions[:, 6:7]

    cr = torch.cos(roll * 0.5)
    sr = torch.sin(roll * 0.5)
    cp = torch.cos(pitch * 0.5)
    sp = torch.sin(pitch * 0.5)
    cy = torch.cos(yaw * 0.5)
    sy = torch.sin(yaw * 0.5)

    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    quat = torch.stack([qw, qx, qy, qz], dim=-1)
    return torch.cat([pos, quat, gripper], dim=-1)


def apply_twist_to_quat_wxyz(
    quat_wxyz: torch.Tensor,
    twist_deg: float,
    axis: str = "x",
    frame: str = "local",
) -> torch.Tensor:
    """Apply a fixed-axis twist to quaternion sequence (wxyz)."""
    if abs(float(twist_deg)) < 1e-12:
        return quat_wxyz

    half = float(np.deg2rad(twist_deg) * 0.5)
    c = float(np.cos(half))
    s = float(np.sin(half))
    axis = str(axis).strip().lower()
    frame = str(frame).strip().lower()
    if axis == "x":
        twist_vals = [c, s, 0.0, 0.0]
    elif axis == "y":
        twist_vals = [c, 0.0, s, 0.0]
    elif axis == "z":
        twist_vals = [c, 0.0, 0.0, s]
    else:
        raise ValueError(f"Unsupported axis='{axis}', expected one of ['x','y','z']")
    if frame not in ("local", "world"):
        raise ValueError(f"Unsupported frame='{frame}', expected one of ['local','world']")

    twist = torch.tensor(twist_vals, device=quat_wxyz.device, dtype=quat_wxyz.dtype).unsqueeze(0)
    twist = twist.expand(quat_wxyz.shape[0], -1)

    # local-axis twist: q_out = q_in * q_twist; world-axis: q_out = q_twist * q_in
    w1, x1, y1, z1 = quat_wxyz.unbind(dim=-1)
    w2, x2, y2, z2 = twist.unbind(dim=-1)
    mul_q_qt = torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )
    if frame == "local":
        return mul_q_qt
    return torch.stack(
        [
            w2 * w1 - x2 * x1 - y2 * y1 - z2 * z1,
            w2 * x1 + x2 * w1 + y2 * z1 - z2 * y1,
            w2 * y1 - x2 * z1 + y2 * w1 + z2 * x1,
            w2 * z1 + x2 * y1 - y2 * x1 + z2 * w1,
        ],
        dim=-1,
    )


def apply_local_x_twist_to_quat_wxyz(quat_wxyz: torch.Tensor, twist_deg: float) -> torch.Tensor:
    """Backward-compatible wrapper: local +X twist."""
    return apply_twist_to_quat_wxyz(quat_wxyz, twist_deg=twist_deg, axis="x", frame="local")


def build_8d_actions_from_obs(episode_data, device: torch.device) -> torch.Tensor | None:
    """
    Build 8D action sequence (pos 3 + quat 4 + gripper 1) from episode obs.
    Used when replaying with xarm_umi IK from assembled HDF5 where actions are joint-space;
    we use obs (eef_pose + gripper_pos) instead.

    episode_data.data may have:
      - "obs" (dict or group): eef_pose (T,7), gripper_pos (T,1) or (T,2)
    Returns (T, 8) tensor or None if obs not present/invalid.
    """
    data = getattr(episode_data, "data", None)
    if not data:
        return None
    obs = data.get("obs") or data.get("observations")
    if obs is None:
        return None
    try:
        eef = obs.get("eef_pose") if hasattr(obs, "get") else getattr(obs, "eef_pose", None)
        gp = obs.get("gripper_pos") if hasattr(obs, "get") else getattr(obs, "gripper_pos", None)
        if eef is None or gp is None:
            return None
        if hasattr(eef, "numpy"):
            eef = eef.numpy()
        elif hasattr(eef, "__array__"):
            eef = np.asarray(eef)
        if hasattr(gp, "numpy"):
            gp = gp.numpy()
        elif hasattr(gp, "__array__"):
            gp = np.asarray(gp)
        eef = np.atleast_2d(eef)
        gp = np.atleast_2d(gp)
        T = eef.shape[0]
        if gp.shape[0] != T:
            return None
        if eef.shape[1] != 7:
            return None
        if gp.shape[1] >= 1:
            gripper_scalar = gp[:, 0:1]
        else:
            return None
        actions_8d = np.concatenate([eef, gripper_scalar], axis=1).astype(np.float32)
        return torch.tensor(actions_8d, device=device, dtype=torch.float32)
    except Exception:
        return None


def resolve_hdf5_from_replayed_demos_dir(task_suite: str, task_id: int) -> str:
    """Resolve a per-task HDF5 file from REPLAYED_DEMOS_DIR by (task_suite, task_id).

    This is a strict resolver used for non-libero/custom suites, to support the same UX
    as Libero: pick a dataset by (task_suite, task_id), not by an explicit file path.

    Rules:
    - Requires env var: REPLAYED_DEMOS_DIR
    - Matches files under that directory using:
        1) {task_suite}_task{task_id}_*_demo.hdf5
    - If multiple matches exist, raise (avoid silently picking the wrong file).
    """
    tid = int(task_id)
    pattern = f'{task_suite}_task{tid}_*_demo.hdf5'
    return _resolve_single_hdf5_from_dir(
        env_var='REPLAYED_DEMOS_DIR',
        env_label='REPLAYED_DEMOS_DIR',
        task_suite=task_suite,
        task_id=tid,
        pattern=pattern,
    )


def resolve_hdf5_from_traj_source_dir(task_suite: str, task_id: int) -> str:
    """Resolve a per-task assembled_hdf5 file from HDF5_TRAJ_SOURCE_DIR by (task_suite, task_id).

    Rules:
    - Requires env var: HDF5_TRAJ_SOURCE_DIR
    - Matches files under that directory using:
        1) {task_suite}_task{task_id}_*_demo.hdf5
    - If multiple matches exist, raise (avoid silently picking the wrong file).
    """
    tid = int(task_id)
    pattern = f'{task_suite}_task{tid}_*_demo.hdf5'
    return _resolve_single_hdf5_from_dir(
        env_var='HDF5_TRAJ_SOURCE_DIR',
        env_label='HDF5_TRAJ_SOURCE_DIR',
        task_suite=task_suite,
        task_id=tid,
        pattern=pattern,
    )


def resolve_hdf5_from_recorded_demos_dir(task_suite: str, task_id: int) -> str:
    """Resolve a per-task recorded demo HDF5 from RECORDED_DEMOS_DIR by (task_suite, task_id).

    Rules:
    - Requires env var: RECORDED_DEMOS_DIR
    - Matches files under that directory using:
        1) {task_suite}_task{task_id}_*_recorded_demo.hdf5
    - If multiple matches exist, raise (avoid silently picking the wrong file).
    """
    tid = int(task_id)
    pattern = f'{task_suite}_task{tid}_*_recorded_demo.hdf5'
    return _resolve_single_hdf5_from_dir(
        env_var='RECORDED_DEMOS_DIR',
        env_label='RECORDED_DEMOS_DIR',
        task_suite=task_suite,
        task_id=tid,
        pattern=pattern,
    )


def resolve_input_hdf5(
    *,
    task: str | None,
    task_suite: str,
    task_id: int,
    prefer: str = 'auto',
) -> tuple[str, str]:
    """Resolve input dataset HDF5 for replay/recording in one place.

    prefer:
    - 'auto'     : choose by env type (task-space -> replayed, otherwise -> assembled)
    - 'replayed' : resolve from REPLAYED_DEMOS_PATH or REPLAYED_DEMOS_DIR
    - 'assembled': resolve from HDF5_TRAJ_SOURCE_DIR
    - 'recorded' : resolve from RECORDED_DEMOS_PATH or RECORDED_DEMOS_DIR
    """

    if prefer not in ('auto', 'replayed', 'assembled', 'recorded'):
        raise ValueError(f"Unsupported prefer='{prefer}'")

    if prefer == 'replayed':
        direct = os.environ.get('REPLAYED_DEMOS_PATH', '').strip()
        if direct:
            return direct, f'Using REPLAYED_DEMOS_PATH: {direct}'
        p = resolve_hdf5_from_replayed_demos_dir(task_suite, task_id)
        return p, f'Using REPLAYED_DEMOS_DIR: {p}'

    if prefer == 'assembled':
        p = resolve_hdf5_from_traj_source_dir(task_suite, task_id)
        return p, f'Using HDF5_TRAJ_SOURCE_DIR: {p}'

    if prefer == 'recorded':
        direct = os.environ.get('RECORDED_DEMOS_PATH', '').strip()
        if direct:
            return direct, f'Using RECORDED_DEMOS_PATH: {direct}'
        p = resolve_hdf5_from_recorded_demos_dir(task_suite, task_id)
        return p, f'Using RECORDED_DEMOS_DIR: {p}'

    # prefer == 'auto'
    is_task_space_env = bool(
        task
        and (
            'IK' in task
            or 'Osc' in task
            or 'Isaac-Libero-Franka-Hybrid-' in task
        )
    )
    is_replay_env = bool(task and 'Replay' in task)
    requires_task_space = bool(is_task_space_env and not is_replay_env)
    if requires_task_space:
        return resolve_input_hdf5(task=task, task_suite=task_suite, task_id=task_id, prefer='replayed')
    return resolve_input_hdf5(task=task, task_suite=task_suite, task_id=task_id, prefer='assembled')


def select_data_source_for_libero(
    task: str | None,
    task_suite: str | None = None,
) -> tuple[str | None, str]:
    """
    Select appropriate data source for Libero tasks based on environment type.
    
    Args:
        task: Task environment name (e.g., "Isaac-Libero-Franka-IK-v0")
        task_suite: Task suite name (for environment variable access)
        
    Returns:
        Tuple of (dataset_file_path, data_source_description)
    """
    if task_suite is None or not task_suite.startswith('libero'):
        return None, ''
    task_id_env = int(os.environ.get('TASK_ID', '0'))
    path, desc = resolve_input_hdf5(task=task, task_suite=task_suite, task_id=task_id_env, prefer='auto')
    return path, desc


def display_action_info(
    episode_data,
    task: str,
    dataset_file: str,
    device: torch.device,
    converted_to_task_space: bool = False,
) -> None:
    """
    Display action information based on environment type and data source.
    
    Args:
        episode_data: Loaded episode data
        task: Task environment name
        dataset_file: Path to dataset file
        device: Torch device
    """
    is_task_space_env = (
        "IK" in task
        or "Osc" in task
        or "Isaac-Libero-Franka-Hybrid-" in task
    )
    is_replayed_source = dataset_file and "replayed_demos" in str(dataset_file).lower()
    action_shape = episode_data.data['actions'].shape
    
    if is_task_space_env:
        if is_replayed_source or converted_to_task_space:
            source = "replayed_demos" if is_replayed_source else "converted current dataset"
            print(f"   → Using Task Space actions from {source} ({action_shape[0]} steps, {action_shape[1]}D)")
        else:
            print(f"   ⚠️  WARNING: Task-space env expects task-space actions, but dataset does not look like replayed_demos.")
            print(f"   → Current data source: {dataset_file}")
            print(f"   → Fix: use replayed_demos (Task Space) and the matching env pairing.")
    else:
        source = "replayed_demos" if is_replayed_source else "assembled_hdf5"
        print(f"   → Using Joint Space actions from {source} ({action_shape[0]} steps, {action_shape[1]}D)")


def _as_numpy_float32(value) -> np.ndarray | None:
    if value is None:
        return None
    with contextlib.suppress(Exception):
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "numpy"):
            value = value.numpy()
    try:
        return np.asarray(value, dtype=np.float32)
    except Exception:
        return None


def extract_sim_tactile_force_lr_xyz(
    obs=None,
    env_id: int = 0,
    channel: str = "gripper_net_force",
) -> np.ndarray | None:
    """Return current sim left/right tactile XYZ force from policy observations."""

    policy_obs = obs.get("policy", {}) if isinstance(obs, dict) else {}
    force = policy_obs.get(channel) if isinstance(policy_obs, dict) else None
    arr = _as_numpy_float32(force)
    if arr is None:
        return None

    if arr.ndim == 4 and arr.shape[-2:] == (2, 3):
        env_idx = min(max(int(env_id), 0), arr.shape[0] - 1)
        return arr[env_idx, 0, :2, :3].astype(np.float32, copy=False)
    if arr.ndim == 3 and arr.shape[-2:] == (2, 3):
        idx = min(max(int(env_id), 0), arr.shape[0] - 1)
        return arr[idx, :2, :3].astype(np.float32, copy=False)
    if arr.ndim == 2 and arr.shape[-2:] == (2, 3):
        return arr[:2, :3].astype(np.float32, copy=False)
    return None


def annotate_tactile_forces(filename: str | Path, weights: Path) -> None:
    """Label exported force channels after the recorder has closed its file."""
    import hashlib

    import h5py

    calibration = weights.stem
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    with h5py.File(filename, "r+") as dataset:
        for demo in dataset["data"].values():
            if "obs" not in demo:
                continue
            obs = demo["obs"]
            if "gripper_sdk_force_estimate_N" not in obs:
                raise ValueError(f"Missing Xense force estimates in {demo.name}")
            estimate = obs["gripper_sdk_force_estimate_N"]
            force = obs["physx_target_contact" if "physx_target_contact" in obs else "gripper_net_force"]
            shape = (len(demo["actions"]), 1, 2, 3)
            if estimate.shape != shape or force.shape != shape:
                raise ValueError(f"Bad Xense force observation shapes in {demo.name}: {estimate.shape}, {force.shape}")
            if not np.isfinite(estimate[:]).all() or not np.isfinite(force[:]).all():
                raise ValueError(f"Nonfinite force in {demo.name}")
            if "physx_pad_force_N" not in obs:
                pad = obs.create_dataset("physx_pad_force_N", data=force[:, 0], compression="gzip")
            else:
                pad = obs["physx_pad_force_N"]
                np.testing.assert_array_equal(pad[:], force[:, 0])
            for field in (pad, force):
                field.attrs.update(source="PhysX contact + friction", unit="N", side_order="left,right",
                                   axes="XYZ", compression="left +Z, right -Z")
            estimate.attrs.update(source="Taco Xense force estimator", unit="SDK-equivalent N",
                                  side_order="left,right", axes="XYZ", compression="both negative Z",
                                  calibration=calibration, model_sha256=digest, sampling="20 Hz, causal")
            if "xensim_force_raw" in obs:
                obs["xensim_force_raw"].attrs.update(source="XenSim FEM", unit="raw, uncalibrated")
            print(f"[XenseForce] {demo.name} {calibration}, {shape[0]} samples, model {digest[:12]}")


def read_hdf5_episode_source_info(dataset_file: str, episode_name: str) -> dict[str, str]:
    try:
        import h5py
    except Exception:
        return {}
    try:
        with h5py.File(dataset_file, "r") as f:
            group = f.get(f"data/{episode_name}")
            if group is None:
                return {}
            out = {}
            for key in ("source_file", "source_demo"):
                if key in group.attrs:
                    value = group.attrs[key]
                    if isinstance(value, bytes):
                        value = value.decode("utf-8", errors="replace")
                    out[key] = str(value)
            return out
    except Exception:
        return {}


def build_replay_episode_label(
    *,
    replay_count: int,
    demo_index: int,
    episode_name: str,
    env_id: int,
    dataset_file: str,
    action_shape,
    force_source: str | None = None,
    source_file: str | None = None,
    source_demo: str | None = None,
) -> str:
    rows = action_shape[0] if len(action_shape) >= 1 else "?"
    cols = action_shape[1] if len(action_shape) >= 2 else "?"
    parts = [
        f"[ReplayEpisode] {int(replay_count)}",
        f"demo #{int(demo_index)} ({episode_name})",
        f"env_{int(env_id)}",
        f"dataset={Path(dataset_file).name}",
        f"actions={rows}x{cols}",
    ]
    if force_source:
        parts.append(f"force_source={force_source}")
    if source_file:
        parts.append(f"source_file={Path(source_file).name}")
    if source_demo:
        parts.append(f"source_demo={source_demo}")
    return " | ".join(parts)


class ReplaySimTactileForceVisualizer:
    """Live sim-only left/right tactile XYZ force plot for replay."""

    def __init__(self, interactive: bool = True):
        if not interactive:
            import matplotlib

            matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if interactive:
            plt.ion()
        self.plt = plt
        self._interactive = bool(interactive)
        self.fig, self.axs = plt.subplots(3, 3, figsize=(14, 8), sharex=True)
        self.t: list[int] = []
        self.episode_label = ""
        self.series = {
            f"{side}_{axis}": []
            for side in ("left", "right")
            for axis in ("x", "y", "z")
        }
        self.series["squeeze_pos"] = []
        self.series["left_norm"] = []
        self.series["right_norm"] = []
        self.series["abs_left_z"] = []
        self.series["abs_right_z"] = []

    def reset(self, episode_label: str = "") -> None:
        self.t.clear()
        self.episode_label = episode_label
        for values in self.series.values():
            values.clear()

    def update(self, *, sim_lr_xyz=None, step_index: int | None = None) -> None:
        if step_index is None:
            step_index = self.t[-1] + 1 if self.t else 0
        self.t.append(int(step_index))

        sim_lr_xyz = _as_numpy_float32(sim_lr_xyz)
        if sim_lr_xyz is None or sim_lr_xyz.shape[-2:] != (2, 3):
            sim_lr_xyz = np.full((2, 3), np.nan, dtype=np.float32)
        else:
            sim_lr_xyz = sim_lr_xyz.reshape(2, 3)

        for side_i, side_name in enumerate(("left", "right")):
            for axis_i, axis_name in enumerate(("x", "y", "z")):
                self.series[f"{side_name}_{axis_name}"].append(float(sim_lr_xyz[side_i, axis_i]))
        left, right = sim_lr_xyz
        lz = float(left[2])
        rz = float(right[2])
        common = min(abs(lz), abs(rz))
        self.series["squeeze_pos"].append(float(2.0 * common))
        # Each pad has its own sensor frame. Do not add their XYZ vectors.
        self.series["left_norm"].append(float(np.linalg.norm(left)))
        self.series["right_norm"].append(float(np.linalg.norm(right)))
        self.series["abs_left_z"].append(abs(lz))
        self.series["abs_right_z"].append(abs(rz))

        t = np.asarray(self.t)
        for side_i, side_name in enumerate(("left", "right")):
            for axis_i, axis_name in enumerate(("x", "y", "z")):
                ax = self.axs[side_i, axis_i]
                ax.cla()
                color = "b-" if side_name == "left" else "g-"
                ax.plot(t, self.series[f"{side_name}_{axis_name}"], color, label=f"{side_name}_{axis_name}")
                ax.set_ylabel(f"F{axis_name} (N)")
                ax.set_title(f"{side_name.capitalize()} tactile F{axis_name.upper()} (sim)")
                ax.legend(loc="upper right")
                ax.grid(True, alpha=0.2)

        ax = self.axs[2, 0]
        ax.cla()
        ax.plot(t, self.series["squeeze_pos"], "r-", label="squeeze_pos")
        ax.set_title("2*min(|Lz|, |Rz|)")
        ax.set_ylabel("N")
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.2)

        ax = self.axs[2, 1]
        ax.cla()
        ax.plot(t, self.series["left_norm"], "b-", label="left")
        ax.plot(t, self.series["right_norm"], "g-", label="right")
        ax.set_title("Per-finger magnitude")
        ax.set_ylabel("N")
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.2)

        ax = self.axs[2, 2]
        ax.cla()
        ax.plot(t, self.series["abs_left_z"], "b-", label="|Lz|")
        ax.plot(t, self.series["abs_right_z"], "g-", label="|Rz|")
        ax.set_title("Abs normal components")
        ax.set_ylabel("N")
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.2)

        for ax in self.axs[-1, :]:
            ax.set_xlabel("Replay step")
        if self.episode_label:
            self.fig.suptitle(self.episode_label)
        self.fig.tight_layout()
        if self._interactive:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
                self.plt.pause(0.001)

    def save(self, path: str | Path) -> None:
        save_path = Path(path).expanduser().resolve()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(save_path, dpi=180, bbox_inches="tight")

    def close(self) -> None:
        if self._interactive:
            self.plt.ioff()
        self.plt.close(self.fig)


def extract_eef_pose_from_robot_states(episode_data, device: torch.device) -> torch.Tensor | None:
    """Deprecated: task-space extraction during replay is intentionally disabled.

    Current policy: do not "fix" dataset/env mismatches in replay. Pick the correct dataset
    (e.g., replayed_demos for task-space envs) instead of extracting task-space actions from robot_states.
    """
    _ = (episode_data, device)
    return None


def compare_states(state_from_dataset, runtime_state, runtime_env_index) -> (bool, str):
    """Compare states from dataset and runtime.

    Args:
        state_from_dataset: State from dataset.
        runtime_state: State from runtime.
        runtime_env_index: Index of the environment in the runtime states to be compared.

    Returns:
        bool: True if states match, False otherwise.
        str: Log message if states don't match.
    """
    states_matched = True
    output_log = ""
    for asset_type in ["articulation", "rigid_object"]:
        for asset_name in runtime_state[asset_type].keys():
            for state_name in runtime_state[asset_type][asset_name].keys():
                runtime_asset_state = runtime_state[asset_type][asset_name][state_name][runtime_env_index]
                dataset_asset_state = state_from_dataset[asset_type][asset_name][state_name]
                # Isaac Lab returns one episode's state with or without a leading environment axis.
                if dataset_asset_state.shape == (1, *runtime_asset_state.shape):
                    dataset_asset_state = dataset_asset_state[0]
                if dataset_asset_state.shape != runtime_asset_state.shape:
                    raise ValueError(
                        f"State shape mismatch for {asset_type}/{asset_name}/{state_name}: "
                        f"dataset {tuple(dataset_asset_state.shape)}, runtime {tuple(runtime_asset_state.shape)}"
                    )
                for i in range(len(dataset_asset_state)):
                    if abs(dataset_asset_state[i] - runtime_asset_state[i]) > 0.01:
                        states_matched = False
                        output_log += f'\tState ["{asset_type}"]["{asset_name}"]["{state_name}"][{i}] don\'t match\r\n'
                        output_log += f"\t  Dataset:\t{dataset_asset_state[i]}\r\n"
                        output_log += f"\t  Runtime: \t{runtime_asset_state[i]}\r\n"
    return states_matched, output_log


def get_episode_map(names):
    """Get a mapping of episode indices to their names.

    Args:
        names: List or dict of episode names

    Returns:
        dict: Mapping of episode indices to their names (e.g., {0: 'episode_0', 2: 'episode_2', 5: 'episode_5'})
    """
    import re

    def extract_episode_index(name):
        """Extract the episode index from the name."""
        match = re.search(r"(\d+)", name)
        if match:
            return int(match.group(1))
        return 0

    # Create a mapping of episode index to episode name
    episode_map = {}
    for name in names:
        idx = extract_episode_index(name)
        episode_map[idx] = name

    return episode_map


def create_video_from_images(input_pattern: str, output_video: str, framerate: float = 20.0):
    """Create a video from a sequence of images using ffmpeg.

    Args:
        input_pattern: Input image pattern (e.g. "frame_%04d_rgb.png")
        output_video: Output video path
        framerate: Video framerate (default: 20.0)
    """
    cmd = [
        "/usr/bin/ffmpeg",
        "-y",
        "-framerate",
        str(framerate),
        "-i",
        input_pattern,
        "-c:v",
        "libx264",  # Use H.264 encoder
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "23",  # Constant Rate Factor (0-51, lower is better quality)
        "-preset",
        "medium",  # Encoding speed preset
        output_video,
    ]

    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        print(f"Error creating video {output_video}: {e}")
    except FileNotFoundError:
        print("Error: ffmpeg not found. Please install ffmpeg: sudo apt install ffmpeg")


def _base_path(task_suite: str | None, task_id: int | None, task: str | None, root_dir_prefix: str = "") -> str:
    """Compute base path for a task or suite."""
    leaf = f"{task_suite}_task{task_id}" if task_suite is not None else str(task)
    if root_dir_prefix:
        return str(Path(root_dir_prefix).expanduser() / leaf)
    return leaf


def setup_video_directories(
    video: bool,
    task_suite: str | None = None,
    task_id: int | None = None,
    task: str | None = None,
    root_dir_prefix: str = "",
):
    """Setup video save directories.

    Args:
        video: Whether video recording is enabled.
        task_suite: Task suite name.
        task_id: Task ID.
        task: Task name.
        root_dir_prefix: Optional root prefix (e.g., "replayed_videos/").

    Returns:
        Video save directory path or None.
    """
    if video:
        base = _base_path(task_suite, task_id, task, root_dir_prefix)
        video_save_dir = f"{base}/videos"
        os.makedirs(video_save_dir, exist_ok=True)
        return video_save_dir
    return None


def setup_replay_output_directories(
    video: bool,
    tactile_sensor_list: list | None = None,
    task_suite: str | None = None,
    task_id: int | None = None,
    task: str | None = None,
    root_dir_prefix: str = "replayed_videos/",
    tactile_output_types: list[str] | None = None,
):
    """Setup replay output directories for videos and tactile outputs.

    Returns:
        (video_save_dir, tactile_outputs_save_dir) or (None, None) if video=False
    """
    if not video:
        return None, None
    base = _base_path(task_suite, task_id, task, root_dir_prefix)
    video_save_dir = f"{base}/videos"
    os.makedirs(video_save_dir, exist_ok=True)

    tactile_outputs_save_dir = None
    if tactile_sensor_list:
        tactile_outputs_save_dir = f"{base}/tactile_outputs"
        os.makedirs(tactile_outputs_save_dir, exist_ok=True)
        if tactile_output_types is not None:
            output_types = normalize_tactile_output_types(tactile_output_types=tactile_output_types)
            if "markers_rgb" in output_types:
                os.makedirs(str(Path(tactile_outputs_save_dir).with_name("marker_outputs")), exist_ok=True)

    return video_save_dir, tactile_outputs_save_dir


def _images_demo_dir(
    current_episode_index: int,
    task_suite: str | None,
    task_id: int | None,
    task: str | None,
    root_dir_prefix: str = "",
) -> str:
    base = _base_path(task_suite, task_id, task, root_dir_prefix)
    return f"{base}/videos/demo_{current_episode_index}"


def _images_failed_dir(
    current_episode_index: int,
    task_suite: str | None,
    task_id: int | None,
    task: str | None,
    root_dir_prefix: str = "",
) -> str:
    base = _base_path(task_suite, task_id, task, root_dir_prefix)
    return f"{base}/videos/failed_{current_episode_index}"


def _tactile_demo_dir(
    current_episode_index: int,
    task_suite: str | None,
    task_id: int | None,
    task: str | None,
    root_dir_prefix: str = "",
) -> str:
    base = _base_path(task_suite, task_id, task, root_dir_prefix)
    return f"{base}/tactile_outputs/demo_{current_episode_index}"


def _tactile_failed_dir(
    current_episode_index: int,
    task_suite: str | None,
    task_id: int | None,
    task: str | None,
    root_dir_prefix: str = "",
) -> str:
    base = _base_path(task_suite, task_id, task, root_dir_prefix)
    return f"{base}/tactile_outputs/failed_{current_episode_index}"


def save_camera_images(
    env,
    env_id: int,
    current_episode_index: int | None,
    frame_index: int,
    video: bool,
    camera_view_list: list,
    save_depth: bool = False,
    task_suite: str | None = None,
    task_id: int | None = None,
    task: str | None = None,
    root_dir_prefix: str = "",
):
    """Save RGB and depth images for the current frame."""
    if not video or current_episode_index is None:
        return

    demo_save_dir = _images_demo_dir(current_episode_index, task_suite, task_id, task, root_dir_prefix)
    os.makedirs(demo_save_dir, exist_ok=True)

    for view in camera_view_list:
        rgb_cam = env.scene.sensors[f"{view}_cam"].data.output["rgb"].cpu().numpy()[env_id]
        rgb_path = os.path.join(demo_save_dir, f"frame_{frame_index:04d}_{view}_rgb.png")
        cv2.imwrite(rgb_path, cv2.cvtColor(rgb_cam, cv2.COLOR_RGB2BGR))

        if save_depth:
            depth_cam = env.scene.sensors[f"{view}_cam"].data.output["distance_to_image_plane"].cpu().numpy()[env_id]
            depth_16bit = (depth_cam * 1000).astype(np.uint16)
            depth_path = os.path.join(demo_save_dir, f"frame_{frame_index:04d}_{view}_depth.png")
            cv2.imwrite(depth_path, depth_16bit)


def process_successful_demo_videos(
    current_episode_index: int | None,
    video_save_dir: str | None,
    video: bool,
    camera_view_list: list,
    save_depth: bool = False,
    task_suite: str | None = None,
    task_id: int | None = None,
    task: str | None = None,
    root_dir_prefix: str = "",
    output_episode_index: int | None = None,
):
    """Process videos for successful demos."""
    if not video or current_episode_index is None:
        return

    demo_save_dir = _images_demo_dir(current_episode_index, task_suite, task_id, task, root_dir_prefix)
    final_episode_index = current_episode_index if output_episode_index is None else output_episode_index

    # 将逐帧图片编码成视频
    num_video_files = 0
    for view in camera_view_list:
        for img_type in ["rgb", "depth"] if save_depth else ["rgb"]:
            input_pattern = os.path.join(demo_save_dir, f"frame_%04d_{view}_{img_type}.png")
            output_video = os.path.join(video_save_dir, f"demo_{final_episode_index}_{view}_{img_type}.mp4")
            create_video_from_images(input_pattern, output_video)
            num_video_files += 1

    # 打印最终视频存储位置（与 HDF5 日志风格一致，更关注“结果”而不是中间临时图片目录）
    print(
        f"🎥 Replay videos saved under: {video_save_dir} "
        f"(demo_{final_episode_index}, {num_video_files} file(s))."
    )

    # 清理临时图片目录（静默或仅在报错时提示）
    try:
        if os.path.exists(demo_save_dir):
            shutil.rmtree(demo_save_dir)
    except Exception as e:
        print(f"Error removing images folder: {e}")


def process_failed_demo_videos(
    current_episode_index: int | None,
    video_save_dir: str | None,
    video: bool,
    camera_view_list: list,
    save_depth: bool = False,
    task_suite: str | None = None,
    task_id: int | None = None,
    task: str | None = None,
    root_dir_prefix: str = "",
):
    """Process videos for failed demos."""
    if not video or current_episode_index is None:
        return

    demo_save_dir = _images_demo_dir(current_episode_index, task_suite, task_id, task, root_dir_prefix)
    failed_save_dir = _images_failed_dir(current_episode_index, task_suite, task_id, task, root_dir_prefix)

    if os.path.exists(demo_save_dir):
        # If failed_dir already exists, remove it first to avoid rename error
        if os.path.exists(failed_save_dir):
            try:
                shutil.rmtree(failed_save_dir)
            except Exception as e:
                print(f"Warning: Failed to remove existing failed_dir {failed_save_dir}: {e}")
        os.rename(demo_save_dir, failed_save_dir)
        print(f"## Renamed unsuccessful demo folder from {demo_save_dir} to {failed_save_dir}")

        for view in camera_view_list:
            for img_type in ["rgb", "depth"] if save_depth else ["rgb"]:
                input_pattern = os.path.join(failed_save_dir, f"frame_%04d_{view}_{img_type}.png")
                output_video = os.path.join(video_save_dir, f"failed_{current_episode_index}_{view}_{img_type}.mp4")
                create_video_from_images(input_pattern, output_video)

        try:
            shutil.rmtree(failed_save_dir)
            print(f"Successfully removed failed demo images folder: {failed_save_dir}")
        except Exception as e:
            print(f"Error removing failed demo images folder: {e}")
    else:
        print(f"## demo_save_dir for demo_{current_episode_index} does not exist...")


TACTILE_OUTPUT_TYPES = ("markers_rgb", "tactile_rgb")


def normalize_tactile_output_types(
    tactile_output_type: str = "tactile_rgb",
    tactile_output_types: list[str] | None = None,
) -> list[str]:
    """Validate tactile output types while preserving request order."""
    requested = list(tactile_output_types) if tactile_output_types is not None else [tactile_output_type]
    normalized = list(dict.fromkeys(requested))
    invalid = [value for value in normalized if value not in TACTILE_OUTPUT_TYPES]
    if invalid:
        raise ValueError(
            f"Invalid tactile output type(s): {invalid}. "
            f"Allowed values: {list(TACTILE_OUTPUT_TYPES)}"
        )
    return normalized


def save_tactile_images(
    env,
    env_id: int,
    current_episode_index: int | None,
    frame_index: int,
    video: bool,
    tactile_sensor_list: list,
    tactile_output_type: str = "tactile_rgb",
    task_suite: str | None = None,
    task_id: int | None = None,
    task: str | None = None,
    root_dir_prefix: str = "",
    tactile_output_types: list[str] | None = None,
):
    """Save tactile images for the current frame."""
    if not video or current_episode_index is None or not tactile_sensor_list:
        return

    output_types = normalize_tactile_output_types(tactile_output_type, tactile_output_types)
    demo_save_dir = _tactile_demo_dir(current_episode_index, task_suite, task_id, task, root_dir_prefix)
    os.makedirs(demo_save_dir, exist_ok=True)

    for tac_sensor in tactile_sensor_list:
        sensor = env.scene.sensors[tac_sensor]
        outputs = sensor.data.output
        for output_type in output_types:
            if output_type not in outputs:
                available = sorted([str(k) for k in outputs.keys()])
                raise KeyError(
                    f"tactile_output_type='{output_type}' not available for sensor '{tac_sensor}'. "
                    f"Available keys: {available}"
                )
            tactile_cam = outputs[output_type].cpu().numpy()[env_id]
            rgb_path = os.path.join(demo_save_dir, f"frame_{frame_index:04d}_{tac_sensor}_{output_type}.png")
            cv2.imwrite(rgb_path, cv2.cvtColor(tactile_cam, cv2.COLOR_RGB2BGR))


def build_tactile_display_mosaic(
    env,
    tactile_sensor_list: list[str],
    output_type: str = "tactile_rgb",
    env_id: int = 0,
) -> np.ndarray:
    """Build a left-to-right BGR mosaic from live tactile sensor outputs."""
    if output_type not in ("markers_rgb", "tactile_rgb"):
        raise ValueError(f"Unsupported tactile display output type: {output_type}")

    images = []
    for sensor_name in tactile_sensor_list:
        if sensor_name not in env.scene.sensors or env.scene.sensors[sensor_name] is None:
            continue
        outputs = env.scene.sensors[sensor_name].data.output
        if output_type not in outputs:
            available = sorted(str(key) for key in outputs.keys())
            raise KeyError(
                f"tactile output '{output_type}' is unavailable for '{sensor_name}'; available={available}"
            )
        image = outputs[output_type].cpu().numpy()[env_id]
        if image.ndim == 3 and image.shape[-1] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        elif image.ndim == 3 and image.shape[-1] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
        images.append(image)

    if not images:
        raise RuntimeError(f"No tactile images available from sensors: {tactile_sensor_list}")
    return np.hstack(images)


def _tactile_video_output_dir(
    tactile_outputs_save_dir: str,
    output_type: str,
    *,
    separate_marker_outputs: bool,
) -> str:
    """Resolve the final video directory for one tactile output type."""
    if separate_marker_outputs and output_type == "markers_rgb":
        output_dir = str(Path(tactile_outputs_save_dir).with_name("marker_outputs"))
    else:
        output_dir = tactile_outputs_save_dir
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def process_successful_tactile_videos(
    current_episode_index: int | None,
    tactile_outputs_save_dir: str | None,
    video: bool,
    tactile_sensor_list: list,
    tactile_output_type: str = "tactile_rgb",
    task_suite: str | None = None,
    task_id: int | None = None,
    task: str | None = None,
    root_dir_prefix: str = "",
    tactile_output_types: list[str] | None = None,
    output_episode_index: int | None = None,
):
    """Encode tactile image sequences into videos for successful demos."""
    if not video or current_episode_index is None:
        return

    tactile_demo_dir = _tactile_demo_dir(current_episode_index, task_suite, task_id, task, root_dir_prefix)

    if not os.path.exists(tactile_demo_dir):
        return

    output_types = normalize_tactile_output_types(tactile_output_type, tactile_output_types)
    separate_marker_outputs = tactile_output_types is not None
    final_episode_index = current_episode_index if output_episode_index is None else output_episode_index
    for output_type in output_types:
        output_dir = _tactile_video_output_dir(
            tactile_outputs_save_dir,
            output_type,
            separate_marker_outputs=separate_marker_outputs,
        )
        for tac_sensor in tactile_sensor_list:
            input_pattern = os.path.join(tactile_demo_dir, f"frame_%04d_{tac_sensor}_{output_type}.png")
            output_video = os.path.join(
                output_dir, f"demo_{final_episode_index}_{tac_sensor}_{output_type}.mp4"
            )
            create_video_from_images(input_pattern, output_video)

    try:
        if os.path.exists(tactile_demo_dir):
            shutil.rmtree(tactile_demo_dir)
    except Exception as e:
        print(f"Error removing tactile images folder: {e}")


def process_failed_tactile_videos(
    current_episode_index: int | None,
    tactile_outputs_save_dir: str | None,
    video: bool,
    tactile_sensor_list: list,
    tactile_output_type: str = "tactile_rgb",
    task_suite: str | None = None,
    task_id: int | None = None,
    task: str | None = None,
    root_dir_prefix: str = "",
    tactile_output_types: list[str] | None = None,
):
    """Encode tactile image sequences into videos for failed demos."""
    if not video or current_episode_index is None:
        return

    tactile_demo_dir = _tactile_demo_dir(current_episode_index, task_suite, task_id, task, root_dir_prefix)
    tactile_failed_dir = _tactile_failed_dir(current_episode_index, task_suite, task_id, task, root_dir_prefix)

    if os.path.exists(tactile_demo_dir):
        # If failed_dir already exists, remove it first to avoid rename error
        if os.path.exists(tactile_failed_dir):
            try:
                shutil.rmtree(tactile_failed_dir)
            except Exception as e:
                print(f"Warning: Failed to remove existing failed_dir {tactile_failed_dir}: {e}")
        os.rename(tactile_demo_dir, tactile_failed_dir)
        print(f"## Renamed unsuccessful tactile folder from {tactile_demo_dir} to {tactile_failed_dir}")

        output_types = normalize_tactile_output_types(tactile_output_type, tactile_output_types)
        separate_marker_outputs = tactile_output_types is not None
        output_dirs = []
        num_video_files = 0
        print(f"Encoding failed tactile videos for failed_{current_episode_index}...", flush=True)
        for output_type in output_types:
            output_dir = _tactile_video_output_dir(
                tactile_outputs_save_dir,
                output_type,
                separate_marker_outputs=separate_marker_outputs,
            )
            output_dirs.append(output_dir)
            for tac_sensor in tactile_sensor_list:
                input_pattern = os.path.join(tactile_failed_dir, f"frame_%04d_{tac_sensor}_{output_type}.png")
                output_video = os.path.join(
                    output_dir, f"failed_{current_episode_index}_{tac_sensor}_{output_type}.mp4"
                )
                create_video_from_images(input_pattern, output_video)
                num_video_files += 1

        print(
            f"Failed tactile videos saved under: {list(dict.fromkeys(output_dirs))} "
            f"(failed_{current_episode_index}, {num_video_files} file(s)).",
            flush=True,
        )

        try:
            if os.path.exists(tactile_failed_dir):
                shutil.rmtree(tactile_failed_dir)
                print(f"Successfully removed failed tactile images folder: {tactile_failed_dir}")
        except Exception as e:
            print(f"Error removing failed tactile images folder: {e}")
    else:
        print(f"## tactile_save_dir for demo_{current_episode_index} does not exist...")


def write_failure_jsonl(output_failure_record_file: str, key: str, failed_demo_ids: list[int]):
    """Append/merge failed demo IDs to a JSONL file with per-task key.

    - Merges with existing entries
    - Removes duplicates while keeping order
    """
    if not failed_demo_ids:
        return

    Path(output_failure_record_file).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)

    # Read existing
    existing: dict[str, list[int]] = {}
    if os.path.exists(output_failure_record_file):
        try:
            with open(output_failure_record_file) as f:
                for line in f:
                    data = json.loads(line.strip())
                    for k, v in data.items():
                        existing.setdefault(k, [])
                        existing[k].extend(v)
        except (json.JSONDecodeError, FileNotFoundError):
            existing = {}

    # Update current key
    current = existing.get(key, [])
    current.extend(failed_demo_ids)
    # Remove duplicates preserve order
    dedup = list(dict.fromkeys(current))
    existing[key] = dedup

    # Write back
    with open(output_failure_record_file, "w") as f:
        for k, v in existing.items():
            f.write(json.dumps({k: v}) + "\n")
    print(f"Failed demo IDs written to {output_failure_record_file}: {key}: {failed_demo_ids}")
