from __future__ import annotations

from dataclasses import MISSING
from typing import TYPE_CHECKING, Sequence

import torch
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

from tac_manip.tasks.manipulation.realworld.mdp.observations import contact_force_in_gripper_frame

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv


def binary_close_mask(actions: torch.Tensor, *, close_action_is_negative: bool) -> torch.Tensor:
    """Return the environments whose binary gripper action requests closing."""
    if close_action_is_negative:
        return actions[:, 0] < 0.0
    return actions[:, 0] >= 0.0


def clamp_gripper_position(
    position: torch.Tensor,
    *,
    close_position: float,
    open_position: float,
) -> torch.Tensor:
    """Clamp a gripper position between its endpoints regardless of joint direction."""
    return torch.clamp(
        position,
        min=float(min(close_position, open_position)),
        max=float(max(close_position, open_position)),
    )


def compute_force_position_command(
    *,
    d_cmd: torch.Tensor,
    measured_squeeze_force: torch.Tensor,
    target_squeeze_force: float,
    squeeze_kp: float,
    squeeze_deadzone: float,
    close_position: float,
    open_position: float,
) -> torch.Tensor:
    """Update a closing-position command from total two-finger squeeze-force error."""
    delta_force = 0.5 * (float(target_squeeze_force) - measured_squeeze_force)
    delta_position = float(squeeze_kp) * delta_force
    if squeeze_deadzone > 0.0:
        delta_position = torch.where(
            torch.abs(delta_force) >= float(squeeze_deadzone),
            delta_position,
            torch.zeros_like(delta_position),
        )
    closing_direction = 1.0 if close_position > open_position else -1.0
    return torch.clamp(
        d_cmd + closing_direction * delta_position,
        min=float(min(close_position, open_position)),
        max=float(max(close_position, open_position)),
    )


@configclass
class ReplayForceGripperActionCfg(ActionTermCfg):
    """Replay-only binary gripper action with an internal squeeze-force-to-position loop."""

    asset_name: str = MISSING
    joint_names: list[str] = MISSING
    contact_sensor_name: str = "contact_gripper"
    target_squeeze_force: float = MISSING
    close_position: float = 0.045
    open_position: float = 0.0
    close_action_is_negative: bool = True
    squeeze_kp: float = 0.0008
    squeeze_deadzone: float = 0.25
    measured_force_filter_alpha: float = 0.2
    class_type: type[ActionTerm] = ActionTerm

    def __post_init__(self):
        if self.class_type is ActionTerm:
            self.class_type = ReplayForceGripperAction


class ReplayForceGripperAction(ActionTerm):
    """Keep replay open/close actions while regulating close-state squeeze force."""

    cfg: ReplayForceGripperActionCfg

    def __init__(self, cfg: ReplayForceGripperActionCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self._robot: Articulation = self._asset
        self._env = env
        self._gripper_joint_ids, self._gripper_joint_names = self._robot.find_joints(
            cfg.joint_names,
            preserve_order=True,
        )
        if len(self._gripper_joint_ids) < 1:
            raise RuntimeError("[ReplayForceGripperAction] no driven gripper joint was found")
        if cfg.target_squeeze_force <= 0.0:
            raise ValueError("target_squeeze_force must be greater than zero")
        if cfg.squeeze_kp <= 0.0:
            raise ValueError("squeeze_kp must be greater than zero")
        if cfg.squeeze_deadzone < 0.0:
            raise ValueError("squeeze_deadzone must be non-negative")
        if not 0.0 < cfg.measured_force_filter_alpha <= 1.0:
            raise ValueError("measured_force_filter_alpha must be in (0, 1]")
        if cfg.close_position == cfg.open_position:
            raise ValueError("close_position and open_position must be different")
        if cfg.contact_sensor_name not in env.scene.keys() or env.scene[cfg.contact_sensor_name] is None:
            raise RuntimeError(
                f"[ReplayForceGripperAction] contact sensor not found: {cfg.contact_sensor_name}"
            )

        self._raw_actions = torch.zeros(self.num_envs, 1, device=self.device)
        self._processed_actions = torch.zeros_like(self._raw_actions)
        self._close_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._was_closed = torch.zeros_like(self._close_mask)
        self._d_cmd = torch.full(
            (self.num_envs,),
            float(cfg.open_position),
            device=self.device,
        )
        self._measured_squeeze_force = torch.zeros(self.num_envs, device=self.device)
        self._force_ema_initialized = torch.zeros_like(self._close_mask)

    @property
    def action_dim(self) -> int:
        return 1

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions
        self._processed_actions[:] = actions
        self._close_mask[:] = binary_close_mask(
            actions,
            close_action_is_negative=self.cfg.close_action_is_negative,
        )

    def apply_actions(self) -> None:
        is_closed = self._close_mask
        is_open = ~is_closed
        newly_closed = is_closed & ~self._was_closed

        current_position = self._robot.data.joint_pos[:, self._gripper_joint_ids].mean(dim=-1)
        self._d_cmd[is_open] = float(self.cfg.open_position)
        self._force_ema_initialized[is_open] = False
        self._d_cmd[newly_closed] = clamp_gripper_position(
            current_position[newly_closed],
            close_position=self.cfg.close_position,
            open_position=self.cfg.open_position,
        )
        self._force_ema_initialized[newly_closed] = False

        force_history_local = contact_force_in_gripper_frame(
            self._env,
            contact_sensor_name=self.cfg.contact_sensor_name,
            history_length=1,
        )
        force_current_local = force_history_local[:, -1, :, :]
        measured_raw = 2.0 * torch.minimum(
            torch.abs(force_current_local[:, 0, 2]),
            torch.abs(force_current_local[:, 1, 2]),
        )

        already_initialized = is_closed & self._force_ema_initialized
        needs_initialization = is_closed & ~self._force_ema_initialized
        alpha = float(self.cfg.measured_force_filter_alpha)
        self._measured_squeeze_force[already_initialized] = (
            alpha * measured_raw[already_initialized]
            + (1.0 - alpha) * self._measured_squeeze_force[already_initialized]
        )
        self._measured_squeeze_force[needs_initialization] = measured_raw[needs_initialization]
        self._force_ema_initialized[is_closed] = True

        updated_command = compute_force_position_command(
            d_cmd=self._d_cmd,
            measured_squeeze_force=self._measured_squeeze_force,
            target_squeeze_force=self.cfg.target_squeeze_force,
            squeeze_kp=self.cfg.squeeze_kp,
            squeeze_deadzone=self.cfg.squeeze_deadzone,
            close_position=self.cfg.close_position,
            open_position=self.cfg.open_position,
        )
        self._d_cmd[is_closed] = updated_command[is_closed]

        joint_targets = self._d_cmd.unsqueeze(-1).expand(-1, len(self._gripper_joint_ids))
        self._robot.set_joint_position_target(joint_targets, joint_ids=self._gripper_joint_ids)
        self._was_closed[:] = is_closed

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self._raw_actions[env_ids] = 0.0
        self._processed_actions[env_ids] = 0.0
        self._close_mask[env_ids] = False
        self._was_closed[env_ids] = False
        self._d_cmd[env_ids] = float(self.cfg.open_position)
        self._measured_squeeze_force[env_ids] = 0.0
        self._force_ema_initialized[env_ids] = False
