from __future__ import annotations

import re
from dataclasses import MISSING

import torch
from isaaclab.managers.action_manager import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

if False:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv


@configclass
class PositionActionCfg(ActionTermCfg):
    """Continuous position action config for actively driven gripper joints."""

    asset_name: str = MISSING
    joint_names: list[str] = MISSING
    open_command_expr: dict[str, float] = MISSING
    close_command_expr: dict[str, float] = MISSING
    clip: tuple[float, float] = (0.0, 1.0)
    class_type: type[ActionTerm] = ActionTerm

    def __post_init__(self):
        if self.class_type is ActionTerm:
            self.class_type = PositionAction


class PositionAction(ActionTerm):
    """Map a 1D [0,1] command to one or more driven gripper joints."""

    cfg: PositionActionCfg

    def __init__(self, cfg: PositionActionCfg, env: "ManagerBasedRLEnv") -> None:
        super().__init__(cfg, env)
        self._robot: "Articulation" = self._asset
        self._device = env.device
        self._gripper_joint_ids, self._gripper_joint_names = self._robot.find_joints(cfg.joint_names)
        if len(self._gripper_joint_ids) < 1:
            raise RuntimeError('[PositionAction] expected at least one driven gripper joint, got 0')

        self._open_pos = self._resolve_command_for_joint_names(cfg.open_command_expr, self._gripper_joint_names).to(
            self._device
        )
        self._close_pos = self._resolve_command_for_joint_names(cfg.close_command_expr, self._gripper_joint_names).to(
            self._device
        )
        self._raw_actions = torch.zeros(self.num_envs, self.action_dim, device=self._device)
        self._processed_actions = torch.zeros_like(self._raw_actions)

    @staticmethod
    def _resolve_command_for_joint_names(command_expr: dict[str, float], joint_names: list[str]) -> torch.Tensor:
        values = []
        for joint_name in joint_names:
            matched = [value for pattern, value in command_expr.items() if re.fullmatch(pattern, joint_name)]
            if len(matched) != 1:
                raise RuntimeError(f"[PositionAction] invalid command mapping for joint '{joint_name}'.")
            values.append(float(matched[0]))
        return torch.tensor(values, dtype=torch.float32)

    @property
    def action_dim(self) -> int:
        return 1

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        lo, hi = self.cfg.clip
        self._processed_actions[:] = torch.clamp(actions, min=float(lo), max=float(hi))

    def apply_actions(self):
        u = self._processed_actions[:, 0:1]
        target = self._close_pos.unsqueeze(0) + u * (self._open_pos - self._close_pos).unsqueeze(0)
        self._robot.set_joint_position_target(target, joint_ids=self._gripper_joint_ids)

