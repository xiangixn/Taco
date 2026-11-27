# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
#
# SPDX-License-Identifier: BSD-3-Clause
"""
xarm_umi 环境命名与 Franka 对齐：
- Replay 系列：关节控制（9D），仅 Replay-Camera-Tactile-v0。
- IK 系列：末端位姿控制（8D），键盘/录制/从 obs 构建 8D 回放用 IK-Camera-Tactile-v0。
"""
import gymnasium as gym

gym.register(
    id="Isaac-Libero-XarmUmi-Replay-Camera-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.xarm_umi_libero_env_cfg:JointPositionXarmUmiLiberoCameraEnvCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Libero-XarmUmi-IK-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.xarm_umi_libero_env_cfg:IKXarmUmiLiberoCameraEnvCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Libero-XarmUmi-Replay-Camera-Tactile-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.xarm_umi_tactile_libero_env_cfg:JointPositionTactileXarmUmiLiberoCameraEnvCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Libero-XarmUmi-IK-Camera-Tactile-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.xarm_umi_tactile_libero_env_cfg:IKTactileXarmUmiLiberoCameraEnvCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Libero-XarmUmi-Position-Tactile-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.xarm_umi_tactile_libero_env_cfg:IKPositionTactileXarmUmiLiberoCameraEnvCfg",
    },
    disable_env_checker=True,
)

