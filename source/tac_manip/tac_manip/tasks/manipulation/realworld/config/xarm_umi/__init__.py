import gymnasium as gym

from .realworld_env_cfg import (
    XarmUmiRealWorldGentleGraspHybridTactileEnvCfg,
    XarmUmiRealWorldGentleGraspJointTactileEnvCfg,
    XarmUmiRealWorldGentleGraspPositionTactileEnvCfg,
    XarmUmiRealWorldGentleGraspTactileEnvCfg,
    XarmUmiRealWorldPickAndPlaceHybridTactileEnvCfg,
    XarmUmiRealWorldPickAndPlaceJointTactileEnvCfg,
    XarmUmiRealWorldPickAndPlacePositionTactileEnvCfg,
    XarmUmiRealWorldPickAndPlaceTactileEnvCfg,
    XarmUmiRealWorldRealPlusJointTactileEnvCfg,
    XarmUmiRealWorldRealPlusTactileEnvCfg,
)

##
# Register Gym environments.
##
gym.register(
    id="Isaac-RealWorld-GentleGrasp-XarmUmi-IK-Camera-Tactile-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": XarmUmiRealWorldGentleGraspTactileEnvCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-RealWorld-GentleGrasp-XarmUmi-Position-Tactile-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": XarmUmiRealWorldGentleGraspPositionTactileEnvCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-RealWorld-GentleGrasp-XarmUmi-Hybrid-Tactile-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": XarmUmiRealWorldGentleGraspHybridTactileEnvCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-RealWorld-GentleGrasp-XarmUmi-Joint-Camera-Tactile-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": XarmUmiRealWorldGentleGraspJointTactileEnvCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-RealWorld-PickAndPlace-XarmUmi-IK-Camera-Tactile-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": XarmUmiRealWorldPickAndPlaceTactileEnvCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-RealWorld-PickAndPlace-XarmUmi-Position-Tactile-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": XarmUmiRealWorldPickAndPlacePositionTactileEnvCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-RealWorld-PickAndPlace-XarmUmi-Hybrid-Tactile-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": XarmUmiRealWorldPickAndPlaceHybridTactileEnvCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-RealWorld-PickAndPlace-XarmUmi-Joint-Camera-Tactile-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": XarmUmiRealWorldPickAndPlaceJointTactileEnvCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-RealWorld-RealPlus-XarmUmi-IK-Camera-Tactile-v0",
    entry_point="tac_manip.tasks.manipulation.realworld.tube_renderer:RealPlusTubeRLEnv",
    kwargs={"env_cfg_entry_point": XarmUmiRealWorldRealPlusTactileEnvCfg},
    disable_env_checker=True,
)

gym.register(
    id="Isaac-RealWorld-RealPlus-XarmUmi-Joint-Camera-Tactile-v0",
    entry_point="tac_manip.tasks.manipulation.realworld.tube_renderer:RealPlusTubeRLEnv",
    kwargs={"env_cfg_entry_point": XarmUmiRealWorldRealPlusJointTactileEnvCfg},
    disable_env_checker=True,
)
