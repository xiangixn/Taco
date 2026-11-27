# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""xArm7 + UMI gripper Libero env with tactile (UMI XENSE + gelpad force).

Uses per-finger UMI XENSE Taxim+FOTS configs (XenseSensor: camera spawned under tactile_pad).
Prim paths (Libero USD): Robot/tacumi/left_tactile_pad, right_tactile_pad. Scene sensor names: xense_left, xense_right.
光学帧 marker：left_xense_camera_frame / right_xense_camera_frame（pad + xense_sensor.LEFT/RIGHT_CAMERA_PROFILE 外参）。
"""

import os

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.utils import configclass
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from tac_manip.core.sensors import GripperContactSensorCfg
from tac_manip.core.sensors.tacex.xense_sensor import xense_optical_frame_offset_from_pad
from tac_manip.tasks.manipulation.libero import mdp
from isaaclab.markers.config import FRAME_MARKER_CFG

from tac_manip.tasks.manipulation.libero.config.franka.franka_tactile_libero_env_cfg import (
    RECORD_FORCE_HISTORY_LENGTH,
)
from .xarm_umi_libero_env_cfg import (
    JointPositionXarmUmiLiberoCameraEnvCfg,
)
from tac_manip.assets import (
    UMI_XENSE_LEFT_TAXIM_FOTS_CFG,
    UMI_XENSE_RIGHT_TAXIM_FOTS_CFG,
    XARM_UMI_LIBERO_HIGH_PD_WITH_XENSE_CFG,
)
from tac_manip.assets.robots.xarm_umi import (
    XARM_UMI_EEF_OFFSET_FROM_LINK7,
    XARM_UMI_FRAME_SOURCE_PRIM_PATH,
    XARM_UMI_GRIPPER_DRIVEN_CLOSE_COMMAND_EXPR,
    XARM_UMI_GRIPPER_DRIVEN_JOINT_NAMES,
    XARM_UMI_GRIPPER_DRIVEN_OPEN_COMMAND_EXPR,
    XARM_UMI_WRIST_LINK_NAME,
)


@configclass
class TactileForceAndMotionPolicyCfgXarmUmi(ObsGroup):
    """Policy observations for tactile xarm_umi (XENSE): EEF + gripper + 7D arm + marker motion + gelpad force."""

    actions = ObsTerm(func=mdp.last_action)
    eef_pose = ObsTerm(func=mdp.ee_frame_pose_in_base_frame)
    gripper_pos = ObsTerm(func=mdp.gripper_pos)
    arm_joint_pos = ObsTerm(func=mdp.xarm_arm_joint_pos)
    gripper_marker_motion = ObsTerm(
        func=mdp.gripper_marker_motion_data,
        params={"sensor_name_list": ["xense_left", "xense_right"]},
    )
    gripper_net_force = ObsTerm(
        func=mdp.contact_force_in_gripper_frame,
        params={
            "contact_sensor_name": "contact_gripper",
            "left_gripper_frame_cfg": SceneEntityCfg("left_gripper_frame"),
            "right_gripper_frame_cfg": SceneEntityCfg("right_gripper_frame"),
            "history_length": RECORD_FORCE_HISTORY_LENGTH,
        },
    )

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = False


@configclass
class JointPositionTactileXarmUmiLiberoCameraEnvCfg(JointPositionXarmUmiLiberoCameraEnvCfg):
    """
    xarm_umi Libero with UMI XENSE tactile + gelpad force (replay).
    Prim paths from xarm_umi.urdf: left/right_tactile_camera_link (camera), left/right_tactile_pad (pad).
    """

    def __post_init__(self):
        super().__post_init__()

        self.observations.policy = TactileForceAndMotionPolicyCfgXarmUmi()

        self.scene.robot = XARM_UMI_LIBERO_HIGH_PD_WITH_XENSE_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        # 默认使用 xarm_umi.py 中的 init_state（便于统一调基座）。
        # 如需沿用任务 JSON 中的 robot_base_pos/ori，可设置环境变量：
        # XARM_USE_TASK_ROBOT_BASE=True
        use_task_robot_base = os.getenv("XARM_USE_TASK_ROBOT_BASE", "False").lower() in ["true", "1", "t"]
        if use_task_robot_base:
            self.scene.robot.init_state.pos = self.libero_config.robot_base_pos
            self.scene.robot.init_state.rot = self.libero_config.robot_base_ori

        self.tactile_marker_0_cfg = FRAME_MARKER_CFG.copy()
        self.tactile_marker_0_cfg.markers["frame"].scale = (0.05, 0.05, 0.05)
        self.tactile_marker_0_cfg.prim_path = "/Visuals/FrameTransformer_gelpad_left"
        self.tactile_marker_1_cfg = self.tactile_marker_0_cfg.copy()
        self.tactile_marker_1_cfg.prim_path = "/Visuals/FrameTransformer_gelpad_right"

        # XENSE: prim paths from xarm_umi.urdf (left/right_tactile_camera_link, left/right_tactile_pad)
        self.scene.xense_left = UMI_XENSE_LEFT_TAXIM_FOTS_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot/tacumi/left_tactile_pad",
            debug_vis=False,
        )
        self.scene.xense_left.marker_motion_sim_cfg.frame_transformer_cfg = FrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/tacumi/left_tactile_pad",
            target_frames=[
                FrameTransformerCfg.FrameCfg(prim_path="{ENV_REGEX_NS}/" + name)
                for name in self.libero_config.tactile_targets
            ],
            debug_vis=False,
            visualizer_cfg=self.tactile_marker_0_cfg,
        )

        self.scene.xense_right = UMI_XENSE_RIGHT_TAXIM_FOTS_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot/tacumi/right_tactile_pad",
            debug_vis=False,
        )
        self.scene.xense_right.marker_motion_sim_cfg.frame_transformer_cfg = FrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/tacumi/right_tactile_pad",
            target_frames=[
                FrameTransformerCfg.FrameCfg(prim_path="{ENV_REGEX_NS}/" + name)
                for name in self.libero_config.tactile_targets
            ],
            debug_vis=False,
            visualizer_cfg=self.tactile_marker_1_cfg,
        )

        self.scene.contact_gripper = GripperContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/tacumi/.*tactile_pad",
            update_period=0.0,
            history_length=RECORD_FORCE_HISTORY_LENGTH,
            debug_vis=False,
            visualize_triaxial_forces=True,
            max_force=5.0,
            max_force_arrow_length=0.5,
            left_finger_offset=OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0)),
            right_finger_offset=OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0)),
        )

        # XENSE 光学帧：tactile_pad + xense_sensor 内 camera profile 的 offset（与 realworld 同源；不修改 ee_frame，避免污染 eef_pose 索引）
        _lib_axes = (0.02, 0.02, 0.02)
        self.libero_left_xense_optical_cfg = FRAME_MARKER_CFG.copy()
        self.libero_left_xense_optical_cfg.markers["frame"].scale = _lib_axes
        self.libero_left_xense_optical_cfg.prim_path = "/Visuals/Libero_left_xense_optical"
        self.libero_right_xense_optical_cfg = FRAME_MARKER_CFG.copy()
        self.libero_right_xense_optical_cfg.markers["frame"].scale = _lib_axes
        self.libero_right_xense_optical_cfg.prim_path = "/Visuals/Libero_right_xense_optical"
        self.scene.left_xense_camera_frame = FrameTransformerCfg(
            prim_path=XARM_UMI_FRAME_SOURCE_PRIM_PATH,
            debug_vis=True,
            visualizer_cfg=self.libero_left_xense_optical_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/tacumi/left_tactile_pad",
                    name="left_xense_optical",
                    offset=xense_optical_frame_offset_from_pad("left"),
                ),
            ],
        )
        self.scene.right_xense_camera_frame = FrameTransformerCfg(
            prim_path=XARM_UMI_FRAME_SOURCE_PRIM_PATH,
            debug_vis=True,
            visualizer_cfg=self.libero_right_xense_optical_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/tacumi/right_tactile_pad",
                    name="right_xense_optical",
                    offset=xense_optical_frame_offset_from_pad("right"),
                ),
            ],
        )


@configclass
class IKTactileXarmUmiLiberoCameraEnvCfg(JointPositionTactileXarmUmiLiberoCameraEnvCfg):
    """xarm_umi 末端位姿控制（8D pose + gripper）+ 触觉。用于键盘控制、录制、以及从 obs 构建 8D 的回放。"""

    def __post_init__(self):
        super().__post_init__()
        self.actions.arm_action = DifferentialInverseKinematicsActionCfg(
            asset_name="robot",
            joint_names=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"],
            body_name=XARM_UMI_WRIST_LINK_NAME,
            controller=DifferentialIKControllerCfg(
                command_type="pose",
                use_relative_mode=False,
                ik_method="dls",
            ),
            scale=1.0,
            body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=XARM_UMI_EEF_OFFSET_FROM_LINK7),
        )
        self.actions.gripper_action = mdp.AbsBinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=list(XARM_UMI_GRIPPER_DRIVEN_JOINT_NAMES),
            threshold=0.5,
            open_command_expr=XARM_UMI_GRIPPER_DRIVEN_OPEN_COMMAND_EXPR,
            close_command_expr=XARM_UMI_GRIPPER_DRIVEN_CLOSE_COMMAND_EXPR,
        )


@configclass
class IKPositionTactileXarmUmiLiberoCameraEnvCfg(IKTactileXarmUmiLiberoCameraEnvCfg):
    """xarm_umi IK 控制机械臂 + 连续 PositionAction 控制夹爪（触觉版）。"""

    def __post_init__(self):
        super().__post_init__()
        self.actions.gripper_action = mdp.PositionActionCfg(
            asset_name="robot",
            joint_names=list(XARM_UMI_GRIPPER_DRIVEN_JOINT_NAMES),
            open_command_expr=XARM_UMI_GRIPPER_DRIVEN_OPEN_COMMAND_EXPR,
            close_command_expr=XARM_UMI_GRIPPER_DRIVEN_CLOSE_COMMAND_EXPR,
            clip=(0.0, 1.0),
            class_type=mdp.PositionAction,
        )

