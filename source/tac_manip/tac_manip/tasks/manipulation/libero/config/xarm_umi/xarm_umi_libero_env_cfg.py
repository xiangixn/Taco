# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""xArm7 + UMI gripper Libero env config.

Strictly for xarm_umi robot: use Isaac-Libero-XarmUmi-* env ids for data collection
and inference. Do not use Franka env ids with this robot.
"""

import os
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensorCfg, FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.utils import configclass
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab_tasks.manager_based.manipulation.stack.mdp import franka_stack_events

from isaaclab.markers.config import FRAME_MARKER_CFG

from tac_manip.tasks.manipulation.libero import mdp
from tac_manip.tasks.manipulation.libero.config.franka.franka_libero_env_cfg import (
    JointPositionLiberoEnvCfg,
    JointPositionLiberoCameraEnvCfg,
    IKLiberoCameraEnvCfg,
    LiberoTaskConfig,
)
from tac_manip.assets import XARM_UMI_LIBERO_HIGH_PD_CFG
from tac_manip.assets.robots.xarm_umi import (
    XARM_UMI_ARM_JOINT_NAMES,
    XARM_UMI_LIBERO_DEFAULT_JOINT_POS,
    XARM_UMI_EEF_OFFSET_FROM_LINK7,
    XARM_UMI_FRAME_SOURCE_PRIM_PATH,
    XARM_UMI_GRIPPER_DRIVEN_CLOSE_COMMAND_EXPR,
    XARM_UMI_GRIPPER_DRIVEN_JOINT_NAMES,
    XARM_UMI_GRIPPER_DRIVEN_OPEN_COMMAND_EXPR,
    XARM_UMI_GRIPPER_MAX_VAL,
    XARM_UMI_GRIPPER_PHYSICAL_JOINT_NAMES,
    XARM_UMI_WRIST_LINK_NAME,
)


# Default pose for xarm_umi: 7 arm + 2 gripper (open), order must match robot joint order
XARM_UMI_DEFAULT_POSE_LIST = [
    XARM_UMI_LIBERO_DEFAULT_JOINT_POS["joint1"],
    XARM_UMI_LIBERO_DEFAULT_JOINT_POS["joint2"],
    XARM_UMI_LIBERO_DEFAULT_JOINT_POS["joint3"],
    XARM_UMI_LIBERO_DEFAULT_JOINT_POS["joint4"],
    XARM_UMI_LIBERO_DEFAULT_JOINT_POS["joint5"],
    XARM_UMI_LIBERO_DEFAULT_JOINT_POS["joint6"],
    XARM_UMI_LIBERO_DEFAULT_JOINT_POS["joint7"],
    XARM_UMI_LIBERO_DEFAULT_JOINT_POS["gear_joint"],
    XARM_UMI_LIBERO_DEFAULT_JOINT_POS["right_gripper_joint"],
    XARM_UMI_LIBERO_DEFAULT_JOINT_POS["left_gripper_joint"],
]


@configclass
class EventCfgXarmUmi:
    """Configuration for events (xarm_umi robot)."""

    init_xarm_umi_arm_pose = EventTerm(
        func=franka_stack_events.set_default_joint_pose,
        mode="reset",
        params={"default_pose": XARM_UMI_DEFAULT_POSE_LIST},
    )

    reset_all = None

    def __post_init__(self):
        libero_config = LiberoTaskConfig()
        self.reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
        for obj in libero_config.objects.items():
            obj_name = obj[0]
            init_region_name = obj[1]["initial_region"]
            event_name = f"init_{obj_name}_pose"
            event_term = EventTerm(
                func=franka_stack_events.randomize_object_pose,
                mode="reset",
                params={
                    "pose_range": libero_config.regions[init_region_name]["pose_range"],
                    "asset_cfgs": [SceneEntityCfg(obj_name)],
                },
            )
            setattr(self, event_name, event_term)


@configclass
class JointPositionXarmUmiLiberoEnvCfg(JointPositionLiberoEnvCfg):
    """Libero env with xArm7 + UMI gripper. Replay uses joint position control."""

    def __post_init__(self):
        super().__post_init__()

        # Replace with xarm_umi robot and xarm-specific config
        self.events = EventCfgXarmUmi()
        self.scene.robot = XARM_UMI_LIBERO_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        # 默认使用 xarm_umi.py 中的 init_state（便于统一调基座）。
        # 如需沿用任务 JSON 中的 robot_base_pos/ori，可设置环境变量：
        # XARM_USE_TASK_ROBOT_BASE=True
        use_task_robot_base = os.getenv("XARM_USE_TASK_ROBOT_BASE", "False").lower() in ["true", "1", "t"]
        if use_task_robot_base:
            self.scene.robot.init_state.pos = self.libero_config.robot_base_pos
            self.scene.robot.init_state.rot = self.libero_config.robot_base_ori

        self.actions.arm_action = mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"],
            scale=1.0,
            use_default_offset=False,
        )
        self.actions.gripper_action = mdp.AbsBinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=list(XARM_UMI_GRIPPER_DRIVEN_JOINT_NAMES),
            threshold=0.5,
            open_command_expr=XARM_UMI_GRIPPER_DRIVEN_OPEN_COMMAND_EXPR,
            close_command_expr=XARM_UMI_GRIPPER_DRIVEN_CLOSE_COMMAND_EXPR,
        )

        self.gripper_joint_names = list(XARM_UMI_GRIPPER_PHYSICAL_JOINT_NAMES)
        # Legacy field name: ForcePositionAction uses this as the numeric upper bound.
        self.gripper_open_val = XARM_UMI_GRIPPER_MAX_VAL
        self.gripper_threshold = 0.01

        # Policy obs: use xarm arm joint pos (strictly for xarm_umi)
        self.observations.policy.arm_joint_pos = ObsTerm(func=mdp.xarm_arm_joint_pos)

        # Finger prim for contact grasp: xarm_umi has right_grip_1, left_grip_1
        for obj in self.libero_config.obj_of_interest:
            name = f"contact_grasp_{obj}"
            if hasattr(self.scene, name):
                old_cfg = getattr(self.scene, name)
                setattr(
                    self.scene,
                    name,
                    ContactSensorCfg(
                        prim_path="{ENV_REGEX_NS}/Robot/tacumi_from_dae/.*tactile_pad",
                        update_period=old_cfg.update_period,
                        history_length=old_cfg.history_length,
                        debug_vis=old_cfg.debug_vis,
                        filter_prim_paths_expr=old_cfg.filter_prim_paths_expr,
                    ),
                )

        self.marker_cfg = FRAME_MARKER_CFG.copy()
        self.marker_cfg.markers["frame"].scale = (0.02, 0.02, 0.02)
        self.marker_cfg.prim_path = "/Visuals/FrameTransformer"

        # ee_frame: 机身基座 link_base -> link7 + offset (TCP = midpoint of left/right xense pads)
        # debug_vis=True 用 Isaac Lab 自带的 frame marker 显示 EEF 坐标轴箭头
        self.scene.ee_frame = FrameTransformerCfg(
            prim_path=XARM_UMI_FRAME_SOURCE_PRIM_PATH,
            debug_vis=True,
            visualizer_cfg=self.marker_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/Robot/{XARM_UMI_WRIST_LINK_NAME}",
                    name="end_effector",
                    offset=OffsetCfg(pos=XARM_UMI_EEF_OFFSET_FROM_LINK7),
                ),
            ],
        )
        self.scene.left_gripper_frame = FrameTransformerCfg(
            prim_path=XARM_UMI_FRAME_SOURCE_PRIM_PATH,
            debug_vis=False,
            visualizer_cfg=self.marker_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/tacumi_from_dae/left_tactile_pad",
                    name="left_gripper",
                    offset=OffsetCfg(pos=[0.0, 0.0, 0.0]),
                ),
            ],
        )
        self.scene.right_gripper_frame = FrameTransformerCfg(
            prim_path=XARM_UMI_FRAME_SOURCE_PRIM_PATH,
            debug_vis=False,
            visualizer_cfg=self.marker_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/tacumi_from_dae/right_tactile_pad",
                    name="right_gripper",
                    offset=OffsetCfg(pos=[0.0, 0.0, 0.0]),
                ),
            ],
        )


@configclass
class JointPositionXarmUmiLiberoCameraEnvCfg(JointPositionXarmUmiLiberoEnvCfg):
    """xarm_umi Libero with cameras (replay and teleop)."""

    def __post_init__(self):
        super().__post_init__()
        # Cameras: mount on wrist (link7) for eye_in_hand; reuse parent agentview logic by re-calling camera setup
        import isaaclab.sim as sim_utils
        from isaaclab.sensors import TiledCameraCfg
        self.scene.eye_in_hand_cam = TiledCameraCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Robot/{XARM_UMI_WRIST_LINK_NAME}/eye_in_hand_camera",
            update_period=0.05,
            height=512,
            width=512,
            data_types=["rgb", "distance_to_image_plane"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=9.77, focus_distance=400.0, horizontal_aperture=15.0, clipping_range=(0.001, 1.0e5)
            ),
            offset=TiledCameraCfg.OffsetCfg(pos=(0.25, 0.0, 0.0), rot=(0.1830, 0.6830, 0.6830, 0.1830), convention="opengl"),
        )
        if self.libero_config.workspace_name == "living_room_table":
            self.scene.agentview_cam = TiledCameraCfg(
                prim_path="{ENV_REGEX_NS}/agentview_camera",
                update_period=0.05,
                height=512,
                width=512,
                data_types=["rgb", "distance_to_image_plane"],
                spawn=sim_utils.PinholeCameraCfg(
                    focal_length=18.0, focus_distance=400.0, horizontal_aperture=15.0, clipping_range=(0.1, 1.9)
                ),
                offset=TiledCameraCfg.OffsetCfg(
                    pos=(0.6065773716836134, 0.0, 0.96),
                    rot=(0.6182166934013367, 0.3432307541370392, 0.3432314395904541, 0.6182177066802979),
                    convention="opengl",
                ),
            )
        elif self.libero_config.workspace_name == "kitchen_table" or self.libero_config.workspace_name == "table":
            self.scene.agentview_cam = TiledCameraCfg(
                prim_path="{ENV_REGEX_NS}/agentview_camera",
                update_period=0.05,
                height=512,
                width=512,
                data_types=["rgb", "distance_to_image_plane"],
                spawn=sim_utils.PinholeCameraCfg(
                    focal_length=18.0, focus_distance=400.0, horizontal_aperture=15.0, clipping_range=(0.1, 1.9)
                ),
                offset=TiledCameraCfg.OffsetCfg(
                    pos=(0.6586131746834771, 0.0, 1.6103500240372423),
                    rot=(0.6380177736282349, 0.3048497438430786, 0.30484986305236816, 0.6380177736282349),
                    convention="opengl",
                ),
            )
        elif self.libero_config.workspace_name == "floor":
            self.scene.agentview_cam = TiledCameraCfg(
                prim_path="{ENV_REGEX_NS}/agentview_camera",
                update_period=0.05,
                height=512,
                width=512,
                data_types=["rgb", "distance_to_image_plane"],
                spawn=sim_utils.PinholeCameraCfg(
                    focal_length=18.0, focus_distance=400.0, horizontal_aperture=15.0, clipping_range=(0.1, 1.9)
                ),
                offset=TiledCameraCfg.OffsetCfg(
                    pos=(0.8965773716836134, 5.216182733499864e-07, 0.65),
                    rot=(0.6182166934013367, 0.3432307541370392, 0.3432314395904541, 0.6182177066802979),
                    convention="opengl",
                ),
            )
        elif self.libero_config.workspace_name == "study_table":
            self.scene.agentview_cam = TiledCameraCfg(
                prim_path="{ENV_REGEX_NS}/agentview_camera",
                update_period=0.05,
                height=512,
                width=512,
                data_types=["rgb", "distance_to_image_plane"],
                spawn=sim_utils.PinholeCameraCfg(
                    focal_length=18.0, focus_distance=400.0, horizontal_aperture=15.0, clipping_range=(0.1, 1.9)
                ),
                offset=TiledCameraCfg.OffsetCfg(
                    pos=(0.4586131746834771, 0.0, 1.6103500240372423),
                    rot=(0.6380177736282349, 0.3048497438430786, 0.30484986305236816, 0.6380177736282349),
                    convention="opengl",
                ),
            )
        else:
            raise ValueError(
                f"Workspace type {self.libero_config.workspace_name} not supported for agentview camera setup."
            )
        self.rerender_on_reset = True
        self.teleop_camera_positions = [(1.0, 0, 1.2), (-0.2, -1.0, 1.2), (-0.25, 0, 2.3)]
        self.teleop_camera_rotations = [(90, 0, 90), (90, 0, 0), (0, 0, 90)]


@configclass
class IKXarmUmiLiberoCameraEnvCfg(JointPositionXarmUmiLiberoCameraEnvCfg):
    """xarm_umi Libero with IK control (for teleop / data collection)."""

    def __post_init__(self):
        super().__post_init__()
        use_relative_mode_env = os.getenv("USE_RELATIVE_MODE", "False")
        self.use_relative_mode = use_relative_mode_env.lower() in ["true", "1", "t"]

        self.actions.arm_action = DifferentialInverseKinematicsActionCfg(
            asset_name="robot",
            joint_names=list(XARM_UMI_ARM_JOINT_NAMES),
            body_name=XARM_UMI_WRIST_LINK_NAME,
            controller=DifferentialIKControllerCfg(
                command_type="pose",
                use_relative_mode=self.use_relative_mode,
                ik_method="dls",
            ),
            scale=1.0,
            body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=XARM_UMI_EEF_OFFSET_FROM_LINK7),
        )
        if self.use_relative_mode:
            self.actions.gripper_action = mdp.BinaryJointPositionActionCfg(
                asset_name="robot",
                joint_names=list(XARM_UMI_GRIPPER_DRIVEN_JOINT_NAMES),
                open_command_expr=XARM_UMI_GRIPPER_DRIVEN_OPEN_COMMAND_EXPR,
                close_command_expr=XARM_UMI_GRIPPER_DRIVEN_CLOSE_COMMAND_EXPR,
            )
