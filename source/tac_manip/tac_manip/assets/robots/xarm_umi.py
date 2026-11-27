# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the xArm7 + UMI gripper robot (xarm_umi).

The following configurations are available:

* :obj:`XARM_UMI_LIBERO_HIGH_PD_CFG`: xArm7 with UMI gripper, stiffer PD control for LIBERO task.
* :obj:`XARM_UMI_LIBERO_HIGH_PD_WITH_XENSE_CFG`: Same with UMI XENSE tactile sensors; uses the same
  USD at Robots/xarm_umi/xarm_umi.usd (robot and sensors in one file; prims: left_tactile_camera_link, right_tactile_camera_link, left_tactile_pad, right_tactile_pad).

URDF: xarm_umi_description/urdf/xarm_umi.urdf
- Base: link_base（固定座）；Arm: joint1..joint7（revolute，连杆 link1..link7）
- Gripper: right_gripper_joint, left_gripper_joint (prismatic; driven target 0=open, 0.045=close)
- Passive: gear_joint (revolute, linked/mimic-like behavior)
"""

# EEF/TCP offset from link7 to the midpoint of left_tactile_pad and right_tactile_pad (in link7 frame).
# Used so that eef_pose and IK target the center between the two XENSE pads. Tune from your USD if needed.
XARM_UMI_EEF_OFFSET_FROM_LINK7 = [0.0, 0.0, 0.232]  #0.195

# FrameTransformer 的 source 必须是 PhysX RigidBody（见 Isaac Lab FrameTransformer 限制）。
# pxr：/UF_ROBOT/world 有 RigidBodyAPI；/UF_ROBOT/world/link_base 仅为 Xform，不能用作 source。
# 不要用 link1：link1 随 joint1 转动，若作「基座」则 eef_pose_in_base_frame 等会随关节旋转而错。
# 挂到场景后：固定系用 Robot 下的 world 刚体。
XARM_UMI_FRAME_SOURCE_PRIM_PATH = "{ENV_REGEX_NS}/Robot/world"

# 腕部 / IK 末端连杆（URDF link7；与 PhysX 刚体名一致）
XARM_UMI_WRIST_LINK_NAME = "link7"

# 机械臂 + 平行夹爪关节名（PhysX；9D 位姿控制顺序 = 7 臂 + 2 指，不含 gear_joint）
XARM_UMI_ARM_JOINT_NAMES: tuple[str, ...] = tuple(f"joint{i}" for i in range(1, 8))
XARM_UMI_GRIPPER_PHYSICAL_JOINT_NAMES: tuple[str, ...] = ("right_gripper_joint", "left_gripper_joint")
XARM_UMI_JOINT_NAME_ORDER_9D: tuple[str, ...] = (
    XARM_UMI_ARM_JOINT_NAMES + XARM_UMI_GRIPPER_PHYSICAL_JOINT_NAMES
)

# 右指是唯一主动 prismatic 关节；左指由 USD Mimic Joint 强制镜像。
# 当前 USD 资产的实际物理方向：主动关节 target 0 张开，向 0.045 运动时闭合。
# MAX_VAL 单独保留给 Hybrid/force-position 控制器作为数值限幅上界，不能用 OPEN_VAL 代替。
XARM_UMI_GRIPPER_OPEN_VAL = 0.0
XARM_UMI_GRIPPER_CLOSE_VAL = 0.045
XARM_UMI_GRIPPER_MAX_VAL = 0.045
XARM_UMI_GRIPPER_DRIVEN_JOINT_NAMES: tuple[str, ...] = ("right_gripper_joint",)
XARM_UMI_GRIPPER_DRIVEN_OPEN_COMMAND_EXPR = {"right_gripper_joint": XARM_UMI_GRIPPER_OPEN_VAL}
XARM_UMI_GRIPPER_DRIVEN_CLOSE_COMMAND_EXPR = {"right_gripper_joint": XARM_UMI_GRIPPER_CLOSE_VAL}

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
import isaaclab.sim as sim_utils

from tac_manip.assets import ASSETS_DATA_DIR

##
# Configuration
##
# 2026-10-26：joint1..joint7 统一共用一组 PD，后续仅修改这里两项。
# 原始 PD：joint1..3 为 7750/960，joint4..7 为 7750/965。
# 2026-10-27：Force E/D 仿真对照后降低 D，减小轨迹跟踪滞后；七关节仍统一配置。
XARM_UMI_ARM_STIFFNESS = 7750.0
XARM_UMI_ARM_DAMPING = 480.0

#[-0.900002, -23.600017, 0.20002, 3.399989, -180.00002, 62.699975, 180.00002]
# Default arm pose for Libero (neutral); joint limits must match xarm_umi.usd
XARM_UMI_LIBERO_DEFAULT_JOINT_POS = {
    'joint1': -0.900002/57.3,
    'joint2': -23.600017/57.3,
    'joint3': 0.20002/57.3,
    'joint4': 3.399989/57.3,
    'joint5': -180.00002/57.3,
    'joint6': 62.699975/57.3,
    'joint7': 180.00002/57.3,
    'gear_joint': 0.0,
    'right_gripper_joint': 0.0,  # open
    'left_gripper_joint': 0.0,   # open
}

XARM_UMI_LIBERO_HIGH_PD_CFG = ArticulationCfg(
    articulation_root_prim_path='/root_joint',
    spawn=sim_utils.UsdFileCfg(
        usd_path=f'{ASSETS_DATA_DIR}/Robots/xarm_umi/xarm_umi.usd',
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=True,
        ),
        # articulation_props=sim_utils.ArticulationRootPropertiesCfg(
        #     enabled_self_collisions=False,
        # ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(-0.5, -0.00, 0.728),  # same base as Franka for libero_living_room_tabletop
        joint_pos=XARM_UMI_LIBERO_DEFAULT_JOINT_POS,
    ),
    actuators={
        'xarm_shoulder': ImplicitActuatorCfg(
            joint_names_expr=['joint1', 'joint2', 'joint3'],
            effort_limit_sim=500.0,
            velocity_limit_sim=3.14,
            stiffness=XARM_UMI_ARM_STIFFNESS,
            damping=XARM_UMI_ARM_DAMPING,
        ),
        'xarm_forearm': ImplicitActuatorCfg(
            joint_names_expr=['joint4', 'joint5'],
            effort_limit_sim=500.0,
            velocity_limit_sim=3.14,
            stiffness=XARM_UMI_ARM_STIFFNESS,
            damping=XARM_UMI_ARM_DAMPING,
        ),
        'xarm_hand': ImplicitActuatorCfg(
            joint_names_expr=['joint6', 'joint7'],
            effort_limit_sim=300.0,
            velocity_limit_sim=3.14,
            stiffness=XARM_UMI_ARM_STIFFNESS,
            damping=XARM_UMI_ARM_DAMPING,
        ),
        # Keep gear_joint passive but mark it as configured to avoid actuator-count mismatch warnings.
        'xarm_gear_passive': ImplicitActuatorCfg(
            joint_names_expr=['gear_joint'],
            effort_limit_sim=0.0,
            velocity_limit_sim=1.0,
            stiffness=0.0,
            damping=0.0,
            friction=0.0,
        ),
        'xarm_gripper': ImplicitActuatorCfg(
            joint_names_expr=list(XARM_UMI_GRIPPER_DRIVEN_JOINT_NAMES),
            effort_limit_sim=500.0,
            velocity_limit_sim=500.0,
            # 2026-10-26：夹爪恢复 1500/150；前一组测试值为 1250/125。
            stiffness=1500.0,
            damping=150.0,
        ),
        'xarm_gripper_mimic': ImplicitActuatorCfg(
            joint_names_expr=['left_gripper_joint'],
            effort_limit_sim=0.0,
            velocity_limit_sim=200.0,
            stiffness=0.0,
            damping=0.0,
        ),
    },
)
"""xArm7 + UMI gripper for LIBERO, high PD gains for replay."""

# Tactile variant: same USD as default (robot + UMI XENSE sensors in one file at xarm_umi/xarm_umi.usd).
XARM_UMI_XENSE_USD_PATH = f'{ASSETS_DATA_DIR}/Robots/xarm_umi/xarm_umi.usd'

XARM_UMI_LIBERO_HIGH_PD_WITH_XENSE_CFG = XARM_UMI_LIBERO_HIGH_PD_CFG.copy()
XARM_UMI_LIBERO_HIGH_PD_WITH_XENSE_CFG.spawn.usd_path = XARM_UMI_XENSE_USD_PATH
