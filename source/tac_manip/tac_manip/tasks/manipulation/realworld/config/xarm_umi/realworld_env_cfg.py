"""Independent realworld task configs for xarm_umi tactile environments."""

import json
import os
from dataclasses import MISSING

import numpy as np
import torch
import isaaclab.sim as sim_utils
from isaaclab.utils.math import subtract_frame_transforms
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObject, RigidObjectCfg
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, FrameTransformerCfg, TiledCameraCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.sim.schemas.schemas_cfg import CollisionPropertiesCfg, RigidBodyPropertiesCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.manipulation.stack.mdp import franka_stack_events
from tac_manip.assets import (
    XARM_UMI_LIBERO_HIGH_PD_WITH_XENSE_CFG,
    ASSETS_DATA_DIR,
    resolve_xense_tactile_backend_cfg,
)
from tac_manip.assets.robots.xarm_umi import (
    XARM_UMI_ARM_JOINT_NAMES,
    XARM_UMI_EEF_OFFSET_FROM_LINK7,
    XARM_UMI_FRAME_SOURCE_PRIM_PATH,
    XARM_UMI_GRIPPER_DRIVEN_CLOSE_COMMAND_EXPR,
    XARM_UMI_GRIPPER_DRIVEN_JOINT_NAMES,
    XARM_UMI_GRIPPER_DRIVEN_OPEN_COMMAND_EXPR,
    XARM_UMI_GRIPPER_MAX_VAL,
    XARM_UMI_GRIPPER_PHYSICAL_JOINT_NAMES,
    XARM_UMI_LIBERO_DEFAULT_JOINT_POS,
    XARM_UMI_WRIST_LINK_NAME,
)
from tac_manip.core.sensors import GripperContactSensorCfg
from tac_manip.core.sensors.tacex.xense_force import MODEL_BY_LABEL
from tac_manip.core.sensors.tacex.xense_sensor import xense_optical_frame_offset_from_pad
from tac_manip.tasks.manipulation.realworld import mdp
from tac_manip.tasks.manipulation.realworld.tube_renderer import TubeCamera
from tac_manip.tasks.manipulation.libero import mdp as libero_mdp

from isaaclab.markers.config import FRAME_MARKER_CFG  # isort: skip


@configclass
class RealWorldTaskConfig:
    """Configuration loader for the realworld task suite."""

    config_dir: str = os.getenv(
        "REALWORLD_CONFIG_DIR",
        os.path.abspath("benchmarks/datasets/realworld/config"),
    )
    assets_dir: str = os.getenv(
        "REALWORLD_ASSETS_DATA_DIR",
        os.path.abspath("assets/USD"),
    )

    def __post_init__(self):
        self.task_suite = os.getenv("REALWORLD_TASK_SUITE", os.getenv("TASK_SUITE", "gentle_grasp"))
        self.task_id = os.getenv("REALWORLD_TASK_ID", os.getenv("TASK_ID", "3" if self.task_suite == "real_plus" else "0"))
        task_suite_info_file = os.path.join(self.config_dir, f"{self.task_suite}.json")
        with open(task_suite_info_file, encoding="utf-8") as file:
            task_suite_info = json.load(file)
            task = next(
                (row for row in task_suite_info["tasks"] if int(row["task_id"]) == int(self.task_id)),
                None,
            )
            if task is None:
                raise ValueError(f"Unknown task ID {self.task_id} in realworld suite {self.task_suite!r}.")
            self.task_info = {**task_suite_info.get("scene", {}), **task}
            self.is_tube = self.task_suite == "real_plus" and task["task_name"] == "insert_tube"
            if self.is_tube:
                # Normal USD directories may contain no tube assets. Use one complete set.
                def has_tube_assets(root):
                    return all(any(os.path.isfile(os.path.join(root, name, name + ext))
                                   for ext in (".usda", ".usdc", ".usd"))
                               for name in ("Tube", "Rack"))

                fallback = os.path.abspath("assets/real_plus")
                if not has_tube_assets(self.assets_dir) and has_tube_assets(fallback):
                    self.assets_dir = fallback
            if self.task_suite == "real_plus" and not self.is_tube:
                raise ValueError(f"real_plus task {self.task_id} has no Taco simulation scene.")
            self.workspace_name = self.task_info["workspace_name"]
            self.fixtures = self.task_info.get("fixtures", {})
            self.objects = self.task_info.get("objects", {})
            self.regions = self.task_info.get("regions", {})
            self.obj_of_interest = self.task_info.get("obj_of_interest", [])
            self.targets = self.task_info.get("targets", [])
            self.goals = self.task_info.get("goals", [])
            self.robot_base_pos = self.task_info["robot_base_pos"]
            self.robot_base_ori = self.task_info["robot_base_ori"]
            self.tactile_targets = self.task_info.get("tactile_targets", self.obj_of_interest)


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

# Third-person TiledCamera extrinsics (world / env frame); must stay in sync with ``scene.agentview_cam`` offset below.
REALWORLD_AGENTVIEW_CAM_POS = (0.6993271747, 0.0, 1.570178)
REALWORLD_AGENTVIEW_CAM_ROT_WXYZ = (
    0.6380177209,
    0.3048497319,
    0.3048498319,
    0.6380177183,
)


def _rotate_vector_by_quat_wxyz(v: np.ndarray, q_wxyz: np.ndarray) -> np.ndarray:
    """Rotate vector ``v`` by unit quaternion ``q`` (w, x, y, z)."""
    w, x, y, z = (float(t) for t in q_wxyz)
    qv = np.array([x, y, z], dtype=np.float64)
    t = 2.0 * np.cross(qv, v)
    return v + w * t + np.cross(qv, t)


def _viewer_eye_lookat_align_agentview(
    cam_pos: tuple[float, float, float],
    cam_quat_wxyz: tuple[float, float, float, float],
    *,
    focus_distance: float = 0.85,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Isaac viewport eye/lookat matching ``agentview_cam`` (OpenGL camera looks along local -Z)."""
    eye = np.asarray(cam_pos, dtype=np.float64)
    q = np.asarray(cam_quat_wxyz, dtype=np.float64)
    forward_w = _rotate_vector_by_quat_wxyz(np.array([0.0, 0.0, -1.0], dtype=np.float64), q)
    n = float(np.linalg.norm(forward_w))
    if n > 1e-9:
        forward_w /= n
    lookat = eye + float(focus_distance) * forward_w
    return tuple(float(x) for x in eye), tuple(float(x) for x in lookat)


def _get_primitive_shape_cfg(
    obj_type: str,
    obj_cfg: dict,
    object_properties: RigidBodyPropertiesCfg,
    activate_contact_sensors: bool = False,
):
    """Build a simple rigid primitive from JSON task config."""

    primitive_types = {
        "box",
        "cuboid",
        "debug_cuboid",
        "rectangular_prism",
        "cylinder",
        "debug_cylinder",
    }
    if obj_type not in primitive_types:
        return None

    color = tuple(float(v) for v in obj_cfg.get("color", [0.15, 0.45, 0.9]))
    mass = float(obj_cfg.get("mass", 0.08))
    common_kwargs = {
        "rigid_props": object_properties,
        "mass_props": sim_utils.MassPropertiesCfg(mass=mass),
        "collision_props": sim_utils.CollisionPropertiesCfg(
            contact_offset=float(obj_cfg.get("contact_offset", 0.002)),
            rest_offset=float(obj_cfg.get("rest_offset", 0.0)),
        ),
        "activate_contact_sensors": activate_contact_sensors,
        "visual_material": sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=0.65),
    }

    if obj_type in {"box", "cuboid", "debug_cuboid", "rectangular_prism"}:
        size = tuple(float(v) for v in obj_cfg.get("size", [0.055, 0.045, 0.12]))
        return sim_utils.CuboidCfg(size=size, **common_kwargs)

    radius = float(obj_cfg.get("radius", 0.032))
    height = float(obj_cfg.get("height", 0.12))
    axis = str(obj_cfg.get("axis", "Z")).upper()
    return sim_utils.CylinderCfg(radius=radius, height=height, axis=axis, **common_kwargs)


@configclass
class EventCfgXarmUmi:
    """Reset/randomization events for xarm_umi in realworld tasks."""

    init_xarm_umi_arm_pose = EventTerm(
        func=franka_stack_events.set_default_joint_pose,
        mode="reset",
        params={"default_pose": XARM_UMI_DEFAULT_POSE_LIST},
    )
    reset_all = None

    def __post_init__(self):
        task_config = RealWorldTaskConfig()
        self.reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
        self.randomize_light = None
        randomize_light = os.getenv("REALWORLD_RANDOMIZE_LIGHT", "0").lower() in {"1", "true", "yes", "on"}
        if randomize_light:
            self.randomize_light = EventTerm(
                func=mdp.randomize_domelight_color_intensity,
                mode="reset",
                params={
                    "intensity_range": (200.0, 700.0),
                    "base_color": (1.0, 1.0, 1.0),
                    "asset_cfg": SceneEntityCfg("fill_light"),
                },
            )
        for obj_name, obj_cfg in task_config.objects.items():
            if obj_cfg["type"] == "Rack":
                continue  # the glued base is spawned at the mounting pose
            init_region_name = obj_cfg.get("initial_region")
            if not init_region_name or init_region_name not in task_config.regions:
                continue
            setattr(
                self,
                f"init_{obj_name}_pose",
                EventTerm(
                    func=franka_stack_events.randomize_object_pose,
                    mode="reset",
                    params={
                        "pose_range": task_config.regions[init_region_name]["pose_range"],
                        "asset_cfgs": [SceneEntityCfg(obj_name)],
                    },
                ),
            )


@configclass
class RealWorldTableSceneCfg(InteractiveSceneCfg):
    """Realworld table scene with a robot and optional task objects."""

    robot: ArticulationCfg = MISSING
    ee_frame: FrameTransformerCfg = MISSING

    light = AssetBaseCfg(
        prim_path="/World/light",
        # Directional light (sun-like), independent of local position.
        # Tilt light direction 10 deg toward +X, then 5 deg toward +Y.
        init_state=AssetBaseCfg.InitialStateCfg(rot=(0.9952465, 0.0434534, -0.0870728, -0.0038017)),
        spawn=sim_utils.DistantLightCfg(color=(0.3, 0.3, 0.3), intensity=1500.0, angle=12.0),
    )
    fill_light = AssetBaseCfg(
        prim_path="/World/fill_light",
        # White dome fill light: lift dark regions without replacing key-light shadows.
        spawn=sim_utils.DomeLightCfg(
            color=(1.0, 1.0, 1.0),
            intensity=250.0,
            visible_in_primary_ray=True,
        ),
    )

   #billbord_size = (1.2, 1.6, 0.018)  # 160cm x 120cm x 1.8cm
    # backdrop = AssetBaseCfg(
    #     prim_path="{ENV_REGEX_NS}/Backdrop",
    #     init_state=AssetBaseCfg.InitialStateCfg(
    #         pos=(-1.0, 0.0, 1.0),           # 先放到桌子对面，按画面再微调
    #         #rot=(0.7071, 0.0, 0.0, 0.7071) # 让平面竖起来
    #     ),
    #     spawn=sim_utils.CuboidCfg(
    #         size=(1.2, 1.6, 0.018) ,
    #         collision_props=CollisionPropertiesCfg(),
    #         visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 1.0, 1.0), roughness=0.6),
    #     ),
    # )


    def __post_init__(self):
        # The visible RealWorld Cuboid is the sole table collider.  It also
        # receives RTX shadows; the RealArmless wrapper has no TableCollision.
        if os.getenv("REALWORLD_EXTERNAL_SCENE_OWNS_TABLE_COLLISION", "False").lower() in {"true", "1", "t"}:
            return
        table_size = (1.2, 1.6, 0.018)  # 160cm x 120cm x 1.8cm
        table_top_height = 0.709
        self.table = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Table",
            # Keep tabletop at roughly the same height as before.
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, table_top_height - table_size[2] * 0.5)),
            spawn=sim_utils.CuboidCfg(
                size=table_size,
                collision_props=CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 1.0, 1.0), roughness=0.6),
            ),
        )


@configclass
class ActionsCfg:
    arm_action: mdp.JointPositionActionCfg = MISSING
    gripper_action: mdp.BinaryJointPositionActionCfg = MISSING


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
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
                "history_length": 1,
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    def __post_init__(self):
        self.policy = ObservationsCfg.PolicyCfg()


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    def __post_init__(self):
        task_config = RealWorldTaskConfig()
        self.success = DoneTerm(
            func=mdp.realworld_goals_reached,
            params={
                "goals": task_config.goals,
                "objects": task_config.objects,
                "regions": task_config.regions,
            },
        )


@configclass
class JointPositionTactileXarmUmiRealWorldCameraEnvCfg(ManagerBasedRLEnvCfg):
    """Realworld xarm_umi tactile env (joint + binary gripper baseline)."""

    scene: RealWorldTableSceneCfg = RealWorldTableSceneCfg(num_envs=4096, env_spacing=2.0, replicate_physics=False)
    actions: ActionsCfg = ActionsCfg()
    commands = None
    rewards = None
    events = None
    curriculum = None

    def __post_init__(self):
        self.realworld_config = RealWorldTaskConfig()
        self.events = EventCfgXarmUmi()
        self.observations = ObservationsCfg()
        self.terminations = TerminationsCfg()

        # Default to the user-aligned lab0903 armless scan.  Keep an explicit
        # environment override so legacy/custom external scenes remain usable.
        default_visual_scene_usd = (
            f"{ASSETS_DATA_DIR}/Scenes/RealArmless/lab0903/real_armless_lab0903.usda"
        )

        # Preserve the established RealWorld robot/table/object world frame.
        # The RealArmless wrapper is registered into this frame, rather than
        # moving the robot or task assets into the scan coordinate system.
        self.scene.robot = XARM_UMI_LIBERO_HIGH_PD_WITH_XENSE_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        use_task_robot_base = os.getenv("XARM_USE_TASK_ROBOT_BASE", "False").lower() in ["true", "1", "t"]
        if use_task_robot_base:
            self.scene.robot.init_state.pos = self.realworld_config.robot_base_pos
            self.scene.robot.init_state.rot = self.realworld_config.robot_base_ori

        _tactile_backend = os.environ.get("TACTILE_BACKEND", "xensim").strip().lower()
        _align_pad = _tactile_backend == "xensim"
        _agentview_cam_rot = REALWORLD_AGENTVIEW_CAM_ROT_WXYZ
        _eye_in_hand_cam_rot = (0.15304593, 0.69034552, 0.69034552, 0.15304593)
        _wrist_focal_mm = 16.916710437
        # Tube replay follows the original 4090 offline renderer (wide + wrist).
        # Keep the previous real-camera landmark fit available as an explicit option.
        _profile = os.getenv("REALWORLD_RGB_PROFILE", "recorded" if _align_pad else "default")
        _agentview_focal_mm = 16.916710437
        if self.realworld_config.is_tube:
            if _profile == "landmarks":
                _agentview_cam_rot = (0.644272879, 0.261598772, 0.312965994, 0.646939584)
                _eye_in_hand_cam_rot = (0.155763532, 0.665535587, 0.714575535, 0.148935924)
                _wrist_focal_mm = 16.0708749
            else:
                # 18 mm aperture, horizontal FOV = 56.03 degrees.
                _agentview_focal_mm = 16.9158530834224
        elif self.realworld_config.task_suite == "pick_and_place" and _profile == "recorded":
            _agentview_cam_rot = (0.637404708, 0.277816618, 0.318232511, 0.644407661)
            _eye_in_hand_cam_rot = (0.128837459, 0.674330267, 0.706561383, 0.171611807)
            _wrist_focal_mm = 16.4092091

        _viewer_eye, _viewer_look = _viewer_eye_lookat_align_agentview(
            REALWORLD_AGENTVIEW_CAM_POS,
            _agentview_cam_rot,
        )
        self.viewer.origin_type = "world"
        self.viewer.asset_name = None
        self.viewer.eye = _viewer_eye
        self.viewer.lookat = _viewer_look

        # The RealArmless wrapper cancels the outer T505 transform and maps
        # the Gaussian scan into the unchanged RealWorld task world frame.
        visual_scene_usd = os.getenv("REALWORLD_VISUAL_SCENE_USD", default_visual_scene_usd)
        if not os.path.exists(visual_scene_usd):
            raise FileNotFoundError(
                f"Visual scene USD not found: {visual_scene_usd}. "
                "Set REALWORLD_VISUAL_SCENE_USD to a valid path."
            )
        self.scene.external_visual_scene = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/ExternalVisualScene",
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=(-2.55, -1.1, 1.8),
                # Rotate external scan scene to lie flat without upside-down flip.
                rot=(0.5, 0.5, -0.5, -0.5),
            ),
            spawn=UsdFileCfg(
                usd_path=visual_scene_usd,
            ),
        )

        # External augmentation configs still use the historical gentle-grasp scene IDs.
        legacy_backdrop = (
            self.realworld_config.task_suite == "gentle_grasp"
            and int(self.realworld_config.task_id) in (1, 5, 6)
        )
        if self.realworld_config.task_info.get("black_backdrop", legacy_backdrop):
            self.scene.backdrop = AssetBaseCfg(
                prim_path="{ENV_REGEX_NS}/GentleGraspBackdrop",
                init_state=AssetBaseCfg.InitialStateCfg(pos=(-1, -1.35, 1.08), rot=(1.0, 0.0, 0.0, 0.0)),
                spawn=sim_utils.CuboidCfg(
                    size=(0.08, 6.2, 2.85),
                    collision_props=None,
                    rigid_props=None,
                    mass_props=None,
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=(0.02, 0.02, 0.02),
                        roughness=0.95,
                    ),
                ),
            )

        self.actions.arm_action = mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=list(XARM_UMI_ARM_JOINT_NAMES),
            scale=1.0,
            use_default_offset=False,
        )
        self.actions.gripper_action = mdp.BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=list(XARM_UMI_GRIPPER_DRIVEN_JOINT_NAMES),
            open_command_expr=XARM_UMI_GRIPPER_DRIVEN_OPEN_COMMAND_EXPR,
            close_command_expr=XARM_UMI_GRIPPER_DRIVEN_CLOSE_COMMAND_EXPR,
        )

        object_properties = RigidBodyPropertiesCfg(
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=1,
            max_angular_velocity=1000.0,
            max_linear_velocity=1000.0,
            max_depenetration_velocity=5.0,
            disable_gravity=False,
        )

        for obj_name, obj in self.realworld_config.objects.items():
            obj_type = obj["type"]
            rigid = object_properties.replace(**obj.get("rigid_body", {}))
            primitive_spawn = _get_primitive_shape_cfg(
                obj_type=obj_type,
                obj_cfg=obj,
                object_properties=rigid,
                activate_contact_sensors=(obj_name in self.realworld_config.targets),
            )
            if primitive_spawn is not None:
                setattr(
                    self.scene,
                    obj_name,
                    RigidObjectCfg(
                        prim_path="{ENV_REGEX_NS}/" + obj_name,
                        init_state=RigidObjectCfg.InitialStateCfg(),
                        spawn=primitive_spawn,
                    ),
                )
            else:
                asset_dir = f"{self.realworld_config.assets_dir}/{obj_type}"
                usd_candidates = [
                    f"{asset_dir}/{obj_type}.usda",
                    f"{asset_dir}/{obj_type}.usdc",
                    f"{asset_dir}/{obj_type}.usd",
                ]
                usd_path = next((p for p in usd_candidates if os.path.exists(p)), None)
                if usd_path is None:
                    raise FileNotFoundError(
                        f"Cannot find USD asset for object type '{obj_type}'. Tried: {usd_candidates}"
                    )
                if obj_type == "Rack":
                    self._configure_rack(obj, usd_path)
                    continue
                setattr(
                    self.scene,
                    obj_name,
                    RigidObjectCfg(
                        prim_path="{ENV_REGEX_NS}/" + obj_name,
                        init_state=RigidObjectCfg.InitialStateCfg(),
                        spawn=UsdFileCfg(
                            usd_path=usd_path,
                            activate_contact_sensors=(obj_name in self.realworld_config.targets),
                            scale=obj["scale"],
                            rigid_props=rigid,
                        ),
                    ),
                )

        self.marker_cfg = FRAME_MARKER_CFG.copy()
        self.marker_cfg.markers["frame"].scale = (0.02, 0.02, 0.02)
        self.marker_cfg.prim_path = "/Visuals/FrameTransformer"

        # 力觉/接触仍在 pad 原点；光学相机位姿 = pad + xense_sensor 中 LEFT/RIGHT_CAMERA_PROFILE 的 offset（与传感器内相机 spawn 一致）
        _opt_axes_scale = (0.02, 0.02, 0.02)
        self.realworld_left_xense_optical_cfg = FRAME_MARKER_CFG.copy()
        self.realworld_left_xense_optical_cfg.markers["frame"].scale = _opt_axes_scale
        self.realworld_left_xense_optical_cfg.prim_path = "/Visuals/RealWorld_left_xense_optical"
        self.realworld_right_xense_optical_cfg = FRAME_MARKER_CFG.copy()
        self.realworld_right_xense_optical_cfg.markers["frame"].scale = _opt_axes_scale
        self.realworld_right_xense_optical_cfg.prim_path = "/Visuals/RealWorld_right_xense_optical"

        _rgbd_cam_axes_scale = (0.025, 0.025, 0.025)
        self.realworld_eye_in_hand_cam_marker_cfg = FRAME_MARKER_CFG.copy()
        self.realworld_eye_in_hand_cam_marker_cfg.markers["frame"].scale = _rgbd_cam_axes_scale
        self.realworld_eye_in_hand_cam_marker_cfg.prim_path = "/Visuals/RealWorld_eye_in_hand_camera"
        self.realworld_agentview_cam_marker_cfg = FRAME_MARKER_CFG.copy()
        self.realworld_agentview_cam_marker_cfg.markers["frame"].scale = _rgbd_cam_axes_scale
        self.realworld_agentview_cam_marker_cfg.prim_path = "/Visuals/RealWorld_agentview_camera"

        self.scene.ee_frame = FrameTransformerCfg(
            prim_path=XARM_UMI_FRAME_SOURCE_PRIM_PATH,
            debug_vis=False,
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
        self.scene.left_xense_camera_frame = FrameTransformerCfg(
            prim_path=XARM_UMI_FRAME_SOURCE_PRIM_PATH,
            debug_vis=False,
            visualizer_cfg=self.realworld_left_xense_optical_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/tacumi_from_dae/left_tactile_pad",
                    name="left_xense_optical",
                    offset=xense_optical_frame_offset_from_pad("left", align_pad_collision=_align_pad),
                ),
            ],
        )
        self.scene.right_xense_camera_frame = FrameTransformerCfg(
            prim_path=XARM_UMI_FRAME_SOURCE_PRIM_PATH,
            debug_vis=False,
            visualizer_cfg=self.realworld_right_xense_optical_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/tacumi_from_dae/right_tactile_pad",
                    name="right_xense_optical",
                    offset=xense_optical_frame_offset_from_pad("right", align_pad_collision=_align_pad),
                ),
            ],
        )

        self.tactile_marker_0_cfg = FRAME_MARKER_CFG.copy()
        self.tactile_marker_0_cfg.markers["frame"].scale = (0.05, 0.05, 0.05)
        self.tactile_marker_0_cfg.prim_path = "/Visuals/FrameTransformer_gelpad_left"
        self.tactile_marker_1_cfg = self.tactile_marker_0_cfg.copy()
        self.tactile_marker_1_cfg.prim_path = "/Visuals/FrameTransformer_gelpad_right"

        # --- Tactile simulation backend selection ---
        _left_sensor_cfg, _right_sensor_cfg = resolve_xense_tactile_backend_cfg(_tactile_backend)
        # A physical force channel is independent of optical/FEM calibration.
        target = self.realworld_config.task_info.get("object_name")
        track_force = _tactile_backend == "xensim" or os.getenv("TACO_PAD_CONTACTS") == "1"
        if track_force and target in self.realworld_config.objects:
            for side in ("left", "right"):
                setattr(self.scene, "target_contact_" + side, ContactSensorCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/tacumi_from_dae/" + side + "_tactile_pad",
                    filter_prim_paths_expr=["{ENV_REGEX_NS}/" + target],
                    update_period=0.0, max_contact_data_count_per_prim=64,
                ))
            physical = ObsTerm(func=mdp.target_force_in_pad_frame)
            if _tactile_backend == "xensim":
                self.observations.policy.gripper_net_force = physical
            else:
                self.observations.policy.physx_target_contact = physical
            print(f"[PadForce] PhysX left/right contact + friction vs {target} (N)")
        if _tactile_backend == "xensim":
            if target not in self.realworld_config.objects:
                print("[PadForce] No named rigid target. Using the original normal-only PhysX contact observation.")
            print("[TactileBackend] Using XenSim for optical data. Raw FEM output is separate.")
            self.observations.policy.xensim_force_raw = ObsTerm(
                func=mdp.xensim_net_force_data, params={"sensor_name_list": ["xense_left", "xense_right"], "history_length": 1},
            )
        elif _tactile_backend == "taxim_fots":
            print("[TactileBackend] Using Taxim+FOTS backend.")

        self.scene.xense_left = _left_sensor_cfg.replace(
            align_pad_collision=_align_pad,
            prim_path="{ENV_REGEX_NS}/Robot/tacumi_from_dae/left_tactile_pad",
            debug_vis=False,
        )
        self.scene.xense_right = _right_sensor_cfg.replace(
            align_pad_collision=_align_pad,
            prim_path="{ENV_REGEX_NS}/Robot/tacumi_from_dae/right_tactile_pad",
            debug_vis=False,
        )

        # FrameTransformer is only required by FOTS marker motion sim.
        if _tactile_backend == "taxim_fots":
            self.scene.xense_left.marker_motion_sim_cfg.frame_transformer_cfg = FrameTransformerCfg(
                prim_path="{ENV_REGEX_NS}/Robot/tacumi_from_dae/left_tactile_pad",
                target_frames=[
                    FrameTransformerCfg.FrameCfg(prim_path="{ENV_REGEX_NS}/" + name)
                    for name in self.realworld_config.tactile_targets
                ],
                debug_vis=False,
                visualizer_cfg=self.tactile_marker_0_cfg,
            )
            self.scene.xense_right.marker_motion_sim_cfg.frame_transformer_cfg = FrameTransformerCfg(
                prim_path="{ENV_REGEX_NS}/Robot/tacumi_from_dae/right_tactile_pad",
                target_frames=[
                    FrameTransformerCfg.FrameCfg(prim_path="{ENV_REGEX_NS}/" + name)
                    for name in self.realworld_config.tactile_targets
                ],
                debug_vis=False,
                visualizer_cfg=self.tactile_marker_1_cfg,
            )

        self.scene.contact_gripper = GripperContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/tacumi_from_dae/.*tactile_pad",
            update_period=0.0,
            history_length=1,
            debug_vis=False,
            visualize_triaxial_forces=True,
            max_force=5.0,
            max_force_arrow_length=0.5,
            left_finger_offset=OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0)),
            right_finger_offset=OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0)),
        )

        # 腕部 / agentview 相机外参只维护一处：下方 tuple 同时用于 TiledCamera 与对应 FrameTransformer marker。
        _eye_in_hand_cam_pos = (0.11, 0.00, 0.05)
        _agentview_cam_pos = REALWORLD_AGENTVIEW_CAM_POS

        self.scene.eye_in_hand_cam = TiledCameraCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Robot/{XARM_UMI_WRIST_LINK_NAME}/eye_in_hand_camera",
            update_period=0.05,
            height=480,
            width=640,
            data_types=["rgb", "distance_to_image_plane"],
            spawn=sim_utils.PinholeCameraCfg(
                # D435i (serial 243722072989) color intrinsics @ 640x480:
                # fx=601.4608, fy=600.8203, cx=323.4081, cy=255.8540
                # focal_length(mm) = fx(px) * horizontal_aperture(mm) / width(px)
                focal_length=_wrist_focal_mm,
                horizontal_aperture=18.0,
                # 对焦距离，400mm 比较通用
                focus_distance=400.0,
                # 裁剪范围改为米，0.1m 是 D435 的最小探测距离
                clipping_range=(0.1, 10.0),
            ),
            offset=TiledCameraCfg.OffsetCfg(
                pos=_eye_in_hand_cam_pos,
                rot=_eye_in_hand_cam_rot,
                convention="opengl",
            ),
        )
        self.scene.agentview_cam = TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/agentview_camera",
            update_period=0.05,
            height=480,
            width=640,
            data_types=["rgb", "distance_to_image_plane"],
            spawn=sim_utils.PinholeCameraCfg(
                # Keep agentview optics consistent with the realworld RGB-D setup.
                focal_length=_agentview_focal_mm,
                horizontal_aperture=18.0,
                # 对焦距离，400mm 比较通用
                focus_distance=400.0,
                # 裁剪范围改为米，0.1m 是 D435 的最小探测距离
                clipping_range=(0.1, 10.0),
            ),
            offset=TiledCameraCfg.OffsetCfg(
                pos=_agentview_cam_pos,
                rot=_agentview_cam_rot,
                convention="opengl",
            ),
        )
        if self.realworld_config.is_tube:
            self.scene.eye_in_hand_cam.class_type = TubeCamera
            self.scene.agentview_cam.class_type = TubeCamera

        # RGB-D 相机帧：FrameTransformer 仅支持刚体。腕部 = link7 + 与上方 TiledCamera 相同位姿。
        # agentview：挂到 Robot/world；marker offset = T_world^{-1} * T_cam（T_cam 与 _agentview_cam_* 一致），随 robot.init_state。
        _rw = self.scene.robot.init_state
        _rw_pos = tuple(float(x) for x in _rw.pos)
        _rw_rot = tuple(float(x) for x in _rw.rot)
        _ag_rel_pos, _ag_rel_quat = subtract_frame_transforms(
            torch.tensor([_rw_pos], dtype=torch.float32),
            torch.tensor([_rw_rot], dtype=torch.float32),
            torch.tensor([_agentview_cam_pos], dtype=torch.float32),
            torch.tensor([_agentview_cam_rot], dtype=torch.float32),
        )
        _agentview_offset_pos = tuple(float(x) for x in _ag_rel_pos[0].tolist())
        _agentview_offset_rot = tuple(float(x) for x in _ag_rel_quat[0].tolist())

        self.scene.eye_in_hand_camera_frame = FrameTransformerCfg(
            prim_path=XARM_UMI_FRAME_SOURCE_PRIM_PATH,
            debug_vis=False,
            visualizer_cfg=self.realworld_eye_in_hand_cam_marker_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/Robot/{XARM_UMI_WRIST_LINK_NAME}",
                    name="eye_in_hand_camera",
                    offset=OffsetCfg(pos=_eye_in_hand_cam_pos, rot=_eye_in_hand_cam_rot),
                ),
            ],
        )
        self.scene.agentview_camera_frame = FrameTransformerCfg(
            prim_path=XARM_UMI_FRAME_SOURCE_PRIM_PATH,
            debug_vis=False,
            visualizer_cfg=self.realworld_agentview_cam_marker_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/world",
                    name="agentview_camera",
                    offset=OffsetCfg(pos=_agentview_offset_pos, rot=_agentview_offset_rot),
                ),
            ],
        )

        self.gripper_joint_names = list(XARM_UMI_GRIPPER_PHYSICAL_JOINT_NAMES)
        # Legacy field name: ForcePositionAction uses this as the numeric upper bound.
        self.gripper_open_val = XARM_UMI_GRIPPER_MAX_VAL
        self.gripper_threshold = 0.01
        self.rerender_on_reset = True
        self.teleop_camera_positions = [(1.0, 0, 1.2), (-0.2, -1.0, 1.2), (-0.25, 0, 2.3)]
        self.teleop_camera_rotations = [(90, 0, 90), (90, 0, 0), (0, 0, 90)]
        self.decimation = 3
        self.sim.render_interval = self.decimation
        self.episode_length_s = 8.0
        if self.realworld_config.is_tube:
            # Preserve the 20 Hz demonstration clock while resolving rim contacts.
            info = self.realworld_config.task_info
            hz = int(info["physics_hz"])
            if hz < 60 or hz % 20:
                raise ValueError("Tube physics_hz must be a multiple of 20 and at least 60")
            self.sim.dt = 1.0 / hz
            self.decimation = self.sim.render_interval = hz // 20
            # Robot defaults are shared across tasks. Change only this instance.
            for name in ("xarm_shoulder", "xarm_forearm", "xarm_hand", "xarm_gripper"):
                group = "gripper" if name == "xarm_gripper" else "arm"
                actuator = self.scene.robot.actuators[name]
                self.scene.robot.actuators[name] = actuator.replace(**{
                    k: float(v) for k, v in info[group].items()
                })


@configclass
class IKTactileXarmUmiRealWorldCameraEnvCfg(JointPositionTactileXarmUmiRealWorldCameraEnvCfg):
    """Realworld xarm_umi tactile env with absolute IK + binary gripper."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.arm_action = DifferentialInverseKinematicsActionCfg(
            asset_name="robot",
            joint_names=list(XARM_UMI_ARM_JOINT_NAMES),
            body_name=XARM_UMI_WRIST_LINK_NAME,
            controller=DifferentialIKControllerCfg(
                command_type="pose",
                use_relative_mode=False,
                ik_method="dls",
            ),
            scale=1.0,
            body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(
                pos=XARM_UMI_EEF_OFFSET_FROM_LINK7
                ),
        )


@configclass
class XarmUmiRealWorldGentleGraspTactileEnvCfg(IKTactileXarmUmiRealWorldCameraEnvCfg):
    """RealWorld gentle-grasp tactile task."""

    task_suite_name: str = "gentle_grasp"

    def __post_init__(self):
        os.environ["REALWORLD_TASK_SUITE"] = self.task_suite_name
        os.environ["TASK_SUITE"] = self.task_suite_name
        if "REALWORLD_TASK_ID" not in os.environ and "TASK_ID" not in os.environ:
            default_id = "3" if self.task_suite_name == "real_plus" else "0"
            os.environ["REALWORLD_TASK_ID"] = default_id
            os.environ["TASK_ID"] = default_id
        super().__post_init__()


@configclass
class XarmUmiRealWorldGentleGraspJointTactileEnvCfg(JointPositionTactileXarmUmiRealWorldCameraEnvCfg):
    """RealWorld gentle-grasp tactile task with joint-position arm action."""

    task_suite_name: str = "gentle_grasp"

    def __post_init__(self):
        os.environ["REALWORLD_TASK_SUITE"] = self.task_suite_name
        os.environ["TASK_SUITE"] = self.task_suite_name
        if "REALWORLD_TASK_ID" not in os.environ and "TASK_ID" not in os.environ:
            default_id = "3" if self.task_suite_name == "real_plus" else "0"
            os.environ["REALWORLD_TASK_ID"] = default_id
            os.environ["TASK_ID"] = default_id
        super().__post_init__()


def _apply_xarm_umi_force_position_hybrid(env_cfg: JointPositionTactileXarmUmiRealWorldCameraEnvCfg) -> None:
    """13D ForcePosition action (Franka Hybrid-Tactile parity); replaces DiffIK arm + separate gripper."""
    env_cfg.actions.arm_action = libero_mdp.ForcePositionActionCfg(
        asset_name="robot",
        gripper_joint_names=list(XARM_UMI_GRIPPER_DRIVEN_JOINT_NAMES),
        ik_cfg=DifferentialInverseKinematicsActionCfg(
            asset_name="robot",
            joint_names=list(XARM_UMI_ARM_JOINT_NAMES),
            body_name=XARM_UMI_WRIST_LINK_NAME,
            controller=DifferentialIKControllerCfg(
                command_type="pose",
                use_relative_mode=False,
                ik_method="dls",
            ),
            scale=1.0,
            body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=XARM_UMI_EEF_OFFSET_FROM_LINK7),
        ),
        ee_frame_name="ee_frame",
        left_gripper_frame_name="left_gripper_frame",
        right_gripper_frame_name="right_gripper_frame",
        contact_sensor_name="contact_gripper",
        history_length=1,
        pos_kp=(-0.0001, -0.0001, -0.0001),
        squeeze_kp=0.0020,
        squeeze_deadzone=0.25,
        squeeze_closing_direction=1.0,
    )
    env_cfg.actions.arm_action.class_type = libero_mdp.ForcePositionAction
    env_cfg.actions.gripper_action = None


@configclass
class XarmUmiRealWorldGentleGraspHybridTactileEnvCfg(XarmUmiRealWorldGentleGraspTactileEnvCfg):
    """RealWorld gentle-grasp with 13D hybrid force–pose."""

    def __post_init__(self):
        super().__post_init__()
        _apply_xarm_umi_force_position_hybrid(self)


@configclass
class XarmUmiRealWorldGentleGraspPositionTactileEnvCfg(XarmUmiRealWorldGentleGraspTactileEnvCfg):
    """RealWorld gentle-grasp tactile task with continuous position gripper."""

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


def _enable_xense_force(cfg):
    """Attach only to calibrated binary absolute-EEF tasks, never joint or hybrid actions."""
    if not hasattr(cfg.scene, "target_contact_left") or os.getenv("TACO_SDK_ESTIMATE", "1") == "0":
        return
    label = cfg.realworld_config.task_info.get("object_label")
    calibration = MODEL_BY_LABEL.get(label)
    if calibration is not None:
        cfg.observations.policy.gripper_sdk_force_estimate_N = ObsTerm(
            func=mdp.XenseForceObservation, params={"calibration": calibration}
        )
        print(f"[XenseForce] {calibration}: SDK-equivalent XYZ separated from mechanical force.")


@configclass
class XarmUmiRealWorldPickAndPlaceTactileEnvCfg(XarmUmiRealWorldGentleGraspTactileEnvCfg):
    task_suite_name: str = "pick_and_place"

    def __post_init__(self):
        super().__post_init__()
        _enable_xense_force(self)


@configclass
class XarmUmiRealWorldPickAndPlacePositionTactileEnvCfg(XarmUmiRealWorldGentleGraspPositionTactileEnvCfg):
    task_suite_name: str = "pick_and_place"


@configclass
class XarmUmiRealWorldPickAndPlaceHybridTactileEnvCfg(XarmUmiRealWorldGentleGraspHybridTactileEnvCfg):
    task_suite_name: str = "pick_and_place"


@configclass
class XarmUmiRealWorldPickAndPlaceJointTactileEnvCfg(XarmUmiRealWorldGentleGraspJointTactileEnvCfg):
    task_suite_name: str = "pick_and_place"


class _GluedRackBase(RigidObject):
    def write_root_com_velocity_to_sim(self, root_velocity, env_ids=None):
        # The standard reset writes zero velocities even to kinematic actors.
        # PhysX rejects that call. A glued fixture can never accept a velocity.
        if torch.any(root_velocity != 0):
            raise ValueError("Cannot apply velocity to the fixed tube rack base")


class _TubeRackMixin:
    def _configure_rack(self, obj, usd_path):
        # Spawn the glued base at its final pose. CPU PhysX can ignore
        # reset-time writes to the transform of a kinematic actor.
        pose = self.realworld_config.regions[obj["initial_region"]]["pose_range"]
        if any(lo != hi for lo, hi in pose.values()) or pose["pitch"][0] or pose["roll"][0]:
            raise ValueError("The tube rack needs a fixed, level mounting pose")
        yaw = pose["yaw"][0] / 2
        pos = tuple(pose[axis][0] for axis in ("x", "y", "z"))
        rot = (float(np.cos(yaw)), 0.0, 0.0, float(np.sin(yaw)))
        spawn = UsdFileCfg(usd_path=usd_path, scale=obj["scale"])
        path = "{ENV_REGEX_NS}/rack"
        if self.realworld_config.task_info["props"].get("rack_flex"):
            # Spawn the joint and both bodies together, then register separate
            # views so replay can distinguish base drift from plate deflection.
            self.scene.rack_assembly = AssetBaseCfg(
                prim_path=path, spawn=spawn, init_state=AssetBaseCfg.InitialStateCfg(pos=pos, rot=rot)
            )
            if self.realworld_config.task_info["props"]["rack_flex"].get("mount"):
                self.scene.rack_anchor = RigidObjectCfg(
                    prim_path=path + "/Anchor", spawn=None, class_type=_GluedRackBase,
                    init_state=RigidObjectCfg.InitialStateCfg(pos=pos, rot=rot),
                )
            self.scene.rack = RigidObjectCfg(
                prim_path=path + "/Base", spawn=None, init_state=RigidObjectCfg.InitialStateCfg(pos=pos, rot=rot)
            )
            self.scene.rack_deck = RigidObjectCfg(
                prim_path=path + "/Deck", spawn=None, init_state=RigidObjectCfg.InitialStateCfg(pos=pos, rot=rot)
            )
        else:
            self.scene.rack = RigidObjectCfg(
                prim_path=path, spawn=spawn, init_state=RigidObjectCfg.InitialStateCfg(pos=pos, rot=rot)
            )
        if not self.realworld_config.task_info["props"].get("rack_flex", {}).get("mount"):
            self.scene.rack.class_type = _GluedRackBase


@configclass
class XarmUmiRealWorldRealPlusTactileEnvCfg(_TubeRackMixin, XarmUmiRealWorldGentleGraspTactileEnvCfg):
    task_suite_name: str = "real_plus"

    def __post_init__(self):
        super().__post_init__()
        _enable_xense_force(self)


@configclass
class XarmUmiRealWorldRealPlusJointTactileEnvCfg(_TubeRackMixin, XarmUmiRealWorldGentleGraspJointTactileEnvCfg):
    task_suite_name: str = "real_plus"
