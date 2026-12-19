"""UMI XENSE tactile sensor: same as GelSight but spawns the camera under the link prim (no pre-existing Camera in USD)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

import torch
import isaaclab.sim as sim_utils
from isaaclab.sensors import TiledCamera, TiledCameraCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaacsim.core.prims import XFormPrim

from .gelsight_sensor import GelSightSensor

if TYPE_CHECKING:
    from .xense_sensor_cfg import XenseSensorCfg


def _quat_wxyz_from_rpy_deg(roll_deg: float, pitch_deg: float, yaw_deg: float) -> tuple[float, float, float, float]:
    """Convert intrinsic XYZ euler angles (deg) to quaternion (w, x, y, z)."""
    r = math.radians(roll_deg) * 0.5
    p = math.radians(pitch_deg) * 0.5
    y = math.radians(yaw_deg) * 0.5
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    yy = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return (w, x, yy, z)


# --- Camera extrinsics / intrinsics: single source of truth (env FrameTransformer markers + sensor spawn) ---
_LEFT_CAMERA_RPY_DEG = (180.0, 0.0, 0.0)
_RIGHT_CAMERA_RPY_DEG = (0.0, 0.0, 0.0)
_LEFT_CAMERA_OFFSET_ROT = _quat_wxyz_from_rpy_deg(*_LEFT_CAMERA_RPY_DEG)
_RIGHT_CAMERA_OFFSET_ROT = _quat_wxyz_from_rpy_deg(*_RIGHT_CAMERA_RPY_DEG)

LEFT_CAMERA_PROFILE = {
    "offset_pos": (0.0, -0.014, 0.03),
    "offset_rot": _LEFT_CAMERA_OFFSET_ROT,
    "offset_convention": "ros",
    "focal_length": 40.0,
    "focus_distance": 400.0,
    "horizontal_aperture": 20.955,
    # 仅覆盖「相机—凝胶」薄层 (~2 mm)，避免拍到凝胶后方场景：
    # near ≈ 相机到凝胶外表面最小距离 (~30 mm)，far ≈ near + 凝胶厚度 (~2 mm)。
    "clipping_range": (0.03035, 0.03235),
}
RIGHT_CAMERA_PROFILE = {
    "offset_pos": (0.0, -0.014, -0.03),
    "offset_rot": _RIGHT_CAMERA_OFFSET_ROT,
    "offset_convention": "ros",
    "focal_length": 40.0,
    "focus_distance": 400.0,
    "horizontal_aperture": 20.955,
    "clipping_range": (0.0306, 0.0326),
}


def _pad_camera_profile(side: Literal["left", "right"], align_pad_collision: bool) -> dict:
    profile = LEFT_CAMERA_PROFILE if side == "left" else RIGHT_CAMERA_PROFILE
    if not align_pad_collision:
        return profile
    # UMI pad-local collision faces (m). Extend the optical range by 0.10 mm
    # beyond each face without changing intrinsics or the 2 mm sensing slab.
    face_z = -0.002 if side == "left" else 0.00325
    offset_z = profile["clipping_range"][1] - abs(face_z) - 0.0001
    return {**profile, "offset_pos": (0.0, -0.0142, -math.copysign(offset_z, face_z))}


def xense_optical_frame_offset_from_pad(
    side: Literal["left", "right"], *, align_pad_collision: bool = False
) -> OffsetCfg:
    """从 tactile_pad link 到 XENSE 光学/相机帧的位姿，与 TiledCameraCfg.OffsetCfg 使用同一组 offset_pos / offset_rot。"""
    prof = _pad_camera_profile(side, align_pad_collision)
    pos = prof["offset_pos"]
    rot = prof["offset_rot"]
    return OffsetCfg(pos=(float(pos[0]), float(pos[1]), float(pos[2])), rot=(float(rot[0]), float(rot[1]), float(rot[2]), float(rot[3])))


class XenseSensor(GelSightSensor):
    """XENSE tactile sensor. Uses the same pipeline as GelSight but spawns the camera under prim_path/Camera when the USD has only the link (e.g. left_tactile_camera_link) with no Camera child."""

    cfg: XenseSensorCfg

    @staticmethod
    def _to_pad_mount_path(prim_path: str) -> str:
        return prim_path.replace('left_tactile_camera_link', 'left_tactile_pad').replace(
            'right_tactile_camera_link', 'right_tactile_pad'
        )

    @staticmethod
    def _camera_appendix_for_mount(mount_path: str) -> str:
        if 'left_tactile_pad' in mount_path:
            return '/LeftCam'
        if 'right_tactile_pad' in mount_path:
            return '/RightCam'
        return '/Camera'

    def _camera_profile_for_mount(self, mount_path: str) -> dict:
        if "left_tactile_pad" in mount_path:
            return _pad_camera_profile("left", self.cfg.align_pad_collision)
        if "right_tactile_pad" in mount_path:
            return _pad_camera_profile("right", self.cfg.align_pad_collision)
        raise RuntimeError(f"Cannot infer XENSE camera side from mount path: {mount_path}")

    def _initialize_impl(self):
        """Same as GelSightSensor but with spawn=PinholeCameraCfg and camera mounted under tactile pad."""
        mount_path = self._to_pad_mount_path(self.cfg.prim_path)
        print(f'Initializing XENSE Sensor `{self.cfg.prim_path}` (mount `{mount_path}`)...')

        super(GelSightSensor, self)._initialize_impl()

        self._prim_view = XFormPrim(prim_paths_expr=mount_path, name=f'{mount_path}', usd=False)
        self._prim_view.initialize()
        if self._prim_view.count != self._num_envs:
            raise RuntimeError(
                f'Number of sensor prims in the view ({self._prim_view.count}) does not match'
                f' the number of environments ({self._num_envs}).'
            )

        if self.cfg.device is not None:
            self._device = self.cfg.device

        self._ALL_INDICES = torch.arange(self._num_envs, device=self._device, dtype=torch.long)
        self._frame = torch.zeros(self._num_envs, device=self._device, dtype=torch.long)
        self._indentation_depth = torch.zeros((self._num_envs), device=self._device)

        if self.cfg.sensor_camera_cfg is not None:
            # Only use generic stream settings from cfg here.
            # Side-specific camera pose/intrinsics are taken from cam_profile.
            cam_profile = self._camera_profile_for_mount(mount_path)
            cam_offset_pos = cam_profile['offset_pos']
            cam_offset_rot = cam_profile['offset_rot']
            cam_offset_conv = cam_profile['offset_convention']
            cam_focal_length = float(cam_profile['focal_length'])
            cam_focus_distance = float(cam_profile['focus_distance'])
            cam_horizontal_aperture = float(cam_profile['horizontal_aperture'])
            cam_clipping_range = cam_profile['clipping_range']
            # Keep post-processing depth range aligned with spawned camera range.
            self.cfg.sensor_camera_cfg.clipping_range = cam_clipping_range
            print(
                f"[XENSE] camera cfg for `{mount_path}`: "
                f"offset_pos={cam_offset_pos}, offset_rot(wxyz)={cam_offset_rot}, convention={cam_offset_conv}, "
                f"focal_length={cam_focal_length}, horizontal_aperture={cam_horizontal_aperture}, "
                f"clipping_range={cam_clipping_range}"
            )
            camera_appendix = self._camera_appendix_for_mount(mount_path)
            # Spawn camera under tactile pad (mount_path + /Camera)
            self.camera_cfg = TiledCameraCfg(
                prim_path=mount_path + camera_appendix,
                update_period=self.cfg.sensor_camera_cfg.update_period,
                height=self.cfg.sensor_camera_cfg.resolution[1],
                width=self.cfg.sensor_camera_cfg.resolution[0],
                data_types=self.cfg.sensor_camera_cfg.data_types,
                update_latest_camera_pose=True,
                offset=TiledCameraCfg.OffsetCfg(
                    pos=cam_offset_pos,
                    rot=cam_offset_rot,
                    convention=cam_offset_conv,
                ),
                spawn=sim_utils.PinholeCameraCfg(
                    focal_length=cam_focal_length,
                    focus_distance=cam_focus_distance,
                    horizontal_aperture=cam_horizontal_aperture,
                    clipping_range=cam_clipping_range,
                ),
            )
            self.camera = TiledCamera(cfg=self.camera_cfg)
            self.camera._initialize_impl()
            self.camera._is_initialized = True

        self._data.output['height_map'] = torch.zeros(
            (self._num_envs, self.camera_cfg.height, self.camera_cfg.width), device=self.cfg.device
        )

        self._initialize_simulators()

        if 'camera_depth' in self.cfg.data_types:
            self._data.output['camera_depth'] = torch.zeros(
                (self._num_envs, self.camera_resolution[1], self.camera_resolution[0], 1), device=self.cfg.device
            )
        if 'camera_rgb' in self.cfg.data_types:
            self._data.output['camera_rgb'] = torch.zeros(
                (self._num_envs, self.camera_resolution[1], self.camera_resolution[0], 3), device=self.cfg.device
            )
        if 'tactile_rgb' in self.cfg.data_types:
            self._data.output['tactile_rgb'] = torch.zeros(
                (
                    self._num_envs,
                    self.cfg.optical_sim_cfg.tactile_img_res[1],
                    self.cfg.optical_sim_cfg.tactile_img_res[0],
                    3,
                ),
                device=self.cfg.device,
                dtype=torch.uint8,
            )
        if 'marker_motion' in self.cfg.data_types:
            marker_motion_shape = self._marker_motion_shape()
            self._data.output['marker_motion'] = torch.zeros(
                marker_motion_shape,
                device=self.cfg.device,
            )
        if 'markers_rgb' in self.cfg.data_types:
            marker_width, marker_height = self._marker_tactile_resolution()
            self._data.output['markers_rgb'] = torch.zeros(
                (
                    self._num_envs,
                    marker_height,
                    marker_width,
                    3,
                ),
                device=self.cfg.device,
                dtype=torch.uint8,
            )

        if 'xensim_force' in self.cfg.data_types:
            self._data.output['xensim_force'] = torch.zeros(
                self._force_shape(),
                device=self.cfg.device,
                dtype=torch.float32,
            )

        if (self.cfg.compute_indentation_depth_class) == 'optical_sim' and (self.optical_simulator is not None):
            self.compute_indentation_depth_func = self.optical_simulator.compute_indentation_depth
        elif (self.cfg.compute_indentation_depth_class == 'marker_motion_sim') and (
            self.marker_motion_simulator is not None
        ):
            self.compute_indentation_depth_func = self.marker_motion_simulator.compute_indentation_depth
        else:
            self.compute_indentation_depth_func = None

        self.reset()
        self._initialize_debug_vis(self._initialize_debug_vis_flag)
