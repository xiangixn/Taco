"""Opt-in renderer/camera profile shared by the replay entry point."""

from pathlib import Path
from scripts.tools.common.camera_teardown import detach_camera_annotators as detach_camera_annotators

from .io import write_json

TRANSPARENCY_SETTINGS = {
    "/rtx/raytracing/fractionalCutoutOpacity": True,
    "/rtx/pathtracing/fractionalCutoutOpacity": True,
}
SETTINGS_KEYS = ["/rtx/translucency/enabled", "/rtx/reflections/enabled", *TRANSPARENCY_SETTINGS]
RIGHT_SURFACE_PROFILE = "material-safe-v6-right-surface-v1"
_TACTILE_ALIGNMENT = None


def _align_right_surface(env_cfg):
    """Match the right optical allowance to the left in this Isaac process only."""
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics
    from .io import sha256
    from tac_manip.core.sensors.tacex.xense_sensor import LEFT_CAMERA_PROFILE, RIGHT_CAMERA_PROFILE

    stage = Usd.Stage.Open(env_cfg.scene.robot.spawn.usd_path)
    distances, bounds = {}, {}
    for side, profile in (("left", LEFT_CAMERA_PROFILE), ("right", RIGHT_CAMERA_PROFILE)):
        pad, = [p for p in stage.Traverse() if p.GetName() == side + "_tactile_pad"]
        inverse = UsdGeom.Xformable(pad).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
        points = []
        for prim in Usd.PrimRange(pad):
            if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI):
                transform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) * inverse
                points.extend(tuple(transform.Transform(p)) for p in UsdGeom.Mesh(prim).GetPointsAttr().Get())
        points = np.array(points)
        outer_z = float(points[:, 2].min() if side == "left" else points[:, 2].max())
        distances[side] = abs(outer_z - profile["offset_pos"][2])
        bounds[side] = dict(pad=str(pad.GetPath()), outer_z_m=outer_z,
                            camera_to_outer_surface_m=distances[side])
    allowance = LEFT_CAMERA_PROFILE["clipping_range"][1] - distances["left"]
    assert 0 < allowance < .002, "Left optical allowance is not the expected calibrated thin layer"
    right = env_cfg.scene.xense_right
    assert Path(right.optical_sim_cfg.calib_folder_path).name == "OG001940"
    far = distances["right"] + allowance
    near = far - right.optical_sim_cfg.gelpad_height
    # OG001940: main's previous window is (0.0306, 0.0326), d_ref=0.0306.
    # Current USD right_tactile_link_3 has its outer gel at +3.25 mm, so
    # the matched 0.35 mm allowance gives (0.0316, 0.0336), d_ref=0.0316.
    # OG001939 left remains (0.03035, 0.03235). Image/marker calibration,
    # intrinsics, camera pose, CAD/colliders and the source files are unchanged.
    previous = dict(clipping_range=list(RIGHT_CAMERA_PROFILE["clipping_range"]),
                    d_ref_m=right.optical_sim_cfg.gelpad_to_camera_min_distance)
    RIGHT_CAMERA_PROFILE["clipping_range"] = (near, far)
    right.sensor_camera_cfg.clipping_range = (near, far)
    right.optical_sim_cfg.gelpad_to_camera_min_distance = near
    return dict(profile=RIGHT_SURFACE_PROFILE, process_scoped=True, applied=True,
        sensor="OG001940", previous=previous, bounds=bounds, allowance_m=allowance,
        corrected=dict(clipping_range=[near, far], d_ref_m=near),
        robot_usd=str(env_cfg.scene.robot.spawn.usd_path), robot_sha256=sha256(env_cfg.scene.robot.spawn.usd_path))


def configure(env_cfg, profile):
    global _TACTILE_ALIGNMENT
    if profile not in ("material-safe-v6", RIGHT_SURFACE_PROFILE):
        raise ValueError(profile)
    if profile == RIGHT_SURFACE_PROFILE:
        _TACTILE_ALIGNMENT = _align_right_surface(env_cfg)
    env_cfg.sim.render.enable_translucency = True
    env_cfg.sim.render.enable_reflections = True
    env_cfg.sim.render.carb_settings = {**(env_cfg.sim.render.carb_settings or {}), **TRANSPARENCY_SETTINGS}
    env_cfg.scene.eye_in_hand_cam.spawn.clipping_range = (0.01, 10.0)


def record(env_cfg, output_dir):
    import carb.settings
    import omni.usd
    from pxr import UsdGeom

    settings = carb.settings.get_settings()
    values = {k: settings.get(k) for k in SETTINGS_KEYS}
    path = env_cfg.scene.eye_in_hand_cam.prim_path.replace("{ENV_REGEX_NS}", "/World/envs/env_0").replace(
        "env_.*", "env_0"
    )
    camera = UsdGeom.Camera(omni.usd.get_context().get_stage().GetPrimAtPath(path))
    clipping = list(camera.GetClippingRangeAttr().Get())
    write_json(Path(output_dir) / "RENDER_SETTINGS.json", values)
    write_json(
        Path(output_dir) / "CAMERA_PROFILE.json",
        dict(eye_in_hand_clipping_range_m=clipping, camera_prim=path, camera_pose_intrinsics_unchanged=True),
    )
    sensors = {}
    stage = omni.usd.get_context().get_stage()
    for side in ("left", "right"):
        sensor = getattr(env_cfg.scene, "xense_" + side)
        mount = sensor.prim_path.replace("{ENV_REGEX_NS}", "/World/envs/env_0").replace("env_.*", "env_0")
        camera_path = mount + ("/LeftCam" if side == "left" else "/RightCam")
        tactile_camera = UsdGeom.Camera(stage.GetPrimAtPath(camera_path))
        sensors[side] = dict(calibration_id=Path(sensor.optical_sim_cfg.calib_folder_path).name,
            camera_prim=camera_path, clipping_range_m=list(tactile_camera.GetClippingRangeAttr().Get()),
            d_ref_m=sensor.optical_sim_cfg.gelpad_to_camera_min_distance,
            gelpad_height_m=sensor.optical_sim_cfg.gelpad_height)
    write_json(Path(output_dir) / "TACTILE_OPTICAL_PROFILE.json",
               dict(alignment=_TACTILE_ALIGNMENT, sensors=sensors))
    import tac_manip
    gripper = env_cfg.scene.robot.actuators["xarm_gripper"]
    write_json(Path(output_dir) / "REPLAY_PROFILE.json", dict(
        source_module=str(Path(tac_manip.__file__).resolve()),
        extension_file_watcher_enabled=settings.get("/app/extensions/fsWatcherEnabled"),
        gripper_effort_limit_sim=gripper.effort_limit_sim,
        gripper_stiffness=gripper.stiffness,
        gripper_damping=gripper.damping,
        tactile_calibration={name: str(getattr(env_cfg.scene, name).optical_sim_cfg.calib_folder_path)
                             for name in ("xense_left", "xense_right")},
    ))
    if not all(values.values()) or abs(clipping[0] - 0.01) > 1e-6:
        raise RuntimeError("Material-safe render profile was not applied")
