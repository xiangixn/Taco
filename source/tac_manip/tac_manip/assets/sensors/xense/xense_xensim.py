"""UMI XENSE tactile sensor: XenSim FEM backend, using XenseSensor.

Provides UMI_XENSE_LEFT_XENSIM_CFG and UMI_XENSE_RIGHT_XENSIM_CFG which replace
Taxim (optical) + FOTS (marker) with a single XenSimSimulator instance producing
tactile_rgb, marker_motion, and xensim_force from one FEM solve per step.
"""

from tac_manip.core.sensors.tacex import XenseSensorCfg
from tac_manip.core.sensors.tacex.simulation_approaches.xensim import (
    XenSimSimulatorCfg,
)

from .xense_calibration import LEFT_XENSE_CALIBRATION, RIGHT_XENSE_CALIBRATION

_LEFT_CALIB = LEFT_XENSE_CALIBRATION
_RIGHT_CALIB = RIGHT_XENSE_CALIBRATION
_LEFT_MARKERS = _LEFT_CALIB.marker_grid
_RIGHT_MARKERS = _RIGHT_CALIB.marker_grid

# --- Shared XenSim cfg for both optical and marker roles ---
# Using the SAME config (same simulation_approach_class) causes GelSightSensor
# to auto-share a single XenSimSimulator instance for both optical_simulator
# and marker_motion_simulator, avoiding double FEM solves.

_LEFT_OPTICAL_XENSIM_CFG = XenSimSimulatorCfg(
    calibrate_file=str(_LEFT_CALIB.xensim_table_file_path),
    fem_file="",             # auto-resolve from xensim wheel
    use_reference_ink=True,
    use_pad_compliance=True,
    depth_size=(100, 175),
    render_size=(400, 700),
    tactile_img_res=_LEFT_CALIB.tactile_img_res,
    gelpad_height=_LEFT_CALIB.gelpad_height,
    gelpad_to_camera_min_distance=_LEFT_CALIB.gelpad_to_camera_min_distance,
    marker_mm_to_pixel=_LEFT_CALIB.marker_mm_to_pixel,
    num_markers=_LEFT_MARKERS.num_markers,
    num_marker_rows=_LEFT_MARKERS.num_markers_row,
    num_marker_cols=_LEFT_MARKERS.num_markers_col,
    marker_x0_pix=_LEFT_MARKERS.x0,
    marker_y0_pix=_LEFT_MARKERS.y0,
    marker_dx_pix=_LEFT_MARKERS.dx,
    marker_dy_pix=_LEFT_MARKERS.dy,
    num_force_nodes=700,
    device="cuda",
    visible=False,
)

_RIGHT_OPTICAL_XENSIM_CFG = XenSimSimulatorCfg(
    calibrate_file=str(_RIGHT_CALIB.xensim_table_file_path),
    fem_file="",
    use_reference_ink=True,
    use_pad_compliance=True,
    depth_size=(100, 175),
    render_size=(400, 700),
    tactile_img_res=_RIGHT_CALIB.tactile_img_res,
    gelpad_height=_RIGHT_CALIB.gelpad_height,
    gelpad_to_camera_min_distance=_RIGHT_CALIB.gelpad_to_camera_min_distance,
    marker_mm_to_pixel=_RIGHT_CALIB.marker_mm_to_pixel,
    num_markers=_RIGHT_MARKERS.num_markers,
    num_marker_rows=_RIGHT_MARKERS.num_markers_row,
    num_marker_cols=_RIGHT_MARKERS.num_markers_col,
    marker_x0_pix=_RIGHT_MARKERS.x0,
    marker_y0_pix=_RIGHT_MARKERS.y0,
    marker_dx_pix=_RIGHT_MARKERS.dx,
    marker_dy_pix=_RIGHT_MARKERS.dy,
    num_force_nodes=700,
    device="cuda",
    visible=False,
)

# --- Public asset configs ---

UMI_XENSE_LEFT_XENSIM_CFG = XenseSensorCfg(
    prim_path="{ENV_REGEX_NS}/Robot/left_tactile_camera_link",
    sensor_camera_cfg=XenseSensorCfg.SensorCameraCfg(
        prim_path_appendix="/Camera",
        update_period=0,
        resolution=_LEFT_CALIB.tactile_img_res,
        data_types=["depth"],
    ),
    update_period=0.01,
    data_types=["tactile_rgb", "marker_motion", "markers_rgb", "xensim_force"],
    case_dimensions=XenseSensorCfg.Dimensions(
        width=17.5 / 1000, length=29.3 / 1000, height=2 / 1000
    ),
    gelpad_dimensions=XenseSensorCfg.Dimensions(
        width=17.5 / 1000, length=29.3 / 1000, height=_LEFT_CALIB.gelpad_height
    ),
    optical_sim_cfg=_LEFT_OPTICAL_XENSIM_CFG,
    marker_motion_sim_cfg=_LEFT_OPTICAL_XENSIM_CFG,  # same cfg → shared instance
    compute_indentation_depth_class="optical_sim",
    device="cuda",
    debug_vis=False,
)

UMI_XENSE_RIGHT_XENSIM_CFG = XenseSensorCfg(
    prim_path="{ENV_REGEX_NS}/Robot/right_tactile_camera_link",
    sensor_camera_cfg=XenseSensorCfg.SensorCameraCfg(
        prim_path_appendix="/Camera",
        update_period=0,
        resolution=_RIGHT_CALIB.tactile_img_res,
        data_types=["depth"],
    ),
    update_period=0.01,
    data_types=["tactile_rgb", "marker_motion", "markers_rgb", "xensim_force"],
    case_dimensions=XenseSensorCfg.Dimensions(
        width=17.5 / 1000, length=29.3 / 1000, height=2 / 1000
    ),
    gelpad_dimensions=XenseSensorCfg.Dimensions(
        width=17.5 / 1000, length=29.3 / 1000, height=_RIGHT_CALIB.gelpad_height
    ),
    optical_sim_cfg=_RIGHT_OPTICAL_XENSIM_CFG,
    marker_motion_sim_cfg=_RIGHT_OPTICAL_XENSIM_CFG,  # same cfg → shared instance
    compute_indentation_depth_class="optical_sim",
    device="cuda",
    debug_vis=False,
)
