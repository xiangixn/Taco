"""UMI XENSE tactile sensor: Taxim + FOTS, using XenseSensor."""

from tac_manip.core.sensors.tacex import XenseSensorCfg
from tac_manip.core.sensors.tacex.simulation_approaches.fots import (
    FOTSMarkerSimulatorCfg,
)
from tac_manip.core.sensors.tacex.simulation_approaches.gpu_taxim import (
    TaximSimulatorCfg,
)

from .xense_calibration import LEFT_XENSE_CALIBRATION, RIGHT_XENSE_CALIBRATION

_LEFT_CALIB = LEFT_XENSE_CALIBRATION
_RIGHT_CALIB = RIGHT_XENSE_CALIBRATION
_LEFT_MARKERS = _LEFT_CALIB.marker_grid
_RIGHT_MARKERS = _RIGHT_CALIB.marker_grid

UMI_XENSE_LEFT_TAXIM_FOTS_CFG = XenseSensorCfg(
    prim_path='{ENV_REGEX_NS}/Robot/left_tactile_camera_link',
    sensor_camera_cfg=XenseSensorCfg.SensorCameraCfg(
        prim_path_appendix='/Camera',
        update_period=0,
        resolution=_LEFT_CALIB.tactile_img_res,
        data_types=['depth'],
        # NOTE: Per-finger camera extrinsics/intrinsics/clipping are defined ONLY in
        # `xense_sensor.py` (_LEFT/_RIGHT_CAMERA_PROFILE) to avoid duplicated sources.
    ),
    update_period=0.01,
    data_types=['tactile_rgb', 'marker_motion', 'markers_rgb'],
    case_dimensions=XenseSensorCfg.Dimensions(width=17.5 / 1000, length=29.3 / 1000, height=2 / 1000),
    gelpad_dimensions=XenseSensorCfg.Dimensions(
        width=17.5 / 1000, length=29.3 / 1000, height=_LEFT_CALIB.gelpad_height
    ),
    optical_sim_cfg=TaximSimulatorCfg(
        calib_folder_path=str(_LEFT_CALIB.calib_folder_path),
        gelpad_height=_LEFT_CALIB.gelpad_height,
        # Taxim 标量：dist=max(0,min(H_m)−d_ref)。clip 近端≈30 mm 时若 d_ref=30 mm 则 dist=0 → 误判满压痕。
        # d_ref 略低于近端 (~28 mm)：min≈30 mm → dist≈2 mm → indent_mm≈0；真接触再变近仍有压痕。
        gelpad_to_camera_min_distance=_LEFT_CALIB.gelpad_to_camera_min_distance,
        with_shadow=False,
        input_color_format=_LEFT_CALIB.input_color_format,
        swap_poly_rb=False,
        use_poly_coord_norm=True,
        tactile_img_res=_LEFT_CALIB.tactile_img_res,
        device='cuda',
    ),
    marker_motion_sim_cfg=FOTSMarkerSimulatorCfg(
        lamb=[0.0003, 0.00018, 0.00038],
        pyramid_kernel_size=[51, 21, 11, 5],
        kernel_size=5,
        marker_params=FOTSMarkerSimulatorCfg.MarkerParams(
            num_markers_col=_LEFT_MARKERS.num_markers_col,
            num_markers_row=_LEFT_MARKERS.num_markers_row,
            num_markers=_LEFT_MARKERS.num_markers,
            x0=_LEFT_MARKERS.x0,
            y0=_LEFT_MARKERS.y0,
            dx=_LEFT_MARKERS.dx,
            dy=_LEFT_MARKERS.dy,
        ),
        tactile_img_res=_LEFT_CALIB.tactile_img_res,
        device='cuda',
        frame_transformer_cfg=None,
        backend='numpy',
    ),
    compute_indentation_depth_class='optical_sim',
    device='cuda',
    debug_vis=False,
)
UMI_XENSE_RIGHT_TAXIM_FOTS_CFG = XenseSensorCfg(
    prim_path='{ENV_REGEX_NS}/Robot/right_tactile_camera_link',
    sensor_camera_cfg=XenseSensorCfg.SensorCameraCfg(
        prim_path_appendix='/Camera',
        update_period=0,
        resolution=_RIGHT_CALIB.tactile_img_res,
        data_types=['depth'],
        # NOTE: Per-finger camera extrinsics/intrinsics/clipping are defined ONLY in
        # `xense_sensor.py` (_LEFT/_RIGHT_CAMERA_PROFILE) to avoid duplicated sources.
    ),
    update_period=0.01,
    data_types=['tactile_rgb', 'marker_motion', 'markers_rgb'],
    case_dimensions=XenseSensorCfg.Dimensions(width=17.5 / 1000, length=29.3 / 1000, height=2 / 1000),
    gelpad_dimensions=XenseSensorCfg.Dimensions(
        width=17.5 / 1000, length=29.3 / 1000, height=_RIGHT_CALIB.gelpad_height
    ),
    optical_sim_cfg=TaximSimulatorCfg(
        calib_folder_path=str(_RIGHT_CALIB.calib_folder_path),
        gelpad_height=_RIGHT_CALIB.gelpad_height,
        gelpad_to_camera_min_distance=_RIGHT_CALIB.gelpad_to_camera_min_distance,
        with_shadow=False,
        input_color_format=_RIGHT_CALIB.input_color_format,
        swap_poly_rb=False,
        use_poly_coord_norm=True,
        tactile_img_res=_RIGHT_CALIB.tactile_img_res,
        device='cuda',
    ),
    marker_motion_sim_cfg=FOTSMarkerSimulatorCfg(
        lamb=[0.0003, 0.00018, 0.00038],
        pyramid_kernel_size=[51, 21, 11, 5],
        kernel_size=5,
        marker_params=FOTSMarkerSimulatorCfg.MarkerParams(
            num_markers_col=_RIGHT_MARKERS.num_markers_col,
            num_markers_row=_RIGHT_MARKERS.num_markers_row,
            num_markers=_RIGHT_MARKERS.num_markers,
            x0=_RIGHT_MARKERS.x0,
            y0=_RIGHT_MARKERS.y0,
            dx=_RIGHT_MARKERS.dx,
            dy=_RIGHT_MARKERS.dy,
        ),
        tactile_img_res=_RIGHT_CALIB.tactile_img_res,
        device='cuda',
        frame_transformer_cfg=None,
        backend='numpy',
    ),
    compute_indentation_depth_class='optical_sim',
    device='cuda',
    debug_vis=False,
)

