"""Configuration for XenSim FEM-based tactile simulation."""

from isaaclab.utils import configclass

from ..gelsight_simulator_cfg import GelSightSimulatorCfg
from .xensim_sim import XenSimSimulator


@configclass
class XenSimSimulatorCfg(GelSightSimulatorCfg):
    simulation_approach_class: type = XenSimSimulator

    # --- NPZ asset paths ---
    # Auto-resolved from xensim wheel (g1-ws_table.npz / g1-ws.npz) when empty.
    calibrate_file: str = ""
    fem_file: str = ""
    use_reference_ink: bool = False
    """Transport the Xense factory print with the FEM mesh instead of drawing synthetic dots."""

    # --- XenSim FEM dimensions ---
    depth_size: tuple = (100, 175)
    """(width, height) of the depth map fed into XenSim FEM solver."""

    render_size: tuple = (400, 700)
    """(width, height) of the tactile image rendered by XenSim."""

    # --- Sensor geometry (used for depth conversion) ---
    gelpad_height: float = 0.0027
    """Gel pad thickness in meters (2.7 mm for Xense)."""

    gelpad_to_camera_min_distance: float = 0.0271
    """Minimum camera-to-gelpad distance in meters (near-clip of depth camera)."""

    # --- Tactile image ---
    tactile_img_res: tuple = (400, 700)
    """Output tactile image resolution (width, height). Same as render_size typically."""

    # --- Marker grid (matches FOTS format) ---
    num_markers: int = 220
    num_marker_rows: int = 11
    num_marker_cols: int = 20
    marker_texture_radius: int = 2

    marker_x0_pix: float = 0.0
    marker_y0_pix: float = 0.0
    marker_dx_pix: float = 16.0
    marker_dy_pix: float = 16.0
    """Calibrated 2D marker grid origin and spacing in tactile image pixels."""

    # --- Force output ---
    num_force_nodes: int = 700
    """Number of per-node force vectors returned by XenSim FemSensor."""

    marker_mm_to_pixel: float = 19.58
    """mm-to-pixel scaling for converting XenSim 3D marker coords to 2D image coords."""

    use_pad_compliance: bool = False
    """Use a soft saturation model for deep overlaps on a compliant mount."""

    use_depth_centroid_pose: bool = True
    """Estimate lateral motion from overlapping contact patches, excluding growth and erosion."""

    object_pose_contact_threshold_mm: float = -0.02
    """Depth threshold for tracking and detecting complete separation before FEM."""

    # --- Device ---
    device: str = "cuda"
    """Device for output torch tensors (XenSim itself runs on CPU/numpy)."""

    # --- Misc ---
    visible: bool = False
    """Whether to show the XenSim 3D preview window (glfw)."""

    def __post_init__(self):
        marker_count_fields = (
            ("num_markers", self.num_markers),
            ("num_marker_rows", self.num_marker_rows),
            ("num_marker_cols", self.num_marker_cols),
        )
        for field_name, value in marker_count_fields:
            if type(value) is not int or value <= 0:
                raise ValueError(
                    f"XenSim {field_name} must be a positive Python int, "
                    f"got {value!r}."
                )

        expected_num_markers = self.num_marker_rows * self.num_marker_cols
        if self.num_markers != expected_num_markers:
            raise ValueError(
                f"XenSim marker config mismatch: num_markers={self.num_markers}, "
                f"but num_marker_rows*num_marker_cols={expected_num_markers}."
            )
        if (
            isinstance(self.marker_texture_radius, bool)
            or not isinstance(self.marker_texture_radius, int)
            or self.marker_texture_radius <= 0
        ):
            raise ValueError(
                "XenSim marker_texture_radius must be a positive integer, "
                f"got {self.marker_texture_radius!r}."
            )
