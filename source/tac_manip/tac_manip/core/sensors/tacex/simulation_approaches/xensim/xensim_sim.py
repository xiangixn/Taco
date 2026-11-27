"""XenSim FEM-based tactile simulator for GelSight/Xense sensors in Isaac Sim.

Replaces BOTH Taxim (optical) and FOTS (marker motion) with a single FEM solve
per environment per step. The existing GelSightSensor init logic auto-shares a
single XenSimSimulator instance when optical_sim_cfg and marker_motion_sim_cfg
carry the same simulation_approach_class.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as F  # noqa: N812

from ..gelsight_simulator import GelSightSimulator
from .image_utils import (
    build_calibrated_marker_texture,
    normalize_xensim_image,
    xensim_contact_mask,
)

if TYPE_CHECKING:
    from ...gelsight_sensor import GelSightSensor
    from .xensim_sim_cfg import XenSimSimulatorCfg


class XenSimSimulator(GelSightSimulator):
    """FEM-based tactile simulator wrapping XenSim FemSensor.

    One FemSensor instance per environment.  Because XenSim operates on numpy
    arrays (CPU, single-instance), multi-env simulation loops sequentially over
    environments.  This is acceptable for replay / evaluation (typically 1 env)
    but may be slow for large-scale RL training.
    """

    cfg: XenSimSimulatorCfg

    def __init__(self, sensor: GelSightSensor, cfg: XenSimSimulatorCfg):
        super().__init__(sensor=sensor, cfg=cfg)
        self._xensim_instances: list = []          # FemSensor per env
        self._cached_tactile_rgb: torch.Tensor | None = None
        self._cached_marker_motion: torch.Tensor | None = None
        self._cached_force: torch.Tensor | None = None
        self._reference_marker_3d: list[np.ndarray | None] = []
        self._step_done: bool = False
        self._reference_no_contact_mm: float = 0.0
        self._init_marker_pos_np: np.ndarray | None = None   # (num_markers, 2)
        self._init_marker_pos_tensor: torch.Tensor | None = None

    # ------------------------------------------------------------------
    #  Initialization
    # ------------------------------------------------------------------

    def _initialize_impl(self):  # noqa: C901
        # -- resolve NPZ paths -------------------------------------------------
        _calibrate = self._resolve_asset_path(self.cfg.calibrate_file, "g1-ws_table.npz")
        _fem = self._resolve_asset_path(self.cfg.fem_file, "g1-ws.npz")

        self._reference_no_contact_mm = (
            self.cfg.gelpad_to_camera_min_distance + self.cfg.gelpad_height
        ) * 1000.0

        self._num_envs = self.sensor._num_envs
        self._device = self.cfg.device if self.cfg.device else self.sensor.device

        # -- compute initial marker positions in 2D pixel space ------------------
        self._init_marker_pos_np = self._compute_initial_marker_pos()
        self._init_marker_pos_tensor = torch.tensor(
            self._init_marker_pos_np, device=self._device, dtype=torch.float32
        )

        # -- lazy import xensim (so module loads fine without it) ---------------
        try:
            from xensim.core import FemSensor, make_transform
        except ImportError as exc:
            raise ImportError(
                "XenSim is not installed.  Install it with:\n"
                "  pip install /path/to/xensim-1.0.0-cp311-*.whl\n"
                f"Original error: {exc}"
            ) from exc

        self._FemSensor = FemSensor
        self._make_transform = make_transform

        # -- pre-allocate output buffers ----------------------------------------
        n, h, w = self._num_envs, self.cfg.tactile_img_res[1], self.cfg.tactile_img_res[0]
        n_markers = self.cfg.num_markers

        self._cached_tactile_rgb = torch.zeros(
            (n, h, w, 3), device=self._device, dtype=torch.uint8
        )
        self._cached_marker_motion = torch.zeros(
            (n, 2, n_markers, 2), device=self._device, dtype=torch.float32
        )
        # init marker positions (same for all envs)
        self._cached_marker_motion[:, 0, :, :] = self._init_marker_pos_tensor

        self._cached_force = torch.zeros(
            (n, self.cfg.num_force_nodes, 3), device=self._device, dtype=torch.float32
        )

        # -- create FemSensor instances lazily (on first step) -------------------
        self._xensim_instances = [None] * n
        self._reference_marker_3d = [None] * n
        self._step_done = False

        print(
            f"[XenSim] Initialized.  calibrate={_calibrate}\n"
            f"         fem={_fem}\n"
            f"         depth_size={self.cfg.depth_size}  render_size={self.cfg.render_size}\n"
            f"         tactile_img_res={self.cfg.tactile_img_res}\n"
            f"         num_markers={n_markers}  grid={self.cfg.num_marker_rows}x{self.cfg.num_marker_cols}\n"
            f"         ref_no_contact_mm={self._reference_no_contact_mm:.2f}\n"
            f"         num_envs={n}"
        )
        if n > 1:
            print(
                f"[XenSim] WARNING: num_envs={n} > 1.  "
                "XenSim is single-instance; each env runs sequentially.  "
                "Performance may be poor for large-scale training."
            )

    # ------------------------------------------------------------------
    #  Core simulation
    # ------------------------------------------------------------------

    def _ensure_step(self):
        """Run one FEM step across all environments (cached per sensor update)."""
        if self._step_done:
            return

        height_map = self.sensor._data.output["height_map"]  # (N, H_cam, W_cam) mm
        n_envs = height_map.shape[0]

        for env_id in range(n_envs):
            # -- convert height_map to XenSim depth ----------------------------
            hm = height_map[env_id]  # (H_cam, W_cam) torch, mm
            depth_np = self._depth_to_xensim(hm)

            # resize to XenSim FEM depth_size
            d_w, d_h = self.cfg.depth_size  # XenSim config is (W, H); numpy image is (H, W)
            if depth_np.shape != (d_h, d_w):
                depth_np = cv2.resize(depth_np, (d_w, d_h), interpolation=cv2.INTER_LINEAR)

            # -- ensure FemSensor instance exists -----------------------------
            if self._xensim_instances[env_id] is None:
                self._xensim_instances[env_id] = self._create_fem_sensor()
                self._reference_marker_3d[env_id] = self._initialize_reference_marker(
                    self._xensim_instances[env_id]
                )

            # -- run FEM step -------------------------------------------------
            fem = self._xensim_instances[env_id]
            obj_pose = self._estimate_object_pose_from_depth(fem, depth_np)
            if obj_pose is None:
                fem.step(depth_np)
            else:
                fem.step(depth_np, obj_pose=obj_pose)

            # -- collect outputs ----------------------------------------------
            img = fem.get_image()                # (H_out, W_out, 3) uint8
            img = normalize_xensim_image(img, self.cfg.tactile_img_res)
            marker_3d = fem.get_marker()         # (rows, cols, 3) float32 mm
            force_3d = fem.get_force()           # (rows, cols, 3) float32

            # store
            self._cached_tactile_rgb[env_id] = torch.from_numpy(img).to(self._device)
            marker_2d = self._marker_3d_to_2d(marker_3d, env_id)
            self._cached_marker_motion[env_id, 1] = torch.from_numpy(marker_2d).to(self._device)

            # Force: XenSim returns (num_nodes, 3) already flat
            force_flat = force_3d.reshape(-1, 3)
            if force_flat.shape[0] != self.cfg.num_force_nodes:
                raise ValueError(
                    "XenSim force node count mismatch: "
                    f"cfg.num_force_nodes={self.cfg.num_force_nodes}, "
                    f"but FemSensor returned {force_flat.shape[0]}. "
                    "Update XenSimSimulatorCfg.num_force_nodes to match the FEM asset."
                )
            self._cached_force[env_id] = torch.from_numpy(force_flat).to(self._device)

        self._step_done = True

    # ------------------------------------------------------------------
    #  GelSightSimulator interface
    # ------------------------------------------------------------------

    def optical_simulation(self) -> torch.Tensor:
        """Return simulated tactile RGB image.  Shape (N, H, W, 3) uint8."""
        self._ensure_step()
        return self._cached_tactile_rgb

    def marker_motion_simulation(self) -> torch.Tensor:
        """Return marker motion data.  Shape (N, 2, num_markers, 2)."""
        self._ensure_step()
        return self._cached_marker_motion

    def marker_motion_rendering(self) -> torch.Tensor | None:
        """Render marker arrows over the tactile image.  Shape (N, H, W, 3) uint8."""
        self._ensure_step()
        rendered = torch.zeros_like(self._cached_tactile_rgb)
        for env_id in range(self._num_envs):
            rendered[env_id] = self._render_marker_overlay(env_id)
        return rendered

    def compute_indentation_depth(self) -> torch.Tensor:
        """Scalar indentation depth [mm] per env (same formula as Taxim for API compat).

        Uses the sensor height_map directly — does NOT require a FEM step,
        so it works even before the first call to optical/marker simulation.
        """
        height_map = self.sensor._data.output["height_map"] / 1000.0  # mm → m
        min_dist = height_map.amin(dim=(1, 2))  # (N,)  closest point in meters
        dist_raw = min_dist - self.cfg.gelpad_to_camera_min_distance
        dist = torch.where(dist_raw < 0, 0.0, dist_raw)
        indent = torch.where(
            dist <= self.cfg.gelpad_height,
            (self.cfg.gelpad_height - dist) * 1000.0,
            torch.zeros_like(dist),
        )
        return indent

    def reset(self):
        """Reset all FemSensor instances and clear cached state."""
        for fem in self._xensim_instances:
            if fem is not None:
                self._close_fem_sensor(fem)
        self._xensim_instances = [None] * self._num_envs
        self._reference_marker_3d = [None] * self._num_envs
        self._step_done = False
        if self._cached_marker_motion is not None:
            self._cached_marker_motion[:, 1, :, :] = 0.0
        if self._cached_force is not None:
            self._cached_force.zero_()

    def begin_update(self):
        """Invalidate cached FEM outputs for the next sensor frame."""
        self._step_done = False

    # ------------------------------------------------------------------
    #  Public helpers
    # ------------------------------------------------------------------

    def get_force_data(self) -> torch.Tensor:
        """Return per-node contact force.  Shape (N, num_force_nodes, 3) float32."""
        self._ensure_step()
        return self._cached_force

    # ------------------------------------------------------------------
    #  Debug visualization
    # ------------------------------------------------------------------

    def _set_debug_vis_impl(self, debug_vis: bool):
        pass  # XenSim has its own glfw window (cfg.visible); skip omni.ui for now.

    def _debug_vis_callback(self, event):
        pass

    # ==================================================================
    #  Internal helpers
    # ==================================================================

    @staticmethod
    def _resolve_asset_path(cfg_path: str, relative_path: str) -> str:
        """Resolve a XenSim FEM asset path.

        Priority:
          1. Explicit path in cfg (if non-empty and exists).
          2. Auto-find from installed xensim wheel via importlib.resources.
        """
        if cfg_path:
            expanded = os.path.abspath(os.path.expanduser(cfg_path))
            if os.path.exists(expanded):
                return expanded
            raise FileNotFoundError(f"XenSim asset not found: {expanded}")

        # Auto-resolve from xensim wheel
        try:
            from importlib.resources import files

            import xensim

            asset = files("xensim") / "assets" / "fem" / relative_path
            if asset.is_file():
                return str(asset)
        except (ImportError, ModuleNotFoundError):
            pass

        raise FileNotFoundError(
            f"XenSim asset '{relative_path}' not found.  "
            "Either install the xensim package, or provide explicit paths "
            "via XenSimSimulatorCfg.calibrate_file / fem_file."
        )

    def _compute_initial_marker_pos(self) -> np.ndarray:
        """Compute initial 2D pixel positions for the marker grid.

        Returns (num_markers, 2) float32 — (x_pixel, y_pixel).
        """
        rows = self.cfg.num_marker_rows   # 11
        cols = self.cfg.num_marker_cols   # 20
        xs = self.cfg.marker_x0_pix + np.arange(cols, dtype=np.float32) * self.cfg.marker_dx_pix
        ys = self.cfg.marker_y0_pix + np.arange(rows, dtype=np.float32) * self.cfg.marker_dy_pix
        xx, yy = np.meshgrid(xs, ys)  # both (rows, cols)
        return np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float32)

    def _create_fem_sensor(self):
        """Create a single FemSensor instance."""
        calib = self._resolve_asset_path(self.cfg.calibrate_file, "g1-ws_table.npz")
        fem = self._resolve_asset_path(self.cfg.fem_file, "g1-ws.npz")
        fem_sensor = self._FemSensor(
            calibrate_file=calib,
            fem_file=fem,
            depth_size=self.cfg.depth_size,
            render_size=self.cfg.render_size,
            marker_row_col=(self.cfg.num_marker_rows, self.cfg.num_marker_cols),
            marker_dx_dy_mm=(
                self.cfg.marker_dx_pix / self.cfg.marker_mm_to_pixel,
                self.cfg.marker_dy_pix / self.cfg.marker_mm_to_pixel,
            ),
            visible=self.cfg.visible,
        )
        try:
            self._configure_marker_texture(fem_sensor)
        except Exception:
            self._close_fem_sensor(fem_sensor)
            raise
        return fem_sensor

    @staticmethod
    def _close_fem_sensor(fem) -> None:
        """Release an existing FemSensor before replacing it."""
        exit_method = getattr(fem, "__exit__", None)
        if callable(exit_method):
            exit_method(None, None, None)
            return
        terminate = getattr(fem, "terminate", None)
        if callable(terminate):
            terminate()

    def _configure_marker_texture(self, fem) -> None:
        """Align the FEM image marker texture with the calibrated Xense grid."""
        texture = build_calibrated_marker_texture(
            self._init_marker_pos_np,
            image_size=self.cfg.tactile_img_res,
            existing_texture=fem.marker_tex_np,
            marker_radius=self.cfg.marker_texture_radius,
            texture_factory=type(fem).make_marker_texture,
        )
        marker_texture = getattr(fem, "marker_tex", None)
        setter = getattr(marker_texture, "setTexture", None)
        if not callable(setter):
            raise RuntimeError("FemSensor marker_tex must expose setTexture().")
        fem.marker_tex_np = texture
        setter(texture)

    def _depth_to_xensim(self, height_map_mm: torch.Tensor) -> np.ndarray:
        """Convert TacManip height_map (mm, camera distance) to XenSim depth (mm).

        TacManip:  height_map ≈ 29.8 mm (no contact), ≈ 27.1 mm (full indent).
        XenSim:    depth < 0 = indentation, depth >= 0 = no contact.

        Formula:  xensim_depth = height_map - reference_no_contact_mm
        """
        depth_np = height_map_mm.cpu().numpy().astype(np.float32)
        if not np.any(depth_np):
            return np.zeros_like(depth_np)
        return depth_np - self._reference_no_contact_mm

    def _marker_3d_to_2d(self, marker_3d: np.ndarray, env_id: int) -> np.ndarray:
        """Convert XenSim marker 3D coords (mm) to 2D pixel positions.

        marker_3d: (rows, cols, 3) — (x, y, z) in mm
        returns:   (rows*cols, 2)   — (x_pixel, y_pixel)
        """
        flat = marker_3d.reshape(-1, 3)  # (N, 3)
        reference = self._reference_marker_3d[env_id]
        if reference is None:
            raise RuntimeError("XenSim reference marker positions were not initialized.")
        ref_flat = reference.reshape(-1, 3)
        displacement_xy_mm = flat[:, :2] - ref_flat[:, :2]
        pixel_x = self._init_marker_pos_np[:, 0] + displacement_xy_mm[:, 0] * self.cfg.marker_mm_to_pixel
        # Image y grows downward, while FemSensor y grows in the sensor frame.
        pixel_y = self._init_marker_pos_np[:, 1] - displacement_xy_mm[:, 1] * self.cfg.marker_mm_to_pixel
        return np.stack([pixel_x, pixel_y], axis=1).astype(np.float32)

    def _initialize_reference_marker(self, fem) -> np.ndarray:
        """Record FemSensor's absolute no-contact marker coordinates."""
        d_w, d_h = self.cfg.depth_size
        zero_depth = np.zeros((d_h, d_w), dtype=np.float32)
        fem.step(zero_depth)
        return fem.get_marker().copy()

    def _estimate_object_pose_from_depth(self, fem, depth_np: np.ndarray):
        """Approximate obj_pose from the contact centroid, matching XenSim examples."""
        if not self.cfg.use_depth_centroid_pose:
            return None
        contact_mask = xensim_contact_mask(
            depth_np,
            threshold_mm=self.cfg.object_pose_contact_threshold_mm,
        )
        if not np.any(contact_mask):
            return None

        ys, xs = np.nonzero(contact_mask)
        cx = float(xs.mean())
        cy = float(ys.mean())
        depth_h, depth_w = depth_np.shape
        gel_w_mm = float(getattr(fem, "gel_w_mm", depth_w))
        gel_h_mm = float(getattr(fem, "gel_h_mm", depth_h))
        dx_mm = (cx - depth_w / 2.0) * gel_w_mm / depth_w
        dy_mm = (depth_h / 2.0 - cy) * gel_h_mm / depth_h
        press_mm = max(0.0, -float(depth_np.min()))
        return self._make_transform(x=dx_mm, y=dy_mm, z=-press_mm)

    def _render_marker_overlay(self, env_id: int) -> torch.Tensor:
        """Draw marker-motion arrows over the tactile RGB image for one env."""
        bg = self._cached_tactile_rgb[env_id].cpu().numpy().copy()  # (H, W, 3)
        init_pos = self._cached_marker_motion[env_id, 0].cpu().numpy()   # (M, 2)
        curr_pos = self._cached_marker_motion[env_id, 1].cpu().numpy()   # (M, 2)

        for i in range(self.cfg.num_markers):
            pt1 = (int(init_pos[i, 0]), int(init_pos[i, 1]))
            pt2 = (int(curr_pos[i, 0]), int(curr_pos[i, 1]))
            # clamp to image bounds
            h, w = bg.shape[:2]
            if 0 <= pt1[0] < w and 0 <= pt1[1] < h and 0 <= pt2[0] < w and 0 <= pt2[1] < h:
                cv2.arrowedLine(bg, pt1, pt2, (0, 255, 0), 1, tipLength=0.3)

        return torch.from_numpy(bg).to(self._device)
