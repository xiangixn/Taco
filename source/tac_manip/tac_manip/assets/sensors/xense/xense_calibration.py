"""Shared UMI XENSE calibration metadata used by tactile backends."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

_ASSETS_DATA_DIR = Path(__file__).resolve().parents[2] / 'data'


@dataclass(frozen=True)
class XenseMarkerGridCfg:
    """2D marker grid calibration in tactile image pixel coordinates."""

    num_markers_col: int
    num_markers_row: int
    x0: float
    y0: float
    dx: float
    dy: float

    @property
    def num_markers(self) -> int:
        return int(self.num_markers_col * self.num_markers_row)


@dataclass(frozen=True)
class XenseCalibrationCfg:
    """Shared per-finger XENSE calibration metadata."""

    calib_folder_path: Path
    tactile_img_res: tuple[int, int]
    gelpad_height: float
    gelpad_to_camera_min_distance: float
    marker_grid: XenseMarkerGridCfg
    input_color_format: str = 'rgb'
    marker_mm_to_pixel: float = 19.58

    @property
    def f0_file_path(self) -> Path:
        return self.calib_folder_path / 'dataPack.npz'

    @property
    def xensim_table_file_path(self) -> Path:
        return self.calib_folder_path / 'xensim_table.npz'


LEFT_XENSE_CALIBRATION = XenseCalibrationCfg(
    calib_folder_path=_ASSETS_DATA_DIR / 'Sensors/Xense/calibs/OG001939',
    tactile_img_res=(400, 700),
    gelpad_height=2.0 / 1000,
    gelpad_to_camera_min_distance=0.03035,
    marker_grid=XenseMarkerGridCfg(
        num_markers_col=11,
        num_markers_row=20,
        # 历史左侧网格：OG000165（后续沿用于 OG000165_new）。
        # 2026-08-22 / 4817ffe4；保留旧值，切勿用于当前 OG001939：
        # x0=27.98,
        # y0=44.79,
        # dx=33.90,
        # dy=31.91,
        # 当前仿真左侧 OG001939：2026-10-20 从自身 dataPack.npz['f0']
        # 的 220 个黑点中心拟合；400x700 图像，x 为列、y 为行，单位 px。
        x0=31.1983,
        y0=48.0891,
        dx=34.0288,
        dy=31.7009,
    ),
)

RIGHT_XENSE_CALIBRATION = XenseCalibrationCfg(
    calib_folder_path=_ASSETS_DATA_DIR / 'Sensors/Xense/calibs/OG001940',
    tactile_img_res=(400, 700),
    gelpad_height=2.0 / 1000,
    gelpad_to_camera_min_distance=0.0306,
    marker_grid=XenseMarkerGridCfg(
        num_markers_col=11,
        num_markers_row=20,
        # 历史右侧网格：OG000708（后续沿用于 OG000708_new）。
        # 2026-08-22 / 4817ffe4；保留旧值，切勿用于当前 OG001940：
        # x0=35.01,
        # y0=48.20,
        # dx=32.34,
        # dy=31.82,
        # 当前仿真右侧 OG001940：2026-10-20 从自身 dataPack.npz['f0']
        # 的 220 个黑点中心拟合；400x700 图像，x 为列、y 为行，单位 px。
        x0=29.6901,
        y0=47.9258,
        dx=33.8643,
        dy=31.7256,
    ),
)
