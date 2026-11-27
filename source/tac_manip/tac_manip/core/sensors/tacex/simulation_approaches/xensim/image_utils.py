"""Image helpers for XenSim output and marker textures."""

from collections.abc import Callable

import cv2
import numpy as np


def _require_rgb_uint8(image: np.ndarray, name: str) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError(f'{name} must be an np.ndarray')
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError(f'{name} must be HxWx3 uint8, got {image.shape} {image.dtype}')


def build_calibrated_marker_texture(
    marker_positions: np.ndarray,
    image_size: tuple[int, int],
    existing_texture: np.ndarray,
    marker_radius: int,
    texture_factory: Callable[..., np.ndarray],
) -> np.ndarray:
    """Create a FEM marker texture from calibrated image coordinates."""
    if (
        not isinstance(marker_positions, np.ndarray)
        or marker_positions.ndim != 2
        or marker_positions.shape[1] != 2
        or marker_positions.shape[0] == 0
        or not np.issubdtype(marker_positions.dtype, np.number)
        or np.iscomplexobj(marker_positions)
        or not np.isfinite(marker_positions).all()
    ):
        raise ValueError('marker_positions must be a finite real array with shape (N, 2)')

    width, height = image_size
    if any(type(value) is not int or value <= 0 for value in (width, height)):
        raise ValueError('image_size must contain positive Python integers')
    if (
        np.any(marker_positions[:, 0] < 0)
        or np.any(marker_positions[:, 0] >= width)
        or np.any(marker_positions[:, 1] < 0)
        or np.any(marker_positions[:, 1] >= height)
    ):
        raise ValueError('marker_positions must lie inside image_size')

    _require_rgb_uint8(existing_texture, 'existing_texture')
    if type(marker_radius) is not int or marker_radius <= 0:
        raise ValueError('marker_radius must be a positive Python integer')

    texture_size = (existing_texture.shape[1], existing_texture.shape[0])
    texture = texture_factory(
        marker_positions,
        (width, height),
        texture_size,
        marker_radius=marker_radius,
    )
    _require_rgb_uint8(texture, 'marker texture')
    if texture.shape != existing_texture.shape:
        raise ValueError(
            f'marker texture shape {texture.shape} does not match {existing_texture.shape}'
        )
    return np.ascontiguousarray(texture)


def xensim_contact_mask(depth_mm: np.ndarray, threshold_mm: float) -> np.ndarray:
    """Return depth pixels used for object-pose centroid estimation."""
    return depth_mm < threshold_mm


def normalize_xensim_image(
    image: np.ndarray, tactile_img_res: tuple[int, int]
) -> np.ndarray:
    """Validate and resize a XenSim RGB image for torch conversion."""
    _require_rgb_uint8(image, 'XenSim image')
    width, height = tactile_img_res
    if image.shape[:2] != (height, width):
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(image)
