"""Canonical tactile_image layout names shared by convert and eval."""

from __future__ import annotations

TACTILE_IMAGE_LAYOUT_MOSAIC_4X4 = "mosaic_4x4"
TACTILE_IMAGE_LAYOUT_CURRENT_LR = "current_lr"
DEFAULT_TACTILE_IMAGE_LAYOUT = TACTILE_IMAGE_LAYOUT_MOSAIC_4X4
TACTILE_IMAGE_LAYOUT_ALIASES = {
    TACTILE_IMAGE_LAYOUT_MOSAIC_4X4: TACTILE_IMAGE_LAYOUT_MOSAIC_4X4,
    "history": TACTILE_IMAGE_LAYOUT_MOSAIC_4X4,
    TACTILE_IMAGE_LAYOUT_CURRENT_LR: TACTILE_IMAGE_LAYOUT_CURRENT_LR,
    "current": TACTILE_IMAGE_LAYOUT_CURRENT_LR,
}


def canonical_tactile_image_layout(value: str) -> str:
    try:
        return TACTILE_IMAGE_LAYOUT_ALIASES[str(value)]
    except KeyError as exc:
        known = ", ".join(TACTILE_IMAGE_LAYOUT_ALIASES)
        raise ValueError(f"Unknown tactile_image_layout: {value!r}; known: {known}") from exc
