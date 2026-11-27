# UMI XENSE sensor configs (Taxim + FOTS; camera spawned under link)

from .xense_calibration import (
    LEFT_XENSE_CALIBRATION,
    RIGHT_XENSE_CALIBRATION,
    XenseCalibrationCfg,
    XenseMarkerGridCfg,
)
from .xense_taxim_fots import (
    UMI_XENSE_LEFT_TAXIM_FOTS_CFG,
    UMI_XENSE_RIGHT_TAXIM_FOTS_CFG,
)
from .xense_xensim import (
    UMI_XENSE_LEFT_XENSIM_CFG,
    UMI_XENSE_RIGHT_XENSIM_CFG,
)


def resolve_xense_tactile_backend_cfg(backend: str):
    """Resolve paired left/right UMI XENSE sensor configs for a tactile backend."""
    normalized_backend = backend.strip().lower()
    if normalized_backend == 'taxim_fots':
        return UMI_XENSE_LEFT_TAXIM_FOTS_CFG, UMI_XENSE_RIGHT_TAXIM_FOTS_CFG
    if normalized_backend == 'xensim':
        return UMI_XENSE_LEFT_XENSIM_CFG, UMI_XENSE_RIGHT_XENSIM_CFG
    raise ValueError(
        f"Unknown tactile backend '{backend}'. Expected 'taxim_fots' or 'xensim'."
    )


__all__ = [
    'UMI_XENSE_LEFT_TAXIM_FOTS_CFG',
    'UMI_XENSE_RIGHT_TAXIM_FOTS_CFG',
    'UMI_XENSE_LEFT_XENSIM_CFG',
    'UMI_XENSE_RIGHT_XENSIM_CFG',
    'resolve_xense_tactile_backend_cfg',
    'LEFT_XENSE_CALIBRATION',
    'RIGHT_XENSE_CALIBRATION',
    'XenseCalibrationCfg',
    'XenseMarkerGridCfg',
]
