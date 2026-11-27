#!/usr/bin/env python3
"""Build per-sensor XenSim tables using Xense no-contact reference images."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from importlib.resources import as_file, files
import os
from pathlib import Path
from runpy import run_path
import tempfile

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CALIBRATION_CONFIG = PROJECT_ROOT / 'source/tac_manip/tac_manip/assets/sensors/xense/xense_calibration.py'


def build_reference_table(base_table: Path, data_pack: Path, output: Path) -> None:
    """Copy XenSim weights and replace its reference image with Xense f0."""
    with np.load(base_table, allow_pickle=False) as source:
        if not {'weights', 'ref'} <= set(source.files):
            raise KeyError(f'{base_table} must contain weights and ref')
        weights = source['weights'].copy()
        source_ref = source['ref']

    with np.load(data_pack, allow_pickle=False) as source:
        if 'f0' not in source.files:
            raise KeyError(f'{data_pack} must contain f0')
        f0 = source['f0'].copy()

    if f0.shape != source_ref.shape:
        raise ValueError(f'f0 shape {f0.shape} does not match ref shape {source_ref.shape}')
    if f0.dtype != np.uint8 or f0.ndim != 3 or f0.shape[2] != 3:
        raise ValueError(f'f0 must be HxWx3 uint8, got {f0.shape} {f0.dtype}')

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output.parent,
            prefix=f'.{output.name}.',
            suffix='.npz',
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            np.savez_compressed(temporary, weights=weights, ref=f0)
        os.replace(temporary_path, output)
    except BaseException:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def main() -> None:
    """Build tables for both Xense sensors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-table', type=Path)
    args = parser.parse_args()

    # Load the shared metadata without importing tac_manip and registering Isaac environments.
    calibrations = run_path(str(CALIBRATION_CONFIG))
    base_context = (
        nullcontext(args.base_table)
        if args.base_table is not None
        else as_file(files('xensim') / 'assets' / 'fem' / 'g1-ws_table.npz')
    )

    with base_context as base_table:
        for name in ('LEFT_XENSE_CALIBRATION', 'RIGHT_XENSE_CALIBRATION'):
            sensor = calibrations[name]
            output = sensor.xensim_table_file_path
            build_reference_table(base_table, sensor.f0_file_path, output)
            print(f'Built {output}')


if __name__ == '__main__':
    main()
