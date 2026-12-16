"""Electrode layouts for Litke arrays.

The .npy files in core/probes/ are the (x, y) columns, in microns, of the
Kilosort channel maps the lab sorts with (LITKE_512_ARRAY.mat,
LITKE_519_ARRAY_30UM.mat, LITKE_519_ARRAY_120UM.mat). Row i is channel i,
i.e. Litke electrode i + 1 (electrode 0 is the TTL line, which the loaders
drop).

There is deliberately no default: an export written with the wrong layout
loads without error and silently corrupts every spatial result downstream.
The array header's array_id is printed for reference but not trusted, because
it is only as good as the recording configuration.
"""
from __future__ import annotations

import os

import numpy as np

_PROBE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "probes")

PRESETS = {
    "litke512_60um": "litke512_60um.npy",
    "litke519_30um": "litke519_30um.npy",
    "litke519_120um": "litke519_120um.npy",
}


def load_positions(spec: str, n_channels: int | None = None) -> np.ndarray:
    """Return a [n_channels, 2] float64 layout from a preset name or a .npy path.

    Raises ValueError if ``spec`` is neither, or if the layout's channel count
    differs from ``n_channels``.
    """
    if spec in PRESETS:
        path = os.path.join(_PROBE_DIR, PRESETS[spec])
    elif os.path.isfile(spec):
        path = spec
    else:
        raise ValueError(
            f"unknown array {spec!r}: use one of {sorted(PRESETS)} or a "
            "channel_positions.npy path"
        )
    pos = np.asarray(np.load(path), dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] < 2:
        raise ValueError(f"{path}: expected [n_channels, 2], got {pos.shape}")
    pos = pos[:, :2]
    if n_channels is not None and pos.shape[0] != int(n_channels):
        raise ValueError(
            f"{spec}: layout has {pos.shape[0]} channels, recording has {n_channels}"
        )
    return pos


def presets_for(n_channels: int) -> list[str]:
    """Preset names whose channel count matches ``n_channels``."""
    return [k for k in PRESETS if load_positions(k).shape[0] == int(n_channels)]
