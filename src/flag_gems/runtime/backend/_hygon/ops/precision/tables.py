# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Storage format for the opt-in Hygon scalar function tables."""

import hashlib
from pathlib import Path

import numpy as np

# Entry counts and SHA-256 of the little-endian FP32 values, in archive order.
TABLES = {
    "rsqrt": (
        16777216,
        "218fc04d271773269367dedf4cff9ff719081b1218c3d67d248d8d6126040246",
    ),
    "gelu-derivative": (
        65536,
        "d5bf9f8a10f443afd7f22cd5c290b7bbaae7f2061d80b015a525e3795d7f40b8",
    ),
    "exp.neg": (
        265289728,
        "26d836d6fdf1ff32156aa3bd62458ce9fa66cce106d4bbc0c42684042b4bc5d1",
    ),
    "log": (
        150996993,
        "95b11d1fabe3bb02a4bdee72368bc62eaabf83f74892f9a9a54af0ef01707fff",
    ),
}


def read_table(directory: Path, name: str):
    count, digest = TABLES[name]
    path = directory / (name + ".f32")
    if path.stat().st_size != 4 * count:
        raise ValueError(f"Incorrect size of scalar table {path}")
    # Copy-on-write permits a tensor view without modifying the on-disk data.
    values = np.memmap(path, mode="c", dtype="<f4", shape=(count,))
    if hashlib.sha256(values).hexdigest() != digest:
        raise ValueError(f"Invalid SHA-256 of scalar table {path}")
    return values
