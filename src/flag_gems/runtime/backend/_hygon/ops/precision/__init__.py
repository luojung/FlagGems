# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in kernels for the Hygon BF16 training profile on Torch-FL."""

import os
from functools import lru_cache
from pathlib import Path

import torch

TABLE_DIR = os.environ.get("FLAGGEMS_HYGON_BF16_TABLES")
ENABLED = bool(TABLE_DIR) and torch._C._get_privateuse1_backend_name() == "flagos"


@lru_cache(maxsize=8)
def lookup(name, device):
    """Load one verified, data-independent scalar function per device."""
    from .tables import read_table

    return torch.from_numpy(read_table(Path(TABLE_DIR), name)).to(device)


def register_backward(convolution_backward, embedding_dense_backward):
    """R9 has no FlagGems bridge for these two Boxing entries."""
    global _backward_lib
    # SpecOpRegistrar also loads the backend under a short module name.
    # Keep the library alive for the lifetime of the selected profile.
    lib = torch.library.Library("aten", "IMPL", "PrivateUse1")
    lib.impl("convolution_backward", convolution_backward)
    lib.impl("embedding_dense_backward", embedding_dense_backward)
    _backward_lib = lib
