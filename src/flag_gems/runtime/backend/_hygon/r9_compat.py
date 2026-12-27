# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Legacy host bindings still requested by the R9 Torch-FL dispatcher."""

import logging

import torch

logger = logging.getLogger(__name__)


def lift(self):
    """ATen's backend lift is an identity. Preserve the input's storage and view."""
    logger.debug("GEMS_HYGON LIFT")
    return self


def lift_out(self, *, out=None):
    from flag_gems import copy_

    logger.debug("GEMS_HYGON LIFT_OUT")
    # R9's generated out bridge may request a functional return and copy it
    # into the provided output itself. Direct calls supply the output here.
    if out is None:
        out = torch.empty_like(self, memory_format=torch.contiguous_format)
    if self.dtype != out.dtype or self.device != out.device:
        raise RuntimeError("lift.out requires matching dtype and device")
    if self.shape != out.shape:
        out.resize_(self.shape)
    return copy_(out, self)
