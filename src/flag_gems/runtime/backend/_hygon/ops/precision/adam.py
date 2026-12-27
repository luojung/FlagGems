# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Preserve one FP32 fused update before writing BF16 AdamW state."""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _adam(P, A, B, Size, weight, OP: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < Size
    x = tl.load(P + i, mask, 0.0).to(tl.float32)
    a = tl.load(A + i, mask, 0.0).to(tl.float32)
    if OP == "lerp":
        result = tl.fma(a - x, weight, x)
    elif OP == "square":
        result = tl.fma(weight, a * a, x)
    else:
        b = tl.load(B + i, mask, 1.0).to(tl.float32)
        result = tl.fma(weight, tl.div_rn(a, b), x)
    tl.store(P + i, result.to(tl.bfloat16), mask)


def _supports(x, y, alpha):
    return (
        x.device.type == "flagos"
        and x.device == y.device
        and x.dtype == y.dtype == torch.bfloat16
        and x.ndim == 1
        and x.shape == y.shape
        and x.numel() > 0
        and x.is_contiguous()
        and y.is_contiguous()
        and isinstance(alpha, float)
        and not torch.is_grad_enabled()
    )


def _update(op, x, a, b, alpha):
    with torch_device_fn.device(x.device):
        _adam[(triton.cdiv(x.numel(), 1024),)](x, a, b, x.numel(), alpha, op, 1024)
    return x


def lerp_update(x, y, weight):
    if _supports(x, y, weight) and 0.0 < weight < 0.5:
        return _update("lerp", x, y, None, weight)
    return None


def addcmul_(inp, tensor1, tensor2, *, value=1.0):
    logger.debug("GEMS_HYGON ADDCMUL_")
    if (
        _supports(inp, tensor1, value)
        and _supports(inp, tensor2, value)
        and tensor1.data_ptr() == tensor2.data_ptr()
    ):
        return _update("square", inp, tensor1, None, value)
    from flag_gems.ops.addcmul import addcmul_ as generic

    return generic(inp, tensor1, tensor2, value=value)


def addcdiv_(inp, tensor1, tensor2, value=1.0):
    logger.debug("GEMS_HYGON ADDCDIV_")
    if _supports(inp, tensor1, value) and _supports(inp, tensor2, value):
        return _update("divide", inp, tensor1, tensor2, value)
    from flag_gems.ops.addcdiv import addcdiv_ as generic

    return generic(inp, tensor1, tensor2, value=value)
