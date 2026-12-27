# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.contiguous import contiguous
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _lookup(DY, Ids, Grad, Pad, Width: tl.constexpr, Block: tl.constexpr):
    pos = tl.program_id(0)
    tok = tl.load(Ids + pos)
    order = tl.arange(0, 512)
    same = tl.load(Ids + order) == tok
    first = tl.min(tl.where(same, order, 512), axis=0)
    if (pos == first) & (tok != Pad) & (tok >= 0) & (tok < 262208):
        col = tl.program_id(1) * Block + tl.arange(0, Block)
        acc = tl.zeros((Block,), tl.float32)
        for group in range(16):
            offsets = group * 32 + tl.arange(0, 32)
            selected = tl.load(Ids + offsets) == tok
            if tl.sum(selected.to(tl.int32), axis=0) > 0:
                partial = tl.zeros((Block,), tl.float32)
                for j in range(32):
                    row = group * 32 + j
                    if tl.load(Ids + row) == tok:
                        partial += tl.load(DY + row * Width + col).to(tl.float32)
                value = partial.to(tl.bfloat16).to(tl.float32)
                acc = (acc + value).to(tl.bfloat16).to(tl.float32)
        tl.store(Grad + tok * Width + col, acc)


def lookup_backward(dy, ids, rows, pad):
    width = dy.size(-1)
    assert ids.numel() == 512 and width % 128 == 0
    dw = dy.new_zeros((rows, width))
    with torch_device_fn.device(dy.device):
        _lookup[(512, width // 128)](
            contiguous(dy), contiguous(ids), dw, pad, width, 128, num_warps=2
        )
    return dw


def embedding_dense_backward(
    grad_output, indices, num_weights, padding_idx=-1, scale_grad_by_freq=False
):
    logger.debug("GEMS_HYGON EMBEDDING_DENSE_BACKWARD")
    if (
        grad_output.device.type == "flagos"
        and grad_output.dtype == torch.bfloat16
        and grad_output.shape == (1, 512, 2560)
        and indices.shape == (1, 512)
        and indices.dtype in (torch.int32, torch.int64)
        and grad_output.device == indices.device
        and num_weights == 262208
        and not scale_grad_by_freq
    ):
        return lookup_backward(grad_output, indices, num_weights, padding_idx)
    from flag_gems.ops.embedding_dense_backward import (
        embedding_dense_backward as generic,
    )

    return generic(grad_output, indices, num_weights, padding_idx, scale_grad_by_freq)
