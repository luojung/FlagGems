# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tiled FP32 layout conversions on Hygon."""

import torch
import triton
import triton.language as tl

from flag_gems.ops.copy import copy_
from flag_gems.runtime import torch_device_fn


@triton.jit
def _copy_swapped_rows(
    src,
    dst,
    CHANNELS: tl.constexpr,
    HEIGHT: tl.constexpr,
    WIDTH: tl.constexpr,
    STEP: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
):
    rows: tl.constexpr = 4
    # Order the programs by source address so neighboring programs read
    # neighboring rows even when the output's first two dimensions are swapped.
    row = tl.program_id(0) * rows + tl.arange(0, rows)
    lane = tl.arange(0, BLOCK_WIDTH)
    channel = row % CHANNELS
    height = row // CHANNELS
    mask = (row[:, None] < CHANNELS * HEIGHT) & (lane[None, :] < WIDTH)
    src_offset = (row[:, None] * WIDTH + lane[None, :]) * STEP
    dst_offset = (channel * HEIGHT + height)[:, None] * WIDTH + lane[None, :]
    values = tl.load(src + src_offset, mask, other=0)
    tl.store(dst + dst_offset, values, mask)


@triton.jit
def _transpose_interleaved_pairs(
    src,
    dst,
    CHANNELS: tl.constexpr,
    HEIGHT: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # Both layouts store the two FP32 elements together. Move each pair as an
    # opaque 64-bit value so the transpose never splits or converts its bits.
    src_pairs = tl.cast(src, tl.pointer_type(tl.int64))
    dst_pairs = tl.cast(dst, tl.pointer_type(tl.int64))
    height = tl.program_id(0) * BLOCK_H + tl.arange(0, BLOCK_H)
    width = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)
    channel = tl.program_id(2)

    src_offset = (width[:, None] * CHANNELS + channel) * HEIGHT + height[None, :]
    values = tl.load(
        src_pairs + src_offset,
        (width[:, None] < WIDTH) & (height[None, :] < HEIGHT),
        other=0,
    )
    dst_offset = (channel * HEIGHT + height[:, None]) * WIDTH + width[None, :]
    tl.store(
        dst_pairs + dst_offset,
        tl.trans(values),
        (height[:, None] < HEIGHT) & (width[None, :] < WIDTH),
    )


def _contiguous_layout(inp):
    if (
        inp.device.type not in ("cuda", "flagos")
        or inp.layout != torch.strided
        or inp.dtype != torch.float32
        or inp.is_conj()
        or inp.is_neg()
        or hasattr(inp, "fake_mode")
        or not 2**20 <= inp.numel() < 2**30
    ):
        return None

    dims = [
        (size, stride) for size, stride in zip(inp.shape, inp.stride()) if size != 1
    ]
    if len(dims) == 4 and dims[-1] == (2, 1):
        (channels, cs), (height, hs), (width, ws), _ = dims
        if (
            cs == height * 2
            and hs == 2
            and ws == channels * height * 2
            and 64 <= height <= 1024
            and 16 <= width <= 1024
            and channels <= 65535
            and inp.data_ptr() % 8 == 0
        ):
            return ("pairs", channels, height, width, 1)
        if ws == 2:
            dims = dims[:2] + [(width * 2, 1)]

    if len(dims) == 3:
        (channels, cs), (height, hs), (width, step) = dims
        if (
            128 <= width <= 512
            and width % 16 == 0
            and step in (1, 2)
            and cs == width * step
            and hs == channels * cs
        ):
            return ("rows", channels, height, width, step)
    return None


class _ContiguousCopy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, memory_format, layout):
        out = torch.empty_like(inp, memory_format=memory_format)
        if layout is None:
            return copy_(out, inp)
        kind, channels, height, width, step = layout
        with torch_device_fn.device(inp.device):
            if kind == "pairs":
                block_h, block_w = 64, 16
                grid = (
                    triton.cdiv(height, block_h),
                    triton.cdiv(width, block_w),
                    channels,
                )
                _transpose_interleaved_pairs[grid](
                    inp, out, channels, height, width, block_h, block_w, num_warps=4
                )
            else:
                grid = (triton.cdiv(channels * height, 4),)
                _copy_swapped_rows[grid](
                    inp,
                    out,
                    channels,
                    height,
                    width,
                    step,
                    triton.next_power_of_2(width),
                    num_warps=4,
                )
        return out

    @staticmethod
    def backward(ctx, grad):
        return grad, None, None


def contiguous(inp, memory_format=torch.contiguous_format):
    if inp.is_contiguous(memory_format=memory_format):
        return inp
    if memory_format == torch.preserve_format:
        raise RuntimeError(
            "preserve memory format is unsupported by the contiguous operator"
        )
    if inp.is_meta or hasattr(inp, "fake_mode"):
        return torch.empty_like(inp, memory_format=memory_format)
    layout = (
        _contiguous_layout(inp) if memory_format == torch.contiguous_format else None
    )
    return _ContiguousCopy.apply(inp, memory_format, layout)
