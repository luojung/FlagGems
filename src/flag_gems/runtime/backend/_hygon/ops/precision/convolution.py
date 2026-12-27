# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Non-overlapping BF16 vision patches and ordered filter gradients."""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

from ..patch_conv import patch_conv2d
from .classifier import _outer_group
from .reductions import sum_channels

logger = logging.getLogger(__name__)


@triton.jit
def _patches(X, Out):
    patch = tl.program_id(0)
    lane = tl.arange(0, 1024)
    offset = (
        lane // 196 * 896 * 896
        + (patch // 64 * 14 + lane // 14 % 14) * 896
        + patch % 64 * 14
        + lane % 14
    )
    tl.store(Out + patch * 588 + lane, tl.load(X + offset, lane < 588, 0.0), lane < 588)


@triton.jit
def _patch_partials(DY, X, Out, ChannelStride, PixelStride, WIDTH: tl.constexpr):
    row = tl.program_id(0) * 32 + tl.arange(0, 32)
    col = tl.program_id(1) * 16 + tl.arange(0, 16)
    part = tl.program_id(2)
    acc = tl.zeros((32, 16), tl.float32)
    # Each of 14 partitions visits 32 consecutive spatial positions at a
    # time. The last, partially populated group ends at patch 4095.
    for i in range(0, 20):
        first = ((i // 2) * 14 + part) * 32 + (i % 2) * 16
        if first < 4096:
            acc = _outer_group(
                DY,
                X,
                row,
                col % WIDTH,
                first,
                acc,
                ChannelStride,
                PixelStride,
                WIDTH,
                1,
            )
    index = (part * 1152 + row[:, None]) * WIDTH + col[None, :]
    tl.store(Out + index, acc, col[None, :] < WIDTH)


@triton.jit
def _combine(Parts, Out, Size: tl.constexpr):
    index = tl.program_id(0) * 512 + tl.arange(0, 512)
    val = tl.load(Parts + index)
    for i in tl.static_range(1, 14):
        val += tl.load(Parts + i * Size + index)
    tl.store(Out + index, val)


def _patch_dw(dy, x):
    patches = torch.empty((4096, 588), device=x.device, dtype=x.dtype)
    parts = torch.empty((14, 1152, 588), device=x.device, dtype=torch.float32)
    dw = torch.empty((1152, 3, 14, 14), device=x.device, dtype=x.dtype)
    with torch_device_fn.device(x.device):
        _patches[(4096,)](x, patches)
        _patch_partials[(36, 37, 14)](
            dy,
            patches,
            parts,
            dy.stride(1),
            dy.stride(3),
            588,
            num_warps=2,
            num_stages=1,
        )
        _combine[(dw.numel() // 512,)](parts, dw, dw.numel())
    return dw


def _supported(
    x, weight, stride, padding, dilation, transposed, output_padding, groups
):
    return (
        x.device.type == "flagos"
        and x.shape == (1, 3, 896, 896)
        and x.is_contiguous()
        and weight.shape == (1152, 3, 14, 14)
        and weight.is_contiguous()
        and x.device == weight.device
        and x.dtype == weight.dtype == torch.bfloat16
        and all(
            isinstance(v, (tuple, list))
            for v in (stride, padding, output_padding, dilation)
        )
        and tuple(stride) in ((14,), (14, 14))
        and tuple(padding) in ((0,), (0, 0))
        and tuple(output_padding) in ((), (0,), (0, 0))
        and tuple(dilation) in ((1,), (1, 1))
        and groups == 1
        and not transposed
    )


def patch_forward(
    input, weight, bias, stride, padding, dilation, transposed, output_padding, groups
):
    if (
        _supported(
            input, weight, stride, padding, dilation, transposed, output_padding, groups
        )
        and bias is not None
        and bias.dtype == input.dtype
        and bias.device == input.device
        and bias.shape == (1152,)
        and bias.is_contiguous()
    ):
        y = torch.empty((1, 1152, 64, 64), device=input.device, dtype=input.dtype)
        patch_conv2d(input, weight, bias, y)
        return y
    return None


def convolution_backward(
    grad_output,
    input,
    weight,
    bias_sizes,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    groups,
    output_mask,
):
    logger.debug("GEMS_HYGON CONVOLUTION_BACKWARD")
    if (
        _supported(
            input, weight, stride, padding, dilation, transposed, output_padding, groups
        )
        and grad_output.dtype == input.dtype
        and grad_output.device == input.device
        and grad_output.shape == (1, 1152, 64, 64)
        and not output_mask[0]
        and output_mask[1]
        and grad_output.stride(2) == 64 * grad_output.stride(3)
    ):
        dw = _patch_dw(grad_output, input)
        db = None
        if output_mask[2]:
            pixels = grad_output.view(1152, 4096).t()
            db = sum_channels(pixels, False, strided=False)
            from flag_gems.ops.copy import copy_

            db = copy_(torch.empty_like(db, dtype=grad_output.dtype), db)
        return None, dw, db
    from flag_gems.ops.convolution_backward import convolution_backward as generic

    return generic(
        grad_output,
        input,
        weight,
        bias_sizes,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        groups,
        output_mask,
    )
