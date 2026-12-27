# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import logging
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_gems.ops.amax import amax
from flag_gems.ops.contiguous import contiguous
from flag_gems.ops.sum import sum_dim
from flag_gems.runtime import torch_device_fn

from . import lookup

logger = logging.getLogger(__name__)


@lru_cache(maxsize=8)
def _attention_tables(device):
    # Most differences between BF16 scores have 12 trailing zero bits.
    # Store those exact entries together for locality, without interpolation.
    full = lookup("exp.neg", device)
    return full, contiguous(full[::4096])


@triton.jit
def _exp_neg(x, table, compact=None):
    bits = tl.abs(x).to(tl.int32, bitcast=True)
    key = bits - (102 << 23)
    addr = table + key
    if compact is not None:
        addr = tl.where(key % 4096 == 0, compact + key // 4096, addr)
    result = tl.load(
        addr, (key >= 0) & (key < 265289728), other=tl.where(key < 0, 1.0, 0.0)
    )
    return tl.where(bits > 0x7F800000, float("nan"), result)


@triton.jit
def _fold(v, groups: tl.constexpr, half: tl.constexpr):
    a, b = tl.split(tl.permute(tl.reshape(v, (groups, 2, half)), (0, 2, 1)))
    return a + b


@triton.jit
def _warp_sum(v, groups: tl.constexpr):
    v16 = _fold(v, groups, 16)
    v8 = _fold(v16, groups, 8)
    v4 = _fold(v8, groups, 4)
    v2 = _fold(v4, groups, 2)
    return tl.sum(v2, axis=1)


@triton.jit
def _reduce(v, threads: tl.constexpr):
    blocks = _warp_sum(v, threads // 32)
    if threads == 32:
        return tl.sum(blocks, axis=0)
    elif threads == 1024:
        return tl.sum(_warp_sum(blocks, 1), axis=0)
    else:
        v8 = _fold(blocks, 1, 8)
        v4 = _fold(v8, 1, 4)
        v2 = _fold(v4, 1, 2)
        return tl.sum(tl.sum(v2, axis=1), axis=0)


@triton.jit
def _forward(X, Out, Table, Compact, W: tl.constexpr, T: tl.constexpr):
    base = tl.program_id(0) * W
    lanes = tl.arange(0, T)
    m = tl.max(tl.load(X + base + tl.arange(0, W)).to(tl.float32), axis=0)
    values = ()
    partial = tl.full((T,), 0.0, tl.float32)
    for i in tl.static_range(W // T):
        x = tl.load(X + base + i * T + lanes).to(tl.float32)
        v = _exp_neg(x - m, Table, Compact)
        partial += v
        values += (v,)
    total = _reduce(partial, T)
    for i in tl.static_range(W // T):
        z = tl.div_rn(values[i], tl.full((T,), 1.0, tl.float32) * total)
        tl.store(Out + base + i * T + lanes, z)


@triton.jit
def _backward(DY, Y, DX, W: tl.constexpr, T: tl.constexpr, V: tl.constexpr):
    base = tl.program_id(0) * W
    lanes = tl.arange(0, T) * V
    total = tl.full((T,), 0.0, tl.float32)
    for i in tl.static_range(W // T):
        off = base + lanes + i // V * (T * V) + i % V
        total += tl.load(DY + off) * tl.load(Y + off)
    dot = _reduce(total, T)
    col = base + tl.arange(0, W)
    y = tl.load(Y + col)
    dy = tl.load(DY + col)
    tl.store(DX + col, tl.fma(-y, dot, y * dy))


def attention_forward(x):
    w = x.size(-1)
    assert w in (512, 4096)
    y = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    with torch_device_fn.device(x.device):
        _forward[(x.numel() // w,)](
            contiguous(x),
            y,
            *_attention_tables(x.device),
            w,
            32 if w == 512 else 1024,
            num_warps=1 if w == 512 else 8,
            enable_fp_fusion=False,
        )
    return y


def attention_backward(dy, y, dtype):
    w = y.size(-1)
    assert w in (512, 4096)
    dx = torch.empty(y.shape, dtype=dtype, device=y.device)
    with torch_device_fn.device(y.device):
        _backward[(y.numel() // w,)](
            contiguous(dy),
            contiguous(y),
            dx,
            w,
            32 if w == 512 else 512,
            1 if w == 512 else 4,
            num_warps=1 if w == 512 else 8,
            enable_fp_fusion=False,
        )
    return dx


@triton.jit
def _normalizer(X, Max, Exponents, Log, Out):
    row = tl.program_id(0)
    m = tl.load(Max + row)
    lane = tl.arange(0, 1024)
    acc = tl.zeros((1024,), tl.float32)
    for i in range(64):
        for j in tl.static_range(4):
            offset = row * 262208 + i * 4096 + lane * 4 + j
            x = tl.load(X + offset)
            e = _exp_neg(x - m, Exponents)
            acc += e
    offset = row * 262208 + 262144 + lane
    x = tl.load(X + offset, lane < 64, -float("inf"))
    acc += _exp_neg(x - m, Exponents)
    total = _reduce(acc, 1024)
    index = total.to(tl.int32, bitcast=True) - (127 << 23)
    value = tl.load(Log + index, (index >= 0) & (index < 150996993), float("nan"))
    tl.store(Out + row, value)


@triton.jit
def _apply(X, Max, Norm, Y, Size, BLOCK: tl.constexpr):
    k = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = k < Size
    m = tl.load(Max + k // 262208, ok, 0.0)
    r = tl.load(Norm + k // 262208, ok, 0.0)
    x = tl.load(X + k, ok, 0.0)
    tl.store(Y + k, (x - m) - r, ok)


@triton.jit
def _derivative(DY, Y, Total, Exponents, DX, Size, BLOCK: tl.constexpr):
    k = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = k < Size
    y = tl.load(Y + k, ok, 0.0)
    dy = tl.load(DY + k, ok, 0.0)
    total = tl.load(Total + k // 262208, ok, 0.0)
    ex = _exp_neg(y, Exponents)
    tl.store(DX + k, tl.fma(-ex, total, dy), ok)


def log_forward(x):
    x = contiguous(x)
    maximum = amax(x, dim=[-1])
    norm = torch.empty_like(maximum)
    y = torch.empty_like(x)
    with torch_device_fn.device(x.device):
        _normalizer[(maximum.numel(),)](
            x,
            maximum,
            lookup("exp.neg", x.device),
            lookup("log", x.device),
            norm,
            num_warps=8,
            enable_fp_fusion=False,
        )
        _apply[(triton.cdiv(x.numel(), 1024),)](x, maximum, norm, y, x.numel(), 1024)
    return y


def log_backward(dy, y):
    dx = torch.empty_like(y, memory_format=torch.contiguous_format)
    total = sum_dim(dy, [-1])
    with torch_device_fn.device(y.device):
        _derivative[(triton.cdiv(y.numel(), 1024),)](
            contiguous(dy),
            contiguous(y),
            total,
            lookup("exp.neg", y.device),
            dx,
            y.numel(),
            1024,
        )
    return dx


def _supported(x, dim, attention):
    shapes = ((1, 16, 4096, 4096), (1, 8, 512, 512)) if attention else ((511, 262208),)
    return (
        x.device.type == "flagos"
        and x.dtype == torch.float32
        and tuple(x.shape) in shapes
        and dim in (-1, x.ndim - 1)
    )


def softmax(self, dim, half_to_float=False):
    logger.debug("GEMS_HYGON SOFTMAX")
    if _supported(self, dim, True) and not half_to_float:
        return attention_forward(self)
    from flag_gems.ops.softmax import softmax as generic

    return generic(self, dim, half_to_float)


def softmax_backward(grad_output, output, dim, input_dtype):
    logger.debug("GEMS_HYGON SOFTMAX_BACKWARD")
    if (
        _supported(output, dim, True)
        and grad_output.dtype == output.dtype
        and grad_output.shape == output.shape
        and grad_output.device == output.device
        and input_dtype == torch.float32
    ):
        return attention_backward(grad_output, output, input_dtype)
    from flag_gems.ops.softmax import softmax_backward as generic

    return generic(grad_output, output, dim, input_dtype)


def log_softmax(self, dim, half_to_float=False):
    logger.debug("GEMS_HYGON LOG_SOFTMAX")
    if _supported(self, dim, False) and not half_to_float:
        return log_forward(self)
    from flag_gems.ops.log_softmax import log_softmax as generic

    return generic(self, dim, half_to_float)


def log_softmax_backward(grad_output, output, dim, input_dtype):
    logger.debug("GEMS_HYGON LOG_SOFTMAX_BACKWARD")
    if (
        _supported(output, dim, False)
        and grad_output.dtype == output.dtype
        and grad_output.shape == output.shape
        and grad_output.device == output.device
        and input_dtype == torch.float32
    ):
        return log_backward(grad_output, output)
    from flag_gems.ops.log_softmax import log_softmax_backward as generic

    return generic(grad_output, output, dim, input_dtype)
