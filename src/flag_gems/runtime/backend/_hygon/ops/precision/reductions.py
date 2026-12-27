# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.contiguous import contiguous
from flag_gems.runtime import torch_device_fn

from . import lookup

logger = logging.getLogger(__name__)


@triton.jit
def _halves(z, n: tl.constexpr):
    a, b = tl.split(tl.trans(tl.reshape(z, (2, n))))
    return a + b


@triton.jit
def _row_reduce(X, Y, width: tl.constexpr, MEAN: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.arange(0, 128)
    acc = tl.full((128,), 0.0, tl.float32)
    for i in range(0, width // 128):
        acc += tl.load(X + row * width + i * 128 + idx)
    even, odd = tl.split(tl.reshape(acc, (32, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    v16 = _halves(((a + b) + c) + d, 16)
    v8 = _halves(v16, 8)
    v4 = _halves(v8, 4)
    v2 = _halves(v4, 2)
    total = tl.sum(v2, 0)
    if MEAN:
        total *= 1.0 / width
    tl.store(Y + row, total)


@triton.jit
def _pool_reduce(X, Y, MEAN: tl.constexpr):
    row = tl.program_id(0)
    offset = tl.arange(0, 128)
    groups = ()
    for i in tl.static_range(4):
        partial = tl.full((128,), 0.0, tl.float32)
        for j in tl.static_range(4):
            k = (j * 4 + i) * 72 + offset
            partial += tl.load(X + row * 1152 + k, offset < 72, 0.0)
        groups += (partial,)
    lanes = ((groups[0] + groups[1]) + groups[2]) + groups[3]
    even, odd = tl.split(tl.reshape(lanes, (32, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    blocks = (a + c) + (b + d)
    low, high = tl.split(tl.permute(tl.reshape(blocks, (2, 2, 2, 4)), (1, 2, 3, 0)))
    l0, l1 = tl.split(tl.permute(low, (1, 2, 0)))
    v0, v1 = tl.split(tl.trans(l0))
    v2, v3 = tl.split(tl.trans(l1))
    h0, h1 = tl.split(tl.permute(high, (1, 2, 0)))
    v4, _ = tl.split(tl.trans(h0))
    result = _halves((((v0 + v1) + v2) + v3) + v4, 2)
    total = tl.sum(result, 0)
    if MEAN:
        total *= 1.0 / 1152
    tl.store(Y + row, total)


@triton.jit
def _inv(value, table):
    bits = value.to(tl.int32, bitcast=True)
    exponent = (bits >> 23) - 127
    index = (bits & 0x007FFFFF) | ((exponent & 1) << 23)
    factor = ((127 - (exponent >> 1)) << 23).to(tl.float32, bitcast=True)
    normal = tl.load(table + index) * factor
    # The table is defined on positive normal inputs. Scale subnormals by
    # their integer mantissa so the device cannot flush them to zero.
    mantissa = bits & 0x007FFFFF
    subnormal = (bits > 0) & (bits < 0x00800000)
    small = tl.rsqrt(mantissa.to(tl.float32)) * 2.6713738906281536e22
    special = tl.where(subnormal, small, tl.rsqrt(value))
    special = tl.where((bits < 0) & ((bits & 0x7FFFFFFF) != 0), float("nan"), special)
    return tl.where((bits >= 0x00800000) & (bits < 0x7F800000), normal, special)


@triton.jit
def _rsqrt(X, Y, T, N, BS: tl.constexpr):
    i = tl.program_id(0) * BS + tl.arange(0, BS)
    x = tl.load(X + i, i < N, 1.0)
    values = _inv(x, T)
    tl.store(Y + i, values, i < N)


@triton.jit
def _gelu_grad(X, D, Y, T, N, BS: tl.constexpr):
    i = tl.program_id(0) * BS + tl.arange(0, BS)
    x = tl.load(X + i, i < N, 0.0)
    dy = tl.load(D + i, i < N, 0.0).to(tl.float32)
    key = x.to(tl.uint16, bitcast=True).to(tl.int32)
    dx = dy * tl.load(T + key)
    tl.store(Y + i, dx.to(tl.bfloat16), i < N)


def reduce_rows(x, mean=True, keepdim=True, pool=False):
    width = x.size(-1)
    rows = x.numel() // width
    result = x.new_empty(x.shape[:-1] + ((1,) if keepdim else ()))
    with torch_device_fn.device(x.device):
        if width == 1152 and (pool or x.stride(-1) != 1):
            _pool_reduce[(rows,)](contiguous(x), result, mean, num_warps=1)
        else:
            _row_reduce[(rows,)](contiguous(x), result, width, mean, num_warps=1)
    return result


def invsqrt(x):
    result = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    with torch_device_fn.device(x.device):
        _rsqrt[(triton.cdiv(x.numel(), 256),)](
            contiguous(x), result, lookup("rsqrt", x.device), x.numel(), 256
        )
    return result


def gelu_grad(dy, x):
    result = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    with torch_device_fn.device(x.device):
        _gelu_grad[(triton.cdiv(x.numel(), 1024),)](
            contiguous(x),
            contiguous(dy),
            result,
            lookup("gelu-derivative", x.device),
            x.numel(),
            1024,
        )
    return result


@triton.jit
def _warp_rows(X, Y, M: tl.constexpr, V: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, 32)
    total = tl.zeros((32,), tl.float32)
    for j in tl.static_range(V):
        partial = tl.zeros((32,), tl.float32)
        for k in range(0, M // (32 * V)):
            offset = row * M + k * 32 * V + lane * V + j
            partial += tl.load(X + offset).to(tl.float32)
        total += partial
    v16 = _halves(total, 16)
    v8 = _halves(v16, 8)
    v4 = _halves(v8, 4)
    v2 = _halves(v4, 2)
    tl.store(Y + row, tl.sum(v2, 0))


@triton.jit
def _lanes(v, BS: tl.constexpr):
    even, odd = tl.split(tl.permute(tl.reshape(v, (2, 2, BS)), (0, 2, 1)))
    a, c = tl.split(tl.trans(even))
    b, d = tl.split(tl.trans(odd))
    return (a + c) + (b + d)


@triton.jit
def _partial(X, Y, M: tl.constexpr, N: tl.constexpr, P: tl.constexpr, BS: tl.constexpr):
    block = tl.program_id(1)
    lane = tl.arange(0, 4)
    col = tl.program_id(0) * BS + tl.arange(0, BS)
    result = tl.zeros((4, BS), tl.float32)
    for j in tl.static_range(4):
        partial = tl.zeros((4, BS), tl.float32)
        for k in range(0, tl.cdiv(M, 16 * P)):
            row = block * 4 + lane + (k * 4 + j) * 4 * P
            partial += tl.load(
                X + row[:, None] * N + col[None, :],
                (row[:, None] < M) & (col[None, :] < N),
                0.0,
            ).to(tl.float32)
        result += partial
    tl.store(Y + block * N + col, _lanes(result, BS), col < N)


@triton.jit
def _final(X, Y, N: tl.constexpr, P: tl.constexpr, BS: tl.constexpr):
    lane = tl.arange(0, 4)
    col = tl.program_id(0) * BS + tl.arange(0, BS)
    v = tl.zeros((4, BS), tl.float32)
    for k in range(0, tl.cdiv(P, 4)):
        row = lane + 4 * k
        v += tl.load(
            X + row[:, None] * N + col[None, :],
            (row[:, None] < P) & (col[None, :] < N),
            0.0,
        )
    tl.store(Y + col, _lanes(v, BS), col < N)


def sum_channels(x, keep=True, strided=None):
    cols = x.size(-1)
    rows = x.numel() // cols
    out = torch.empty((cols,), dtype=torch.float32, device=x.device)
    if strided is None:
        strided = x.stride(-1) != 1
    with torch_device_fn.device(x.device):
        if strided:
            v = 8 if x.dtype == torch.bfloat16 else 4
            values = contiguous(x.view(rows, cols).t())
            _warp_rows[(cols,)](values, out, rows, v, num_warps=1)
        else:
            p = (
                63
                if (rows, cols) == (4096, 4304)
                else (rows // 64 if rows >= 1024 else 1)
            )
            bs = 32
            buf = (
                torch.empty((p, cols), dtype=torch.float32, device=x.device)
                if p > 1
                else out
            )
            _partial[(triton.cdiv(cols, bs), p)](
                contiguous(x), buf, rows, cols, p, bs, num_warps=1
            )
            if p > 1:
                _final[(triton.cdiv(cols, bs),)](buf, out, cols, p, bs, num_warps=1)
    return out.view((1,) * (x.ndim - 1) + (cols,)) if keep else out


@triton.jit
def _sum511(X, Y):
    row = tl.program_id(0)
    lane = tl.arange(0, 64)
    partial = ()
    for j in tl.static_range(4):
        k = lane * 4 + j
        v = tl.load(X + row * 511 + k) + tl.load(X + row * 511 + 256 + k, k < 252, 0.0)
        if j == 0:
            v += tl.load(X + row * 511 + 508 + lane, lane < 3, 0.0)
        partial += (v,)
    total = ((partial[0] + partial[1]) + partial[2]) + partial[3]
    v32 = _halves(total, 32)
    v16 = _halves(v32, 16)
    v8 = _halves(v16, 8)
    v4 = _halves(v8, 4)
    v2 = _halves(v4, 2)
    tl.store(Y + row, tl.sum(v2, 0))


def sum511(x):
    assert x.size(-1) == 511 and x.dtype == torch.float32
    y = x.new_empty(x.shape[:-1])
    with torch_device_fn.device(x.device):
        _sum511[(y.numel(),)](contiguous(x), y, num_warps=1)
    return y


_RMS_SHAPES = {(1, 512, 2560), (1, 8, 512, 256), (1, 4, 512, 256), (1, 256, 1152)}
_RMS_STATS = {shape[:-1] + (1,) for shape in _RMS_SHAPES}
_CHANNEL_SHAPES = _RMS_SHAPES | {(4096, 1152), (4096, 4304)}


def statistics(x):
    return (
        x.device.type == "flagos"
        and x.dtype == torch.float32
        and tuple(x.shape) in _RMS_STATS
        and x.is_contiguous()
    )


def _last(x, dim, dtype):
    return (
        x.device.type == "flagos"
        and x.dtype == torch.float32
        and dtype in (None, torch.float32)
        and tuple(x.shape) in _RMS_SHAPES
        and dim in ([-1], [x.ndim - 1], (-1,), (x.ndim - 1,))
    )


def aligned_mean(inp, dim, keepdim, dtype):
    dims = [dim] if isinstance(dim, int) else dim
    if _last(inp, dims, dtype):
        return reduce_rows(inp, True, keepdim)
    return None


def sum(inp, *, dtype=None):
    logger.debug("GEMS_HYGON SUM")
    if (
        inp.device.type == "flagos"
        and inp.shape == (511,)
        and inp.dtype == torch.float32
        and dtype in (None, torch.float32)
    ):
        return sum511(inp)
    from flag_gems.ops.sum import sum as generic

    return generic(inp, dtype=dtype)


def aligned_sum(inp, dims, keepdim, dtype):
    if _last(inp, dims, dtype):
        return reduce_rows(inp, False, keepdim, pool=inp.shape == (1, 256, 1152))
    if (
        inp.device.type == "flagos"
        and tuple(inp.shape) in _CHANNEL_SHAPES
        and inp.dtype in (torch.float32, torch.bfloat16)
        and (dtype or inp.dtype) == torch.float32
        and isinstance(dims, (tuple, list))
        and tuple(dims) == tuple(range(inp.ndim - 1))
    ):
        return sum_channels(
            inp, keepdim, strided=inp.shape == (1, 256, 1152) or inp.stride(-1) != 1
        )
    return None


@triton.jit
def _rms_power(X, Y, N, DEGREE: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < N, 0.0)
    if DEGREE == 3:
        result = (x * x) * x
    elif DEGREE == 2:
        result = x * x
    else:
        result = x
    tl.store(Y + i, result, i < N)


def rms_power(x, degree):
    if degree == 3:
        if not statistics(x):
            return None
    elif (
        degree not in (1, 2)
        or x.device.type != "flagos"
        or x.dtype != torch.float32
        or tuple(x.shape) not in _RMS_SHAPES
        or not x.is_contiguous()
    ):
        return None
    out = torch.empty_like(x)
    block = 256 if degree == 3 else 1024
    with torch_device_fn.device(x.device):
        _rms_power[(triton.cdiv(x.numel(), block),)](x, out, x.numel(), degree, block)
    return out


@triton.jit
def _expand_scale(X, Y, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    scaled = tl.load(X + row) * (1.0 / WIDTH)
    tl.store(Y + row * WIDTH + col, scaled, col < WIDTH)


_EXPANDED_STRIDES = {
    (1, 256, 1152): (256, 1, 0),
    (1, 512, 2560): (512, 1, 0),
    (1, 4, 512, 256): (2048, 512, 1, 0),
    (1, 8, 512, 256): (4096, 512, 1, 0),
}


def expanded_division(x, other):
    if (
        x.device.type != "flagos"
        or x.dtype != torch.float32
        or not isinstance(other, (int, float))
        or x.stride() != _EXPANDED_STRIDES.get(tuple(x.shape))
        or other != x.size(-1)
    ):
        return None
    width = x.size(-1)
    y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    with torch_device_fn.device(x.device):
        _expand_scale[(x.numel() // width,)](x, y, width, triton.next_power_of_2(width))
    return y
