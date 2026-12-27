# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import torch
import triton
import triton.language as tl

from flag_gems.ops.contiguous import contiguous
from flag_gems.runtime import torch_device_fn

from . import lookup
from .reductions import _inv


@triton.jit
def _pair(v, width: tl.constexpr):
    return tl.split(tl.permute(tl.reshape(v, (4, 2, width)), (0, 2, 1)))


@triton.jit
def _within(m, v, width: tl.constexpr, n):
    a, b = _pair(m, width)
    va, vb = _pair(v, width)
    d = a - b
    return (a + b) * 0.5, tl.fma((d * d) * n, 0.5, va + vb)


@triton.jit
def _stats(X, M, S, T):
    row = tl.program_id(0)
    lane = tl.arange(0, 128)
    base = X + row * 1152 + lane * 4
    mean = tl.load(base)
    variance = tl.zeros((128,), tl.float32)
    for i in tl.static_range(1, 12):
        x = tl.load(base + (i // 4) * 512 + i % 4, (lane < 32) | (i < 8), 0.0)
        d = x - mean
        m = tl.fma(d, 1.0 / (i + 1), mean)
        v = tl.fma(d, x - m, variance)
        if i < 8:
            mean, variance = m, v
        else:
            mean = tl.where(lane < 32, m, mean)
            variance = tl.where(lane < 32, v, variance)
    n = tl.where(tl.arange(0, 4)[:, None] == 0, 12.0, 8.0)
    m1, v1 = _within(mean, variance, 16, n)
    m2, v2 = _within(m1, v1, 8, n * 2)
    m3, v3 = _within(m2, v2, 4, n * 4)
    m4, v4 = _within(m3, v3, 2, n * 8)
    m5, v5 = _within(m4, v4, 1, n * 16)
    a, b = tl.split(tl.trans(tl.reshape(m5, (2, 2))))
    va, vb = tl.split(tl.trans(tl.reshape(v5, (2, 2))))
    wa = tl.where(tl.arange(0, 2) == 0, 3.0 / 5, 0.5)
    wb = tl.where(tl.arange(0, 2) == 0, 2.0 / 5, 0.5)
    pair_m = tl.fma(b, wb, a * wa)
    pair_v = tl.fma((a - b) * (a - b) * 256.0, wa, va + vb)
    u, w = tl.split(tl.reshape(pair_m, (1, 2)))
    vu, vw = tl.split(tl.reshape(pair_v, (1, 2)))
    mu = tl.sum(tl.fma(w, 4.0 / 9, u * (5.0 / 9)), 0)
    total = tl.sum(tl.fma((u - w) * (u - w) * 512.0, 5.0 / 9, vu + vw), 0)
    approx = total * (1.0 / 1152)
    var = tl.fma(tl.fma(approx, -1152.0, total), 1.0 / 1152, approx)
    inv = _inv(var + 1.0e-6, T)
    tl.store(M + row, mu)
    tl.store(S + row, inv)


@triton.jit
def _apply(X, W, B, M, S, Y, N, BS: tl.constexpr):
    i = tl.program_id(0) * BS + tl.arange(0, BS)
    r = i // 1152
    k = i % 1152
    x = tl.load(X + i, i < N, 0.0)
    w = tl.load(W + k)
    b = tl.load(B + k)
    m = tl.load(M + r, i < N, 0.0)
    s = tl.load(S + r, i < N, 0.0)
    y = tl.fma((x - m) * s, w, b)
    tl.store(Y + i, y, i < N)


def layer_norm(x, w, b):
    m = x.new_empty(x.shape[:-1] + (1,))
    s = torch.empty_like(m)
    y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    values = contiguous(x)
    with torch_device_fn.device(x.device):
        _stats[(m.numel(),)](
            values, m, s, lookup("rsqrt", x.device), num_warps=2, enable_fp_fusion=False
        )
        _apply[(triton.cdiv(x.numel(), 512),)](
            values, w, b, m, s, y, x.numel(), 512, enable_fp_fusion=False
        )
    return y, m, s


@triton.jit
def _sumlanes(v):
    a1, b1 = _pair(v, 16)
    a2, b2 = _pair(a1 + b1, 8)
    a3, b3 = _pair(a2 + b2, 4)
    a4, b4 = _pair(a3 + b3, 2)
    a5, b5 = _pair(a4 + b4, 1)
    a6, b6 = tl.split(tl.trans(tl.reshape(a5 + b5, (2, 2))))
    return tl.sum(a6 + b6, 0)


@triton.jit
def _dx(X, W, D, M, S, DX, WEIGHT_FIRST: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, 128)
    mean = tl.load(M + row)
    inv = tl.load(S + row)
    total = tl.zeros((128,), tl.float32)
    corr = tl.zeros((128,), tl.float32)
    for i in tl.static_range(12):
        k = lane * 4 + (i // 4) * 512 + i % 4
        j = row * 1152 + k
        x = tl.load(X + j, k < 1152, 0.0)
        dy = tl.load(D + j, k < 1152, 0.0)
        w = tl.load(W + k, k < 1152, 0.0)
        pair = dy * w
        total += pair
        corr = tl.fma(pair * (x - mean), inv, corr)
    a = _sumlanes(total)
    b = _sumlanes(corr)
    scale = inv * (1.0 / 1152)
    ids = tl.arange(0, 2048)
    offset = row * 1152 + ids
    x = tl.load(X + offset, ids < 1152, 0.0)
    dy = tl.load(D + offset, ids < 1152, 0.0)
    w = tl.load(W + ids, ids < 1152, 0.0)
    adj = (x - mean) * inv * b
    if WEIGHT_FIRST:
        result = (tl.fma(1152.0 * w, dy, -adj) - a) * scale
    else:
        result = (tl.fma(1152.0 * dy, w, -adj) - a) * scale
    tl.store(DX + offset, result, ids < 1152)


def grad_x(dy, x, m, s, w, weight_first=True):
    dx = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    with torch_device_fn.device(x.device):
        _dx[(m.numel(),)](
            contiguous(x),
            w,
            contiguous(dy),
            m,
            s,
            dx,
            weight_first,
            num_warps=2,
            enable_fp_fusion=False,
        )
    return dx


@triton.jit
def _fold(x, half: tl.constexpr, cols: tl.constexpr):
    a, b = tl.split(tl.permute(tl.reshape(x, (2, half, cols)), (1, 2, 0)))
    return a + b


@triton.jit
def _tree(x, cols: tl.constexpr):
    v16 = _fold(x, 16, cols)
    v8 = _fold(v16, 8, cols)
    v4 = _fold(v8, 4, cols)
    v2 = _fold(v4, 2, cols)
    return tl.sum(v2, 0)


@triton.jit
def _params(X, D, M, S, W, B, COLS: tl.constexpr):
    col = tl.program_id(0) * COLS + tl.arange(0, COLS)
    lane = tl.arange(0, 32)
    dw = tl.zeros((32, COLS), tl.float32)
    db = tl.zeros((32, COLS), tl.float32)
    for i in range(128):
        row = lane * 8 + (i // 8) * 256 + i % 8
        k = row[:, None] * 1152 + col[None, :]
        x = tl.load(X + k)
        dy = tl.load(D + k)
        mu = tl.load(M + row)
        inv = tl.load(S + row)
        dw = tl.fma(dy * (x - mu[:, None]), inv[:, None], dw)
        db += dy
    tl.store(W + col, _tree(dw, COLS))
    tl.store(B + col, _tree(db, COLS))


def affine(dy, x, m, s):
    w = x.new_empty(1152)
    b = torch.empty_like(w)
    with torch_device_fn.device(x.device):
        _params[(36,)](
            contiguous(x),
            contiguous(dy),
            m,
            s,
            w,
            b,
            32,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return w, b


def supports(x, shape, weight, bias):
    return (
        x.device.type == "flagos"
        and tuple(x.shape) == (1, 4096, 1152)
        and tuple(shape) == (1152,)
        and weight is not None
        and bias is not None
        and weight.shape == bias.shape == (1152,)
        and weight.dtype == bias.dtype == x.dtype == torch.float32
        and weight.device == x.device == bias.device
        and weight.is_contiguous()
        and bias.is_contiguous()
    )


def backward(dy, x, mean, rstd, weight):
    dx = grad_x(dy, x, mean, rstd, weight)
    dw, db = affine(dy, x, mean, rstd)
    return dx, dw, db
