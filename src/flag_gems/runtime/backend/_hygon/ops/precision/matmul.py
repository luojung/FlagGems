# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""BF16 matrix products with selective, ordered recomputation near rounding boundaries."""

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

# Matrix dimensions are (M, K, N). The two large classifier gradients have
# separate reduction orders and are handled before this table is consulted.
_LINEAR = {
    (256, 1152, 2560),
    (1152, 256, 2560),
    (256, 2560, 1152),
    (512, 2560, 262208),
    (4096, 1152, 1152),
    (1152, 4096, 1152),
    (4096, 1152, 4304),
    (4096, 4304, 1152),
    (1152, 4096, 4304),
    (4304, 4096, 1152),
}
for _width in (1024, 2048, 10240):
    _LINEAR.update(
        {
            (512, 2560, _width),
            (512, _width, 2560),
            (_width, 512, 2560),
            (2560, 512, _width),
        }
    )

_BATCHED = {
    (16, 4096, 72, 4096),
    (16, 4096, 4096, 72),
    (16, 72, 4096, 4096),
    (8, 512, 256, 512),
    (8, 512, 512, 256),
    (8, 256, 512, 512),
}


@triton.jit
def _pack(
    X,
    Packed,
    Rows,
    BatchStride,
    RowStride,
    KStride,
    Count,
    K,
    WIDTH: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    INTERLEAVED: tl.constexpr,
):
    # Group neighboring K strips to avoid repeatedly gathering across the
    # same memory banks for 4096- and 10240-wide operands.
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    group = tl.program_id(1)
    batch = tl.program_id(2)
    lane = tl.arange(0, WIDTH)
    k = group * WIDTH + lane
    offsets = batch * BatchStride + row[:, None] * RowStride + k[None, :] * KStride
    if INTERLEAVED:
        dst = (
            (group * tl.num_programs(2) + batch) * Rows + row[:, None]
        ) * WIDTH + lane[None, :]
        mask = row[:, None] < Rows
    else:
        dst = (batch * Rows + row[:, None]) * K + k[None, :]
        mask = (row[:, None] < Rows) & (k[None, :] < K)
    values = tl.load(X + offsets, mask, 0.0)
    tl.store(Packed + dst, values, mask)
    # Reset the work queue once, before the screen can append any indices.
    if Count is not None:
        if (tl.program_id(0) | group | batch) == 0:
            tl.store(Count, 0)


@triton.jit
def _offset(row, k, rows, K, STRIP: tl.constexpr):
    if STRIP:
        return ((k // STRIP) * rows + row) * STRIP + k % STRIP
    return row * K + k


@triton.jit
def _panel(
    A,
    B,
    Bias,
    Out,
    Ids,
    Count,
    M,
    N,
    K,
    Margin,
    BIAS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    EVEN: tl.constexpr,
    STRIP: tl.constexpr,
    COLUMN_MAJOR: tl.constexpr,
):
    batch = tl.program_id(2)
    batches = tl.num_programs(2)
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    peak = tl.zeros((BM, BN), tl.float32)
    magnitude = tl.zeros((BM, BN), tl.float32)
    for step in range(0, tl.cdiv(K, BK)):
        k = step * BK + tl.arange(0, BK)
        left = _offset(batch * M + row[:, None], k[None, :], batches * M, K, STRIP)
        right = _offset(batch * N + col[None, :], k[:, None], batches * N, K, STRIP)
        if EVEN:
            a = tl.load(A + left)
            w = tl.load(B + right)
        else:
            a = tl.load(A + left, (row[:, None] < M) & (k[None, :] < K), 0.0)
            w = tl.load(B + right, (col[None, :] < N) & (k[:, None] < K), 0.0)
        acc = tl.dot(a, w, acc)
        magnitude = tl.dot(tl.abs(a), tl.abs(w), magnitude)
        peak = tl.maximum(peak, tl.abs(acc))
    if BIAS:
        bias = tl.load(Bias + col, col < N, 0.0).to(tl.float32)
        acc += bias[None, :]
    dst = (batch * M + row[:, None]) * N + col[None, :]
    ok = (row[:, None] < M) & (col[None, :] < N)
    if COLUMN_MAJOR:
        tl.store(Out + col[None, :] * M + row[:, None], acc, ok)
    else:
        tl.store(Out + dst, acc, ok)
    # Midpoints between neighboring BF16 values have low FP32 bits 0x8000.
    # Include cancellation and the peak partial sum in the screening radius.
    bits = tl.abs(acc).to(tl.int32, bitcast=True)
    boundary = ((bits & -65536) + 32768).to(tl.float32, bitcast=True)
    radius = (
        (peak * (K / 16.0) + 2.0 * magnitude + tl.abs(acc))
        * Margin
        * 5.960464477539063e-8
    )
    uncertain = ok & (magnitude > 0.0) & (tl.abs(tl.abs(acc) - boundary) <= radius)
    flat = tl.reshape(uncertain, (BM * BN,)).to(tl.int32)
    length = tl.sum(flat, 0)
    if length > 0:
        base = tl.atomic_add(Count, length, sem="relaxed")
        indices = tl.cumsum(flat, 0) - 1
        tl.store(Ids + base + indices, tl.reshape(dst, (BM * BN,)), flat != 0)


@triton.jit
def _truncate(total, unit):
    # Integer-to-float conversion rounds to nearest. Undo an upward rounding
    # of the magnitude to emulate truncation of each 16-term partial sum.
    value = total.to(tl.float32)
    overshoot = tl.abs(value.to(tl.int32)) > tl.abs(total)
    bits = value.to(tl.int32, bitcast=True) - overshoot.to(tl.int32)
    return bits.to(tl.float32, bitcast=True) * unit


@triton.jit
def _recompute(
    A,
    B,
    Bias,
    Y,
    Ids,
    Count,
    M,
    N,
    K,
    Batches,
    BIAS: tl.constexpr,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
    STRIP: tl.constexpr,
    COLUMN_MAJOR: tl.constexpr,
    GROUPS: tl.constexpr,
):
    count = tl.load(Count)
    for i in range(tl.program_id(0), tl.cdiv(count, BLOCK), tl.num_programs(0)):
        slot = i * BLOCK + tl.arange(0, BLOCK)
        target = tl.load(Ids + slot, slot < count, 0)
        row = target // N
        col = (row // M) * N + target % N
        acc = tl.full((BLOCK,), 0.0, tl.float32)
        # Overlap the loads and exponent reductions of independent groups.
        # Each 16-product group still rounds before its successor is added.
        for chunk in range(0, tl.cdiv(K, GROUPS * 16)):
            products = ()
            exponents = ()
            for j in tl.static_range(GROUPS):
                group = chunk * GROUPS + j
                k = group * 16 + tl.arange(0, 16)
                p = _offset(row[:, None], k[None, :], Batches * M, K, STRIP)
                q = _offset(col[:, None], k[None, :], Batches * N, K, STRIP)
                if EVEN:
                    x = tl.load(A + p).to(tl.float32)
                    w = tl.load(B + q).to(tl.float32)
                else:
                    x = tl.load(A + p, k[None, :] < K, 0.0).to(tl.float32)
                    w = tl.load(B + q, k[None, :] < K, 0.0).to(tl.float32)
                exponent = (
                    (tl.abs(x).to(tl.int32, bitcast=True) >> 23)
                    + (tl.abs(w).to(tl.int32, bitcast=True) >> 23)
                    - 127
                )
                products += (x * w,)
                exponents += (tl.max(exponent, 1),)
            for j in tl.static_range(GROUPS):
                largest = tl.maximum(
                    exponents[j], tl.abs(acc).to(tl.int32, bitcast=True) >> 23
                )
                power = tl.maximum(largest, 26) - 25
                scale = ((254 - power) << 23).to(tl.float32, bitcast=True)
                unit = (power << 23).to(tl.float32, bitcast=True)
                scaled = products[j] * scale[:, None]
                total = (acc * scale).to(tl.int32) + tl.sum(scaled.to(tl.int32), 1)
                acc = _truncate(total, unit)
        if BIAS:
            acc += tl.load(Bias + col).to(tl.float32)
        if COLUMN_MAJOR:
            target = col * M + row
        tl.store(Y + target, acc, slot < count)


@triton.jit
def _clear(Count):
    tl.store(Count, 0)


def _prepare(x, strip, count):
    rows, k = x.shape[-2:]
    batch = x.size(0) if x.ndim == 3 else 1
    batch_stride = x.stride(0) if x.ndim == 3 else 0
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    width = strip or (32 if k == 72 else 64)
    block = 32
    _pack[(triton.cdiv(rows, block), triton.cdiv(k, width), batch)](
        x,
        out,
        rows,
        batch_stride,
        x.stride(-2),
        x.stride(-1),
        count,
        k,
        width,
        block,
        bool(strip),
        num_warps=4,
    )
    return out


def _multiply(a, b, bias, margin, strip, block, warps):
    m, k = a.shape[-2:]
    n = b.size(-1)
    batch = a.size(0) if a.ndim == 3 else 1
    # The projector gradient feeds a strided reduction. Keep the native
    # column-major layout and write it directly, including the corrections.
    column_major = (m, k, n) == (256, 2560, 1152)
    if column_major:
        output = torch.empty_strided((m, n), (1, m), device=a.device, dtype=a.dtype)
    else:
        output = torch.empty((*a.shape[:-1], n), device=a.device, dtype=a.dtype)
    size = output.numel()
    ids = torch.empty(size, device=a.device, dtype=torch.int32)
    count = torch.empty(1, device=a.device, dtype=torch.int32)
    bm, bn = 64, 128 if k == 72 else 64
    # Extra groups are legal only for complete chunks.
    groups = 4 if k >= 1024 and k % 64 == 0 and n != 262208 else 1
    # Keep the partial peak after the first 64 terms and reduce tail padding.
    bk = 32 if k == 72 else 64
    grid = (triton.cdiv(m, bm), triton.cdiv(n, bn), batch)
    with torch_device_fn.device(a.device):
        right = b.transpose(-2, -1)
        pack_left = bool(strip) or not a.is_contiguous()
        pack_right = bool(strip) or not right.is_contiguous()
        left = _prepare(a, strip, count) if pack_left else a
        if pack_right:
            right = _prepare(right, strip, None if pack_left else count)
        elif not pack_left:
            _clear[(1,)](count, num_warps=1)
        _panel[grid](
            left,
            right,
            bias,
            output,
            ids,
            count,
            m,
            n,
            k,
            margin,
            bias is not None,
            bm,
            bn,
            bk,
            m % bm == n % bn == k % bk == 0,
            strip,
            column_major,
            num_warps=4,
            num_stages=2,
        )
        _recompute[(min(8192, triton.cdiv(size, block)),)](
            left,
            right,
            bias,
            output,
            ids,
            count,
            m,
            n,
            k,
            batch,
            bias is not None,
            block,
            k % 16 == 0,
            strip,
            column_major,
            groups,
            num_warps=warps,
            num_stages=2,
        )
    return output


def projection(a, b, bias=None):
    if (
        a.ndim not in (2, 3)
        or a.dtype != torch.bfloat16
        or b.dtype != a.dtype
        or a.device.type != "flagos"
        or a.device != b.device
        or a.ndim != b.ndim
        or a.size(-1) != b.size(-2)
    ):
        return None
    m, k = a.shape[-2:]
    n = b.size(-1)
    if bias is not None and (
        bias.shape != (n,)
        or bias.dtype != a.dtype
        or bias.device != a.device
        or not bias.is_contiguous()
    ):
        return None
    if a.ndim == 3:
        if a.size(0) != b.size(0) or (a.size(0), m, k, n) not in _BATCHED:
            return None
        if k == 4096:
            return _multiply(a, b, None, 8.0 if n == 72 else 4.0, 128, 64, 1)
        return _multiply(a, b, None, 4.0, 0, 64, 1)
    if bias is None and (m, k, n) in ((512, 262208, 2560), (262208, 512, 2560)):
        from .classifier import classifier_grad

        return classifier_grad(a, b)
    if (m, k, n) not in _LINEAR:
        return None
    margin = 5.0 if (m, k, n) == (1152, 4096, 1152) else 2.0
    if n == 262208:
        return _multiply(a, b, bias, margin, 128, 256, 4)
    if k == 4304:
        strip = 16
    elif k == 1152 and n == 4304:
        strip = 32
    else:
        strip = 64 if k >= 2048 else 0
    block = 32 if k in (1152, 2048, 4304) else 64
    return _multiply(a, b, bias, margin, strip, block, 1)
