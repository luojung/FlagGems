# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ordered split-K and sparse token groups for the tied classifier gradients."""

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

from .matmul import _truncate


@triton.jit
def _active_rows(D, Flags, RowStride, ColStride):
    row = tl.program_id(0)
    lane = tl.arange(0, 1024)
    active = tl.full((1024,), 0, tl.int32)
    for start in range(0, 262208, 1024):
        v = tl.load(
            D + row * RowStride + (start + lane) * ColStride, start + lane < 262208, 0.0
        )
        active = active | (v != 0.0).to(tl.int32)
    tl.store(Flags + row, tl.max(active, 0))


@triton.jit
def _compact(Flags, Slots, Count, GROUPS: tl.constexpr):
    active = tl.load(Flags + tl.arange(0, 512))
    if GROUPS:
        valid = tl.max(tl.reshape(active, (32, 16)), 1)
        index = tl.arange(0, 32)
    else:
        valid = active
        index = tl.arange(0, 512)
    # Prefix positions retain token order. Keep the count on device to avoid
    # synchronizing the host between the two classifier products.
    pos = tl.cumsum(valid, 0) - 1
    tl.store(Slots + pos, index, valid != 0)
    tl.store(Count, tl.sum(valid, 0))


@triton.jit
def _outer_group(A, B, rows, cols, first, acc, AM, AK, BK, BN):
    products = ()
    largest = tl.maximum(tl.abs(acc).to(tl.int32, bitcast=True) >> 23, 26)
    for i in tl.static_range(16):
        x = tl.load(A + rows * AM + (first + i) * AK).to(tl.float32)
        y = tl.load(B + cols * BN + (first + i) * BK).to(tl.float32)
        products += (x[:, None] * y[None, :],)
        ex = tl.abs(x).to(tl.int32, bitcast=True) >> 23
        ey = tl.abs(y).to(tl.int32, bitcast=True) >> 23
        largest = tl.maximum(largest, ex[:, None] + ey[None, :] - 127)
    power = largest - 25
    scale = ((254 - power) << 23).to(tl.float32, bitcast=True)
    unit = (power << 23).to(tl.float32, bitcast=True)
    total = (acc * scale).to(tl.int32)
    for j in tl.static_range(16):
        total += (products[j] * scale).to(tl.int32)
    return _truncate(total, unit)


@triton.jit
def _weight(A, B, Slots, Count, Out, AM, AK, BK, BN):
    row = tl.program_id(0) * 32 + tl.arange(0, 32)
    col = tl.program_id(1) * 32 + tl.arange(0, 32)
    acc = tl.zeros((32, 32), tl.float32)
    count = tl.load(Count)
    for i in range(0, count):
        group = tl.load(Slots + i)
        acc = _outer_group(A, B, row, col, group * 16, acc, AM, AK, BK, BN)
    tl.store(Out + row[:, None] * 2560 + col[None, :], acc)


@triton.jit
def _pack_active(A, Slots, Count, Tile, AM, AK):
    group = tl.program_id(1)
    count = tl.load(Count)
    if group * 4 < count:
        slot = group * 4 + tl.arange(0, 4)
        row = tl.load(Slots + slot, slot < count, 0)
        k = tl.program_id(0) * 256 + tl.arange(0, 256)
        data = tl.load(
            A + row[:, None] * AM + k[None, :] * AK, k[None, :] < 262208, 0.0
        )
        tl.store(
            Tile + (group * 262208 + k[None, :]) * 4 + tl.arange(0, 4)[:, None],
            data,
            k[None, :] < 262208,
        )


@triton.jit
def _input_split(A, B, Slots, Count, Parts, BK, BN):
    group_id = tl.program_id(2)
    slot = group_id * 4 + tl.arange(0, 4)
    count = tl.load(Count)
    if group_id * 4 < count:
        row = tl.load(Slots + slot, slot < count, 0)
        col = tl.program_id(0) * 16 + tl.arange(0, 16)
        part = tl.program_id(1)
        acc = tl.zeros((4, 16), tl.float32)
        # The reference uses four consecutive split-K partitions. The last
        # contains the remaining 65408 elements instead of 65600.
        for group in range(part * 4100, tl.minimum((part + 1) * 4100, 16388)):
            acc = _outer_group(
                A + group_id * 262208 * 4,
                B,
                tl.arange(0, 4),
                col,
                group * 16,
                acc,
                1,
                4,
                BK,
                BN,
            )
        dst = (part * 512 + row[:, None]) * 2560 + col[None, :]
        tl.store(Parts + dst, acc, slot[:, None] < count)


@triton.jit
def _merge(Parts, Out, Size: tl.constexpr):
    idx = tl.program_id(0) * 512 + tl.arange(0, 512)
    total = tl.load(Parts + idx)
    for i in tl.static_range(1, 4):
        total += tl.load(Parts + idx + i * Size)
    tl.store(Out + idx, total)


def classifier_grad(a, b):
    weight_grad = a.size(1) == 512
    flags = torch.empty(512, dtype=torch.int32, device=a.device)
    slots = torch.empty_like(flags)
    count = torch.empty(1, dtype=torch.int32, device=a.device)
    result = torch.empty((a.size(0), b.size(1)), dtype=a.dtype, device=a.device)
    rs, cs = a.stride()
    with torch_device_fn.device(a.device):
        _active_rows[(512,)](
            a, flags, cs if weight_grad else rs, rs if weight_grad else cs, num_warps=4
        )
        _compact[(1,)](flags, slots, count, weight_grad)
        if weight_grad:
            _weight[(262208 // 32, 2560 // 32)](
                a,
                b,
                slots,
                count,
                result,
                rs,
                cs,
                *b.stride(),
                num_warps=4,
                num_stages=1,
            )
        else:
            parts = torch.zeros((4, 512, 2560), dtype=torch.float32, device=a.device)
            tile = torch.empty(a.shape, dtype=a.dtype, device=a.device)
            _pack_active[(triton.cdiv(262208, 256), 128)](a, slots, count, tile, rs, cs)
            _input_split[(160, 4, 128)](
                tile, b, slots, count, parts, *b.stride(), num_warps=1, num_stages=1
            )
            _merge[(2560,)](parts, result, 512 * 2560)
    return result
