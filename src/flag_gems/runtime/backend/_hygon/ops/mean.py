# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_gems.ops.mean import mean_dim as general_mean_dim
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from ..arch import get_hygon_arch


@lru_cache(maxsize=16)
def _is_gfx938(device_index):
    return get_hygon_arch(device_index) == "gfx938"


@libentry(cache_binding=True)
@triton.jit
def _mean_last_dim_kernel(
    inp,
    out,
    rows,
    width: tl.constexpr,
    height: tl.constexpr,
    heads: tl.constexpr,
    block_rows: tl.constexpr,
    block_cols: tl.constexpr,
    cache: tl.constexpr,
):
    row = tl.program_id(0) * block_rows + tl.arange(0, block_rows)
    col = tl.arange(0, block_cols)
    # Visit contiguous physical rows. For [1, heads, height, width] views
    # backed by [1, height, heads, width], write in logical output order.
    if heads == 1:
        out_row = row
    else:
        out_row = row % heads * height + row // heads

    ptrs = inp + row[:, None] * width + col[None, :]
    row_mask = row[:, None] < rows
    if block_cols < width:
        acc = tl.load(ptrs, row_mask, 0.0, cache_modifier=cache).to(tl.float32)
        for step in tl.static_range(1, width // block_cols):
            acc += tl.load(
                ptrs + step * block_cols, row_mask, 0.0, cache_modifier=cache
            ).to(tl.float32)
        if width % block_cols:
            tail = width // block_cols * block_cols
            acc += tl.load(
                ptrs + tail,
                row_mask & (col[None, :] < width - tail),
                0.0,
                cache_modifier=cache,
            ).to(tl.float32)
    else:
        acc = tl.load(
            ptrs, row_mask & (col[None, :] < width), 0.0, cache_modifier=cache
        ).to(tl.float32)
    tl.store(out + out_row, tl.sum(acc, axis=1) * (1.0 / width), row < rows)


def _choose_tile(width, rows, is_half):
    if width == 2560:
        if is_half:
            if rows <= 512:
                return 1, 2048, 4, ".cg"
            return 4, 1024, 4, ".cg"
        if rows <= 512:
            return 1, 2048, 1, ""
        if rows <= 8192:
            return 2, 2048, 1, ".cg"
        return 2, 2048, 4, ".cg"
    if width <= 256:
        bc = triton.next_power_of_2(max(width, 16))
        if rows <= 256 and width < 256:
            return 1, bc, 1, ""
        if rows <= 2048:
            return 2, bc, 1, ""
        if rows <= 16384:
            return 16, bc, 4, ""
        return 32, bc, 8, ".cg"
    if width <= 1024:
        bc = triton.next_power_of_2(width)
        br = 1 if rows <= 512 else (2 if rows <= 4096 else 4)
        return br, bc, 4, ".cg" if rows > 512 else ""
    if width <= 4096:
        bc = 1024 if rows >= 1024 else 2048
        br = 4 if (bc == 1024 and rows >= 1024) else (2 if rows >= 512 else 1)
        return br, bc, 4, ".cg"
    return 1, 2048, 4, ".cg"


def _fast_layout(inp, dim, dtype):
    if inp.ndim < 2 or inp.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return None
    out_dtype = inp.dtype if dtype is None else dtype
    if out_dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return None
    dims = (dim,) if isinstance(dim, int) else dim
    if not isinstance(dims, (list, tuple)) or len(dims) != 1:
        return None
    if not isinstance(dims[0], int) or dims[0] not in (-1, inp.ndim - 1):
        return None
    if inp.is_neg() or (inp.requires_grad and torch.is_grad_enabled()):
        return None

    width = inp.shape[-1]
    if not (0 < width <= 8192) or not 0 < inp.numel() < 2**31 - 32768:
        return None
    rows = inp.numel() // width
    if inp.is_contiguous():
        return rows, width, 1, 1, out_dtype
    if inp.ndim == 4 and inp.shape[0] == 1 and width == 256:
        _, heads, height, _ = inp.shape
        if inp.stride()[1:] == (width, heads * width, 1):
            return rows, width, height, heads, out_dtype
    return None


def mean_dim(inp, dim=None, keepdim=False, *, dtype=None):
    layout = _fast_layout(inp, dim, dtype)
    if layout is None or not _is_gfx938(inp.device.index):
        return general_mean_dim(inp, dim, keepdim, dtype=dtype)

    rows, width, height, heads, out_dtype = layout
    is_half = inp.dtype in (torch.float16, torch.bfloat16)
    block_rows, block_cols, warps, cache = _choose_tile(width, rows, is_half)
    shape = (*inp.shape[:-1], 1) if keepdim else inp.shape[:-1]
    out = torch.empty(shape, dtype=out_dtype, device=inp.device)
    guard = (
        nullcontext()
        if torch_device_fn.current_device() == inp.device.index
        else torch_device_fn.device(inp.device)
    )
    with guard:
        _mean_last_dim_kernel[(triton.cdiv(rows, block_rows),)](
            inp,
            out,
            rows,
            width,
            height,
            heads,
            block_rows,
            block_cols,
            cache,
            num_warps=warps,
        )
    return out
