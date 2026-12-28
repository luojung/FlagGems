import torch
import triton
import triton.language as tl

# ---------------------------------------------------------------------------
# scatter_add / scatter_add_ for Hygon DCU (gfx928/gfx936/gfx938)
#
# Reference semantics:
#   scatter_add(inp, dim, index, src)  -> out = inp.clone(); out.scatter_add_(dim, index, src)
#   scatter_add_(inp, dim, index, src) -> in-place atomic add into inp, returns inp
#
# Three scatter paths:
#   1. _scatter2d_kernel: `dim == ndim - 1` with unit inner stride on index & src.
#   2. _scatter2d_dim0_kernel: 2D `dim == 0` with unit inner stride on out & src
#      (covers GNN message aggregation `[E, D] -> [N, D]` including stride-(1, 0)
#      broadcasted `view(-1, 1).expand(E, D)` indices with 1 index load per row,
#      zero 64-bit divmod, coalesced feature-dim loads, and relaxed atomics).
#   3. _scatter_kernel: general N-D arbitrary-stride fallback.
# ---------------------------------------------------------------------------

_COPY_BLOCK = 1024
_COPY_WARPS = 4
_SCATTER_BLOCK = 1024
_SCATTER_WARPS = 4


@triton.jit
def _copy_kernel(
    inp_ptr,
    out_ptr,
    numel,
    NDIM: tl.constexpr,
    TAILS: tl.constexpr,
    ISTR: tl.constexpr,
    OSTR: tl.constexpr,
    CONTIG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    f = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = f < numel
    if CONTIG:
        ioff = f
        ooff = f
    else:
        rem = f
        ioff = tl.zeros([BLOCK], dtype=tl.int64)
        ooff = tl.zeros([BLOCK], dtype=tl.int64)
        for k in tl.static_range(NDIM):
            c = rem // TAILS[k]
            rem -= c * TAILS[k]
            ioff += c * ISTR[k]
            ooff += c * OSTR[k]
    val = tl.load(inp_ptr + ioff, mask=mask)
    tl.store(out_ptr + ooff, val, mask=mask)


@triton.jit
def _scatter2d_kernel(
    out_ptr,
    idx_ptr,
    src_ptr,
    J,
    NDIM: tl.constexpr,
    REST_TAILS: tl.constexpr,
    IX_RSTR: tl.constexpr,
    SR_RSTR: tl.constexpr,
    OU_RSTR: tl.constexpr,
    IX_STR: tl.constexpr,
    SR_STR: tl.constexpr,
    OU_STR: tl.constexpr,
    BLOCK: tl.constexpr,
    NO_MASK: tl.constexpr,
):
    pid_x = tl.program_id(0)
    pid_y = tl.program_id(1).to(tl.int64)
    rem = pid_y
    bix = 0
    bsr = 0
    bou = 0
    for k in tl.static_range(NDIM - 1):
        c = rem // REST_TAILS[k]
        rem -= c * REST_TAILS[k]
        bix += c * IX_RSTR[k]
        bsr += c * SR_RSTR[k]
        bou += c * OU_RSTR[k]
    jj = pid_x.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    if NO_MASK:
        idx = tl.load(idx_ptr + bix + jj * IX_STR)
        val = tl.load(src_ptr + bsr + jj * SR_STR)
        ooff = bou + idx.to(tl.int64) * OU_STR
        tl.atomic_add(out_ptr + ooff, val, sem="relaxed")
    else:
        mask = jj < J
        idx = tl.load(idx_ptr + bix + jj * IX_STR, mask=mask)
        val = tl.load(src_ptr + bsr + jj * SR_STR, mask=mask)
        ooff = bou + idx.to(tl.int64) * OU_STR
        tl.atomic_add(out_ptr + ooff, val, mask=mask, sem="relaxed")


@triton.jit
def _scatter2d_dim0_kernel(
    out_ptr,
    idx_ptr,
    src_ptr,
    R,
    C,
    ix_str0,
    ix_str1,
    sr_str0,
    ou_str0,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
    IX_BCAST: tl.constexpr,
    MASK_C: tl.constexpr,
):
    pid_c = tl.program_id(0).to(tl.int64)
    pid_r = tl.program_id(1).to(tl.int64)
    rr = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    cc = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    r_mask = rr < R
    if MASK_C:
        c_mask = cc < C
        mask = r_mask[:, None] & c_mask[None, :]
    else:
        mask = r_mask[:, None]

    if IX_BCAST:
        idx = tl.load(idx_ptr + rr * ix_str0, mask=r_mask, other=0).to(tl.int64)
        ooff = idx[:, None] * ou_str0 + cc[None, :]
    else:
        idx = tl.load(
            idx_ptr + rr[:, None] * ix_str0 + cc[None, :] * ix_str1,
            mask=mask,
            other=0,
        ).to(tl.int64)
        ooff = idx * ou_str0 + cc[None, :]

    val = tl.load(src_ptr + rr[:, None] * sr_str0 + cc[None, :], mask=mask, other=0)
    tl.atomic_add(out_ptr + ooff, val, mask=mask, sem="relaxed")


@triton.jit
def _scatter_kernel(
    out_ptr,
    idx_ptr,
    src_ptr,
    numel,
    NDIM: tl.constexpr,
    DIM: tl.constexpr,
    TAILS: tl.constexpr,
    IXSTR: tl.constexpr,
    SRCSTR: tl.constexpr,
    OUTSTR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    f = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = f < numel
    rem = f
    idx_off = tl.zeros([BLOCK], dtype=tl.int64)
    soff = tl.zeros([BLOCK], dtype=tl.int64)
    ooff = tl.zeros([BLOCK], dtype=tl.int64)
    for k in tl.static_range(NDIM):
        c = rem // TAILS[k]
        rem -= c * TAILS[k]
        idx_off += c * IXSTR[k]
        soff += c * SRCSTR[k]
        if k != DIM:
            ooff += c * OUTSTR[k]
    idx = tl.load(idx_ptr + idx_off, mask=mask)
    val = tl.load(src_ptr + soff, mask=mask)
    ooff += idx.to(tl.int64) * OUTSTR[DIM]
    tl.atomic_add(out_ptr + ooff, val, mask=mask, sem="relaxed")


def _tails(shape):
    """prod(shape[k+1:]) for every k, i.e. the size-stride used for divmod."""
    n = len(shape)
    t = [1] * n
    acc = 1
    for k in range(n - 1, -1, -1):
        t[k] = acc
        acc *= shape[k]
    return tuple(t)


def _fast_config(j):
    """Block/warp choice for the 2D-grid scatter path."""
    b = 128
    while b * 2 <= j and b < 4096:
        b *= 2
    w = max(1, min(16, b // 128))
    if b == 4096:
        # Debug sweeps: 16 warps helps the mid-size (J=8192, ~33M elem)
        # workloads; 8 warps is best for the huge rows (J=131072).
        w = 16 if j <= 16384 else 8
    return b, w


def _dim0_config(C):
    """Pick coalesced (BLOCK_R, BLOCK_C, num_warps) for 2D dim=0 scatter."""
    bc = 1
    while bc < C and bc < 256:
        bc *= 2
    if bc < 32:
        bc = 32
    br = max(1, min(32, 1024 // bc))
    warps = 4 if (br * bc) <= 512 else 8
    return br, bc, warps


def _normalize_dim(inp, dim):
    ndim = inp.dim()
    d = int(dim.item()) if isinstance(dim, torch.Tensor) else int(dim)
    if ndim > 0 and d < 0:
        d += ndim
    return ndim, d


def _launch_scatter(out, ndim, d, index, src):
    numel_idx = index.numel()
    if numel_idx == 0:
        return
    last = ndim - 1

    if d == last and index.stride(d) == 1 and src.stride(d) == 1:
        J = index.size(d)
        rest = [k for k in range(ndim) if k != d]
        b, w = _fast_config(J)
        _scatter2d_kernel[(triton.cdiv(J, b), numel_idx // J)](
            out,
            index,
            src,
            J,
            NDIM=ndim,
            REST_TAILS=_tails(tuple(index.size(k) for k in rest)),
            IX_RSTR=tuple(index.stride(k) for k in rest),
            SR_RSTR=tuple(src.stride(k) for k in rest),
            OU_RSTR=tuple(out.stride(k) for k in rest),
            IX_STR=index.stride(d),
            SR_STR=src.stride(d),
            OU_STR=out.stride(d),
            BLOCK=b,
            NO_MASK=(J % b == 0),
            num_warps=w,
        )
    elif (
        ndim == 2
        and d == 0
        and index.stride(1) == 0
        and out.stride(1) == 1
        and src.stride(1) == 1
    ):
        R, C = index.size(0), index.size(1)
        br, bc, warps = _dim0_config(C)
        _scatter2d_dim0_kernel[(triton.cdiv(C, bc), triton.cdiv(R, br))](
            out,
            index,
            src,
            R,
            C,
            index.stride(0),
            index.stride(1),
            src.stride(0),
            out.stride(0),
            BLOCK_R=br,
            BLOCK_C=bc,
            IX_BCAST=True,
            MASK_C=(C % bc != 0),
            num_warps=warps,
        )
    else:
        _scatter_kernel[(triton.cdiv(numel_idx, _SCATTER_BLOCK),)](
            out,
            index,
            src,
            numel_idx,
            NDIM=ndim,
            DIM=d,
            TAILS=_tails(tuple(index.shape)),
            IXSTR=tuple(index.stride()),
            SRCSTR=tuple(src.stride()),
            OUTSTR=tuple(out.stride()),
            BLOCK=_SCATTER_BLOCK,
            num_warps=_SCATTER_WARPS,
        )


def run(inp, dim, index, src):
    ndim, d = _normalize_dim(inp, dim)
    is_0d = ndim == 0
    if is_0d:
        inp_v = inp.view(1)
        index = index.view(1)
        src = src.view(1)
        ndim, d = 1, 0
    else:
        inp_v = inp

    out = torch.empty_like(inp_v)
    numel_inp = inp_v.numel()
    if numel_inp > 0:
        _copy_kernel[(triton.cdiv(numel_inp, _COPY_BLOCK),)](
            inp_v,
            out,
            numel_inp,
            NDIM=ndim,
            TAILS=_tails(tuple(inp_v.shape)),
            ISTR=tuple(inp_v.stride()),
            OSTR=tuple(out.stride()),
            CONTIG=inp_v.is_contiguous() and out.is_contiguous(),
            BLOCK=_COPY_BLOCK,
            num_warps=_COPY_WARPS,
        )

    _launch_scatter(out, ndim, d, index, src)
    return out.view(()) if is_0d else out


def scatter_add_(inp, dim, index, src):
    ndim, d = _normalize_dim(inp, dim)
    if ndim == 0:
        out_v = inp.view(1)
        idx_v = index.view(1)
        src_v = src.view(1)
        if out_v.data_ptr() == src_v.data_ptr():
            src_v = src_v.clone()
        _launch_scatter(out_v, 1, 0, idx_v, src_v)
        return inp

    if inp.numel() > 0 and src.numel() > 0 and inp.data_ptr() == src.data_ptr():
        src = src.clone()
    _launch_scatter(inp, ndim, d, index, src)
    return inp


# Alias for FlagGems import convention
scatter_add = run
