# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

from ...arch import get_hygon_arch


@triton.jit
def _pack_batch_inner_fp32_kernel(
    SRC,
    DST,
    X: tl.constexpr,
    P: tl.constexpr,
    TP: tl.constexpr,
    TX: tl.constexpr,
    EVEN_P: tl.constexpr,
    EVEN_X: tl.constexpr,
):
    """Coalesced 2D transpose (P, X) -> (X, P) for stride(0)==1 FP32 BMM inputs."""
    p = (tl.program_id(0) * TP + tl.arange(0, TP))[:, None]
    x = (tl.program_id(1) * TX + tl.arange(0, TX))[None, :]
    p64 = p.to(tl.int64)
    x64 = x.to(tl.int64)
    p_stride = tl.full((), P, tl.int64)
    x_stride = tl.full((), X, tl.int64)
    if EVEN_P and EVEN_X:
        vals = tl.load(SRC + p64 * x_stride + x64)
        tl.store(DST + x64 * p_stride + p64, vals)
    else:
        mask = (p < P) & (x < X)
        vals = tl.load(SRC + p64 * x_stride + x64, mask, other=0.0)
        tl.store(DST + x64 * p_stride + p64, vals, mask)


def _is_packable_batch_inner(t):
    b, d1, d2 = t.shape
    s0, s1, s2 = t.stride()
    return s0 == 1 and ((s2 == b and s1 == d2 * b) or (s1 == b and s2 == d1 * b))


def _pack_batch_inner_fp32(t):
    b, d1, d2 = t.shape
    s0, s1, s2 = t.stride()
    p = d1 * d2
    if s0 == 1 and s2 == b and s1 == d2 * b:
        dst = torch.empty((b, d1, d2), dtype=t.dtype, device=t.device)
        _pack_batch_inner_fp32_kernel[(triton.cdiv(p, 32), triton.cdiv(b, 32))](
            t,
            dst,
            b,
            p,
            32,
            32,
            EVEN_P=(p % 32 == 0),
            EVEN_X=(b % 32 == 0),
            num_warps=4,
        )
        return dst
    if s0 == 1 and s1 == b and s2 == d1 * b:
        dst = torch.empty((b, d2, d1), dtype=t.dtype, device=t.device)
        _pack_batch_inner_fp32_kernel[(triton.cdiv(p, 32), triton.cdiv(b, 32))](
            t,
            dst,
            b,
            p,
            32,
            32,
            EVEN_P=(p % 32 == 0),
            EVEN_X=(b % 32 == 0),
            num_warps=4,
        )
        return dst.transpose(1, 2)
    return t


@triton.jit
def _pack_ab_batch_inner_fp32_kernel(
    A,
    B,
    PA,
    PB,
    BATCH,
    PA_P: tl.constexpr,
    PB_P: tl.constexpr,
    BB: tl.constexpr,
    TP: tl.constexpr,
    VEC4_B: tl.constexpr,
):
    """Single-launch coalesced 2D transpose of BOTH batch-innermost A[PA_P, B] and B[PB_P, B] -> [B, P].

    When BATCH % 4 == 0 (VEC4_B=True), the interior full-tile branch emits 128-bit
    global_load_dwordx4 / global_store_dwordx4 without predication.
    """
    pb = tl.program_id(0)
    pp = tl.program_id(1)
    which = tl.program_id(2)
    b0 = pb * BB
    p0 = pp * TP
    rb = b0 + tl.arange(0, BB)
    rp = p0 + tl.arange(0, TP)
    if VEC4_B:
        b_stride = (BATCH // 4) * 4
        tl.multiple_of(b_stride, 4)
    else:
        b_stride = BATCH
    full_b = (b0 + BB) <= BATCH
    if which == 0:
        if full_b and (p0 + TP) <= PA_P:
            if VEC4_B:
                tl.multiple_of(rb, 4)
                tl.multiple_of(rp, 4)
            vals = tl.load(A + rp[:, None].to(tl.int64) * b_stride + rb[None, :])
            tl.store(PA + rb[:, None].to(tl.int64) * PA_P + rp[None, :], tl.trans(vals))
        else:
            mb = rb < BATCH
            mp = rp < PA_P
            vals = tl.load(
                A + rp[:, None].to(tl.int64) * b_stride + rb[None, :],
                mask=mp[:, None] & mb[None, :],
                other=0.0,
            )
            tl.store(
                PA + rb[:, None].to(tl.int64) * PA_P + rp[None, :],
                tl.trans(vals),
                mask=mb[:, None] & mp[None, :],
            )
    else:
        if full_b and (p0 + TP) <= PB_P:
            if VEC4_B:
                tl.multiple_of(rb, 4)
                tl.multiple_of(rp, 4)
            vals = tl.load(B + rp[:, None].to(tl.int64) * b_stride + rb[None, :])
            tl.store(PB + rb[:, None].to(tl.int64) * PB_P + rp[None, :], tl.trans(vals))
        else:
            mb = rb < BATCH
            mp = rp < PB_P
            vals = tl.load(
                B + rp[:, None].to(tl.int64) * b_stride + rb[None, :],
                mask=mp[:, None] & mb[None, :],
                other=0.0,
            )
            tl.store(
                PB + rb[:, None].to(tl.int64) * PB_P + rp[None, :],
                tl.trans(vals),
                mask=mb[:, None] & mp[None, :],
            )


@triton.jit
def _bmm_small_packed_fp32_kernel(
    PA,
    PB,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    A_ROW_CONTIG: tl.constexpr,
    B_ROW_CONTIG: tl.constexpr,
    EVEN_MNK: tl.constexpr,
):
    """Single-K-tile FP32 MMAC BMM on packed [B, M, K] / [B, K, M] and [B, K, N] / [B, N, K] (M,N,K <= 32)."""
    b = tl.program_id(0).to(tl.int64)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    if EVEN_MNK:
        if A_ROW_CONTIG:
            a = tl.load(PA + b * (M * K) + rm[:, None] * K + rk[None, :])
        else:
            a = tl.trans(tl.load(PA + b * (M * K) + rk[:, None] * M + rm[None, :]))
        if B_ROW_CONTIG:
            b_mat = tl.load(PB + b * (K * N) + rk[:, None] * N + rn[None, :])
        else:
            b_mat = tl.trans(tl.load(PB + b * (K * N) + rn[:, None] * K + rk[None, :]))
        c = tl.dot(a, b_mat, input_precision="ieee")
        tl.store(
            C + b * (M * N) + rm[:, None] * N + rn[None, :],
            c,
            cache_modifier=".cs",
        )
    else:
        mm = rm < M
        mn = rn < N
        mk = rk < K
        if A_ROW_CONTIG:
            a = tl.load(
                PA + b * (M * K) + rm[:, None] * K + rk[None, :],
                mask=mm[:, None] & mk[None, :],
                other=0.0,
            )
        else:
            a = tl.trans(
                tl.load(
                    PA + b * (M * K) + rk[:, None] * M + rm[None, :],
                    mask=mk[:, None] & mm[None, :],
                    other=0.0,
                )
            )
        if B_ROW_CONTIG:
            b_mat = tl.load(
                PB + b * (K * N) + rk[:, None] * N + rn[None, :],
                mask=mk[:, None] & mn[None, :],
                other=0.0,
            )
        else:
            b_mat = tl.trans(
                tl.load(
                    PB + b * (K * N) + rn[:, None] * K + rk[None, :],
                    mask=mn[:, None] & mk[None, :],
                    other=0.0,
                )
            )
        c = tl.dot(a, b_mat, input_precision="ieee")
        tl.store(
            C + b * (M * N) + rm[:, None] * N + rn[None, :],
            c,
            mask=mm[:, None] & mn[None, :],
            cache_modifier=".cs",
        )


def try_small_batch_inner_fp32_bmm(a, b):
    """Fused dual-operand pack + single-K MMAC for batch-innermost small FP32 BMM (16 <= M,N,K <= 32)."""
    if a.dtype != torch.float32 or b.dtype != torch.float32:
        return None
    if a.ndim != 3 or b.ndim != 3 or a.device != b.device:
        return None
    batch, m, k = a.shape
    n = b.shape[2]
    if (
        b.shape[:2] != (batch, k)
        or batch < 32
        or not (16 <= m <= 32 and 16 <= n <= 32 and 16 <= k <= 32)
        or a.is_neg()
        or b.is_neg()
        or a._is_zerotensor()
        or b._is_zerotensor()
    ):
        return None
    if not (_is_packable_batch_inner(a) and _is_packable_batch_inner(b)):
        return None
    with torch_device_fn.device(a.device):
        if get_hygon_arch(a.device) != "gfx938":
            return None
        pa_p = m * k
        pb_p = k * n
        ws = torch.empty((batch * (pa_p + pb_p),), dtype=torch.float32, device=a.device)
        pa = ws[: batch * pa_p]
        pb = ws[batch * pa_p :]
        max_p = max(pa_p, pb_p)
        bb, tp = 32, 32
        bm = triton.next_power_of_2(m)
        bn = triton.next_power_of_2(n)
        bk = triton.next_power_of_2(k)
        _pack_ab_batch_inner_fp32_kernel[
            (triton.cdiv(batch, bb), triton.cdiv(max_p, tp), 2)
        ](
            a,
            b,
            pa,
            pb,
            batch,
            PA_P=pa_p,
            PB_P=pb_p,
            BB=bb,
            TP=tp,
            VEC4_B=(batch % 4 == 0 and pa_p % 4 == 0 and pb_p % 4 == 0),
            num_warps=4,
            num_stages=1,
        )
        out = torch.empty((batch, m, n), dtype=torch.float32, device=a.device)
        _bmm_small_packed_fp32_kernel[(batch,)](
            pa,
            pb,
            out,
            M=m,
            N=n,
            K=k,
            BM=bm,
            BN=bn,
            BK=bk,
            A_ROW_CONTIG=(a.stride(2) == batch),
            B_ROW_CONTIG=(b.stride(2) == batch),
            EVEN_MNK=(m == bm and n == bn and k == bk),
            num_warps=2,
            num_stages=1,
            matrix_instr_nonkdim=16,
            kpack=1,
        )
        return out


@triton.jit
def _strided_fp32_bmm_kernel(
    A,
    B,
    Out,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    A_BATCH,
    A_ROW,
    A_COL,
    B_BATCH,
    B_ROW,
    B_COL,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
    A_ROW_CONTIG: tl.constexpr,  # True: A_COL==1 (row-major); False: A_ROW==1 (col-major)
    B_ROW_CONTIG: tl.constexpr,  # True: B_COL==1 (row-major); False: B_ROW==1 (col-major)
):
    batch = tl.program_id(1)
    pid = tl.program_id(0)
    tiles_n: tl.constexpr = tl.cdiv(N, BLOCK_N)
    rows = pid // tiles_n * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid % tiles_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)

    mask_m = None if EVEN_M else (rows[:, None] < M)
    mask_m_t = None if EVEN_M else (rows[None, :] < M)
    mask_n = None if EVEN_N else (cols[None, :] < N)
    mask_n_t = None if EVEN_N else (cols[:, None] < N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    b64 = batch.to(tl.int64)
    a_base = A + b64 * A_BATCH
    b_base = B + b64 * B_BATCH

    full_k: tl.constexpr = K // BLOCK_K
    for step in tl.range(full_k, num_stages=1):
        kk = step * BLOCK_K + rk
        if A_ROW_CONTIG:
            pa = a_base + rows[:, None] * A_ROW + kk[None, :]
            lhs = tl.load(pa) if EVEN_M else tl.load(pa, mask_m, other=0.0)
        else:
            # Physically [K, M] contiguous along M; load and transpose in registers.
            pa = a_base + kk[:, None] * A_COL + rows[None, :]
            lhs = tl.trans(
                tl.load(pa) if EVEN_M else tl.load(pa, mask_m_t, other=0.0)
            )
        if B_ROW_CONTIG:
            pb = b_base + kk[:, None] * B_ROW + cols[None, :]
            rhs = tl.load(pb) if EVEN_N else tl.load(pb, mask_n, other=0.0)
        else:
            # Physically [N, K] contiguous along K; load and transpose in registers.
            pb = b_base + cols[:, None] * B_COL + kk[None, :]
            rhs = tl.trans(
                tl.load(pb) if EVEN_N else tl.load(pb, mask_n_t, other=0.0)
            )
        acc = tl.dot(lhs, rhs, acc, input_precision="ieee")

    if not EVEN_K:
        kk = full_k * BLOCK_K + rk
        if A_ROW_CONTIG:
            pa = a_base + rows[:, None] * A_ROW + kk[None, :]
            ma = (
                (kk[None, :] < K)
                if EVEN_M
                else ((rows[:, None] < M) & (kk[None, :] < K))
            )
            lhs = tl.load(pa, ma, other=0.0)
        else:
            pa = a_base + kk[:, None] * A_COL + rows[None, :]
            ma = (
                (kk[:, None] < K)
                if EVEN_M
                else ((kk[:, None] < K) & (rows[None, :] < M))
            )
            lhs = tl.trans(tl.load(pa, ma, other=0.0))
        if B_ROW_CONTIG:
            pb = b_base + kk[:, None] * B_ROW + cols[None, :]
            mb = (
                (kk[:, None] < K)
                if EVEN_N
                else ((kk[:, None] < K) & (cols[None, :] < N))
            )
            rhs = tl.load(pb, mb, other=0.0)
        else:
            pb = b_base + cols[:, None] * B_COL + kk[None, :]
            mb = (
                (kk[None, :] < K)
                if EVEN_N
                else ((cols[:, None] < N) & (kk[None, :] < K))
            )
            rhs = tl.trans(tl.load(pb, mb, other=0.0))
        acc = tl.dot(lhs, rhs, acc, input_precision="ieee")

    po = Out + b64 * tl.full((), M * N, tl.int64) + rows[:, None] * N + cols[None, :]
    if EVEN_M and EVEN_N:
        tl.store(po, acc)
    elif EVEN_M:
        tl.store(po, acc, cols[None, :] < N)
    elif EVEN_N:
        tl.store(po, acc, rows[:, None] < M)
    else:
        tl.store(po, acc, (rows[:, None] < M) & (cols[None, :] < N))


def _intra_matrix_fits_int32(t):
    _, d1, d2 = t.shape
    _, s1, s2 = t.stride()
    # Include max tile overhang (64) so masked out-of-bounds lanes cannot wrap int32.
    return s1 >= 0 and s2 >= 0 and (d1 + 64) * s1 + (d2 + 64) * s2 < (1 << 31)


def _has_unit_matrix_stride(t):
    return (t.stride(2) == 1 or t.stride(1) == 1) and t.stride(0) >= 0


def try_strided_fp32_bmm(a, b):
    if a.dtype != torch.float32 or b.dtype != torch.float32:
        return None
    if a.ndim != 3 or b.ndim != 3 or a.device != b.device:
        return None
    batch, m, k = a.shape
    n = b.shape[2]
    if b.shape[:2] != (batch, k) or batch < 4 or m < 64 or n < 64 or k < 32:
        return None
    if torch.is_grad_enabled() and (a.requires_grad or b.requires_grad):
        return None
    if a.is_neg() or b.is_neg() or a._is_zerotensor() or b._is_zerotensor():
        return None

    # Case A: Batch-innermost layout (stride(0)==1, e.g. AlphaFold/La-Proteina
    # permute_final_dims TriangleMultiplication). Empirically verified on gfx938:
    # 2D coalesced pack + tiled MMAC crosses over above batch>=32 and
    # batch*max(M*K, K*N)>=750K, achieving 1.8x-23.6x over generic BMM (1.2x-5x DAS).
    pack_a = _is_packable_batch_inner(a)
    pack_b = _is_packable_batch_inner(b)
    if pack_a or pack_b:
        if (
            batch < 32
            or max(m, n, k) > 1024
            or batch * max(m * k, k * n) < 750_000
            or (
                not pack_a
                and (not _has_unit_matrix_stride(a) or not _intra_matrix_fits_int32(a))
            )
            or (
                not pack_b
                and (not _has_unit_matrix_stride(b) or not _intra_matrix_fits_int32(b))
            )
        ):
            return None
        with torch_device_fn.device(a.device):
            if get_hygon_arch(a.device) != "gfx938":
                return None
            if pack_a:
                a = _pack_batch_inner_fp32(a)
            if pack_b:
                b = _pack_batch_inner_fp32(b)
            return _launch_strided_fp32(a, b)

    # Case B: Direct coalesced strided/contiguous FP32 BMM (NN/NT/TN/TT).
    # Empirically verified on gfx938:
    # - Transposed layouts (NT/TN/TT) speed up 1.2x-2.6x across [64..1024].
    # - Pure row-major NN crosses over upstream above max(M, N) >= 256 (1.1x-1.9x).
    both_row_major = a.stride(2) == 1 and b.stride(2) == 1
    if (
        max(m, n, k) > 1024
        or (both_row_major and max(m, n) < 256)
        or not _has_unit_matrix_stride(a)
        or not _has_unit_matrix_stride(b)
        or not _intra_matrix_fits_int32(a)
        or not _intra_matrix_fits_int32(b)
    ):
        return None
    with torch_device_fn.device(a.device):
        if get_hygon_arch(a.device) != "gfx938":
            return None
        return _launch_strided_fp32(a, b)


def _launch_strided_fp32(a, b):
    batch, m, k = a.shape
    n = b.shape[2]
    if batch * triton.cdiv(m, 64) * triton.cdiv(n, 64) < 64:
        bm, bn, bk = 32, 64, 32
    else:
        bm, bn, bk = 64, 64, 32
    out = torch.empty((batch, m, n), dtype=torch.float32, device=a.device)
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn), batch)
    _strided_fp32_bmm_kernel[grid](
        a,
        b,
        out,
        m,
        n,
        k,
        *a.stride(),
        *b.stride(),
        bm,
        bn,
        bk,
        EVEN_M=(m % bm == 0),
        EVEN_N=(n % bn == 0),
        EVEN_K=(k % bk == 0),
        A_ROW_CONTIG=(a.stride(2) == 1),
        B_ROW_CONTIG=(b.stride(2) == 1),
        num_warps=4,
        num_stages=1,
        kpack=1,
        matrix_instr_nonkdim=0,
        async_copy_use_single_buffer=False,
        enable_fp_fusion=True,
        allow_flush_denorm=False,
    )
    return out
