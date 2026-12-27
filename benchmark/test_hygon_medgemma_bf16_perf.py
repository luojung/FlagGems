# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Time R9's actual ATen calls with the repository's operator benchmark."""

import math
import os

import pytest
import torch

import flag_gems

from .base import Benchmark

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name != "hygon"
    or torch._C._get_privateuse1_backend_name() != "flagos"
    or not os.environ.get("FLAGGEMS_HYGON_BF16_TABLES"),
    reason="Requires the R9 BF16 example on BW1000",
)
aten = torch.ops.aten


def values(*shape, dtype=torch.bfloat16):
    return torch.randn(shape, dtype=dtype).to("flagos")


def measure(name, op, *args, **kwargs):
    # Torch-FL installs the active routes during import. Re-registering ATen
    # here would benchmark a different entry point from the actual training.
    benchmark = Benchmark(op_name=name, torch_op=op, dtypes=[args[0].dtype])
    ms = benchmark.get_latency(op, *args, **kwargs)
    assert math.isfinite(ms) and ms > 0
    print(f"HYGON_BF16_MS {name} {tuple(args[0].shape)} {ms:.6f}")


@pytest.mark.mm
@pytest.mark.addmm
def test_projection():
    x = values(512, 2560)
    measure("mm", aten.mm.default, x, values(10240, 2560).t())
    measure(
        "addmm",
        aten.addmm.default,
        values(1152),
        values(4096, 4304),
        values(1152, 4304).t(),
    )


@pytest.mark.bmm
@pytest.mark.parametrize("batch,m,k", [(8, 512, 256), (16, 4096, 72)])
def test_batched_attention(batch, m, k):
    x = values(batch, m, k)
    y = values(batch, m, k).transpose(-2, -1)
    measure("bmm", aten.bmm.default, x, y)


@pytest.mark.rsqrt
@pytest.mark.pow_tensor_scalar
@pytest.mark.mean_dim
@pytest.mark.sum
@pytest.mark.sum_dim
@pytest.mark.true_divide
def test_reductions():
    x = values(1, 512, 2560, dtype=torch.float32)
    stats = x.square().mean(-1, keepdim=True) + 1e-6
    measure("pow_tensor_scalar", aten.pow.Tensor_Scalar, x, 2)
    measure("mean_dim", aten.mean.dim, x, [-1], True)
    measure("rsqrt", aten.rsqrt.default, stats)
    measure("sum_dim", aten.sum.dim_IntList, x, [-1], True)
    measure("true_divide", aten.div.Scalar, stats.expand_as(x), 2560)
    measure("sum", aten.sum.default, values(511, dtype=torch.float32))


@pytest.mark.softmax
@pytest.mark.softmax_backward
@pytest.mark.log_softmax
@pytest.mark.log_softmax_backward
def test_softmax():
    x = values(1, 8, 512, 512, dtype=torch.float32)
    measure("softmax", aten._softmax.default, x, -1, False)
    measure(
        "softmax_backward",
        aten._softmax_backward_data.default,
        x,
        x.softmax(-1),
        -1,
        x.dtype,
    )
    scores = values(511, 262208, dtype=torch.float32)
    measure("log_softmax", aten._log_softmax.default, scores, -1, False)
    measure(
        "log_softmax_backward",
        aten._log_softmax_backward_data.default,
        scores,
        scores.log_softmax(-1),
        -1,
        scores.dtype,
    )


@pytest.mark.native_layer_norm
@pytest.mark.layer_norm_backward
@pytest.mark.gelu_backward
def test_vision():
    x = values(1, 4096, 1152, dtype=torch.float32)
    w = values(1152, dtype=x.dtype)
    b = values(1152, dtype=x.dtype)
    fn = aten.native_layer_norm.default
    measure("native_layer_norm", fn, x, [1152], w, b, 1e-6)
    y, mean, inv = fn(x, [1152], w, b, 1e-6)
    measure(
        "layer_norm_backward",
        aten.native_layer_norm_backward.default,
        y,
        x,
        [1152],
        mean,
        inv,
        w,
        b,
        [True, True, True],
    )
    hidden = values(1, 4096, 4304)
    measure(
        "gelu_backward", aten.gelu_backward.default, hidden, hidden, approximate="tanh"
    )


@pytest.mark.convolution
@pytest.mark.convolution_backward
def test_patch_embedding():
    x = values(1, 3, 896, 896)
    w = values(1152, 3, 14, 14)
    opts = ([14, 14], [0, 0], [1, 1], False, [0, 0], 1)
    measure("convolution", aten.convolution.default, x, w, values(1152), *opts)
    measure(
        "convolution_backward",
        aten.convolution_backward.default,
        values(1, 1152, 64, 64),
        x,
        w,
        [1152],
        *opts,
        [False, True, True],
    )


@pytest.mark.embedding_dense_backward
def test_token_embedding():
    ids = (torch.arange(512) % 96).view(1, 512).to("flagos")
    measure(
        "embedding_dense_backward",
        aten.embedding_dense_backward.default,
        values(1, 512, 2560),
        ids,
        262208,
        0,
        False,
    )


@pytest.mark.lerp_scalar_
@pytest.mark.addcmul_
@pytest.mark.addcdiv_
@torch.no_grad()
def test_adamw():
    length = 512 * 2560
    x, grad, denom = values(length), values(length), values(length).abs_().add_(0.125)
    measure("lerp_scalar_", aten.lerp_.Scalar, x, grad, 0.1)
    measure("addcmul_", aten.addcmul_.default, x, grad, grad, value=0.001)
    measure("addcdiv_", aten.addcdiv_.default, x, grad, denom, value=-1e-5)
