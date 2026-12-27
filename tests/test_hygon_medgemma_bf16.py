# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""R9 integration tests. Import torch_fl before starting pytest on a BW1000."""

import os

import pytest
import torch

import flag_gems

ON_R9 = (
    flag_gems.vendor_name == "hygon"
    and torch._C._get_privateuse1_backend_name() == "flagos"
)
PROFILE = bool(os.environ.get("FLAGGEMS_HYGON_BF16_TABLES"))
pytestmark = pytest.mark.skipif(not ON_R9, reason="Requires Hygon Torch-FL")
profile_only = pytest.mark.skipif(not PROFILE, reason="Requires the R9 BF16 profile")
aten = torch.ops.aten


@pytest.fixture
def rng():
    return torch.Generator().manual_seed(42)


def grid(shape, rng):
    # Exact powers-of-two fractions isolate reduction, layout and rounding errors.
    return torch.randint(-4, 5, shape, generator=rng).float() / 16


def device(x):
    return x.to("flagos")


@pytest.mark.mm
def test_profile_selection():
    registry = {key: fn for key, fn, *_ in flag_gems._FULL_CONFIG}
    for key in (
        "_softmax",
        "embedding_dense_backward",
        "convolution_backward",
        "addcmul_",
    ):
        assert (".precision." in registry[key].__module__) == PROFILE
    assert ("lift" in registry) == PROFILE
    assert ("lift.out" in registry) == PROFILE


@pytest.mark.lift
@profile_only
@pytest.mark.parametrize("initial_shape", [(0,), (8, 6)])
def test_r9_legacy_lift(initial_shape):
    x = torch.arange(48, dtype=torch.float32).view(6, 8).t()
    src = device(x)
    assert aten.lift.default(src).data_ptr() == src.data_ptr()
    out = torch.empty(initial_shape, device=src.device, dtype=src.dtype)
    y = aten.lift.out(src, out=out)
    assert y.data_ptr() == out.data_ptr()
    torch.testing.assert_close(out.cpu(), x, rtol=0, atol=0)
    wrong_dtype = torch.empty(x.shape, device=src.device, dtype=torch.int32)
    with pytest.raises(RuntimeError):
        aten.lift.out(src, out=wrong_dtype)


@pytest.mark.mm
@pytest.mark.addmm
@profile_only
@pytest.mark.parametrize("m,k,n", [(256, 1152, 2560), (4096, 4304, 1152)])
def test_bf16_projection(m, k, n, rng):
    a = grid((m, k), rng)
    b = grid((n, k), rng).t()
    bias = grid((n,), rng)
    x, y = device(a.bfloat16()), device(b.bfloat16())
    expected = a @ b
    result = torch.mm(x, y)
    torch.testing.assert_close(result.cpu(), expected.bfloat16(), rtol=0, atol=0)
    result = torch.addmm(device(bias.bfloat16()), x, y)
    torch.testing.assert_close(
        result.cpu(), (expected + bias).bfloat16(), rtol=0, atol=0
    )


@pytest.mark.bmm
@profile_only
def test_bf16_batched_backward(rng):
    a = grid((8, 512, 256), rng)
    b = grid((8, 512, 256), rng).transpose(-2, -1)
    dy = grid((8, 512, 512), rng)
    x = device(a.bfloat16()).requires_grad_()
    y = device(b.bfloat16()).requires_grad_()
    z = flag_gems.bmm(x, y)
    dx, dw = torch.autograd.grad(z, (x, y), device(dy.bfloat16()))
    for result, expected in (
        (z, a @ b),
        (dx, dy @ b.transpose(-2, -1)),
        (dw, a.transpose(-2, -1) @ dy),
    ):
        torch.testing.assert_close(
            result.detach().cpu(), expected.bfloat16(), rtol=0, atol=0
        )


@pytest.mark.mean_dim
@pytest.mark.sum_dim
@pytest.mark.sum
@pytest.mark.rsqrt
@pytest.mark.pow_tensor_scalar
@pytest.mark.true_divide
@profile_only
def test_normalization_and_reductions(rng):
    x = grid((1, 512, 2560), rng)
    d = device(x)
    for degree in (1, 2):
        torch.testing.assert_close(d.pow(degree).cpu(), x.pow(degree), rtol=0, atol=0)
    ms = x.square().mean(-1, keepdim=True) + 1e-6
    actual = d.square().mean(-1, keepdim=True) + 1e-6
    torch.testing.assert_close(actual.cpu(), ms)
    torch.testing.assert_close(actual.rsqrt().cpu(), ms.rsqrt(), rtol=2e-7, atol=0)
    torch.testing.assert_close(actual.pow(3).cpu(), ms.pow(3), rtol=5e-7, atol=0)
    expanded = actual.expand_as(d) / d.shape[-1]
    torch.testing.assert_close(expanded.cpu(), (ms / x.shape[-1]).expand_as(x))
    torch.testing.assert_close(d.sum(-1).cpu(), x.sum(-1), rtol=0, atol=0)
    torch.testing.assert_close(d.sum((0, 1)).cpu(), x.sum((0, 1)), rtol=0, atol=0)
    losses = torch.randn(511, generator=rng)
    torch.testing.assert_close(
        device(losses).sum().cpu(), losses.sum(), rtol=1e-5, atol=1e-5
    )


@pytest.mark.mean_dim
@pytest.mark.convolution
def test_unrelated_shapes(rng):
    x = grid((3, 19, 17), rng).transpose(1, 2)
    torch.testing.assert_close(device(x).mean(1).cpu(), x.mean(1))
    signal = grid((1, 4, 256), rng)
    kernel = grid((4, 1, 3), rng)
    params = (None, [1], [1], [1], False, [0], 4)
    result = aten.convolution.default(device(signal), device(kernel), *params)
    expected = aten.convolution.default(signal, kernel, *params)
    torch.testing.assert_close(result.cpu(), expected)


@pytest.mark.native_layer_norm
@pytest.mark.layer_norm_backward
@profile_only
def test_vision_layer_norm(rng):
    x = torch.randn(1, 4096, 1152, generator=rng)
    w, b = torch.randn(2, 1152, generator=rng)
    dy = torch.randn(x.shape, generator=rng)
    shape = [1152]

    def evaluate(x, w, b, dy):
        y, mean, inv = aten.native_layer_norm.default(x, shape, w, b, 1e-6)
        grads = aten.native_layer_norm_backward.default(
            dy, x, shape, mean, inv, w, b, [True, True, True]
        )
        return (y, mean, inv, *grads)

    expected = evaluate(x, w, b, dy)
    actual = evaluate(device(x), device(w), device(b), device(dy))
    for k, (result, reference) in enumerate(zip(actual, expected)):
        torch.testing.assert_close(
            result.cpu(), reference, rtol=1e-5, atol=1e-4 if k >= 4 else 5e-6
        )


@pytest.mark.softmax
@pytest.mark.softmax_backward
@profile_only
def test_attention_softmax(rng):
    logits = torch.randn(1, 8, 512, 512, generator=rng)
    logits[..., 256:] = -torch.inf
    dy = torch.randn(logits.shape, generator=rng)
    ref = logits.softmax(-1)
    y = device(logits).softmax(-1)
    torch.testing.assert_close(y.cpu(), ref, rtol=2e-6, atol=2e-8)
    dx = aten._softmax_backward_data.default(device(dy), y, -1, torch.float32)
    expected = aten._softmax_backward_data.default(dy, ref, -1, torch.float32)
    torch.testing.assert_close(dx.cpu(), expected, rtol=3e-6, atol=5e-8)


@pytest.mark.log_softmax
@pytest.mark.log_softmax_backward
@profile_only
def test_classifier_normalization(rng):
    x = torch.randn(1, 262208, generator=rng)
    dy = torch.zeros_like(x)
    dy[0, -1] = -1
    expected = x.log_softmax(-1)
    grad = aten._log_softmax_backward_data.default(dy, expected, -1, torch.float32)
    logits = device(x).expand(511, -1)
    y = logits.log_softmax(-1)
    dx = aten._log_softmax_backward_data.default(
        device(dy).expand_as(y), y, -1, torch.float32
    )
    for row in (0, 255, 510):
        torch.testing.assert_close(y[row].cpu(), expected[0], rtol=1e-6, atol=2e-6)
        torch.testing.assert_close(dx[row].cpu(), grad[0], rtol=5e-6, atol=1e-10)


@pytest.mark.gelu_backward
@profile_only
def test_gelu_gradient(rng):
    x = torch.randn(1, 512, 10240, generator=rng).bfloat16()
    dy = torch.randn(x.shape, generator=rng).bfloat16()
    fn = aten.gelu_backward.default
    actual = fn(device(dy), device(x), approximate="tanh")
    ref = fn(dy.float(), x.float(), approximate="tanh").bfloat16()
    torch.testing.assert_close(actual.cpu(), ref, rtol=0.008, atol=2e-6)


@pytest.mark.lerp_scalar_
@pytest.mark.addcmul_
@pytest.mark.addcdiv_
@profile_only
@torch.no_grad()
def test_adamw_state_and_inplace_identity(rng):
    p, g, m, v = grid((4, 65537), rng).bfloat16()
    v = v.abs()
    param, grad, first, second = map(device, (p, g, m, v))
    assert first.lerp_(grad, 0.1).data_ptr() == first.data_ptr()
    assert second.addcmul_(grad, grad, value=0.001).data_ptr() == second.data_ptr()
    denom = device(v.float().add(0.125).bfloat16())
    assert param.addcdiv_(first, denom, value=-0.01).data_ptr() == param.data_ptr()
    m_ref = torch.lerp(m.float(), g.float(), 0.1).bfloat16()
    v_ref = torch.addcmul(v.float(), g.float(), g.float(), value=0.001).bfloat16()
    p_ref = torch.addcdiv(p.float(), m_ref.float(), v.float() + 0.125, value=-0.01)
    for got, expected in ((first, m_ref), (second, v_ref), (param, p_ref.bfloat16())):
        torch.testing.assert_close(got.cpu(), expected, rtol=0, atol=0)


@pytest.mark.embedding_dense_backward
@profile_only
def test_embedding_padding_and_repeated_tokens(rng):
    dy = grid((1, 512, 2560), rng)
    ids = torch.arange(512).view(1, 512) % 96
    ids[0, -1] = 262207
    result = aten.embedding_dense_backward.default(
        device(dy.bfloat16()), device(ids), 262208, 0, False
    )
    assert result.shape == (262208, 2560)
    for token in (0, 1, 31, 95, 100, 262207):
        ref = dy[ids == token].sum(0) if token else torch.zeros(2560)
        torch.testing.assert_close(result[token].cpu(), ref.bfloat16(), rtol=0, atol=0)


@pytest.mark.convolution
@pytest.mark.convolution_backward
@profile_only
def test_vision_patch_convolution(rng):
    x = grid((1, 3, 896, 896), rng)
    w = grid((1152, 3, 14, 14), rng)
    bias = grid((1152,), rng)
    dy = grid((1, 1152, 64, 64), rng)
    xd, wd, bd, dyd = (device(t.bfloat16()) for t in (x, w, bias, dy))
    options = ([14, 14], [0, 0], [1, 1], False, [0, 0], 1)
    y = aten.convolution.default(xd, wd, bd, *options)
    ref = aten.convolution.default(x, w, None, *options).bfloat16()
    ref = (ref.float() + bias[None, :, None, None]).bfloat16()
    torch.testing.assert_close(y.cpu(), ref, rtol=0, atol=0)
    mask = [False, True, True]
    grad = aten.convolution_backward.default(dyd, xd, wd, [1152], *options, mask)
    expected = aten.convolution_backward.default(dy, x, w, [1152], *options, mask)
    assert grad[0] is None
    for result, reference in zip(grad[1:], expected[1:]):
        torch.testing.assert_close(result.cpu(), reference.bfloat16(), rtol=0, atol=0)
