# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Start the two-rank VERL example after checking the selected Hygon backend."""

import hashlib
import os
import re
from functools import wraps
from pathlib import Path

# R9 must install its accelerator support before torch initializes CUDA hooks.
import torch_fl

# isort: split
import torch
import triton
from torch.distributed.fsdp import _common_utils, _flat_param, _runtime_utils
from torch_fl.flagos._streams import _StreamHandle
from verl.trainer import fsdp_sft_trainer

import flag_gems

EXPECTED = {
    "_log_softmax": "precision.softmax.log_softmax",
    "_log_softmax_backward_data": "precision.softmax.log_softmax_backward",
    "_softmax": "precision.softmax.softmax",
    "_softmax_backward_data": "precision.softmax.softmax_backward",
    "addcdiv_": "precision.adam.addcdiv_",
    "addcmul_": "precision.adam.addcmul_",
    "addmm": "addmm_kernel90.addmm",
    "bmm": "bmm_specialized.bmm",
    "convolution": "conv1d.convolution",
    "convolution_backward": "precision.convolution.convolution_backward",
    "div.Scalar": "true_divide.true_divide",
    "embedding_dense_backward": "precision.embedding.embedding_dense_backward",
    "gelu_backward": "gelu.gelu_backward",
    "lerp_.Scalar": "lerp.lerp_scalar_",
    "mean.dim": "mean.mean_dim",
    "mm": "mm.mm",
    "native_layer_norm": "layernorm.native_layer_norm",
    "native_layer_norm_backward": "layernorm.layer_norm_backward",
    "pow.Tensor_Scalar": "pow.pow_tensor_scalar",
    "rsqrt": "rsqrt.rsqrt",
    "sum": "precision.reductions.sum",
    "sum.dim_IntList": "sum.sum_dim",
}
ROUTES_SHA256 = "e6ac8ebc7eb077778c1232ec0f9e5de4e6fcd2ab06808cae1a729603d8298324"


def check_runtime():
    expected_src = Path(__file__).resolve().parents[2] / "src/flag_gems"
    if Path(flag_gems.__file__).resolve().parent != expected_src:
        raise RuntimeError(f"Unexpected FlagGems checkout: {flag_gems.__file__}")
    if torch.flagos.device_count() != 2 or os.environ.get("WORLD_SIZE") != "2":
        raise RuntimeError("Expected exactly two visible BW1000 devices and two ranks")
    if torch.__version__ != "2.10.0+cpu" or triton.__version__ != "3.6.0":
        raise RuntimeError(
            f"Unexpected torch/triton: {torch.__version__}/{triton.__version__}"
        )
    config = Path(torch_fl.backend_config_path())
    if hashlib.sha256(config.read_bytes()).hexdigest() != ROUTES_SHA256:
        raise RuntimeError(f"Unexpected R9 backend configuration: {config}")
    registry = {name: fn for name, fn, *_ in flag_gems._FULL_CONFIG}
    routes = set(
        re.findall(
            r"^([\w.]+)\s*=\s*flaggems\b", config.read_text(encoding="utf-8"), re.M
        )
    )
    missing = routes.difference(registry)
    if len(routes) != 453 or missing:
        raise RuntimeError(f"Incomplete R9 FlagGems registry: {sorted(missing)}")
    expected_trainer = Path.cwd() / "source/verl/trainer/fsdp_sft_trainer.py"
    if Path(fsdp_sft_trainer.__file__).resolve() != expected_trainer.resolve(
        strict=True
    ):
        raise RuntimeError(f"Unexpected VERL trainer: {fsdp_sft_trainer.__file__}")
    for name, entry in EXPECTED.items():
        fn = registry.get(name)
        if fn is None or fn.__module__ + "." + fn.__name__ != "_hygon.ops." + entry:
            raise RuntimeError(f"Unexpected implementation for aten::{name}: {fn}")
    print(
        f"Verified {len(routes)} R9 registrations and {len(EXPECTED)} Hygon entries on rank {rank}",
        flush=True,
    )


record_stream = _common_utils._no_dispatch_record_stream


def record_fsdp_stream(tensor, stream):
    # The current release's legacy DCU facade represents the shared queue
    # with a Python handle. FSDP requires a PyTorch Stream for that queue.
    handle = getattr(stream, "_stream", stream)
    if tensor.device.type == "flagos" and isinstance(handle, _StreamHandle):
        native_stream = torch.accelerator.current_stream(handle.device_index)
        if native_stream.stream_id != handle.stream_id:
            raise RuntimeError("The FlagOS stream does not match the PyTorch queue")
        stream = native_stream
    return record_stream(tensor, stream)


for module in (_common_utils, _flat_param, _runtime_utils):
    module._no_dispatch_record_stream = record_fsdp_stream

rank = int(os.environ["LOCAL_RANK"])
check_runtime()
if rank == 0:
    print(
        "TRAIN_RUNTIME",
        f"torch={torch.__version__}",
        f"triton={triton.__version__}",
        f"torch_fl={torch_fl.__file__}",
        f"flag_gems={flag_gems.__file__}",
        f"dcu_count={torch.flagos.device_count()}",
        flush=True,
    )

training_step = fsdp_sft_trainer.FSDPSFTTrainer.training_step


@wraps(training_step)
def verify_training_precision(self, batch):
    if not getattr(self, "_bf16_verified", False):
        arch = str(triton.runtime.driver.active.get_current_target().arch).split(":")[0]
        if arch != "gfx936":
            raise RuntimeError(f"Expected the BW1000 gfx936 target, got {arch}")
        print(f"TRAIN_DEVICE rank={rank} arch={arch}", flush=True)
        parameters = list(self.fsdp_model.parameters())
        if not parameters or any(p.dtype != torch.bfloat16 for p in parameters):
            raise RuntimeError("Expected BF16 FSDP parameters")
        if self.config.model.fsdp_config.model_dtype != "bf16" or (
            os.environ.get("VERL_FP32_MODEL") != "0"
            or os.environ.get("VERL_FP32_LOSS") != "1"
        ):
            raise RuntimeError("Expected BF16 training with FP32 loss")
        print(
            f"TRAIN_PRECISION rank={rank} dtype={parameters[0].dtype} "
            f"model_config_dtype={self.model_config.torch_dtype}",
            flush=True,
        )
        self._bf16_verified = True
    return training_step(self, batch)


fsdp_sft_trainer.FSDPSFTTrainer.training_step = verify_training_precision
fsdp_sft_trainer.main()
