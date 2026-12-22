# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import sys

import torch
import triton
import triton.language as tl

from flag_gems.ops.zeros import zero_ as generic_zero_
from flag_gems.runtime import device, torch_device_fn


@triton.jit
def _zero_complex64_kernel(out, n, BLOCK: tl.constexpr, EVEN: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        tl.store(out + offsets, 0)
    else:
        tl.store(out + offsets, 0, mask=offsets < n)


def zero_(x: torch.Tensor) -> torch.Tensor:
    if x.dtype != torch.complex64 or not x.is_contiguous():
        return generic_zero_(x)

    n = x.numel()
    if n == 0:
        return x
    if n >= 2**31:
        return generic_zero_(x)

    # Clear both components with a single store, without dispatching view_as_real.
    block, warps = (64, 1) if n <= 16384 else (256, 2)
    with torch_device_fn.device(x.device):
        _zero_complex64_kernel[(triton.cdiv(n, block),)](
            triton.reinterpret(x, tl.int64),
            n,
            block,
            n % block == 0,
            num_warps=warps,
        )
    return x


def _register_flagos_zero():
    # Torch-FL's Python bridge copies the result back even when zero_ returned
    # the original tensor. Register only this in-place overload on FlagOS.
    config_path = getattr(sys.modules.get("torch_fl"), "backend_config_path", None)
    if (
        config_path is None
        or device.vendor_name != "hygon"
        or torch._C._get_privateuse1_backend_name() != "flagos"
        or "aten/zero_/PrivateUse1" in getattr(torch.library, "_impls", ())
    ):
        return None

    # Leave explicit overrides and non-FlagGems routes to Torch-FL.
    if (
        os.getenv("FLAGOS_FORCE_BACKEND")
        or os.getenv("FLAGOS_OP_zero_")
        or os.getenv("FLAGOS_DISABLE_FLAGGEMS_PY")
    ):
        return None
    path = config_path()
    if not path:
        return None
    route = None
    try:
        with open(path, encoding="utf-8") as config:
            for line in config:
                name, _, backend = line.partition("#")[0].partition("=")
                if name.strip() == "zero_":
                    route = backend.strip()
    except OSError:
        return None
    if route != "flaggems":
        return None

    lib = torch.library.Library("aten", "IMPL", "PrivateUse1")
    lib.impl("zero_", zero_)
    return lib


# Keep the registration alive across calls and module reloads.
if "_zero_library" not in globals():
    _zero_library = _register_flagos_zero()
