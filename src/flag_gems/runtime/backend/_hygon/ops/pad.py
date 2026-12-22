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

import torch
import triton
import triton.language as tl

from flag_gems.ops.pad import constant_pad_nd as generic_constant_pad_nd
from flag_gems.runtime import torch_device_fn


@triton.jit
def _pad_complex64_kernel(
    x, out, n, WIDTH: tl.constexpr, PADDED: tl.constexpr, BLOCK: tl.constexpr
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = offsets // PADDED
    col = offsets % PADDED
    valid = offsets < n
    data = tl.load(x + row * WIDTH + col, mask=valid & (col < WIDTH), other=0)
    tl.store(out + offsets, data, mask=valid)


def constant_pad_nd(self, pad_list, value=0):
    if not (
        self.dtype == torch.complex64
        and self.ndim > 0
        and self.numel() > 0
        and self.is_contiguous()
        and not self.is_conj()
        and not self.is_neg()
        and len(pad_list) == 2
        and pad_list[0] == 0
        and pad_list[1] > 0
        and value == 0
    ):
        return generic_constant_pad_nd(self, pad_list, value)

    width = self.shape[-1]
    padded = width + pad_list[1]
    n = self.numel() // width * padded
    if n >= 2**31:
        return generic_constant_pad_nd(self, pad_list, value)

    # A complex64 element is a pair of float32 words. Copy both words
    # and write the right-hand padding in the same pass.
    out = torch.empty((*self.shape[:-1], padded), dtype=self.dtype, device=self.device)
    block = 128
    with torch_device_fn.device(self.device):
        _pad_complex64_kernel[(triton.cdiv(n, block),)](
            triton.reinterpret(self, tl.int64),
            triton.reinterpret(out, tl.int64),
            n,
            width,
            padded,
            block,
            num_warps=1,
        )
    return out
