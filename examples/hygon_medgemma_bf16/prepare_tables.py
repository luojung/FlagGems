# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Restore the four FP32 functions offline, or regenerate their archive on CUDA."""

import argparse
import hashlib
import lzma
import os
import runpy
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# This utility runs before importing Torch-FL or initializing an accelerator.
FORMAT = runpy.run_path(
    str(
        HERE.parents[1] / "src/flag_gems/runtime/backend/_hygon/ops/precision/tables.py"
    )
)
TABLES = FORMAT["TABLES"]
CHUNK = 1 << 22
ARCHIVE = HERE / "scalar-values.xz"


def restore(directory, archive=ARCHIVE):
    directory.mkdir(parents=True, exist_ok=True)
    if all((directory / (name + ".f32")).is_file() for name in TABLES):
        for name in TABLES:
            FORMAT["read_table"](directory, name)
        print("Verified existing scalar tables", directory)
        return

    with (
        tempfile.TemporaryDirectory(dir=directory) as work,
        lzma.open(archive, "rb") as stream,
    ):
        for name, (count, digest) in TABLES.items():
            target = Path(work) / (name + ".f32")
            checksum = hashlib.sha256()
            previous = np.uint32(0)
            with target.open("wb") as output:
                for start in range(0, count, CHUNK):
                    size = min(count - start, CHUNK)
                    raw = stream.read(4 * size)
                    if len(raw) != 4 * size:
                        raise ValueError(f"Truncated table {name}")
                    planes = np.frombuffer(raw, dtype=np.uint8).reshape(4, size)
                    delta = np.ascontiguousarray(planes.T).view("<u4").ravel()
                    values = np.cumsum(delta, dtype="<u4")
                    values += previous
                    previous = values[-1]
                    checksum.update(values)
                    output.write(values)
            if checksum.hexdigest() != digest:
                raise ValueError(f"Incorrect values for {name}")
            print("Verified", name, digest, flush=True)
        if stream.read(1):
            raise ValueError("Unexpected trailing table data")
        for path in Path(work).iterdir():
            os.replace(path, directory / path.name)


def cuda_values(name, start, size):
    import torch

    if name == "gelu-derivative":
        bits = torch.arange(start, start + size, dtype=torch.int32)
        x = bits.short().view(torch.bfloat16).cuda().float()
        return torch.ops.aten.gelu_backward.default(
            torch.ones_like(x), x, approximate="tanh"
        )
    begin = start + ((102 if name == "exp.neg" else 127) << 23)
    x = torch.arange(begin, begin + size, device="cuda", dtype=torch.int32).view(
        torch.float32
    )
    if name == "exp.neg":
        return torch.exp(-x)
    if name == "log":
        return torch.log(x)
    return torch.rsqrt(x)


def build(archive):
    """Regenerate from mathematical arguments only. Require the exact CUDA results."""
    with tempfile.TemporaryDirectory(dir=archive.parent) as work:
        staged = Path(work) / archive.name
        with lzma.open(staged, "wb", preset=1) as output:
            for name, (count, digest) in TABLES.items():
                checksum = hashlib.sha256()
                previous = np.uint32(0)
                for start in range(0, count, CHUNK):
                    values = cuda_values(name, start, min(count - start, CHUNK))
                    bits = values.cpu().numpy().view("<u4")
                    checksum.update(bits)
                    delta = np.diff(bits, prepend=previous)
                    previous = bits[-1]
                    output.write(delta.view(np.uint8).reshape(-1, 4).T.tobytes())
                if checksum.hexdigest() != digest:
                    raise ValueError(
                        f"CUDA math differs from the pinned values of {name}"
                    )
        os.replace(staged, archive)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "directory", type=Path, help="Output directory for restored .f32 files"
    )
    cli.add_argument("--archive", type=Path, default=ARCHIVE)
    cli.add_argument("--build-on-cuda", action="store_true")
    args = cli.parse_args()
    if args.build_on_cuda:
        build(args.archive)
    restore(args.directory, args.archive)
