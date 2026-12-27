# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare a finished two-rank VERL run with the fixed native H100 run."""

import argparse
import csv
import hashlib
import io
import os
import re
import tempfile
from decimal import Decimal, localcontext
from pathlib import Path
from statistics import median

# Independent verification only. The launcher and kernels never load the CSV.
H100_SHA256 = "65875a00c2a61df8a11c2fc7483bd9b441c8aefe19a4b8a09fcc57fcdd63d1ca"
RECORD = re.compile(
    r"step:(\d+) - train/loss:(\S+) - train/grad_norm:(\S+)"
    r" - train/lr\(1e-3\):(\S+) - train/time\(s\):(\S+)"
)
HEADER = [
    "step",
    "h100_loss",
    "bw1000_loss",
    "absolute_error",
    "relative_error_pct",
    "below_2pct",
    "h100_grad_norm",
    "bw1000_grad_norm",
    "h100_lr_1e-3",
    "bw1000_lr_1e-3",
    "bw1000_seconds",
]


def reference(path):
    # Ignore the transport BOM and CRLF/LF differences only.
    text = path.read_text(encoding="utf-8-sig")
    if hashlib.sha256(text.encode()).hexdigest() != H100_SHA256:
        raise ValueError("Expected the original 300-step two-rank H100 CSV")
    rows = list(csv.DictReader(io.StringIO(text)))
    if [int(row["step"]) for row in rows] != list(range(1, 301)):
        raise ValueError("Invalid H100 step sequence")
    return rows


def check_run(text, steps):
    if not 1 <= steps <= 300:
        raise ValueError("Expected 1 to 300 steps")
    if re.findall(r"TRAIN_START .*? steps=(\d+) ", text) != [str(steps)]:
        raise ValueError("Run length or start marker mismatch")
    if "dcu_count=2" not in text or text.count("VERL_SFT_CLEAN_EXIT") != 2:
        raise ValueError("Expected a clean exit from both ranks")
    if "FSDP sharding strategy: ShardingStrategy.FULL_SHARD" not in text:
        raise ValueError("Expected full FSDP sharding")
    for rank in (0, 1):
        markers = (
            f"TRAIN_DEVICE rank={rank} arch=gfx936",
            f"TRAIN_PRECISION rank={rank} dtype=torch.bfloat16 model_config_dtype=torch.bfloat16",
            f"Verified 453 R9 registrations and 22 Hygon entries on rank {rank}",
        )
        for marker in markers:
            if text.count(marker) != 1:
                raise ValueError(f"Missing or repeated runtime check: {marker}")
    records = RECORD.findall(text)
    if len(records) != steps or text.count(" - train/loss:") != steps:
        raise ValueError(
            f"Expected {steps} complete training records, found {len(records)}"
        )
    return records


def compare(records, baseline):
    if not records or len(records) > len(baseline):
        raise ValueError("Incompatible step counts")
    table = []
    with localcontext() as context:
        context.prec = 50
        for step, (record, base) in enumerate(zip(records, baseline), 1):
            if int(record[0]) != step or int(base["step"]) != step:
                raise ValueError(f"Missing, repeated or out-of-order step {step}")
            loss, grad, lr, seconds = map(Decimal, record[1:])
            h_loss, h_grad, h_lr = (
                Decimal(base[k]) for k in ("loss", "grad_norm", "lr")
            )
            if not all(
                x.is_finite() for x in (loss, grad, lr, seconds, h_loss, h_grad, h_lr)
            ):
                raise ValueError(f"Non-finite metric at step {step}")
            if h_loss == 0 or lr != h_lr or seconds <= 0:
                raise ValueError(
                    f"Invalid reference, learning rate or step time at step {step}"
                )
            delta = abs(loss - h_loss)
            percent = 100 * delta / abs(h_loss)
            passed = 100 * delta < 2 * abs(h_loss)
            table.append(
                [
                    step,
                    h_loss,
                    loss,
                    delta,
                    percent,
                    passed,
                    h_grad,
                    grad,
                    h_lr,
                    lr,
                    seconds,
                ]
            )
    return table


def decimal_text(value):
    if isinstance(value, Decimal):
        return format(value, "f") if value else "0"
    return value


def write_csv(path, table):
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "comparison.csv"
        with staged.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(HEADER)
            for row in table:
                writer.writerow([decimal_text(value) for value in row])
        os.replace(staged, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=300)
    args = parser.parse_args()
    if args.output.resolve() in {args.log.resolve(), args.reference.resolve()}:
        parser.error("Choose a separate output path")
    records = check_run(
        args.log.read_text(encoding="utf-8", errors="replace"), args.steps
    )
    table = compare(records, reference(args.reference))
    write_csv(args.output, table)
    failed = [row[0] for row in table if not row[5]]
    print(f"Loss error < 2%: {len(table) - len(failed)}/{len(table)}")
    print("Max absolute error:", max(row[3] for row in table))
    print("Max relative error (%):", max(row[4] for row in table))
    print("Identical loss:", sum(row[1] == row[2] for row in table))
    print("Identical grad_norm:", sum(row[6] == row[7] for row in table))
    if len(table) >= 3:
        print("Median seconds/step from step 3:", median(row[-1] for row in table[2:]))
    if failed:
        print("Failed steps:", failed)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
