# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline checks for the comparison and table integrity safeguards."""

import lzma
import tempfile
import unittest
from pathlib import Path

from compare import check_run, compare, reference
from prepare_tables import FORMAT, TABLES, restore


class TestComparison(unittest.TestCase):
    def setUp(self):
        self.base = [{"step": "1", "loss": "0.0001", "grad_norm": "3", "lr": "0.1"}]
        self.record = ("1", "0.0001", "3", "0.1", "30")

    def test_strict_threshold(self):
        for loss, passed in (
            ("0.00010199999", True),
            ("0.000102", False),
            ("0.000098", False),
            ("0.0000979", False),
        ):
            with self.subTest(loss=loss):
                record = ("1", loss, *self.record[2:])
                self.assertEqual(compare([record], self.base)[0][5], passed)

    def test_incomplete_or_invalid_run(self):
        for record in (
            ("2", *self.record[1:]),
            ("1", "NaN", *self.record[2:]),
            ("1", "Infinity", *self.record[2:]),
            (*self.record[:3], "0.11", "30"),
            (*self.record[:4], "0"),
        ):
            with self.subTest(record=record), self.assertRaises(ValueError):
                compare([record], self.base)
        with self.assertRaises(ValueError):
            compare([self.record] * 2, self.base * 2)
        with self.assertRaises(ValueError):
            check_run("VERL_SFT_CLEAN_EXIT", 1)
        with self.assertRaises(ValueError):
            compare([self.record], [dict(self.base[0], loss="0")])

    def test_wrong_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wrong.csv"
            path.write_text("step,loss,grad_norm,lr\n1,0.0001,3,0.1\n")
            with self.assertRaises(ValueError):
                reference(path)


class TestTables(unittest.TestCase):
    def test_wrong_size_and_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            name = "gelu-derivative"
            path = directory / (name + ".f32")
            for length in (7, 4 * TABLES[name][0]):
                path.write_bytes(bytes(length))
                with self.assertRaises(ValueError):
                    FORMAT["read_table"](directory, name)

    def test_truncated_archive_is_never_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            archive = directory / "truncated.xz"
            archive.write_bytes(lzma.compress(b"truncated"))
            tables = directory / "output"
            with self.assertRaisesRegex(ValueError, "Truncated table"):
                restore(tables, archive)
            self.assertEqual(list(tables.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
