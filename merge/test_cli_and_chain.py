"""CLI contract and end-to-end 01 -> 02 -> 03 chain tests."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import _test_support as S

MOD01 = S.load_script("01_preprocess_sta.py", "candidate_01_cli")
MOD02 = S.load_script("02_preprocess_spa.py", "candidate_02_cli")
MOD03 = S.load_script("03_combine_sta_spa.py", "candidate_03_cli")


class CliContractTests(unittest.TestCase):
    def test_help_works_for_all_three(self) -> None:
        for module, needle in (
            (MOD01, "clean+recovered"),
            (MOD02, "tubular"),
            (MOD03, "near-radius"),
        ):
            rc, out, _ = S.run_cli(module, ["--help"])
            self.assertEqual(rc, 0, msg=module.__name__)
            self.assertIn("usage:", out)
            self.assertIn(needle, out)

    def test_import_has_no_side_effects(self) -> None:
        before = set(os.listdir(S.HERE))
        S.load_script("01_preprocess_sta.py", "side_effect_probe_01")
        S.load_script("02_preprocess_spa.py", "side_effect_probe_02")
        S.load_script("03_combine_sta_spa.py", "side_effect_probe_03")
        after = set(os.listdir(S.HERE))
        self.assertEqual(before, after)

    def test_missing_required_arguments_is_usage_error(self) -> None:
        for module in (MOD01, MOD02, MOD03):
            rc, _, err = S.run_cli(module, [])
            self.assertEqual(rc, 2, msg=module.__name__)
            self.assertIn("usage:", err)

    def test_version_and_source_hash_are_declared(self) -> None:
        for module in (MOD01, MOD02, MOD03):
            self.assertEqual(module.__version__, "1.0.0")
            self.assertEqual(len(module.SOURCE_SHA256), 64)
            int(module.SOURCE_SHA256, 16)  # valid hex


class ChainTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="merge_chain_")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_01_to_02_to_03_and_no_overwrite(self) -> None:
        sta_fixture = S.make_sta_pair_fixture(self.root / "sta_fixture")
        spa_fixture = S.make_spa_fixture(self.root / "spa_fixture")
        out01 = self.root / "out01"
        out02 = self.root / "out02"
        out03 = self.root / "out03"

        rc1, _, err1 = S.run_cli(
            MOD01,
            ["--ori-dir", str(sta_fixture["ori_dir"]),
             "--clean-dir", str(sta_fixture["clean_dir"]),
             "--out-dir", str(out01), "--combine"],
        )
        self.assertEqual(rc1, 0, msg=err1)
        self.assertTrue((out01 / "combined_recover_sta.star").exists())

        rc2, _, err2 = S.run_cli(
            MOD02,
            ["--input-dir", str(spa_fixture["input_dir"]),
             "--out-dir", str(out02), "--dbscan-eps", "2.5", "--combine"],
        )
        self.assertEqual(rc2, 0, msg=err2)
        self.assertTrue((out02 / "combined_filtered_spa.star").exists())

        sta_before = S.sha256(sta_fixture["ori_dir"] / "sample_group_a.star")
        spa_before = S.sha256(spa_fixture["input_dir"] / "sample_group_a.star")

        rc3, _, err3 = S.run_cli(
            MOD03,
            ["--sta-dir", str(out01), "--spa-dir", str(out02), "--out-dir", str(out03)],
        )
        self.assertEqual(rc3, 0, msg=err3)
        combined = S.read_star(out03 / "combined_sta_spa.star")
        # 19 STA rows from 01 + 11 SPA rows from 02.  The combined files in
        # out01/out02 must be excluded, otherwise these counts would double.
        self.assertEqual(len(combined), 30)
        self.assertEqual(
            combined["rlnSourceType"].value_counts().to_dict(),
            {"STA": 19, "SPA_tubular": 11},
        )
        self.assertEqual(len(list((out03 / "per_image").glob("*.star"))), 2)
        self.assertEqual(S.sha256(sta_fixture["ori_dir"] / "sample_group_a.star"), sta_before)
        self.assertEqual(S.sha256(spa_fixture["input_dir"] / "sample_group_a.star"), spa_before)

        first_bytes = (out03 / "combined_sta_spa.star").read_bytes()
        rc4, _, err4 = S.run_cli(
            MOD03,
            ["--sta-dir", str(out01), "--spa-dir", str(out02), "--out-dir", str(out03)],
        )
        self.assertEqual(rc4, 2)
        self.assertIn("overwrite", err4)
        self.assertEqual((out03 / "combined_sta_spa.star").read_bytes(), first_bytes)


if __name__ == "__main__":
    unittest.main()
