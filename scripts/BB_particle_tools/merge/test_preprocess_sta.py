"""Unit tests for the MIX-01 STA preprocessing port."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

import _test_support as S

MOD = S.load_script("01_preprocess_sta.py", "candidate_01")


class PreprocessStaTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="merge01_")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.fixture = S.make_sta_pair_fixture(self.root)
        self.out = self.root / "out"

    def _run(self, extra: list[str] | None = None):
        argv = [
            "--ori-dir", str(self.fixture["ori_dir"]),
            "--clean-dir", str(self.fixture["clean_dir"]),
            "--out-dir", str(self.out),
        ]
        if extra:
            argv.extend(extra)
        return S.run_cli(MOD, argv)

    def test_help(self) -> None:
        rc, out, _ = S.run_cli(MOD, ["--help"])
        self.assertEqual(rc, 0)
        self.assertIn("usage:", out)
        self.assertIn("clean+recovered", out)

    def test_outputs_and_flags(self) -> None:
        rc, out, err = self._run(["--combine"])
        self.assertEqual(rc, 0, msg=err)
        self.assertIn("Per-pair processing done", out)

        prefix = "sample_group_a"
        paths = MOD.output_paths(str(self.out), prefix)
        clean_plus = S.read_star(paths["clean_plus_recovered"])
        recovered = S.read_star(paths["recovered_only"])
        bad = S.read_star(paths["bad_particles"])
        flags = S.read_star(paths["all_with_flags"])
        combined = S.read_star(self.out / "combined_recover_sta.star")
        stats = pd.read_csv(paths["tube_stats"])

        self.assertEqual(len(clean_plus), 19)
        self.assertEqual(len(recovered), 2)
        self.assertEqual(len(bad), 14)
        self.assertEqual(len(flags), 30)
        self.assertEqual(len(combined), 19)
        self.assertEqual(len(stats), 3)

        # The downstream merge consumes only clean_plus_recovered, which keeps
        # the original columns and drops helper/flag columns.
        self.assertEqual(len(clean_plus.columns), 15)
        self.assertNotIn("rlnCandidateRecovered", clean_plus.columns)

        self.assertEqual(int((clean_plus["rlnHelicalTubeID"] == 1).sum()), 6)
        self.assertEqual(int((clean_plus["rlnHelicalTubeID"] == 2).sum()), 8)
        self.assertEqual(int((clean_plus["rlnHelicalTubeID"] == 3).sum()), 5)

        g1 = flags[flags["rlnHelicalTubeID"] == 1]
        self.assertTrue(g1["bad_tube_ends"].all())
        self.assertFalse(g1["bad_tube_global"].any())
        self.assertEqual(int(g1["rlnCandidateRecovered"].sum()), 0)

        g2 = flags[flags["rlnHelicalTubeID"] == 2]
        self.assertFalse(g2["bad_tube_global"].any())
        self.assertFalse(g2["bad_tube_ends"].any())
        self.assertEqual(int(g2["rlnCandidateRecovered"].sum()), 2)
        recovered_pos = sorted(round(float(v), 6) for v in g2.loc[g2["rlnCandidateRecovered"], "pos_norm"])
        self.assertEqual(recovered_pos, [0.444444, 0.555556])

        g3 = flags[flags["rlnHelicalTubeID"] == 3]
        self.assertTrue(g3["bad_tube_global"].all())
        self.assertTrue(g3["rlnBadParticleFlag"].all())
        self.assertEqual(int(g3["rlnCandidateRecovered"].sum()), 0)

        self.assertEqual(int(recovered["rlnHelicalTubeID"].nunique()), 1)
        self.assertTrue((recovered["rlnHelicalTubeID"] == 2).all())

    def test_inputs_preserved_and_no_overwrite(self) -> None:
        ori = self.fixture["ori_dir"] / "sample_group_a.star"
        clean = self.fixture["clean_dir"] / "sample_group_a.star"
        before = {ori: S.sha256(ori), clean: S.sha256(clean)}

        rc, _, err = self._run()
        self.assertEqual(rc, 0, msg=err)
        self.assertEqual(before, {ori: S.sha256(ori), clean: S.sha256(clean)})

        target = self.out / "sample_group_a_clean_plus_recovered.star"
        first_bytes = target.read_bytes()
        rc2, _, err2 = self._run()
        self.assertEqual(rc2, 2)
        self.assertIn("already exist", err2)
        self.assertEqual(target.read_bytes(), first_bytes)
        self.assertEqual(before, {ori: S.sha256(ori), clean: S.sha256(clean)})

    def test_missing_clean_is_skipped(self) -> None:
        extra = self.fixture["ori_dir"] / "sample_group_c.star"
        S.write_star(extra, [S.particle_row("sample_group_c.mrc", 0, 0, 1)])
        rc, out, err = self._run()
        self.assertEqual(rc, 0, msg=err)
        self.assertIn("Skip ORI (no matching CLEAN)", out)
        self.assertFalse((self.out / "sample_group_c_clean_plus_recovered.star").exists())
        self.assertTrue((self.out / "sample_group_a_clean_plus_recovered.star").exists())

    def test_optics_table_is_rejected_unless_explicit(self) -> None:
        ori_df = S.read_star(self.fixture["ori_dir"] / "sample_group_a.star")
        multi_dir = self.root / "ori_multi"
        multi_dir.mkdir()
        S.write_multi_table_star(multi_dir / "sample_group_a.star", ori_df)

        rc, _, err = S.run_cli(
            MOD,
            ["--ori-dir", str(multi_dir), "--clean-dir", str(self.fixture["clean_dir"]),
             "--out-dir", str(self.out / "rejected")],
        )
        self.assertEqual(rc, 2)
        self.assertIn("optics", err)
        self.assertFalse((self.out / "rejected").exists())

        rc2, _, err2 = S.run_cli(
            MOD,
            ["--ori-dir", str(multi_dir), "--clean-dir", str(self.fixture["clean_dir"]),
             "--out-dir", str(self.out / "allowed"), "--allow-optics-drop"],
        )
        self.assertEqual(rc2, 0, msg=err2)
        self.assertTrue((self.out / "allowed" / "sample_group_a_clean_plus_recovered.star").exists())

    def test_particle_key_rounding(self) -> None:
        df = pd.DataFrame([S.particle_row("sample_group_a.mrc", 1.234, 5.678, 1)])
        keyed = MOD.build_particle_key(df, coord_decimals=2)
        self.assertEqual(keyed.loc[0, "__key__"], "sample_group_a.mrc|1|1.23|5.68")

    def test_frozen_default_recovery_ratio_is_source_run_value(self) -> None:
        # The source contains an internal 0.4 default in analyze_tubes, but the
        # production caller (main/process_pair) passes 0.2.  The port's default
        # is the value actually used by the source run, not the unused 0.4.
        self.assertEqual(MOD.PreprocessParams().max_recover_ratio_per_tube, 0.2)


if __name__ == "__main__":
    unittest.main()
