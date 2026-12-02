"""Unit tests for the MIX-03 STA+SPA merge port."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import _test_support as S

MOD = S.load_script("03_combine_sta_spa.py", "candidate_03")


class CombineStaSpaTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="merge03_")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.fixture = S.make_merge_fixture(self.root)
        self.out = self.root / "out"

    def _run(self, extra: list[str] | None = None):
        argv = [
            "--sta-dir", str(self.fixture["sta_dir"]),
            "--spa-dir", str(self.fixture["spa_dir"]),
            "--out-dir", str(self.out),
        ]
        if extra:
            argv.extend(extra)
        return S.run_cli(MOD, argv)

    def test_help(self) -> None:
        rc, out, _ = S.run_cli(MOD, ["--help"])
        self.assertEqual(rc, 0)
        self.assertIn("usage:", out)
        self.assertIn("near-radius", out)

    def test_fusion_keeps_sta_and_uses_strict_15_boundary(self) -> None:
        rc, _, err = self._run(["--verbose"])
        self.assertEqual(rc, 0, msg=err)

        combined = S.read_star(self.out / "combined_sta_spa.star")
        self.assertEqual(len(combined), 7)
        self.assertEqual(
            combined["rlnSourceType"].value_counts().to_dict(),
            {"STA": 3, "SPA_tubular": 4},
        )

        g1 = combined[combined["rlnMicrographName"] == "sample_group_a.mrc"]
        self.assertEqual(len(g1), 5)
        self.assertEqual(int((g1["rlnSourceType"] == "STA").sum()), 3)
        self.assertEqual(int((g1["rlnSourceType"] == "SPA_tubular").sum()), 2)

        spa_y = sorted(g1.loc[g1["rlnSourceType"] == "SPA_tubular", "rlnCoordinateY"].tolist())
        # 0 and 10 are within 15 of an STA point; exactly 15 is removed;
        # 15.0001 and (100, 100) are kept.
        self.assertEqual(spa_y, [15.0001, 100.0])

        self.assertEqual(set(g1.loc[g1["rlnSourceType"] == "STA", "rlnAreaID"]), {7})
        self.assertEqual(set(g1.loc[g1["rlnSourceType"] == "SPA_tubular", "rlnAreaID"]), {-1})

        g2 = combined[combined["rlnMicrographName"] == "sample_group_b.mrc"]
        self.assertEqual(len(g2), 2)
        self.assertTrue((g2["rlnSourceType"] == "SPA_tubular").all())
        self.assertTrue((g2["rlnAreaID"] == -1).all())

        per_image = sorted((self.out / "per_image").glob("*.star"))
        self.assertEqual(len(per_image), 2)
        self.assertTrue(any("group_a" in p.name for p in per_image))
        self.assertTrue(any("group_b" in p.name for p in per_image))

    def test_source_type_missing_column_gets_route_labels(self) -> None:
        sta = [
            S.particle_row("sample_group_a.mrc", 0, 0, 1, area=7),
            S.particle_row("sample_group_a.mrc", 10, 0, 1, area=7),
            S.particle_row("sample_group_a.mrc", 20, 0, 1, area=7),
        ]
        spa = [
            S.particle_row("sample_group_a.mrc", 0, 0, 1, area=5),
            S.particle_row("sample_group_a.mrc", 0, 15.0001, 1, area=5),
            S.particle_row("sample_group_a.mrc", 100, 100, 1, area=5),
            S.particle_row("sample_group_b.mrc", 0, 0, 1, area=5),
            S.particle_row("sample_group_b.mrc", 10, 0, 1, area=5),
        ]
        sta_dir = self.root / "sta_nosrc"
        spa_dir = self.root / "spa_nosrc"
        sta_dir.mkdir()
        spa_dir.mkdir()
        S.write_star(sta_dir / "sta.star", sta)
        S.write_star(spa_dir / "spa.star", spa)

        out = self.root / "out_nosrc"
        rc, _, err = S.run_cli(
            MOD,
            ["--sta-dir", str(sta_dir), "--spa-dir", str(spa_dir), "--out-dir", str(out)],
        )
        self.assertEqual(rc, 0, msg=err)
        combined = S.read_star(out / "combined_sta_spa.star")
        self.assertEqual(
            combined["rlnSourceType"].value_counts().to_dict(),
            {"STA": 3, "SPA_extra": 2, "SPA_only": 2},
        )

    def test_exact_group_key_and_nan_rejection(self) -> None:
        sta = [
            S.particle_row("A/sample_group_a.mrc", 0, 0, 1, area=7),
            S.particle_row("a/sample_group_a.mrc", 10, 0, 1, area=7),
        ]
        sta_dir = self.root / "sta_case"
        sta_dir.mkdir()
        S.write_star(sta_dir / "sta.star", sta)

        out = self.root / "out_case"
        rc, _, err = S.run_cli(
            MOD, ["--sta-dir", str(sta_dir), "--out-dir", str(out), "--no-per-image"]
        )
        self.assertEqual(rc, 0, msg=err)
        combined = S.read_star(out / "combined_sta_spa.star")
        self.assertEqual(len(combined), 2)

        # A NaN group key would be silently dropped by a plain groupby.
        bad = [
            S.particle_row("sample_group_a.mrc", 0, 0, 1, area=7),
            S.particle_row("sample_group_b.mrc", 10, 0, 1, area=7),
        ]
        bad_df = pd.DataFrame(bad)
        bad_df.loc[1, "rlnMicrographName"] = np.nan
        bad_dir = self.root / "sta_nan"
        bad_dir.mkdir()
        S.write_star(bad_dir / "sta.star", bad_df)
        rc2, _, err2 = S.run_cli(
            MOD, ["--sta-dir", str(bad_dir), "--out-dir", str(self.root / "out_nan")]
        )
        self.assertEqual(rc2, 2)
        self.assertIn("missing value", err2)

    def test_sanitized_filename_collision_is_rejected_before_writing(self) -> None:
        sta = [
            S.particle_row("a/b.mrc", 0, 0, 1, area=7),
            S.particle_row("a\\b.mrc", 10, 0, 1, area=7),
        ]
        sta_dir = self.root / "sta_collision"
        sta_dir.mkdir()
        S.write_star(sta_dir / "sta.star", sta)

        out = self.root / "out_collision"
        rc, _, err = S.run_cli(
            MOD, ["--sta-dir", str(sta_dir), "--out-dir", str(out)]
        )
        self.assertEqual(rc, 2)
        self.assertIn("collision", err)
        self.assertFalse((out / "combined_sta_spa.star").exists())

    def test_inputs_preserved_and_no_overwrite(self) -> None:
        sta_file = self.fixture["sta_dir"] / "sta.star"
        spa_file = self.fixture["spa_dir"] / "spa.star"
        before = {sta_file: S.sha256(sta_file), spa_file: S.sha256(spa_file)}

        rc, _, err = self._run()
        self.assertEqual(rc, 0, msg=err)
        self.assertEqual(before, {sta_file: S.sha256(sta_file), spa_file: S.sha256(spa_file)})

        combined = self.out / "combined_sta_spa.star"
        first_bytes = combined.read_bytes()
        rc2, _, err2 = self._run()
        self.assertEqual(rc2, 2)
        self.assertIn("overwrite", err2)
        self.assertEqual(combined.read_bytes(), first_bytes)
        self.assertEqual(before, {sta_file: S.sha256(sta_file), spa_file: S.sha256(spa_file)})

    def test_optics_table_is_rejected_unless_explicit(self) -> None:
        sta_df = S.read_star(self.fixture["sta_dir"] / "sta.star")
        multi_dir = self.root / "sta_multi"
        multi_dir.mkdir()
        S.write_multi_table_star(multi_dir / "sta.star", sta_df)

        rc, _, err = S.run_cli(
            MOD,
            ["--sta-dir", str(multi_dir), "--spa-dir", str(self.fixture["spa_dir"]),
             "--out-dir", str(self.root / "out_rejected")],
        )
        self.assertEqual(rc, 2)
        self.assertIn("optics", err)
        self.assertFalse((self.root / "out_rejected" / "combined_sta_spa.star").exists())

        rc2, _, err2 = S.run_cli(
            MOD,
            ["--sta-dir", str(multi_dir), "--spa-dir", str(self.fixture["spa_dir"]),
             "--out-dir", str(self.root / "out_allowed"), "--allow-optics-drop"],
        )
        self.assertEqual(rc2, 0, msg=err2)
        self.assertTrue((self.root / "out_allowed" / "combined_sta_spa.star").exists())

    def test_required_tube_id_and_finite_coordinates(self) -> None:
        sta = [S.particle_row("sample_group_a.mrc", 0, 0, 1, area=7)]
        sta_df = pd.DataFrame(sta).drop(columns=["rlnHelicalTubeID"])
        bad_dir = self.root / "sta_notube"
        bad_dir.mkdir()
        S.write_star(bad_dir / "sta.star", sta_df)
        rc, _, err = S.run_cli(
            MOD,
            ["--sta-dir", str(bad_dir), "--spa-dir", str(self.fixture["spa_dir"]),
             "--out-dir", str(self.root / "out_notube")],
        )
        self.assertEqual(rc, 2)
        self.assertIn("rlnHelicalTubeID", err)

        nan_sta = [S.particle_row("sample_group_a.mrc", np.nan, 0, 1, area=7)]
        nan_dir = self.root / "sta_nancoord"
        nan_dir.mkdir()
        S.write_star(nan_dir / "sta.star", nan_sta)
        rc2, _, err2 = S.run_cli(
            MOD,
            ["--sta-dir", str(nan_dir), "--spa-dir", str(self.fixture["spa_dir"]),
             "--out-dir", str(self.root / "out_nancoord")],
        )
        self.assertEqual(rc2, 2)
        self.assertIn("missing token", err2)

    def test_excludes_combined_file_by_default(self) -> None:
        # Put a combined copy beside the per-image file; it must not double count.
        sta_dir = self.root / "sta_with_combined"
        spa_dir = self.root / "spa_with_combined"
        shutil.copytree(self.fixture["sta_dir"], sta_dir)
        shutil.copytree(self.fixture["spa_dir"], spa_dir)
        shutil.copy2(sta_dir / "sta.star", sta_dir / "combined_duplicate.star")
        shutil.copy2(spa_dir / "spa.star", spa_dir / "combined_duplicate.star")

        out = self.root / "out_excluded"
        rc, _, err = S.run_cli(
            MOD,
            ["--sta-dir", str(sta_dir), "--spa-dir", str(spa_dir), "--out-dir", str(out),
             "--no-per-image"],
        )
        self.assertEqual(rc, 0, msg=err)
        combined = S.read_star(out / "combined_sta_spa.star")
        self.assertEqual(len(combined), 7)

    def test_no_per_image(self) -> None:
        rc, _, err = self._run(["--no-per-image"])
        self.assertEqual(rc, 0, msg=err)
        self.assertTrue((self.out / "combined_sta_spa.star").exists())
        self.assertFalse((self.out / "per_image").exists())

    def test_tube_extension_merges_collinear_segments(self) -> None:
        rows = []
        for x in (0, 2, 4):
            rows.append(S.particle_row("sample_group_a.mrc", x, 0, 1, source="SPA_tubular"))
        for x in (10, 12, 14):
            rows.append(S.particle_row("sample_group_a.mrc", x, 0, 2, source="SPA_tubular"))
        df = pd.DataFrame(rows)
        extended = MOD.extend_tubes_spa_only(df, MOD.MergeParams())
        self.assertEqual(sorted(extended["rlnHelicalTubeID"].unique().tolist()), [1])

        # A large parallel offset must prevent extension.
        rows2 = []
        for x in (0, 2, 4):
            rows2.append(S.particle_row("sample_group_a.mrc", x, 0, 1, source="SPA_tubular"))
        for x in (10, 12, 14):
            rows2.append(S.particle_row("sample_group_a.mrc", x, 100, 2, source="SPA_tubular"))
        extended2 = MOD.extend_tubes_spa_only(pd.DataFrame(rows2), MOD.MergeParams())
        self.assertEqual(sorted(extended2["rlnHelicalTubeID"].unique().tolist()), [1, 2])

    def test_frozen_defaults_are_source_values(self) -> None:
        p = MOD.MergeParams()
        self.assertEqual(p.near_radius, 15.0)
        self.assertEqual(p.extension_max_distance, 30.0)
        self.assertEqual(p.extension_max_angle_deg, 15.0)
        self.assertEqual(p.midpoint_distance_threshold, 800.0)


if __name__ == "__main__":
    unittest.main()
