"""Unit tests for the MIX-02 SPA preprocessing port."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import _test_support as S

MOD = S.load_script("02_preprocess_spa.py", "candidate_02")


class PreprocessSpaTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="merge02_")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.fixture = S.make_spa_fixture(self.root)
        self.out = self.root / "out"

    def _run(self, extra: list[str] | None = None):
        argv = [
            "--input-dir", str(self.fixture["input_dir"]),
            "--out-dir", str(self.out),
            "--dbscan-eps", "2.5",
        ]
        if extra:
            argv.extend(extra)
        return S.run_cli(MOD, argv)

    def test_help(self) -> None:
        rc, out, _ = S.run_cli(MOD, ["--help"])
        self.assertEqual(rc, 0)
        self.assertIn("usage:", out)
        self.assertIn("tubular", out)

    def test_filters_assigns_ids_and_z(self) -> None:
        rc, out, err = self._run(["--combine"])
        self.assertEqual(rc, 0, msg=err)
        self.assertIn("kept 6 particles", out)
        self.assertIn("kept 5 particles", out)

        filtered = S.read_star(self.out / "sample_group_a_filtered.star")
        combined = S.read_star(self.out / "combined_filtered_spa.star")
        self.assertEqual(len(filtered), 11)
        self.assertEqual(len(combined), 11)

        self.assertTrue((filtered["rlnSourceType"] == "SPA_tubular").all())
        self.assertTrue((filtered["rlnCoordinateZ"] == 0.0).all())
        self.assertEqual(set(filtered["rlnHelicalTubeID"].astype(int)), {1})

        # Pseudo tube IDs restart at 1 in each micrograph group.
        for micro, sub in filtered.groupby("rlnMicrographName"):
            self.assertEqual(set(sub["rlnHelicalTubeID"].astype(int)), {1}, msg=micro)
            self.assertGreaterEqual(len(sub), 5)

        # The isolated DBSCAN noise point at (500, 500) is dropped.
        self.assertFalse(((filtered["rlnCoordinateX"] == 500.0) & (filtered["rlnCoordinateY"] == 500.0)).any())

    def test_source_type_and_z_are_overwritten(self) -> None:
        rows = []
        for i in range(6):
            row = S.particle_row("sample_group_a.mrc", 2 * i, 100.0, 1, z=9.5, psi=0.0)
            row["rlnSourceType"] = "RAW"
            row.pop("rlnHelicalTubeID", None)
            row.pop("rlnAreaID", None)
            rows.append(row)
        input_dir = self.root / "spa_raw"
        input_dir.mkdir()
        S.write_star(input_dir / "sample_group_a.star", rows)

        out = self.root / "out_raw"
        rc, _, err = S.run_cli(
            MOD,
            ["--input-dir", str(input_dir), "--out-dir", str(out), "--dbscan-eps", "2.5"],
        )
        self.assertEqual(rc, 0, msg=err)
        df = S.read_star(out / "sample_group_a_filtered.star")
        self.assertEqual(len(df), 6)
        self.assertTrue((df["rlnSourceType"] == "SPA_tubular").all())
        self.assertTrue((df["rlnCoordinateZ"] == 0.0).all())

    def test_inputs_preserved_and_no_overwrite(self) -> None:
        source = self.fixture["input_dir"] / "sample_group_a.star"
        before = S.sha256(source)
        rc, _, err = self._run()
        self.assertEqual(rc, 0, msg=err)
        self.assertEqual(S.sha256(source), before)

        target = self.out / "sample_group_a_filtered.star"
        first_bytes = target.read_bytes()
        rc2, _, err2 = self._run()
        self.assertEqual(rc2, 2)
        self.assertIn("overwrite", err2)
        self.assertEqual(target.read_bytes(), first_bytes)
        self.assertEqual(S.sha256(source), before)

    def test_empty_input_writes_no_output(self) -> None:
        empty_dir = self.root / "spa_empty"
        empty_dir.mkdir()
        empty = pd.DataFrame(
            {
                "rlnMicrographName": pd.Series(dtype=object),
                "rlnCoordinateX": pd.Series(dtype=float),
                "rlnCoordinateY": pd.Series(dtype=float),
                "rlnAngleRot": pd.Series(dtype=float),
                "rlnAngleTilt": pd.Series(dtype=float),
                "rlnAnglePsi": pd.Series(dtype=float),
            }
        )
        S.write_star(empty_dir / "empty.star", empty)
        out = self.root / "out_empty"
        rc, _, err = S.run_cli(
            MOD, ["--input-dir", str(empty_dir), "--out-dir", str(out), "--dbscan-eps", "2.5"]
        )
        self.assertEqual(rc, 0, msg=err)
        self.assertFalse((out / "empty_filtered.star").exists())

    def test_nan_micrograph_is_rejected(self) -> None:
        rows = [S.particle_row("sample_group_a.mrc", 0, 100.0, 1, psi=0.0) for _ in range(6)]
        for i, row in enumerate(rows):
            row["rlnCoordinateX"] = float(2 * i)
            row.pop("rlnHelicalTubeID", None)
            row.pop("rlnAreaID", None)
            row.pop("rlnCoordinateZ", None)
        bad = dict(rows[0])
        bad["rlnMicrographName"] = np.nan
        rows.append(bad)
        input_dir = self.root / "spa_nan"
        input_dir.mkdir()
        S.write_star(input_dir / "nan.star", rows)

        rc, _, err = S.run_cli(
            MOD,
            ["--input-dir", str(input_dir), "--out-dir", str(self.root / "out_nan"),
             "--dbscan-eps", "2.5"],
        )
        self.assertEqual(rc, 2)
        self.assertIn("missing value", err)

    def test_missing_coordinates_is_rejected(self) -> None:
        input_dir = self.root / "spa_nocoord"
        input_dir.mkdir()
        S.write_star(
            input_dir / "nocoord.star",
            [{"rlnMicrographName": "sample_group_a.mrc", "rlnAnglePsi": 0.0}],
        )
        rc, _, err = S.run_cli(
            MOD,
            ["--input-dir", str(input_dir), "--out-dir", str(self.root / "out_nocoord"),
             "--dbscan-eps", "2.5"],
        )
        self.assertEqual(rc, 2)
        self.assertIn("coordinate", err)

    def test_optics_table_is_rejected_unless_explicit(self) -> None:
        particles = S.read_star(self.fixture["input_dir"] / "sample_group_a.star")
        multi_dir = self.root / "spa_multi"
        multi_dir.mkdir()
        S.write_multi_table_star(multi_dir / "sample_group_a.star", particles)

        rc, _, err = S.run_cli(
            MOD,
            ["--input-dir", str(multi_dir), "--out-dir", str(self.root / "out_rejected"),
             "--dbscan-eps", "2.5"],
        )
        self.assertEqual(rc, 2)
        self.assertIn("optics", err)
        self.assertFalse((self.root / "out_rejected" / "sample_group_a_filtered.star").exists())

        rc2, _, err2 = S.run_cli(
            MOD,
            ["--input-dir", str(multi_dir), "--out-dir", str(self.root / "out_allowed"),
             "--dbscan-eps", "2.5", "--allow-optics-drop"],
        )
        self.assertEqual(rc2, 0, msg=err2)
        self.assertTrue((self.root / "out_allowed" / "sample_group_a_filtered.star").exists())

    def test_euler_direction_formula(self) -> None:
        dirs = MOD.euler_to_2d_direction(
            np.array([0.0, 0.0, 0.0]),
            np.array([90.0, 90.0, 0.0]),
            np.array([0.0, 90.0, 0.0]),
        )
        self.assertTrue(np.allclose(dirs[0], [1.0, 0.0]))
        self.assertTrue(np.allclose(dirs[1], [0.0, 1.0]))
        self.assertTrue(np.allclose(dirs[2], [0.0, 0.0]))

        # The source formula's projected z axis is independent of Rot.
        dirs2 = MOD.euler_to_2d_direction(
            np.array([10.0, 20.0, 30.0]),
            np.array([90.0, 90.0, 90.0]),
            np.array([0.0, 0.0, 0.0]),
        )
        self.assertTrue(np.allclose(dirs2, np.array([[1.0, 0.0]] * 3)))

    def test_frozen_defaults_are_source_values(self) -> None:
        p = MOD.SpaParams()
        self.assertEqual(p.dbscan_eps, 80.0)
        self.assertEqual(p.tube_max_rmsd_to_axis, 80.0)
        self.assertEqual(p.tube_min_length_along_axis, 5.0)
        self.assertEqual(p.max_local_direction_angle_deg, 25.0)


if __name__ == "__main__":
    unittest.main()
