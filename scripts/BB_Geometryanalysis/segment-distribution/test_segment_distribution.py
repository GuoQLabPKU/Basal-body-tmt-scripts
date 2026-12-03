"""Check the public CLI against analytic fractions on synthetic split STARs."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import starfile

from make_synthetic_example import make_example

SCRIPT = Path(__file__).with_name("estimate_segment_proportions.py").resolve()


def hashes(root):
    return {p.relative_to(root): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


class SegmentCLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory(prefix="bb-segment-test-")
        cls.addClassCleanup(temp.cleanup)
        cls.work = Path(temp.name)
        cls.inputs = cls.work / "input"
        cls.outputs = cls.work / "results"
        make_example(cls.inputs)
        cls.input_hashes = hashes(cls.inputs)
        cls.command = [sys.executable, "-B", str(SCRIPT), "--base-dir", "input", "--output-dir", "results"]
        cls.env = {**os.environ, "MPLBACKEND": "Agg"}
        run = subprocess.run(cls.command, cwd=cls.work, env=cls.env, capture_output=True, text=True, timeout=120)
        if run.returncode:
            raise AssertionError(run.stdout + "\n" + run.stderr)

    def test_numeric_result(self):
        table = pd.read_csv(self.outputs / "segment_distribution_summary.csv")
        self.assertEqual(list(table["segment"]), ["proximal_pin", "middle_wdr90", "distal_incomC"])
        self.assertEqual(list(table["included_tubes"]), [6, 6, 6])
        np.testing.assert_allclose(table["equal_tube_mean"], (0.195, 0.3, 0.505), atol=1e-12, rtol=0)
        self.assertTrue((table["jitter_ci95_low"] < table["equal_tube_mean"]).all())
        self.assertTrue((table["jitter_ci95_high"] > table["equal_tube_mean"]).all())
        excluded = pd.read_csv(self.outputs / "excluded_tubes.csv")
        self.assertEqual(list(excluded["exclusion_reason"]), ["short_tube"])
        sensitivity = pd.read_csv(self.outputs / "segment_distribution_length_sensitivity.csv")
        self.assertEqual(list(sensitivity["included_tubes"]), [5] * 3 + [4] * 3)
        self.assertEqual(list(sensitivity["note"]), ["small_n"] * 3 + ["too_few_tubes"] * 3)

    def test_lineage_and_outputs(self):
        qc = pd.read_csv(self.outputs / "matching_qc.csv")
        self.assertEqual(set(qc["match_status"]), {"matched"})
        np.testing.assert_allclose(qc["match_distance_px"], 1.0, atol=1e-12, rtol=0)
        manifest = pd.read_csv(self.outputs / "used_particle_star_manifest.csv")
        self.assertEqual(list(manifest["particle_count"]), [101] * 6)
        for name in manifest["output_file"]:
            out = starfile.read(self.outputs / "used_particles_by_micrograph" / name)
            self.assertEqual(list(out["rlnEstimatedSegmentClass"].value_counts().sort_index().index), [1, 2, 3])
            self.assertEqual(set(out["rlnHelicalTubeID"]), {1})
        for plot in ("segment_distribution_qc.png", "segment_distribution_per_tube.png"):
            self.assertEqual((self.outputs / plot).read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual(hashes(self.inputs), self.input_hashes)

    def test_refuses_to_overwrite(self):
        before = hashes(self.outputs)
        run = subprocess.run(self.command, cwd=self.work, env=self.env, capture_output=True, text=True, timeout=120)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("FileExistsError", run.stderr)
        self.assertEqual(hashes(self.outputs), before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
