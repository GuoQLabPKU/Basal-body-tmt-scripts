"""Synthetic compatibility check across the merge and SPA batch boundary."""

from collections import Counter
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import warnings

import numpy as np
import pandas as pd
import starfile

ROOT = Path(__file__).resolve().parent


def particles(star_path):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=FutureWarning, module=r'starfile(\.|$)')
        obj = starfile.read(star_path)
    return obj['particles'] if isinstance(obj, dict) else obj


def coord_fixture(image, source, xvalues):
    is_sta = source == 'STA'
    return pd.DataFrame({'rlnMicrographName': image, 'rlnCoordinateX': list(xvalues),
                         'rlnCoordinateY': 60.0, 'rlnCoordinateZ': 0.0,
                         'rlnAngleRot': 0.0, 'rlnAngleTilt': 90.0, 'rlnAnglePsi': 0.0,
                         'rlnAngleTiltPrior': 90.0, 'rlnAnglePsiPrior': 0.0,
                         'rlnHelicalTubeID': 1 if is_sta else 7,
                         'rlnAreaID': 1 if is_sta else -1, 'rlnSourceType': source})


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class BatchBoundary(unittest.TestCase):
    def test_merge_combined_passes_spa_split_sort_polish_and_audit(self):
        with tempfile.TemporaryDirectory(prefix='bb-em-bridge-') as name:
            work = Path(name)
            sta, spa, merged, split, ordered, polished = (
                work / role for role in ('sta', 'spa', 'merged', 'split', 'ordered', 'polished')
            )
            sta.mkdir(); spa.mkdir()
            for i in range(2):
                identifier = f'test_image_{i+1:02d}'
                starfile.write(coord_fixture(identifier + '.mrc', 'STA', (100, 110, 120)),
                               sta / (identifier + '.star'))
                starfile.write(coord_fixture(identifier + '.mrc', 'SPA_tubular', (101, 200, 210, 220)),
                               spa / (identifier + '.star'))
            originals = {path: sha(path) for d in (sta, spa) for path in d.glob('*.star')}
            env = dict(os.environ, MPLBACKEND='Agg', MPLCONFIGDIR=str(work / 'mpl'))

            def call(script, *args):
                result = subprocess.run([sys.executable, '-E', '-s', '-B', str(ROOT / script), *map(str, args)],
                                        cwd=work, env=env, text=True, capture_output=True, timeout=100)
                self.assertEqual(result.returncode, 0, result.stdout + '\n' + result.stderr)
                return result.stdout

            call('merge/03_combine_sta_spa.py', '--sta-dir', sta, '--spa-dir', spa, '--out-dir', merged)
            combined = merged / 'combined_sta_spa.star'
            merged_rows = particles(combined)
            self.assertEqual(merged_rows['rlnSourceType'].value_counts().to_dict(), {'STA': 6, 'SPA_tubular': 6})
            self.assertNotIn(101, merged_rows['rlnCoordinateX'].tolist())
            before = sha(combined)
            call('spa/02_split_spa_star.py', '--input', combined, '--output', work / 'prep.star',
                 '--pixel-size', '1.54', '--no-shift', '--no-simplify', '--split-dir', split)
            call('spa/03_sort_spa_tubes.py', '--input-dir', split, '--output-dir', ordered)
            cols = ['rlnMicrographName', 'rlnSourceType', 'rlnCoordinateX', 'rlnCoordinateY']
            as_rows = lambda f: Counter(f[cols].itertuples(index=False, name=None))
            new_rows = pd.concat([particles(path) for path in ordered.glob('*.star')], ignore_index=True)
            self.assertEqual(as_rows(merged_rows), as_rows(new_rows))
            new_combined = polished / 'combined.star'
            call('spa/04_polish_spa_tubes.py', '--input-dir', ordered, '--output-dir', polished,
                 '--pixel-size', '1.54', '--period-a', '15.4', '--no-auto-period',
                 '--preset', 'round3', '--combine', '--combined', new_combined)
            output = particles(new_combined)
            self.assertGreater(len(output), 0)
            self.assertTrue(np.isfinite(output[['rlnCoordinateX', 'rlnCoordinateY']].to_numpy()).all())
            self.assertEqual(len(output), sum(len(particles(p)) for p in polished.glob('*.star') if p != new_combined))
            stdout = call('spa/01_curate_spa_gui.py', '--input', new_combined, '--check-only',
                          '--expect-merged-count', str(len(output)))
            self.assertIn('AUDIT status=ok', stdout)
            self.assertEqual(sha(combined), before)
            self.assertEqual({path: sha(path) for path in originals}, originals)


if __name__ == '__main__':
    unittest.main()
