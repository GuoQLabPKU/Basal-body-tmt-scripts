"""End-to-end synthetic chain and packaging checks for SPA-01..04."""

import os
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import starfile

warnings.filterwarnings('ignore')
HERE = Path(__file__).resolve().parent
SCRIPTS = {
    '01': HERE / '01_curate_spa_gui.py',
    '02': HERE / '02_split_spa_star.py',
    '03': HERE / '03_sort_spa_tubes.py',
    '04': HERE / '04_polish_spa_tubes.py',
}


def optics_table():
    return pd.DataFrame({
        'rlnOpticsGroupName': ['opticsGroup1'],
        'rlnOpticsGroup': [1],
        'rlnImageSize': [64],
        'rlnMicrographOriginalPixelSize': [1.54],
        'rlnVoltage': [300.0],
        'rlnSphericalAberration': [2.7],
        'rlnAmplitudeContrast': [0.07],
        'rlnImagePixelSize': [3.08],
        'rlnImageDimensionality': [2],
    })


def particle_table(n_per_tube=8):
    rows = []
    for micro in ('micro_0001.mrc', 'micro_0002.mrc'):
        for tube in (1, 2):
            for i in range(n_per_tube):
                rows.append({
                    'rlnMicrographName': micro,
                    'rlnCoordinateX': 100.0 + tube * 10.0 + i * 5.0,
                    'rlnCoordinateY': 200.0 + i * 5.0,
                    'rlnCoordinateZ': 0.0,
                    'rlnAngleRot': 0.0,
                    'rlnAngleTilt': 90.0,
                    'rlnAnglePsi': 0.0,
                    'rlnHelicalTubeID': tube,
                    'rlnAreaID': -1.0,
                    'rlnAngleTiltPrior': 90.0,
                    'rlnAnglePsiPrior': 0.0,
                    'rlnOriginXAngst': 0.77 * (i % 3),
                    'rlnOriginYAngst': -0.77 * (i % 2),
                    'rlnOriginZAngst': 0.0,
                    'rlnMaxValueProbDistribution': 0.5 + 0.01 * i,
                })
    return pd.DataFrame(rows)


def write_star(path, particles, with_optics=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if with_optics:
        starfile.write({'optics': optics_table(), 'particles': particles}, str(path))
    else:
        starfile.write(particles, str(path))
    return path


def read_particles(path):
    data = starfile.read(str(path))
    if isinstance(data, dict):
        return data['particles']
    return data


def run_script(key, args, cwd, env):
    return subprocess.run(
        [sys.executable, '-B', str(SCRIPTS[key]), *args],
        cwd=cwd, env=env, capture_output=True, text=True, timeout=300,
    )


class TestSPAChain(unittest.TestCase):
    def test_full_chain_02_03_04_01(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            env = dict(
                os.environ,
                PYTHONDONTWRITEBYTECODE='1',
                MPLBACKEND='Agg',
                MPLCONFIGDIR=str(tmp / 'mplconfig'),
            )
            raw = write_star(tmp / 'input' / 'raw.star', particle_table())
            raw_hash = raw.read_bytes()
            basic = tmp / 'stage02' / 'basic.star'
            split = tmp / 'stage02' / 'split'
            sorted_dir = tmp / 'stage03'
            polished = tmp / 'stage04'
            combined = polished / 'combined.star'

            result = run_script('02', [
                '--input', str(raw), '--output', str(basic), '--pixel-size', '1.54',
                '--split-dir', str(split),
            ], cwd=tmp, env=env)
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            self.assertEqual(len(read_particles(basic)), 32)
            self.assertEqual(len(list(split.glob('*.star'))), 2)

            result = run_script('03', [
                '--input-dir', str(split), '--output-dir', str(sorted_dir),
            ], cwd=tmp, env=env)
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            self.assertEqual(len(list(sorted_dir.glob('*.star'))), 2)
            self.assertEqual(sum(len(read_particles(p)) for p in sorted_dir.glob('*.star')), 32)

            result = run_script('04', [
                '--input-dir', str(sorted_dir), '--output-dir', str(polished),
                '--pixel-size', '1.54', '--period-a', '20', '--no-auto-period',
                '--combine', '--combined', str(combined),
            ], cwd=tmp, env=env)
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            self.assertFalse(list(tmp.rglob('*.star~')), 'starfile backup files were left behind')
            self.assertFalse(list(tmp.rglob('.spa_tmp_*')), 'temporary STAR files were left behind')
            per_file = list(polished.glob('*.star'))
            per_file = [p for p in per_file if p.name != 'combined.star']
            self.assertEqual(len(per_file), 2)
            self.assertTrue(combined.exists())
            self.assertEqual(
                sum(len(read_particles(p)) for p in per_file),
                len(read_particles(combined)),
            )
            self.assertEqual(raw.read_bytes(), raw_hash, 'input STAR was modified')

            result = run_script('01', [
                '--input', str(combined), '--check-only',
            ], cwd=tmp, env=env)
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            self.assertIn('AUDIT batch_particles=32', result.stdout)
            self.assertIn('AUDIT status=ok', result.stdout)

    def test_output_plan_rejects_collisions_before_any_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            env = dict(os.environ, MPLBACKEND='Agg', MPLCONFIGDIR=str(tmp / 'mplconfig'))
            raw = write_star(tmp / 'input' / 'micro_0001.star', particle_table().iloc[:8])
            original = raw.read_bytes()
            split = tmp / 'split'
            collision = split / raw.name
            result = run_script('02', ['--input', str(raw), '--output', str(collision),
                                        '--pixel-size', '1.54', '--split-dir', str(split), '--force'], tmp, env)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('collides', result.stdout)
            self.assertFalse(split.exists())
            result = run_script('02', ['--input', str(raw), '--output', str(tmp / 'result.star'),
                                        '--pixel-size', '1.54', '--split-dir', str(split),
                                        '--split-prefix=../'], tmp, env)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('plain filename', result.stdout)
            self.assertFalse((tmp / 'result.star').exists())
            out = tmp / 'polished'
            result = run_script('04', ['--input-dir', str(raw.parent), '--output-dir', str(out),
                                        '--pixel-size', '1.54', '--combine', '--combined', str(out / raw.name)], tmp, env)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('must not collide', result.stdout)
            self.assertFalse(out.exists())
            self.assertEqual(raw.read_bytes(), original)

    def test_help_and_import_create_no_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cwd = tmp / 'cwd'
            cwd.mkdir()
            env = dict(
                os.environ,
                PYTHONDONTWRITEBYTECODE='1',
                MPLBACKEND='Agg',
                MPLCONFIGDIR=str(tmp / 'mplconfig'),
            )
            for key, script in SCRIPTS.items():
                with self.subTest(script=key, mode='help'):
                    result = run_script(key, ['--help'], cwd=cwd, env=env)
                    self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
                    self.assertIn('--', result.stdout)
                    self.assertEqual(list(cwd.iterdir()), [], f'{script.name} --help wrote files')

                with self.subTest(script=key, mode='import'):
                    code = (
                        'import importlib.util, sys\n'
                        f'spec = importlib.util.spec_from_file_location("_m", r"{script}")\n'
                        'm = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n'
                        'print("tkinter", "tkinter" in sys.modules)\n'
                        'print("pyplot", "matplotlib.pyplot" in sys.modules)\n'
                        'print("output_dir", getattr(m, "OUTPUT_DIR", None))\n'
                    )
                    result = subprocess.run(
                        [sys.executable, '-B', '-c', code], cwd=cwd, env=env,
                        capture_output=True, text=True, timeout=120,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn('tkinter False', result.stdout)
                    self.assertIn('pyplot False', result.stdout)
                    self.assertEqual(list(cwd.iterdir()), [], f'{script.name} import wrote files')

    def test_no_project_specific_defaults_in_source(self):
        # Check generic private path patterns without embedding real internal keys in this fixture.
        patterns = (r'(?i)\b(?:job|ref)\d{3,}\b', r'(?i)\bMotionCorr[\\/]',
                    r'(?i)\bEXPDATA_\d+\b')
        for path in (*SCRIPTS.values(), HERE / 'README.md'):
            text = path.read_text(encoding='utf-8')
            for pattern in patterns:
                self.assertNotRegex(text, pattern, f'{path.name} contains a project-specific path')


if __name__ == '__main__':
    unittest.main()
