"""Synthetic contract tests for the four SPA scripts; no project data are used."""

import contextlib
import importlib.util
import io
import os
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


def load(filename):
    name = f'_spa_test_{filename.replace(".", "_")}'
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


m01 = load('01_curate_spa_gui.py')
m02 = load('02_split_spa_star.py')
m03 = load('03_sort_spa_tubes.py')
m04 = load('04_polish_spa_tubes.py')


def optics_table(pixel_size=3.08):
    return pd.DataFrame({
        'rlnOpticsGroupName': ['opticsGroup1'],
        'rlnOpticsGroup': [1],
        'rlnImageSize': [64],
        'rlnMicrographOriginalPixelSize': [1.54],
        'rlnVoltage': [300.0],
        'rlnSphericalAberration': [2.7],
        'rlnAmplitudeContrast': [0.07],
        'rlnImagePixelSize': [pixel_size],
        'rlnImageDimensionality': [2],
    })


def particle_table(micrographs=('m1_EER.mrc', 'm2_EER.mrc'),
                   tubes=(1, 2), n_per_tube=8, z=0.0, origins=True,
                   shuffle=False):
    rows = []
    for micro in micrographs:
        for tube in tubes:
            for i in range(n_per_tube):
                row = {
                    'rlnMicrographName': micro,
                    'rlnCoordinateX': 100.0 + tube * 10.0 + i * 5.0,
                    'rlnCoordinateY': 200.0 + i * 5.0,
                    'rlnCoordinateZ': z,
                    'rlnAngleRot': 0.0,
                    'rlnAngleTilt': 90.0,
                    'rlnAnglePsi': 0.0,
                    'rlnHelicalTubeID': tube,
                    'rlnAreaID': -1.0,
                    'rlnAngleTiltPrior': 90.0,
                    'rlnAnglePsiPrior': 0.0,
                    'rlnMaxValueProbDistribution': 0.5 + 0.01 * i,
                }
                if origins:
                    row['rlnOriginXAngst'] = 0.77 * (i % 3)
                    row['rlnOriginYAngst'] = -0.77 * (i % 2)
                    row['rlnOriginZAngst'] = 0.0
                rows.append(row)
    frame = pd.DataFrame(rows)
    if shuffle:
        frame = frame.sample(frac=1.0, random_state=7).reset_index(drop=True)
    return frame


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


def run_main(module, argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = module.main(argv)
    return code, buf.getvalue()


class TestSPA02Contract(unittest.TestCase):
    def test_shift_drops_optics_and_preserves_existing_z(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            particles = particle_table(z=5.0)
            source = write_star(tmp / 'input.star', particles)
            out = tmp / 'basic.star'
            code, text = run_main(m02, [
                '--input', str(source), '--output', str(out), '--pixel-size', '1.54',
            ])
            self.assertEqual(code, 0, text)
            result = starfile.read(str(out))
            self.assertIsInstance(result, pd.DataFrame)
            self.assertNotIn('optics', result.columns)
            expected_x = particles['rlnCoordinateX'] - particles['rlnOriginXAngst'] / 1.54
            expected_y = particles['rlnCoordinateY'] - particles['rlnOriginYAngst'] / 1.54
            np.testing.assert_allclose(result['rlnCoordinateX'], expected_x, atol=1e-9)
            np.testing.assert_allclose(result['rlnCoordinateY'], expected_y, atol=1e-9)
            np.testing.assert_allclose(result['rlnCoordinateZ'], 5.0, atol=0.0)
            self.assertNotIn('rlnOriginXAngst', result.columns)
            self.assertIn('rlnVoltage', result.columns)

    def test_keep_optics_and_report_pixel_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            particles = particle_table()
            particles['rlnOriginX'] = 2.0  # legacy pixel-origin column
            source = write_star(tmp / 'input.star', particles)
            out = tmp / 'keep.star'
            code, text = run_main(m02, [
                '--input', str(source), '--output', str(out), '--pixel-size', '1.54',
                '--keep-optics',
            ])
            self.assertEqual(code, 0, text)
            self.assertIn('CONTRACT WARNING', text)
            self.assertIn('legacy_origin_columns=rlnOriginX', text)
            result = starfile.read(str(out))
            self.assertIsInstance(result, dict)
            self.assertIn('optics', result)
            self.assertIn('particles', result)

    def test_refuses_existing_output_and_input_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            source = write_star(tmp / 'input.star', particle_table())
            out = tmp / 'basic.star'
            code, text = run_main(m02, [
                '--input', str(source), '--output', str(out), '--pixel-size', '1.54',
            ])
            self.assertEqual(code, 0, text)
            before = out.read_bytes()
            code, text = run_main(m02, [
                '--input', str(source), '--output', str(out), '--pixel-size', '1.54',
            ])
            self.assertEqual(code, 2)
            self.assertIn('ERROR', text)
            self.assertEqual(out.read_bytes(), before)

            code, text = run_main(m02, [
                '--input', str(source), '--output', str(source), '--pixel-size', '1.54',
            ])
            self.assertEqual(code, 2)
            self.assertIn('must not equal', text)

    def test_split_outputs_one_micrograph_each(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            particles = particle_table(origins=False)
            source = write_star(tmp / 'input.star', particles)
            out = tmp / 'basic.star'
            split = tmp / 'split'
            code, text = run_main(m02, [
                '--input', str(source), '--output', str(out), '--pixel-size', '1.54',
                '--split-dir', str(split), '--split-source', 'modified',
            ])
            self.assertEqual(code, 0, text)
            files = sorted(split.glob('*.star'))
            self.assertEqual(len(files), 2)
            for path in files:
                table = read_particles(path)
                self.assertEqual(len(table), 16)
                self.assertEqual(table['rlnMicrographName'].nunique(), 1)
                np.testing.assert_allclose(table['rlnCoordinateZ'], 0.0)


class TestSPA03Contract(unittest.TestCase):
    def test_sort_preserves_values_and_optics_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            particles = particle_table(shuffle=True)
            source = write_star(tmp / 'input.star', particles, with_optics=True)
            outdir = tmp / 'sorted'
            code, text = run_main(m03, [
                '--input-dir', str(tmp), '--output-dir', str(outdir),
            ])
            self.assertEqual(code, 0, text)
            out_path = outdir / 'input.star'
            result = starfile.read(str(out_path))
            self.assertIsInstance(result, dict)
            self.assertIn('optics', result)
            self.assertIn('particles', result)
            pd.testing.assert_frame_equal(result['optics'], optics_table(),
                                          check_dtype=False, check_exact=False)
            columns = list(particles.columns)
            expected = particles.sort_values(by=columns, kind='mergesort').reset_index(drop=True)
            actual = result['particles'].sort_values(by=columns, kind='mergesort').reset_index(drop=True)
            pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_exact=False,
                                          rtol=1e-9, atol=1e-9)
            # Per-tube order is monotonic along the dominant axis or its reverse.
            for _, tube in result['particles'].groupby('rlnHelicalTubeID'):
                x = tube['rlnCoordinateX'].to_numpy()
                self.assertTrue(np.all(np.diff(x) >= 0) or np.all(np.diff(x) <= 0))

    def test_missing_particle_column_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            particles = particle_table().drop(columns=['rlnAnglePsi'])
            source = write_star(tmp / 'bad.star', particles, with_optics=False)
            outdir = tmp / 'sorted'
            code, text = run_main(m03, [
                '--input-dir', str(tmp), '--output-dir', str(outdir),
            ])
            self.assertEqual(code, 2)
            self.assertIn('missing', text.lower())
            self.assertFalse(any(outdir.glob('*.star')) if outdir.exists() else False)

    def test_refuses_same_directory_and_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            write_star(tmp / 'input.star', particle_table())
            code, text = run_main(m03, [
                '--input-dir', str(tmp), '--output-dir', str(tmp),
            ])
            self.assertEqual(code, 2)
            self.assertIn('must differ', text)

            outdir = tmp / 'sorted'
            write_star(outdir / 'input.star', particle_table())
            before = (outdir / 'input.star').read_bytes()
            code, text = run_main(m03, [
                '--input-dir', str(tmp), '--output-dir', str(outdir),
            ])
            self.assertEqual(code, 2)
            self.assertEqual((outdir / 'input.star').read_bytes(), before)


class TestSPA04Contract(unittest.TestCase):
    def test_presets_match_the_verified_difference(self):
        old = (m04.SPLINE_CAND_S, m04.ENDPOINT_STRENGTHS)
        try:
            m04.apply_preset('round3')
            self.assertEqual(m04.SPLINE_CAND_S, (4.0, 6.0))
            self.assertEqual(m04.ENDPOINT_STRENGTHS, (-0.1, -0.05, -0.02, 0.02, 0.05, 0.1))
            m04.apply_preset('concat3')
            self.assertEqual(m04.SPLINE_CAND_S, (4.0, 6.0, 8.0, 10.0, 12.0))
            self.assertEqual(m04.ENDPOINT_STRENGTHS, (-0.1, -0.05, -0.03, 0.03, 0.05, 0.1))
        finally:
            m04.SPLINE_CAND_S, m04.ENDPOINT_STRENGTHS = old
        self.assertEqual(m04.PRESET_ROUND3['spline_candidates'], (4.0, 6.0))
        self.assertEqual(m04.PRESET_CONCAT3['spline_candidates'], (4.0, 6.0, 8.0, 10.0, 12.0))

    def test_combines_only_current_run_and_preserves_optics(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            indir = tmp / 'sorted'
            indir.mkdir()
            write_star(indir / 'm1.star', particle_table(micrographs=('m1_EER.mrc',)))
            outdir = tmp / 'polished'
            outdir.mkdir()
            # A stale STAR from an older run must not enter the combined table.
            stale = particle_table(micrographs=('stale.mrc',), n_per_tube=1)
            stale['rlnCoordinateX'] = 9999.0
            write_star(outdir / 'stale.star', stale, with_optics=False)
            combined = outdir / 'combined.star'
            code, text = run_main(m04, [
                '--input-dir', str(indir), '--output-dir', str(outdir),
                '--pixel-size', '1.54', '--period-a', '20', '--no-auto-period',
                '--combine', '--combined', str(combined), '--force',
            ])
            self.assertEqual(code, 0, text)
            per_file = starfile.read(str(outdir / 'm1.star'))
            self.assertIsInstance(per_file, dict)
            self.assertIn('optics', per_file)
            table = per_file['particles']
            self.assertGreater(len(table), 0)
            self.assertTrue(np.all(np.isfinite(table['rlnCoordinateX'])))
            self.assertIn('rlnAngleTiltPrior', table.columns)
            combined_table = read_particles(combined)
            self.assertEqual(len(combined_table), len(table))
            self.assertLess(combined_table['rlnCoordinateX'].max(), 9000.0)
            np.testing.assert_allclose(combined_table['rlnCoordinateZ'], 0.0)

    def test_refuses_existing_outputs_without_force(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            indir = tmp / 'sorted'
            indir.mkdir()
            write_star(indir / 'm1.star', particle_table(micrographs=('m1_EER.mrc',)))
            outdir = tmp / 'polished'
            outdir.mkdir()
            write_star(outdir / 'stale.star', particle_table(micrographs=('stale.mrc',), n_per_tube=1),
                       with_optics=False)
            code, text = run_main(m04, [
                '--input-dir', str(indir), '--output-dir', str(outdir),
                '--pixel-size', '1.54', '--period-a', '20', '--no-auto-period',
            ])
            self.assertEqual(code, 2)
            self.assertIn('already contains', text)
            self.assertFalse((outdir / 'm1.star').exists())

    def test_import_does_not_create_output_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
            code = (
                'import importlib.util, os, sys\n'
                f'spec = importlib.util.spec_from_file_location("_m04", r"{HERE / "04_polish_spa_tubes.py"}")\n'
                'm = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n'
                'print(m.OUTPUT_DIR)\n'
            )
            import subprocess
            result = subprocess.run([sys.executable, '-B', '-c', code], cwd=tmp,
                                    env=env, capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), 'None')
            self.assertEqual(list(tmp.iterdir()), [])


class TestSPA01Contract(unittest.TestCase):
    def _write_history(self, tmp, combined, drop=2):
        history = tmp / 'history'
        history.mkdir()
        for path in sorted((tmp / 'polished').glob('*.star')):
            if path.name == combined.name:
                continue
            table = read_particles(path).iloc[drop:].copy()
            starfile.write(table, str(history / path.name.replace('.star', '_mod.star')))
        return history

    def _make_polished_and_history(self, tmp):
        particles = particle_table(micrographs=('m1_EER.mrc', 'm2_EER.mrc'),
                                   tubes=(1, 2), n_per_tube=2)
        polished = tmp / 'polished'
        polished.mkdir()
        for micro in ('m1_EER.mrc', 'm2_EER.mrc'):
            sub = particles[particles['rlnMicrographName'] == micro].copy()
            name = Path(micro).stem + '.star'
            starfile.write(sub, str(polished / name))
        combined = polished / 'combined.star'
        starfile.write(particles, str(combined))
        history = self._write_history(tmp, combined)
        return combined, history

    def test_check_only_reports_history_and_merge_mixing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            combined, history = self._make_polished_and_history(tmp)
            code, text = run_main(m01, [
                '--input', str(combined), '--modified-dir', str(history), '--check-only',
            ])
            self.assertEqual(code, 0, text)
            self.assertIn('AUDIT history_deleted=4', text)
            self.assertIn('AUDIT legacy_merge_particles=8', text)
            self.assertIn('AUDIT history_aware_merge_particles=4', text)
            self.assertIn('AUDIT legacy_readd=4', text)
            self.assertIn('AUDIT status=ok', text)

            code, text = run_main(m01, [
                '--input', str(combined), '--modified-dir', str(history), '--check-only',
                '--expect-merged-count', '4',
            ])
            self.assertEqual(code, 0, text)
            code, text = run_main(m01, [
                '--input', str(combined), '--modified-dir', str(history), '--check-only',
                '--expect-merged-count', '3',
            ])
            self.assertEqual(code, 2)
            self.assertIn('count_mismatch', text)

    def test_merge_honours_history_and_new_deletion(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            combined, history = self._make_polished_and_history(tmp)
            merged = tmp / 'merged.star'

            m01.INPUT_STAR = str(combined)
            m01.MODI_STAR_DIR = str(history)
            m01.MODI_STAR_MERGED = str(merged)
            m01.CONTINUE_MODE = True
            m01.FORCE_OVERWRITE = False
            m01.MODIFIED_MICROS = {}
            try:
                _, particles, _ = m01.read_particles_from_star(str(combined))
                micro = 'm1_EER.mrc'
                part, gidx, all_idx = m01.load_particles_for_micrograph_continue(
                    particles, micro, str(history), True
                )
                # History dropped 2 rows; delete one more row in this session.
                alive = np.ones(len(part), dtype=bool)
                alive[-1] = False
                positions = np.searchsorted(all_idx, gidx)
                full = np.zeros(len(all_idx), dtype=bool)
                full[positions] = alive
                m01.MODIFIED_MICROS[micro] = {
                    'global_index': all_idx.copy(),
                    'alive_mask': full,
                }
                m01.write_modified_stars(particles)
            finally:
                m01.MODIFIED_MICROS = {}
            table = read_particles(merged)
            self.assertEqual(len(table), 8 - 4 - 1)
            # No row from the historical-deleted prefix may return.
            self.assertFalse(((table['rlnMicrographName'] == micro)
                              & (table['rlnCoordinateX'] < 120.0)).any())

    def test_history_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            combined, history = self._make_polished_and_history(tmp)
            mod = sorted(history.glob('*_mod.star'))[0]
            table = read_particles(mod)
            extra = table.iloc[[0]].copy()
            extra['rlnCoordinateX'] = 9999.0
            starfile.write(pd.concat([table, extra], ignore_index=True), str(mod))

            code, text = run_main(m01, [
                '--input', str(combined), '--modified-dir', str(history), '--check-only',
            ])
            self.assertEqual(code, 2)
            self.assertIn('history_mismatch', text)
            self.assertIn('AUDIT history_extra=1', text)

    def test_check_only_applies_mask_in_display_coordinates(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            combined, _ = self._make_polished_and_history(tmp)
            masks = tmp / 'masks'
            masks.mkdir()
            polygon = np.array([
                [18.0, 32.5], [19.5, 32.5], [19.5, 34.5], [18.0, 34.5], [18.0, 32.5],
            ], dtype=np.float32)
            for micro in ('m1_EER', 'm2_EER'):
                np.save(masks / f'{micro}_lasso_mask.npy', polygon)
            code, text = run_main(m01, [
                '--input', str(combined), '--mask-dir', str(masks), '--check-only',
                '--img-bin', '6', '--particle-bin', '1',
            ])
            self.assertEqual(code, 0, text)
            # Each micrograph has four particles; the display-coordinate polygon
            # keeps the two particles of the first tube in each.
            self.assertIn('AUDIT batch_particles=4', text)
            self.assertIn('AUDIT history_files=0', text)

    def test_check_only_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            combined, history = self._make_polished_and_history(tmp)
            before = sorted(p.relative_to(tmp).as_posix() for p in tmp.rglob('*'))
            code, text = run_main(m01, [
                '--input', str(combined), '--modified-dir', str(history), '--check-only',
            ])
            self.assertEqual(code, 0, text)
            after = sorted(p.relative_to(tmp).as_posix() for p in tmp.rglob('*'))
            self.assertEqual(before, after)


if __name__ == '__main__':
    unittest.main()
