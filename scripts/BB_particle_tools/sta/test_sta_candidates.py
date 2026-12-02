"""Synthetic-only regression tests for the six STA candidate entry points.

Run from this directory with::

    python -B -m unittest -v

The tests never read production data, never write outside a temporary
directory, and never start the PyVista GUI.  They cover the documented CLI
contract, no-overwrite policy, STAR/optics handling, the np.matrix replacement,
the SPA cos(theta) period factor, and the two-point-tube direction hint.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
warnings.filterwarnings('ignore', category=FutureWarning)

import numpy as np
import pandas as pd
import starfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, str(HERE / filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


M01 = _load('sta01', '01_cluster_tubes.py')
M02 = _load('sta02', '02_label_tubes_gui.py')
M03 = _load('sta03', '03_sort_gapstop_tubes.py')
M04 = _load('sta04', '04_resample_tubes.py')
M05 = _load('sta05', '05_combine_tube_stars.py')
M06 = _load('sta06', '06_polish_sta_tubes.py')

_OPTICS = pd.DataFrame({'rlnOpticsGroup': [1], 'rlnImagePixelSize': [1.0]})


def write_star(path, particles, optics=None):
    data = particles if optics is None else {'optics': optics, 'particles': particles}
    starfile.write(data, str(path))


def particle_rows(tid, points, rot=0.0, tilt=0.0, psi=0.0, area=1, micrograph='tomo1'):
    rows = []
    for x, y, z in points:
        rows.append({
            'rlnCoordinateX': float(x),
            'rlnCoordinateY': float(y),
            'rlnCoordinateZ': float(z),
            'rlnAngleRot': float(rot),
            'rlnAngleTilt': float(tilt),
            'rlnAnglePsi': float(psi),
            'rlnHelicalTubeID': int(tid),
            'rlnAreaID': int(area),
            'rlnMicrographName': micrograph,
        })
    return rows


@contextlib.contextmanager
def temporary_attrs(module, **values):
    old = {name: getattr(module, name) for name in values}
    try:
        for name, value in values.items():
            setattr(module, name, value)
        yield
    finally:
        for name, value in old.items():
            setattr(module, name, value)


class TempCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix='sta_test_')
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def run_cli(self, script, *args, cwd=None):
        env = dict(os.environ)
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        env['PYTHONWARNINGS'] = 'ignore'
        return subprocess.run(
            [sys.executable, '-B', '-W', 'ignore', str(HERE / script), *args],
            cwd=str(cwd or self.tmp),
            env=env,
            capture_output=True,
            text=True,
        )


class TestCommon(TempCase):
    def test_write_refuses_overwrite_and_leaves_no_temp(self):
        from _common import OutputExistsError, write_star

        path = self.tmp / 'out.star'
        df = pd.DataFrame({'rlnCoordinateX': [1.0], 'rlnCoordinateY': [2.0]})
        write_star(df, path)
        before = path.read_bytes()
        with self.assertRaises(OutputExistsError):
            write_star(df, path)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual([p.name for p in self.tmp.iterdir()], ['out.star'])

    def test_iter_star_files_filters_extensions(self):
        from _common import iter_star_files

        (self.tmp / 'a.star').write_text('data_\n', encoding='utf-8')
        (self.tmp / 'b.txt').write_text('x', encoding='utf-8')
        (self.tmp / 'sub').mkdir()
        (self.tmp / 'sub' / 'c.star').write_text('data_\n', encoding='utf-8')
        self.assertEqual([p.name for p in iter_star_files(self.tmp)], ['a.star'])

    def test_find_column_accepts_underscore_variant(self):
        from _common import find_column

        df = pd.DataFrame({'_rlnCoordinateX': [1.0]})
        self.assertEqual(find_column(df, 'rlnCoordinateX'), '_rlnCoordinateX')


class Test01Cluster(TempCase):
    def test_help_is_import_safe_and_complete(self):
        result = self.run_cli('01_cluster_tubes.py', '--help')
        self.assertEqual(result.returncode, 0, result.stderr)
        for flag in ('--input', '--output-dir', '--overwrite', '--validate-only'):
            self.assertIn(flag, result.stdout)
        self.assertEqual(list(self.tmp.iterdir()), [])

    def test_validate_only_writes_nothing(self):
        source = self.tmp / 'in'
        source.mkdir()
        df = pd.DataFrame(particle_rows(1, [(i * 5.0, 0.0, 0.0) for i in range(10)]))
        write_star(source / 't1.star', df)
        out = self.tmp / 'out'
        result = self.run_cli(
            '01_cluster_tubes.py', '--input-dir', str(source),
            '--output-dir', str(out), '--validate-only',
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('no output written', result.stdout)
        self.assertFalse(out.exists())

    def test_end_to_end_cluster(self):
        source = self.tmp / 'in'
        source.mkdir()
        df = pd.DataFrame(particle_rows(1, [(i * 5.0, 0.0, 0.0) for i in range(10)]))
        write_star(source / 't1.star', df)
        out = self.tmp / 'out'
        result = self.run_cli(
            '01_cluster_tubes.py', '--input-dir', str(source),
            '--output-dir', str(out), '--min-length-along-axis', '10',
            '--no-concat-fragments',
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        target = out / 't1_filtered_3D.star'
        self.assertTrue(target.exists())
        result_df = starfile.read(str(target))
        self.assertGreater(len(result_df), 0)
        self.assertTrue((result_df['rlnHelicalTubeID'] >= 1).all())

    def test_renumber_and_geometry(self):
        df = pd.DataFrame({'rlnHelicalTubeID': [5, 2, 5, 7]})
        renamed = M01.renumber_tube_ids_sequential(df)
        self.assertEqual(renamed['rlnHelicalTubeID'].tolist(), [2, 1, 2, 3])

        xyz = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0]])
        df_xyz = pd.DataFrame(xyz, columns=['rlnCoordinateX', 'rlnCoordinateY', 'rlnCoordinateZ'])
        start, end, direction = M01._fit_tube_geometry_3d(df_xyz)
        self.assertTrue(np.allclose(start, [0.0, 0.0, 0.0]))
        self.assertTrue(np.allclose(end, [20.0, 0.0, 0.0]))
        self.assertTrue(np.allclose(direction, [1.0, 0.0, 0.0]))


class Test02Label(TempCase):
    def make_star(self):
        path = self.tmp / 't1.star'
        df = pd.DataFrame(particle_rows(1, [(0.0, 0.0, 0.0), (1.0, 1.0, 1.0)]))
        write_star(path, df, optics=_OPTICS)
        return path

    def test_read_and_write_preserve_optics_header(self):
        path = self.make_star()
        obj, df, key = M02.load_star_particles(path, re3_mode=1)
        self.assertEqual(key, 'particles')
        self.assertEqual(len(df), 2)
        out = self.tmp / 'labeled.star'
        M02.write_star_output(
            obj, df, key, out, re3_mode=1, contain_starheader=1, overwrite=False
        )
        written = starfile.read(str(out))
        self.assertIsInstance(written, dict)
        self.assertIn('optics', written)
        self.assertEqual(len(written['particles']), 2)

    def test_write_refuses_overwrite(self):
        path = self.make_star()
        obj, df, key = M02.load_star_particles(path, re3_mode=1)
        out = self.tmp / 'labeled.star'
        M02.write_star_output(obj, df, key, out, overwrite=False)
        with self.assertRaises(Exception):
            M02.write_star_output(obj, df, key, out, overwrite=False)

    def test_validate_only_without_pyvista(self):
        path = self.make_star()
        code = f"""
import sys, importlib.util
sys.path.insert(0, {str(HERE)!r})
sys.modules['pyvista'] = None
spec = importlib.util.spec_from_file_location('m02', {str(HERE / '02_label_tubes_gui.py')!r})
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
rc = m.main(['--input', {str(path)!r}, '--validate-only'])
print('RC', rc)
print('PYVISTA_LOADED', sys.modules.get('pyvista') is not None)
"""
        result = subprocess.run(
            [sys.executable, '-B', '-W', 'ignore', '-c', code],
            cwd=str(self.tmp), capture_output=True, text=True,
            env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONWARNINGS': 'ignore'},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('RC 0', result.stdout)
        self.assertIn('PYVISTA_LOADED False', result.stdout)
        self.assertEqual(list(self.tmp.iterdir()), [path])

    def test_help_does_not_require_pyvista(self):
        result = self.run_cli('02_label_tubes_gui.py', '--help')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--output-dir', result.stdout)


class Test03Sort(TempCase):
    def test_numpy_matrix_replacement_preserves_rotation_math(self):
        self.assertIsInstance(M03.Ry(0.1), np.ndarray)
        self.assertTrue(np.allclose(M03.Ry(0.1) @ M03.Ry(0.2), M03.Ry(0.3)))
        self.assertTrue(np.allclose(M03.Rz(0.1) @ M03.Rz(0.2), M03.Rz(0.3)))

    def test_sort_tube_known_direction(self):
        df = pd.DataFrame(particle_rows(1, [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (20.0, 0.0, 0.0)]))
        ordered = M03.sort_tube(df)
        self.assertEqual(ordered['rlnCoordinateX'].tolist(), [20.0, 10.0, 0.0])

    def test_single_point_tube_does_not_crash(self):
        df = pd.DataFrame(particle_rows(1, [(0.0, 0.0, 0.0)]))
        self.assertEqual(len(M03.sort_tube(df)), 1)

    def test_area_orientation_correction(self):
        df = pd.DataFrame(
            particle_rows(1, [(0.0, 0.0, 0.0)] * 4, tilt=90.0, psi=0.0)
        )
        df.loc[3, 'rlnAnglePsi'] = 180.0
        fixed, corrected = M03.preprocess_area_orientations(df)
        self.assertEqual(corrected, 1)
        self.assertAlmostEqual(float(fixed.loc[3, 'rlnAnglePsi']), 0.0, places=6)

    def test_process_one_file_sorts_and_drops_unlabelled(self):
        source = self.tmp / 't1.star'
        rows = particle_rows(1, [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (20.0, 0.0, 0.0)])
        rows += particle_rows(-1, [(5.0, 5.0, 0.0)])
        write_star(source, pd.DataFrame(rows))
        out = self.tmp / 'out.star'
        M03.process_one_file(str(source), str(out), overwrite=False)
        written = starfile.read(str(out))
        self.assertEqual(written['rlnCoordinateX'].tolist(), [20.0, 10.0, 0.0])
        self.assertEqual(written['rlnHelicalTubeID'].tolist(), [1, 1, 1])

    def test_validate_only_writes_nothing(self):
        source = self.tmp / 'in'
        source.mkdir()
        df = pd.DataFrame(particle_rows(1, [(0.0, 0.0, 0.0), (5.0, 0.0, 0.0)]))
        write_star(source / 't1.star', df)
        out = self.tmp / 'out'
        result = self.run_cli(
            '03_sort_gapstop_tubes.py', '--input-dir', str(source),
            '--output-dir', str(out), '--validate-only',
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(out.exists())


class Test04Resample(TempCase):
    def make_star(self):
        path = self.tmp / 't1.star'
        df = pd.DataFrame(particle_rows(1, [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (20.0, 0.0, 0.0)]))
        write_star(path, df, optics=_OPTICS)
        return path

    def test_legacy_sta_period_is_unchanged(self):
        nominal = M04.compute_target_interval_pixels(80.0, 9.24, 1)
        self.assertAlmostEqual(nominal, 80.0 / 9.24, places=9)
        clamped = M04.compute_target_interval_pixels(80.0, 9.24, 1, median_step_px=4.0)
        self.assertAlmostEqual(clamped, (80.0 / 9.24) * 0.9, places=9)

    def test_spa_cos_theta_is_not_overwritten(self):
        with_cos = M04.compute_target_interval_pixels(
            80.0, 9.24, 2, cos_theta_mean=0.5, median_step_px=80.0 / 9.24
        )
        self.assertAlmostEqual(with_cos, (80.0 / 9.24) * 0.5, places=9)
        no_adaptive = M04.compute_target_interval_pixels(
            80.0, 9.24, 2, cos_theta_mean=0.5, median_step_px=80.0 / 9.24,
            adaptive=False,
        )
        self.assertAlmostEqual(no_adaptive, (80.0 / 9.24) * 0.5, places=9)

    def test_vector_to_tilt_psi(self):
        tilt, psi = M04.vector_to_tilt_psi(np.array([0.0, 0.0, 1.0]))
        self.assertAlmostEqual(tilt, 0.0, places=6)
        self.assertAlmostEqual(psi, 180.0, places=6)
        tilt, psi = M04.vector_to_tilt_psi(np.array([0.0, 0.0, -1.0]))
        self.assertAlmostEqual(tilt, 180.0, places=6)
        self.assertAlmostEqual(psi, 180.0, places=6)

    def test_resample_straight_line(self):
        pts = np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]])
        with temporary_attrs(M04, INTERP_MODE='endpoint'):
            out = M04.resample_curve_spline(pts, target_interval_pixels=5.0)
        self.assertEqual(out.shape, (5, 3))
        self.assertTrue(np.allclose(out[0], [0.0, 0.0, 0.0]))
        self.assertTrue(np.allclose(out[-1], [20.0, 0.0, 0.0]))

    def test_process_preserves_optics_and_refuses_overwrite(self):
        source = self.make_star()
        out = self.tmp / 'out.star'
        with temporary_attrs(
            M04,
            star_mode=1,
            interpo_period=10.0,
            bin=1,
            bin1_pixel_size=1.0,
            AUTO_INTERPO_PERIOD=False,
            ADAPTIVE_PERIOD=False,
            INTERP_MODE='endpoint',
            OUTLIER_REMOVAL_ENABLED=False,
            APPLY_RANSAC_OUTLIERS_REMOVAL=False,
        ):
            particles = M04.process_star_file(str(source), str(out), overwrite=False)
            self.assertIsNotNone(particles)
            written = starfile.read(str(out))
            self.assertIsInstance(written, dict)
            self.assertIn('optics', written)
            with self.assertRaises(Exception):
                M04.process_star_file(str(source), str(out), overwrite=False)
            M04.process_star_file(str(source), str(out), overwrite=True)

    def test_validate_only_writes_nothing(self):
        source = self.make_star()
        out = self.tmp / 'out'
        result = self.run_cli(
            '04_resample_tubes.py', '--input-dir', str(source.parent),
            '--output-dir', str(out), '--validate-only',
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(out.exists())


class Test05Combine(TempCase):
    def make_inputs(self, optics_b=None):
        source = self.tmp / 'in'
        source.mkdir()
        df1 = pd.DataFrame(particle_rows(1, [(1.0, 1.0, 0.0), (2.0, 2.0, 0.0)]))
        df2 = pd.DataFrame(particle_rows(2, [(3.0, 3.0, 0.0)]))
        write_star(source / '0442_a.star', df1, optics=_OPTICS)
        write_star(source / '0443_b.star', df2, optics=_OPTICS if optics_b is None else optics_b)
        (source / 'notes.txt').write_text('ignore', encoding='utf-8')
        return source

    def test_default_template_filters_and_keeps_optics(self):
        source = self.make_inputs()
        out = self.tmp / 'combined.star'
        combined = M05.combine_star_files(source, out, overwrite=False)
        self.assertEqual(len(combined), 3)
        written = starfile.read(str(out))
        self.assertIsInstance(written, dict)
        self.assertIn('optics', written)
        self.assertEqual(
            written['particles']['rlnMicrographName'].tolist(),
            ['0442.tomostar', '0442.tomostar', '0443.tomostar'],
        )

    def test_explicit_legacy_prefix(self):
        source = self.make_inputs()
        out = self.tmp / 'combined.star'
        M05.combine_star_files(
            source, out,
            micrograph_template='LEGACY_{stem4}.tomostar',
        )
        written = starfile.read(str(out))
        self.assertEqual(
            written['particles']['rlnMicrographName'].tolist(),
            ['LEGACY_0442.tomostar', 'LEGACY_0442.tomostar', 'LEGACY_0443.tomostar'],
        )

    def test_different_optics_are_rejected(self):
        other = pd.DataFrame({'rlnOpticsGroup': [1], 'rlnImagePixelSize': [2.0]})
        source = self.make_inputs(optics_b=other)
        with self.assertRaises(Exception):
            M05.combine_star_files(source, self.tmp / 'combined.star')

    def test_overwrite_guard(self):
        source = self.make_inputs()
        out = self.tmp / 'combined.star'
        out.write_text('occupied', encoding='utf-8')
        with self.assertRaises(Exception):
            M05.combine_star_files(source, out, overwrite=False)
        self.assertEqual(out.read_text(encoding='utf-8'), 'occupied')

    def test_mixed_optics_requires_drop_flag(self):
        source = self.tmp / 'mixed'
        source.mkdir()
        df1 = pd.DataFrame(particle_rows(1, [(1.0, 1.0, 0.0)]))
        df2 = pd.DataFrame(particle_rows(2, [(3.0, 3.0, 0.0)]))
        write_star(source / 'a.star', df1, optics=_OPTICS)
        write_star(source / 'b.star', df2)
        with self.assertRaises(Exception):
            M05.combine_star_files(source, self.tmp / 'combined.star')
        combined = M05.combine_star_files(
            source, self.tmp / 'combined.star', drop_optics=True
        )
        self.assertEqual(len(combined), 2)
        written = starfile.read(str(self.tmp / 'combined.star'))
        self.assertIsInstance(written, pd.DataFrame)

    def test_validate_only(self):
        source = self.make_inputs()
        out = self.tmp / 'combined.star'
        M05.combine_star_files(source, out, validate_only=True)
        self.assertFalse(out.exists())


class Test06Polish(TempCase):
    def test_forward_hint_for_two_points(self):
        pts = np.array([[1.0, 2.0, 3.0], [4.0, 6.0, 3.0]])
        self.assertTrue(np.allclose(M06.forward_hint(pts), [3.0, 4.0, 0.0]))
        self.assertIsNone(M06.forward_hint(pts[:1]))

    def test_two_point_tube_uses_its_own_hint(self):
        source = self.tmp / 't1.star'
        rows = []
        rows += particle_rows(1, [(0.0, 0.0, 0.0), (3.0, 0.0, 0.0), (6.0, 0.0, 0.0), (9.0, 0.0, 0.0)])
        rows += particle_rows(2, [(5.0, 0.0, 0.0), (5.0, 3.0, 0.0)])
        write_star(source, pd.DataFrame(rows), optics=_OPTICS)

        hints = []
        original = M06.postprocess_with_resampled_spline

        def spy(orig_pts, resampled_pts, tube_forward_hint=None, **kwargs):
            hints.append(None if tube_forward_hint is None else np.asarray(tube_forward_hint).copy())
            return original(
                orig_pts=orig_pts,
                resampled_pts=resampled_pts,
                tube_forward_hint=tube_forward_hint,
                **kwargs,
            )

        out = self.tmp / 'out.star'
        with temporary_attrs(
            M06,
            INTERPO_PERIOD_A=10.0,
            BIN=1,
            BIN1_PIXEL_SIZE=1.0,
            INTERP_MODE='endpoint',
            USE_POSTPROCESS=True,
            OUTLIER_REMOVAL_ENABLED=False,
            APPLY_RANSAC=False,
        ):
            old_fn = M06.postprocess_with_resampled_spline
            M06.postprocess_with_resampled_spline = spy
            try:
                M06.process_star_file(str(source), str(out), overwrite=False)
            finally:
                M06.postprocess_with_resampled_spline = old_fn
        self.assertEqual(len(hints), 2)
        self.assertTrue(np.allclose(hints[0], [9.0, 0.0, 0.0]))
        self.assertTrue(np.allclose(hints[1], [0.0, 3.0, 0.0]))

    def test_process_refuses_overwrite(self):
        source = self.tmp / 't1.star'
        rows = particle_rows(1, [(0.0, 0.0, 0.0), (3.0, 0.0, 0.0), (6.0, 0.0, 0.0)])
        write_star(source, pd.DataFrame(rows), optics=_OPTICS)
        out = self.tmp / 'out.star'
        with temporary_attrs(
            M06,
            INTERPO_PERIOD_A=10.0,
            BIN=1,
            BIN1_PIXEL_SIZE=1.0,
            INTERP_MODE='endpoint',
            OUTLIER_REMOVAL_ENABLED=False,
        ):
            M06.process_star_file(str(source), str(out), overwrite=False)
            with self.assertRaises(Exception):
                M06.process_star_file(str(source), str(out), overwrite=False)
            M06.process_star_file(str(source), str(out), overwrite=True)

    def test_validate_reports_two_point_tubes(self):
        source = self.tmp / 'in'
        source.mkdir()
        rows = particle_rows(1, [(0.0, 0.0, 0.0), (3.0, 0.0, 0.0)])
        write_star(source / 't1.star', pd.DataFrame(rows))
        result = self.run_cli(
            '06_polish_sta_tubes.py', '--input-dir', str(source), '--validate-only'
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('tubes_lt3=1', result.stdout)


class TestCollisionGuards(TempCase):
    def sha(self, path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def make_tube(self, path, n=3):
        write_star(
            path,
            pd.DataFrame(particle_rows(1, [(float(i * 5), 0.0, 0.0) for i in range(n)])),
        )

    def test_common_relative_alias_and_duplicate_outputs(self):
        from _common import OutputCollisionError, validate_output_plan

        source = self.tmp / 'a.star'
        self.make_tube(source)
        (self.tmp / 'sub').mkdir()
        alias = self.tmp / 'sub' / '..' / 'a.star'
        with self.assertRaises(OutputCollisionError):
            validate_output_plan([source], [alias])
        with self.assertRaises(OutputCollisionError):
            validate_output_plan([], ['out.star'], combined_output='out.star')

    def test_common_existing_combined_is_rejected_before_work(self):
        from _common import OutputCollisionError, validate_output_plan

        per_file = self.tmp / 'per.star'
        combined = self.tmp / 'combined.star'
        per_file.write_text('sentinel', encoding='utf-8')
        combined.write_text('sentinel', encoding='utf-8')
        before = self.sha(per_file), self.sha(combined)
        with self.assertRaises(OutputCollisionError):
            validate_output_plan([], [per_file], combined_output=combined)
        self.assertEqual((self.sha(per_file), self.sha(combined)), before)
        with self.assertRaises(Exception):
            validate_output_plan([], [per_file], allow_existing=False)

    def test_02_single_file_refuses_output_equal_input_without_gui(self):
        source = self.tmp / 't1.star'
        self.make_tube(source)
        before = self.sha(source)
        result = self.run_cli(
            '02_label_tubes_gui.py', '--input', str(source), '--output', str(source)
        )
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn('refusing to write', result.stdout + result.stderr)
        self.assertEqual(self.sha(source), before)
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), ['t1.star'])

    def test_03_refuses_output_dir_equal_input_dir(self):
        source = self.tmp / 't1.star'
        self.make_tube(source)
        before = self.sha(source)
        result = self.run_cli(
            '03_sort_gapstop_tubes.py', '--input-dir', str(self.tmp),
            '--output-dir', str(self.tmp), '--overwrite',
        )
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn('refusing to write', result.stdout + result.stderr)
        self.assertEqual(self.sha(source), before)

    def test_04_refuses_output_dir_equal_input_dir(self):
        source = self.tmp / 't1.star'
        self.make_tube(source)
        before = self.sha(source)
        result = self.run_cli(
            '04_resample_tubes.py', '--input-dir', str(self.tmp),
            '--output-dir', str(self.tmp), '--overwrite',
            '--period', '10', '--bin', '1', '--bin1-pixel-size', '1.0',
        )
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn('refusing to write', result.stdout + result.stderr)
        self.assertEqual(self.sha(source), before)

    def test_06_refuses_output_dir_equal_input_dir(self):
        source = self.tmp / 't1.star'
        self.make_tube(source)
        before = self.sha(source)
        result = self.run_cli(
            '06_polish_sta_tubes.py', '--input-dir', str(self.tmp),
            '--output-dir', str(self.tmp), '--overwrite',
            '--period', '10', '--bin', '1', '--bin1-pixel-size', '1.0',
        )
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn('refusing to write', result.stdout + result.stderr)
        self.assertEqual(self.sha(source), before)

    def test_05_refuses_output_equal_input(self):
        a = self.tmp / 'a.star'
        b = self.tmp / 'b.star'
        self.make_tube(a)
        self.make_tube(b)
        before = self.sha(a), self.sha(b)
        result = self.run_cli(
            '05_combine_tube_stars.py', '--input-dir', str(self.tmp),
            '--output', str(a), '--overwrite',
        )
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn('refusing to write', result.stdout + result.stderr)
        self.assertEqual((self.sha(a), self.sha(b)), before)

    def test_01_refuses_per_file_output_that_is_another_input(self):
        a = self.tmp / 't1.star'
        b = self.tmp / 't1_filtered_3D.star'
        self.make_tube(a)
        self.make_tube(b)
        before = self.sha(a), self.sha(b)
        result = self.run_cli(
            '01_cluster_tubes.py', '--input-dir', str(self.tmp),
            '--output-dir', str(self.tmp), '--overwrite',
        )
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn('refusing to write', result.stdout + result.stderr)
        self.assertEqual((self.sha(a), self.sha(b)), before)

    def test_combined_collision_with_per_file_is_rejected(self):
        cases = [
            ('01_cluster_tubes.py', ['--combine', '--combined-name', 't1_filtered_3D.star']),
            ('04_resample_tubes.py', ['--combine', '--combined-name', 't1.star',
                                      '--period', '10', '--bin', '1', '--bin1-pixel-size', '1.0']),
            ('06_polish_sta_tubes.py', ['--combined-name', 't1.star',
                                        '--period', '10', '--bin', '1', '--bin1-pixel-size', '1.0']),
        ]
        for script, extra in cases:
            with self.subTest(script=script):
                source_dir = self.tmp / f'in_{script.split("_")[0]}'
                source_dir.mkdir()
                self.make_tube(source_dir / 't1.star')
                out = self.tmp / f'out_{script.split("_")[0]}'
                result = self.run_cli(
                    script, '--input-dir', str(source_dir), '--output-dir', str(out), *extra
                )
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn('same path', result.stdout + result.stderr)
                self.assertFalse(out.exists(), 'collision must be detected before any write')

    def test_combined_with_existing_per_file_is_not_silently_incomplete(self):
        cases = [
            ('01_cluster_tubes.py', 't1_filtered_3D.star', ['--combine']),
            ('04_resample_tubes.py', 't1.star', ['--combine']),
            ('06_polish_sta_tubes.py', 't1.star', []),
        ]
        for script, existing_name, extra in cases:
            with self.subTest(script=script):
                source_dir = self.tmp / f'in_{script.split("_")[0]}'
                out = self.tmp / f'out_{script.split("_")[0]}'
                source_dir.mkdir()
                out.mkdir()
                self.make_tube(source_dir / 't1.star')
                sentinel = out / existing_name
                sentinel.write_text('SENTINEL', encoding='utf-8')
                before = self.sha(sentinel)
                result = self.run_cli(
                    script, '--input-dir', str(source_dir), '--output-dir', str(out),
                    *extra,
                )
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn('combined output would be incomplete', result.stdout + result.stderr)
                self.assertEqual(self.sha(sentinel), before)
                self.assertEqual(
                    sorted(p.name for p in out.iterdir()), [existing_name]
                )


class TestStarAmbiguity(TempCase):
    def test_optics_only_is_rejected(self):
        from _common import StarContractError, particles_table

        optics = pd.DataFrame({'rlnOpticsGroup': [1], 'rlnImagePixelSize': [1.0]})
        with self.assertRaises(StarContractError):
            particles_table({'optics': optics})

    def test_ambiguous_coordinate_tables_are_rejected(self):
        from _common import StarContractError, particles_table

        a = pd.DataFrame({'rlnCoordinateX': [1.0], 'rlnCoordinateY': [2.0]})
        b = pd.DataFrame({'rlnCoordinateX': [3.0], 'rlnCoordinateY': [4.0]})
        with self.assertRaises(StarContractError):
            particles_table({'first': a, 'second': b})

    def test_unique_non_particles_name_is_accepted(self):
        from _common import particles_table

        a = pd.DataFrame({'rlnCoordinateX': [1.0], 'rlnCoordinateY': [2.0]})
        table, key = particles_table({'coordinates': a})
        self.assertIs(table, a)
        self.assertEqual(key, 'coordinates')

    def test_explicit_particles_block_wins_over_other_tables(self):
        from _common import particles_table

        a = pd.DataFrame({'rlnCoordinateX': [1.0], 'rlnCoordinateY': [2.0]})
        b = pd.DataFrame({'rlnCoordinateX': [3.0], 'rlnCoordinateY': [4.0]})
        table, key = particles_table({'particles': a, 'other': b})
        self.assertIs(table, a)
        self.assertEqual(key, 'particles')


class TestAllHelp(TempCase):
    SCRIPTS = [
        '01_cluster_tubes.py',
        '02_label_tubes_gui.py',
        '03_sort_gapstop_tubes.py',
        '04_resample_tubes.py',
        '05_combine_tube_stars.py',
        '06_polish_sta_tubes.py',
    ]

    def test_each_help_exits_zero_and_writes_nothing(self):
        for script in self.SCRIPTS:
            with self.subTest(script=script):
                result = self.run_cli(script, '--help')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('usage:', result.stdout)
        self.assertEqual(list(self.tmp.iterdir()), [])


if __name__ == '__main__':
    unittest.main(verbosity=2)
