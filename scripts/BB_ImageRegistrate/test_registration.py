"""Synthetic regression tests. No production files or paths are needed."""

import contextlib
import importlib.util
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mrcfile
import numpy as np
import pandas as pd
from scipy.ndimage import fourier_shift, rotate, shift

import registration_common as rc

HERE = Path(__file__).resolve().parent


def load(stem):
    name = f'_test_{stem}'
    spec = importlib.util.spec_from_file_location(name, HERE / f'{stem}.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


transfer = load('01_convert_sta_to_spa')
measure = load('03_measure_transforms')
polish = load('04_apply_transforms')


def particle_table(key='0001', area=1, point=(44.0, 40.0, 5.0)):
    return pd.DataFrame({
        'rlnCoordinateX': [point[0]], 'rlnCoordinateY': [point[1]], 'rlnCoordinateZ': [point[2]],
        'rlnAngleRot': [13.0], 'rlnAngleTilt': [179.5], 'rlnAnglePsi': [35.0],
        'rlnAreaID': [area], 'rlnHelicalTubeID': [1], 'rlnOpticsGroup': [1],
        'rlnMicrographName': [f'Micrographs/pair_{key}_EER.mrc'],
    })


def write_mrc(path, array):
    with mrcfile.new(path) as out:
        out.set_data(np.asarray(array, dtype=np.float32))
        out.voxel_size = 6.16


@contextlib.contextmanager
def work_directory():
    earlier = Path.cwd()
    with tempfile.TemporaryDirectory(prefix='bb-regression-') as name:
        try:
            os.chdir(name)
            yield Path(name)
        finally:
            os.chdir(earlier)


class RegistrationRegression(unittest.TestCase):
    def test_poles_keep_the_same_rotation(self):
        for theta in (0, 0.005, 67, 179.5, 179.995, 180):
            with self.subTest(theta=theta):
                original = rc.zyz_to_matrix(27, theta, -62)
                recovered = rc.matrix_to_zyz(original)
                self.assertAlmostEqual(recovered[1], theta, places=10)
                np.testing.assert_allclose(rc.zyz_to_matrix(*recovered), original, atol=1e-12)

    def test_mdoc_named_tilt_and_duplicate_id(self):
        with work_directory():
            p = Path('pair_0001.mdoc')
            p.write_text('PixelSpacing = 1.54\n[T = Tilt axis angle = 84.33, Binning = 1]\n', encoding='utf-8')
            self.assertEqual(rc.tilt_angles('.', ['0001']), {'0001': 84.33})
            p.write_text('PixelSpacing = 1.54\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Tilt axis angle'):
                rc.tilt_angles('.', ['0001'])
            p.write_text('Tilt axis angle = 2\nTilt axis angle = 3\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Conflicting'):
                rc.tilt_angles('.', ['0001'])
            Path('pair_0001_copy.mdoc').touch()
            with self.assertRaisesRegex(ValueError, 'Duplicate image ID'):
                rc.files_by_id('.', '.mdoc')
            with self.assertRaises(ValueError):
                rc.image_id('pair_00011.mrc')

    def test_periodic_peak_and_patch_misses_image(self):
        fixed = np.random.default_rng(42).normal(size=(41, 43))
        moving = np.fft.ifftn(fourier_shift(np.fft.fftn(fixed), (0.32, -0.36))).real
        tx, ty, *_ = measure.phase_correlation_shift_local(fixed, moving)
        self.assertLess(tx, -0.01)
        self.assertGreater(ty, 0.01)
        self.assertLess(abs(tx + 0.36), 0.3)
        self.assertLess(abs(ty - 0.32), 0.3)
        block, *_ = measure.extract_patch(np.ones((65, 65)), -100, 25, 16)
        self.assertEqual(block.shape, (16, 16))
        self.assertEqual(np.count_nonzero(block), 0)

    def test_global_rotation_and_integer_translation(self):
        rng = np.random.default_rng(2026)
        yy, xx = np.mgrid[:257, :257]
        moving = np.zeros_like(yy, dtype=float)
        for _ in range(25):
            x, y = rng.uniform(35, 222, 2)
            sigma = rng.uniform(1, 7)
            moving += rng.uniform(0.5, 2) * np.exp(-((xx - x)**2 + (yy - y)**2) / (2 * sigma**2))
        fixed = shift(rotate(moving, 2, reshape=False, order=1), (-3, 4), order=1)
        a, tx, ty, *_ = measure.estimate_rotation_translation_global(fixed, moving)
        np.testing.assert_allclose((a, tx, ty), (2, -4, 3), atol=1e-7)

    def test_transfer_keeps_z_and_particle_orientation(self):
        f = particle_table()
        out = transfer._transform_particles(f, tilt_angle=20, center=np.array([50, 50, 25]),
                                            scale=2, set_z_to_zero=False, source='fixture')
        self.assertEqual(out['rlnCoordinateZ'].iat[0], 10)
        self.assertAlmostEqual(out['rlnAngleTilt'].iat[0], 179.5)
        np.testing.assert_allclose(rc.zyz_to_matrix(*(out.iloc[0][list(rc.ANGLES)])),
                                  rc.zyz_to_matrix(13, 179.5, 35) @ rc.rz(-20), atol=1e-12)

    def test_local_application_and_optics_combining(self):
        a = particle_table(area=1)
        b = particle_table(area=2)
        pair = {'raw_shape': [129, 129], 'crop_shape': [97, 97], 'offset': [16, 16]}
        p, stats = polish.polish_particles(pd.concat([a, b]), pair, (0, 0, 0), {1: (0, 1.5, -2, 20, 20)}, 'fixture')
        np.testing.assert_allclose(p[list(polish.XY)], [[38, 48], [44, 40]])
        self.assertEqual(stats['retained_with_local'], 1)
        optics = pd.DataFrame({'rlnOpticsGroup': [1], 'rlnImagePixelSize': [1.54]})
        result = polish.combine_products([({'optics': optics.copy(), 'particles': f}, f) for f in (a, b)])
        self.assertEqual(len(result['particles']), 2)
        pd.testing.assert_frame_equal(result['optics'], optics)
        other = optics.assign(rlnImagePixelSize=1.496)
        with self.assertRaisesRegex(ValueError, 'Incompatible'):
            polish.combine_products([({'optics': optics, 'particles': a}, a), ({'optics': other, 'particles': b}, b)])

    def test_default_median_projection_and_nlm(self):
        from scipy.ndimage import median_filter
        from skimage.restoration import denoise_nl_means, estimate_sigma

        projection = load('02_project_and_crop')
        rng = np.random.default_rng(819)
        planes = rng.normal(size=(5, 37, 39)).astype(np.float32)
        planes[:, 10, 11] = 100
        planes[:, 25, 30] = -100
        clean = []
        for plane in planes:
            middle = np.median(plane)
            mad = np.median(np.abs(plane - middle))
            mask = np.abs(plane - middle) > 6 * mad
            clean.append(np.where(mask, median_filter(plane, size=3, mode='reflect'), plane))
        expected = np.median(clean, axis=0)
        with patch.object(projection, 'MAX_BLOCK_BYTES', 5 * 39 * 4 * 3):
            actual = projection._project_volume(planes, 0, len(planes), 'fixture')
        np.testing.assert_array_equal(actual, expected)
        expected_denoised = denoise_nl_means(
            expected, h=0.8 * float(estimate_sigma(expected, channel_axis=None)),
            fast_mode=True, patch_size=5, patch_distance=7, channel_axis=None, preserve_range=True,
        )
        np.testing.assert_allclose(projection._denoise(actual, 'fixture'), expected_denoised, atol=1e-6)

    def test_four_steps_use_one_matching_set_and_no_stale_outputs(self):
        projection = load('02_project_and_crop')
        with work_directory(), contextlib.redirect_stdout(io.StringIO()):
            for d in ('Split_star', 'mdocs', 'Tomograms2', 'SPAimage2'):
                Path(d).mkdir()
            rng = np.random.default_rng(43)
            y, x = np.mgrid[:129, :129]
            tomo = np.zeros((129, 129), dtype=float)
            for _ in range(16):
                a, b = rng.uniform(32, 96, 2)
                sigma = rng.uniform(2, 4)
                tomo += rng.uniform(0.3, 2) * np.exp(-((x - a)**2 + (y - b)**2) / (2 * sigma**2))
            spa = shift(tomo, (-2, 3), order=0)
            optics = pd.DataFrame({'rlnOpticsGroup': [1], 'rlnImagePixelSize': [1.54]})
            for key, area in [('0001', 1), ('0002', -1)]:
                label = f'pair_{key}'
                rc.write_star(Path('Split_star') / f'{label}.star',
                              {'optics': optics, 'particles': particle_table(key, area, (130, 130, 3))})
                (Path('mdocs') / f'{label}.mdoc').write_text('[T = Tilt axis angle = 0, Binning = 1]\n', encoding='utf-8')
                write_mrc(Path('Tomograms2') / f'{label}.mrc', np.repeat(tomo[None, :, :], 5, axis=0))
                write_mrc(Path('SPAimage2') / f'{label}_EER.mrc', spa)
            star_inputs = {p: rc.sha256(p) for p in Path('Split_star').glob('*.star')}
            transfer.convert(sta_size=(258, 258, 20))
            for key in ('0001', '0002'):
                _, converted = rc.read_particles(Path('ConvertStar') / f'pair_{key}.star')
                self.assertEqual(converted['rlnMicrographName'].iat[0], f'Micrographs/pair_{key}_EER.mrc')
            with patch.object(projection, 'CROP_SIZE', 97), patch.object(projection, 'ENABLE_BAD_PIXEL_FILTER', False), patch.object(projection, 'ENABLE_POST_DENOISE', False):
                projection.main()
                with self.assertRaises(FileExistsError):
                    projection.main()
            geometry = rc.load_geometry()
            self.assertEqual(geometry['pairs']['0001']['offset'], [16, 16])
            # Isolate the small-image plumbing test from taper/filter bias. The
            # separate rotation test above exercises the default filters.
            with patch.multiple(measure, LOCAL_PATCH_SIZE=48, COARSE_RANGE=0, REFINE_RANGE=0,
                                APPLY_HANNING=False, APPLY_LOWPASS=False):
                measure.main()
                with self.assertRaises((FileExistsError, RuntimeError, ValueError)):
                    measure.main()
            local = rc.read_csv(rc.RESULT_DIR / rc.LOCAL_NAME, rc.LOCAL_FIELDS)
            self.assertIn('0001', {r['image_id'] for r in local})
            self.assertNotIn('0002', {r['image_id'] for r in local})
            with patch.object(polish, 'COMBINE_STAR', True):
                polish.main()
            d = Path('PolishStar')
            for key in ('0001', '0002'):
                raw, particles = rc.read_particles(d / f'pair_{key}.star')
                self.assertEqual(len(particles), 1)
                pd.testing.assert_frame_equal(raw['optics'], optics)
                np.testing.assert_allclose(particles[list(polish.XY)], [[272, 252]], atol=0.01)
            self.assertEqual(len(rc.read_particles(d / polish.COMBINED_NAME)[1]), 2)
            report = rc.read_csv(d / polish.SUMMARY_NAME, polish.SUMMARY_FIELDS)
            self.assertEqual([(r['image_id'], r['output_particles']) for r in report], [('0001', '1'), ('0002', '1')])
            before = rc.sha256(d / 'pair_0002.star')
            with self.assertRaises(FileExistsError):
                polish.main()
            self.assertEqual(rc.sha256(d / 'pair_0002.star'), before)
            with (rc.RESULT_DIR / rc.LOCAL_NAME).open('a', encoding='utf-8') as f:
                f.write('\n')
            with patch.object(polish, 'POLISH_DIR', Path('must_not_exist')):
                with self.assertRaisesRegex(ValueError, 'changed|different'):
                    polish.main()
            self.assertFalse(Path('must_not_exist').exists())
            self.assertEqual({p: rc.sha256(p) for p in star_inputs}, star_inputs)


if __name__ == '__main__':
    unittest.main(verbosity=2)
