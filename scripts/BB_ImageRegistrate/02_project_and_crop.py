"""REG-02: Project tomograms and crop the matched SPA images.

Inputs: MRCs in Tomograms/ and SPAimage/, plus tilt-axis MDOCs in mdocs/.
The paired MRCs must already have the same XY shape and pixel spacing.
Writes: paired crops in PROJ_croppedtt/ and SPA_croppedtt/, plus
Registration_geometry.json for the next step.

Run from the registration work/ folder:
    python -B ../02_project_and_crop.py

Adjust CROP_SIZE if your images are smaller than the default crop.
"""

import math
from pathlib import Path

import mrcfile
import numpy as np

try:
    from scipy.ndimage import gaussian_filter, median_filter, rotate
except Exception:  # reported with a clear error when the run needs it
    gaussian_filter = None
    median_filter = None
    rotate = None

try:
    from skimage.restoration import denoise_nl_means, estimate_sigma
except Exception:  # reported with a clear error when the run needs it
    denoise_nl_means = None
    estimate_sigma = None

from registration_common import (
    FILE_PREFIX,
    GEOMETRY_PATH,
    IMAGE_BIN,
    MDOC_DIR,
    PROJ_DIR,
    SPA_CROP_DIR,
    files_by_id,
    new_directory,
    require_unused,
    sha256,
    tilt_angles,
    write_json,
)

# ---------------------------------------------------------------------------
# Configuration (tests may change these module attributes before calling main)
# ---------------------------------------------------------------------------

TOMOGRAM_DIR = Path('Tomograms')
SPA_IMAGE_DIR = Path('SPAimage')

CENTER_SLICES = 360
CROP_SIZE = int(3276 / 4)  # 819 bin4 px, the old 3276/4096 = 80 % figure

ENABLE_BAD_PIXEL_FILTER = True
BAD_PIXEL_MAD = 6.0
MEDIAN_FILTER_SIZE = 3

ENABLE_POST_DENOISE = True
POST_DENOISE_METHOD = 'nlm'  # nlm | gaussian
POST_DENOISE_SIGMA = 0.8  # used by the explicit gaussian mode
NLM_PATCH_SIZE = 5
NLM_PATCH_DISTANCE = 7
NLM_H = None  # None -> 0.8 * estimated sigma
NLM_FAST_MODE = True

VOXEL_SIZE_WARN_REL = 0.002
MAX_BLOCK_BYTES = 64 * 1024 * 1024


# ---------------------------------------------------------------------------
# Dependency checks
# ---------------------------------------------------------------------------


def _require_scipy(use_bad_pixel_filter):
    if rotate is None:
        raise RuntimeError(
            'scipy is required for projection rotation; install scipy before running'
        )
    if use_bad_pixel_filter and median_filter is None:
        raise RuntimeError(
            'scipy is required for the default 6 x MAD median replacement; install scipy '
            'or set ENABLE_BAD_PIXEL_FILTER = False explicitly'
        )


def _require_denoise():
    if not ENABLE_POST_DENOISE:
        return
    method = str(POST_DENOISE_METHOD).strip().lower()
    if method == 'nlm':
        if denoise_nl_means is None:
            raise RuntimeError(
                'scikit-image is required for the default NLM denoising but is not '
                'installed; install scikit-image, or set ENABLE_POST_DENOISE = False '
                '(or POST_DENOISE_METHOD = "gaussian") explicitly'
            )
    elif method == 'gaussian':
        if gaussian_filter is None:
            raise RuntimeError('scipy is required for the gaussian denoising mode')
    else:
        raise ValueError(f'Unknown POST_DENOISE_METHOD: {POST_DENOISE_METHOD!r}')


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _require_finite(array, source):
    if not np.isfinite(array).all():
        bad = np.argwhere(~np.isfinite(array))
        location = tuple(int(v) for v in bad[0])
        raise ValueError(f'{source}: non-finite value at index {location}')


def _check_dtype(dtype, source):
    dtype = np.dtype(dtype)
    if dtype == bool or not np.issubdtype(dtype, np.number) or np.issubdtype(dtype, np.complexfloating):
        raise ValueError(f'{source}: unsupported MRC data type {dtype}')


def _mrc_header(path):
    """Return (shape, dtype, voxel_size) without reading the pixel data."""
    with mrcfile.mmap(str(path), mode='r', permissive=True) as mrc:
        data = mrc.data
        if data is None:
            raise ValueError(f'{path}: MRC contains no data')
        shape = tuple(int(v) for v in data.shape)
        dtype = np.dtype(data.dtype)
        try:
            # mrcfile returns a 0-d recarray with x/y/z fields, which is not
            # iterable; .tolist() gives the three pixel sizes as a tuple.
            voxel = tuple(float(v) for v in mrc.voxel_size.tolist())
        except Exception:
            try:
                size = mrc.voxel_size
                voxel = (float(size.x), float(size.y), float(size.z))
            except Exception:
                voxel = None
    return shape, dtype, voxel


def _volume_shape(shape, path):
    """Normalise a tomogram header to (nz, height, width); require real 3D."""
    if len(shape) == 3:
        nz, height, width = shape
    elif len(shape) == 2:
        nz, height, width = 1, shape[0], shape[1]
    else:
        raise ValueError(f'{path}: unsupported MRC shape {shape}; expected a 3D tomogram')
    if nz < 2:
        raise ValueError(
            f'{path}: shape {shape} is a single 2D plane, not a 3D tomogram; '
            'a projection cannot be made from it'
        )
    if height < 1 or width < 1:
        raise ValueError(f'{path}: empty frame {shape}')
    return nz, height, width


def _spa_frame_shape(shape, path):
    """Normalise an SPA header to (height, width); allow an explicit singleton Z."""
    if len(shape) == 2:
        height, width = shape
    elif len(shape) == 3:
        if shape[0] != 1:
            raise ValueError(
                f'{path}: SPA MRC has {shape[0]} Z planes (shape {shape}); expected a 2D '
                'image or a 3D image with exactly one Z plane'
            )
        height, width = shape[1], shape[2]
    else:
        raise ValueError(f'{path}: unsupported MRC shape {shape}; expected a 2D SPA image')
    if height < 1 or width < 1:
        raise ValueError(f'{path}: empty frame {shape}')
    return height, width


def _center_bounds(nz, center_slices):
    """The old centre-slice rule: at most ``center_slices`` slices around nz//2."""
    if center_slices < 1:
        raise ValueError('CENTER_SLICES must be positive')
    center = nz // 2
    half = center_slices // 2
    z0 = max(0, center - half)
    z1 = min(nz, z0 + center_slices)
    if (z1 - z0) < center_slices:
        z0 = max(0, z1 - center_slices)
    return z0, z1


def _crop_origin(shape, crop_size):
    """Integer top-left crop origin, identical for both members of a pair."""
    height, width = shape
    if crop_size < 1:
        raise ValueError('CROP_SIZE must be positive')
    if height < crop_size or width < crop_size:
        raise ValueError(
            f'frame {height} x {width} is smaller than the {crop_size} px crop'
        )
    return height // 2 - crop_size // 2, width // 2 - crop_size // 2


def _positive_pair(voxel):
    return (
        voxel is not None
        and len(voxel) >= 2
        and all(math.isfinite(v) and v > 0 for v in voxel[:2])
    )


def _voxel_note(proj_voxel, spa_voxel):
    if _positive_pair(proj_voxel) and _positive_pair(spa_voxel):
        rel = max(
            abs(proj_voxel[i] - spa_voxel[i]) / max(proj_voxel[i], spa_voxel[i])
            for i in (0, 1)
        )
        if rel > VOXEL_SIZE_WARN_REL:
            return (
                f'[WARN] voxel sizes differ between projections '
                f'({proj_voxel[0]:.6g}, {proj_voxel[1]:.6g} A/px) and SPA images '
                f'({spa_voxel[0]:.6g}, {spa_voxel[1]:.6g} A/px), relative difference '
                f'{rel:.3%}; no rescaling is applied and both inputs are taken to be '
                f'pre-binned to bin{IMAGE_BIN}'
            )
        return None
    return (
        '[INFO] voxel-size metadata is missing or zero on some input MRC files; '
        f'the pre-binned bin{IMAGE_BIN} input contract is assumed and no recalibration '
        'is applied'
    )


# ---------------------------------------------------------------------------
# Validation / planning (no output is touched here)
# ---------------------------------------------------------------------------


def _plan_pair(key, proj_path, spa_path, angle, crop_size, center_slices):
    proj_shape, proj_dtype, proj_voxel = _mrc_header(proj_path)
    spa_shape, spa_dtype, spa_voxel = _mrc_header(spa_path)
    _check_dtype(proj_dtype, f'{key}: projection {proj_path}')
    _check_dtype(spa_dtype, f'{key}: SPA image {spa_path}')

    nz, height, width = _volume_shape(proj_shape, f'{key}: projection {proj_path}')
    spa_height, spa_width = _spa_frame_shape(spa_shape, f'{key}: SPA image {spa_path}')
    if (spa_height, spa_width) != (height, width):
        raise ValueError(
            f'{key}: frame mismatch, projection {proj_path.name} is '
            f'{height} x {width} but SPA {spa_path.name} is {spa_height} x {spa_width}; '
            'both sides must be pre-binned to the same scale and frame'
        )

    angle = float(angle)
    if not math.isfinite(angle):
        raise ValueError(f'{key}: non-finite tilt-axis angle')

    crop_h = crop_w = int(crop_size)
    oy, ox = _crop_origin((height, width), crop_h)
    z0, z1 = _center_bounds(nz, int(center_slices))

    return {
        'key': key,
        'proj_path': Path(proj_path),
        'spa_path': Path(spa_path),
        'proj_shape': proj_shape,
        'spa_shape': spa_shape,
        'raw_shape': (height, width),
        'crop_shape': (crop_h, crop_w),
        'offset': (oy, ox),
        'z0': z0,
        'z1': z1,
        'angle': angle,
        'voxel_note': _voxel_note(proj_voxel, spa_voxel),
    }


def _discover(tomogram_dir, spa_image_dir, mdoc_dir, crop_size, center_slices):
    """Return (plans, notes); every check is done before outputs are created."""
    try:
        proj_inputs = files_by_id(tomogram_dir, '.mrc')
        spa_inputs = files_by_id(spa_image_dir, '.mrc')
    except ValueError as exc:
        raise ValueError(f'Input pairing failed: {exc}') from exc
    if not proj_inputs:
        raise ValueError(f'No .mrc tomograms in {tomogram_dir}')
    if not spa_inputs:
        raise ValueError(f'No .mrc SPA images in {spa_image_dir}')

    proj_ids = set(proj_inputs)
    spa_ids = set(spa_inputs)
    if proj_ids != spa_ids:
        only_proj = ', '.join(sorted(proj_ids - spa_ids)) or '-'
        only_spa = ', '.join(sorted(spa_ids - proj_ids)) or '-'
        raise ValueError(
            f'Unpaired image IDs: only in {tomogram_dir}: {only_proj}; '
            f'only in {spa_image_dir}: {only_spa}'
        )

    ids = sorted(proj_ids)
    try:
        angles = tilt_angles(mdoc_dir, ids)
    except (OSError, ValueError) as exc:
        raise ValueError(f'MDOC pairing failed: {exc}') from exc

    plans = [
        _plan_pair(key, proj_inputs[key], spa_inputs[key], angles[key], crop_size, center_slices)
        for key in ids
    ]
    notes = []
    for plan in plans:
        note = plan['voxel_note']
        if note is not None and note not in notes:
            notes.append(note)
    return plans, notes


# ---------------------------------------------------------------------------
# Image processing (old scientific recipe, memory-bounded)
# ---------------------------------------------------------------------------


def _replace_bad_pixels(block, statistics):
    """Apply the old 6 x MAD + 3x3 median replacement to a (z, y, x) block.

    ``statistics`` holds the full-slice (median, MAD) of every slice, so the
    mask is identical to the old per-slice implementation while the block only
    carries the rows that are being projected.
    """
    med = np.asarray([item[0] for item in statistics], dtype=np.float32)[:, None, None]
    mad = np.asarray([item[1] for item in statistics], dtype=np.float32)[:, None, None]
    with np.errstate(invalid='ignore'):
        mask = np.abs(block - med) > (BAD_PIXEL_MAD * mad)
    mask &= mad > 1e-12
    if not mask.any():
        return block
    filtered = median_filter(
        block,
        size=(1, MEDIAN_FILTER_SIZE, MEDIAN_FILTER_SIZE),
        mode='reflect',
    )
    np.copyto(block, filtered, where=mask)
    return block


def _project_volume(data, z0, z1, key):
    """Median-project ``data[z0:z1]`` while copying one horizontal block at a time."""
    nz = z1 - z0
    height, width = int(data.shape[1]), int(data.shape[2])
    per_row_bytes = max(1, nz * width * 4)
    block_rows = max(1, min(height, MAX_BLOCK_BYTES // per_row_bytes))

    statistics = []
    if ENABLE_BAD_PIXEL_FILTER:
        for index in range(z0, z1):
            plane = np.asarray(data[index], dtype=np.float32)
            if plane.shape != (height, width):
                raise ValueError(f'{key}: unexpected slice shape {plane.shape} at Z {index}')
            _require_finite(plane, f'{key}: projection slice Z={index}')
            med = float(np.median(plane))
            mad = float(np.median(np.abs(plane - med)))
            statistics.append((med, mad))

    projection = np.empty((height, width), dtype=np.float32)
    for r0 in range(0, height, block_rows):
        r1 = min(height, r0 + block_rows)
        # One row of context on each side makes the 3x3 median filter identical
        # to filtering the full slice; only the block interior is kept.
        lo = max(0, r0 - 1)
        hi = min(height, r1 + 1)
        block = np.array(data[z0:z1, lo:hi, :], dtype=np.float32, copy=True, order='C')
        if not statistics:
            _require_finite(block, f'{key}: projection rows {r0}:{r1}')
        else:
            block = _replace_bad_pixels(block, statistics)
        start = r0 - lo
        projection[r0:r1] = np.median(block[:, start:start + (r1 - r0), :], axis=0)
    return projection


def _denoise(image, key):
    if not ENABLE_POST_DENOISE:
        return image
    method = str(POST_DENOISE_METHOD).strip().lower()
    image = np.ascontiguousarray(image, dtype=np.float32)
    if method == 'nlm':
        if denoise_nl_means is None:
            raise RuntimeError(
                f'{key}: scikit-image disappeared after the pre-run check; cannot denoise'
            )
        if NLM_H is None:
            if estimate_sigma is not None:
                sigma_est = float(estimate_sigma(image, channel_axis=None))
            else:
                sigma_est = float(np.std(image))
            h_value = 0.8 * sigma_est
        else:
            h_value = float(NLM_H)
        if not math.isfinite(h_value) or h_value < 0:
            raise ValueError(f'{key}: invalid NLM h value {h_value!r}')
        result = denoise_nl_means(
            image,
            h=h_value,
            patch_size=int(NLM_PATCH_SIZE),
            patch_distance=int(NLM_PATCH_DISTANCE),
            fast_mode=bool(NLM_FAST_MODE),
            channel_axis=None,
            preserve_range=True,
        )
        return np.ascontiguousarray(result, dtype=np.float32)
    if method == 'gaussian':
        sigma = float(POST_DENOISE_SIGMA)
        if not math.isfinite(sigma) or sigma < 0:
            raise ValueError(f'{key}: invalid gaussian sigma {sigma!r}')
        return np.ascontiguousarray(gaussian_filter(image, sigma=sigma), dtype=np.float32)
    raise ValueError(f'{key}: unknown POST_DENOISE_METHOD {POST_DENOISE_METHOD!r}')


def _read_spa(path, expected_shape):
    with mrcfile.mmap(str(path), mode='r', permissive=True) as mrc:
        data = mrc.data
        if data is None:
            raise ValueError(f'{path}: MRC contains no data')
        shape = tuple(int(v) for v in data.shape)
        _check_dtype(data.dtype, str(path))
        if len(shape) == 3:
            if shape[0] != 1:
                raise ValueError(
                    f'{path}: SPA MRC has {shape[0]} Z planes; expected a 2D image'
                )
            plane = np.array(data[0], dtype=np.float32, copy=True, order='C')
        elif len(shape) == 2:
            plane = np.array(data, dtype=np.float32, copy=True, order='C')
        else:
            raise ValueError(f'{path}: unsupported MRC shape {shape}')
    height, width = expected_shape
    if plane.shape != (height, width):
        raise ValueError(
            f'{path}: unexpected SPA frame {plane.shape}; expected {height} x {width}'
        )
    _require_finite(plane, f'SPA image {path}')
    return plane


def _write_mrc(path, image):
    require_unused(path)
    data = np.ascontiguousarray(image, dtype=np.float32)
    with mrcfile.new(str(path)) as mrc:
        mrc.set_data(data)


def _process_pair(plan, proj_out, spa_out):
    key = plan['key']
    z0, z1 = plan['z0'], plan['z1']
    crop_h, crop_w = plan['crop_shape']
    oy, ox = plan['offset']

    with mrcfile.mmap(str(plan['proj_path']), mode='r', permissive=True) as mrc:
        data = mrc.data
        if data is None:
            raise ValueError(f'{key}: projection MRC contains no data')
        shape = tuple(int(v) for v in data.shape)
        if shape != plan['proj_shape']:
            raise ValueError(
                f'{key}: projection shape changed from {plan["proj_shape"]} to {shape}'
            )
        projection = _project_volume(data, z0, z1, key)

    projection = _denoise(projection, key)
    _require_finite(projection, f'{key}: denoised projection')
    if rotate is None:
        raise RuntimeError('scipy is required for projection rotation')
    # Negative angle: the old sign convention, preserved verbatim.
    rotated = rotate(
        projection,
        -plan['angle'],
        reshape=False,
        order=1,
        mode='constant',
        cval=0.0,
    )
    if rotated.shape != (plan['raw_shape'][0], plan['raw_shape'][1]):
        raise ValueError(f'{key}: rotated projection has unexpected shape {rotated.shape}')
    if _crop_origin(rotated.shape, crop_h) != (oy, ox):
        raise ValueError(f'{key}: crop origin changed while processing')

    proj_crop = rotated[oy:oy + crop_h, ox:ox + crop_w]
    spa_image = _read_spa(plan['spa_path'], plan['raw_shape'])
    spa_crop = spa_image[oy:oy + crop_h, ox:ox + crop_w]

    if proj_crop.shape != (crop_h, crop_w) or spa_crop.shape != (crop_h, crop_w):
        raise ValueError(f'{key}: crop produced {proj_crop.shape} / {spa_crop.shape}')
    _require_finite(proj_crop, f'{key}: cropped projection')
    _require_finite(spa_crop, f'{key}: cropped SPA image')

    _write_mrc(proj_out, proj_crop)
    _write_mrc(spa_out, spa_crop)
    return proj_crop, spa_crop


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _output_names(key):
    return (
        f'{FILE_PREFIX}{key}_proj_crop.mrc',
        f'{FILE_PREFIX}{key}_spa_crop.mrc',
    )


def main(
    tomogram_dir=None,
    spa_image_dir=None,
    mdoc_dir=None,
    proj_dir=None,
    spa_crop_dir=None,
    geometry_path=None,
    center_slices=None,
    crop_size=None,
):
    """Run the strict projection/cropping step for every paired image.

    Paths default to the module attributes (and therefore to the current working
    directory when they are relative).  ``center_slices`` and ``crop_size``
    default to the module attributes as well; an explicit argument lets a test
    use another value without editing the module.
    """
    tomogram_dir = Path(TOMOGRAM_DIR if tomogram_dir is None else tomogram_dir)
    spa_image_dir = Path(SPA_IMAGE_DIR if spa_image_dir is None else spa_image_dir)
    mdoc_dir = Path(MDOC_DIR if mdoc_dir is None else mdoc_dir)
    proj_dir = Path(PROJ_DIR if proj_dir is None else proj_dir)
    spa_crop_dir = Path(SPA_CROP_DIR if spa_crop_dir is None else spa_crop_dir)
    geometry_path = Path(GEOMETRY_PATH if geometry_path is None else geometry_path)

    # Tests patch these globals; read them at call time, never bind defaults.
    center_slices = int(CENTER_SLICES if center_slices is None else center_slices)
    crop_size = int(CROP_SIZE if crop_size is None else crop_size)
    if center_slices < 1:
        raise ValueError(f'CENTER_SLICES must be positive, got {center_slices}')
    if crop_size < 1:
        raise ValueError(f'CROP_SIZE must be positive, got {crop_size}')

    if proj_dir.resolve() == spa_crop_dir.resolve():
        raise ValueError(f'PROJ_DIR and SPA_CROP_DIR must differ: {proj_dir}')
    if geometry_path.resolve() in (proj_dir.resolve(), spa_crop_dir.resolve()):
        raise ValueError(f'GEOMETRY_PATH must not be an output directory: {geometry_path}')
    if not geometry_path.parent.is_dir():
        raise FileNotFoundError(
            f'Geometry directory does not exist: {geometry_path.parent}'
        )

    # Fail fast and make sure nothing can be replaced, before reading inputs.
    require_unused(proj_dir, spa_crop_dir, geometry_path)

    _require_scipy(bool(ENABLE_BAD_PIXEL_FILTER))
    _require_denoise()

    plans, notes = _discover(
        tomogram_dir, spa_image_dir, mdoc_dir, crop_size, center_slices
    )
    for note in notes:
        print(note)
    print(
        f'[INFO] {len(plans)} image pair(s); central {center_slices} slices, '
        f'{crop_size} px crop, image bin {IMAGE_BIN}'
    )

    new_directory(proj_dir)
    new_directory(spa_crop_dir)

    records = {}
    total = len(plans)
    for index, plan in enumerate(plans, start=1):
        key = plan['key']
        proj_name, spa_name = _output_names(key)
        proj_out = proj_dir / proj_name
        spa_out = spa_crop_dir / spa_name
        z0, z1 = plan['z0'], plan['z1']
        oy, ox = plan['offset']
        print(
            f'[{index}/{total}] {key}: Z {z0}:{z1} ({z1 - z0} slices), '
            f'angle {plan["angle"]:+.3f} deg, crop {crop_size}x{crop_size} at '
            f'({oy}, {ox})'
        )
        _process_pair(plan, proj_out, spa_out)
        records[key] = {
            'proj': proj_name,
            'spa': spa_name,
            'raw_shape': [int(plan['raw_shape'][0]), int(plan['raw_shape'][1])],
            'crop_shape': [int(plan['crop_shape'][0]), int(plan['crop_shape'][1])],
            'offset': [int(oy), int(ox)],
            'tilt_axis_angle': float(plan['angle']),
            'proj_sha256': sha256(proj_out),
            'spa_sha256': sha256(spa_out),
        }

    geometry = {
        'schema': 1,
        'image_bin': int(IMAGE_BIN),
        'pairs': records,
    }
    write_json(geometry_path, geometry)
    print(
        f'[INFO] Wrote {len(records)} pair(s) to {proj_dir} and {spa_crop_dir}; '
        f'geometry: {geometry_path}'
    )
    return geometry


if __name__ == '__main__':
    main()
