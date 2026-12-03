#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""REG-03: Measure global and per-area shifts and rotations.

Inputs: ConvertStar/ and the cropped MRC pairs and geometry JSON from REG-02.
Writes: global and local CSV tables and a run manifest in Registration_results/.

Run from the registration work/ folder:
    python -B ../03_measure_transforms.py

Set QC_ENABLED = True to save overlays. For a manual overlay, rotate the
moving image first, then shift by (-ty, -tx) in (row, column) order.
"""

from __future__ import annotations

import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

try:
    from scipy.ndimage import gaussian_filter, rotate, shift
except Exception as exc:  # pragma: no cover - environment error
    raise RuntimeError(
        "scipy is required for scipy.ndimage.{rotate, shift, gaussian_filter}"
    ) from exc

# Make the sibling registration_common.py importable even when this file is
# loaded through importlib from a different working directory.
_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import registration_common as rc


# ---------------------------------------------------------------------------
# Shared names (root owns registration_common.py; these aliases are kept here
# so a test harness can point the script at a synthetic directory tree).
# ---------------------------------------------------------------------------

FILE_PREFIX = rc.FILE_PREFIX
IMAGE_BIN = int(rc.IMAGE_BIN)
STAR_BIN = int(rc.STAR_BIN)

CONVERT_DIR = Path(rc.CONVERT_DIR)
PROJ_DIR = Path(rc.PROJ_DIR)
SPA_CROP_DIR = Path(rc.SPA_CROP_DIR)
GEOMETRY_PATH = Path(rc.GEOMETRY_PATH)
RESULT_DIR = Path(rc.RESULT_DIR)

GLOBAL_NAME = rc.GLOBAL_NAME
LOCAL_NAME = rc.LOCAL_NAME
RESULT_MANIFEST_NAME = rc.RESULT_MANIFEST_NAME

GLOBAL_FIELDS = tuple(rc.GLOBAL_FIELDS)
LOCAL_FIELDS = tuple(rc.LOCAL_FIELDS)

GLOBAL_SCHEMA = tuple(GLOBAL_FIELDS)
LOCAL_SCHEMA = tuple(LOCAL_FIELDS)


# ---------------------------------------------------------------------------
# Tunables.  The defaults reproduce the published registration settings:
# global -6..+6 deg / 0.5 deg coarse then +/-2 deg / 0.1 deg fine; local
# +/-3 deg / 0.25 deg coarse then +/-1 deg / 0.05 deg fine; 512 px patches;
# local pass = score >= 0.010 and SPA non-empty fraction >= 0.25.
# ---------------------------------------------------------------------------

EPS = 1e-8

# Global search
APPLY_HANNING = True
APPLY_LOWPASS = True
LOWPASS_SIGMA = 5.0
COARSE_STEP = 0.5
COARSE_RANGE = 6.0          # degrees
REFINE_RANGE = 2.0          # degrees
REFINE_STEP = 0.1           # degrees
GLOBAL_MAX_RUNTIME = None   # seconds; None disables the global time guard
GLOBAL_MIN_SCORE = 0.0      # success requires score > this value
GLOBAL_REJECT_AT_SEARCH_LIMIT = False

# Local search
LOCAL_PATCH_SIZE = 512
LOCAL_HANNING = True
LOCAL_LOWPASS = True
LOCAL_LOWPASS_SIGMA = 5.0
LOCAL_COARSE_STEP = 0.25
LOCAL_COARSE_RANGE = 3.0    # degrees
LOCAL_REFINE_RANGE = 1.0    # degrees
LOCAL_REFINE_STEP = 0.05    # degrees
LOCAL_MAX_RUNTIME = 180.0   # seconds per patch; None disables the time guard
LOCAL_SCORE_THRESHOLD = 0.010
LOCAL_NON_EMPTY_THRESHOLD = 0.25

# Ellipse centre from per-tube centroids
ELLIPSE_MIN_TUBES = 5
ELLIPSE_MIN_COVERAGE_DEG = 120.0
ELLIPSE_MAX_COND = 1e12
ELLIPSE_MAX_CENTER_FACTOR = 10.0
ELLIPSE_MIN_AXIS_RATIO = 1e-2
ELLIPSE_NUMERIC_EPS = 1e-12

# Optional lightweight QC.  Off by default; never modifies input data.
QC_ENABLED = False
QC_MAX_DIM = 1200
QC_MAX_PAIRS = 0            # 0 = all successful pairs


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


class RegistrationError(RuntimeError):
    """Fatal input/result error (no result directory is published)."""


class ImageRejected(ValueError):
    """An image cannot be registered (shape, numeric type, zero signal)."""


class StarRejected(ValueError):
    """A STAR file cannot provide local patch centres."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _fmt_float(value, digits: int = 9) -> str:
    if value is None:
        return ""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(number):
        return ""
    return f"{number:.{digits}f}"


def _fmt_score(value) -> str:
    """Score with enough significant digits that a tiny positive value never
    rounds to an apparent zero (Step 4 rejects a successful row with score 0)."""
    if value is None:
        return ""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(number):
        return ""
    return f"{number:.12g}"


def _safe_reason(exc) -> str:
    text = f"{type(exc).__name__}: {exc}" if not isinstance(exc, str) else exc
    text = re.sub(r"[\r\n\t]+", " ", text).strip()
    return text[:300]


def _norm_name(value: str) -> str:
    return os.path.normcase(str(value)).casefold()


def _is_sha256(value) -> bool:
    return bool(re.fullmatch(r"[0-9a-fA-F]{64}", str(value or "")))


def _require_finite_image(image: np.ndarray, source: str) -> None:
    if not np.isfinite(image).all():
        raise ImageRejected(f"{source}: non-finite pixel value")


def _resolve_patch_size(patch_size=None) -> int:
    size = int(LOCAL_PATCH_SIZE if patch_size is None else patch_size)
    if size < 8 or size % 2:
        raise ValueError(f"LOCAL_PATCH_SIZE must be an even integer >= 8, got {size}")
    return size


def _angle_grid(center: float, radius: float, step: float) -> np.ndarray:
    center = float(center)
    radius = float(abs(radius))
    step = float(abs(step))
    if not math.isfinite(radius) or not math.isfinite(step) or step <= 0:
        raise ValueError("rotation step must be a positive finite number")
    count = int(round((2.0 * radius) / step))
    if count > 10000:
        raise ValueError(f"rotation grid too dense: {count + 1} angles")
    return center - radius + np.arange(count + 1, dtype=np.float64) * step


# ---------------------------------------------------------------------------
# Image reading / validation
# ---------------------------------------------------------------------------


def _read_mrc(path: Path) -> np.ndarray:
    import mrcfile

    with mrcfile.open(str(path), permissive=True) as handle:
        data = handle.data
        if data is None:
            raise ValueError(f"empty MRC data: {path}")
        array = np.array(data, copy=True)
    if array.ndim == 3:
        if array.shape[0] == 1:
            array = array[0]
        elif array.shape[-1] == 1:
            array = array[..., 0]
        else:
            raise ValueError(
                f"{path}: expected a 2D image, got MRC stack {array.shape}"
            )
    return array


def _read_raster(path: Path) -> np.ndarray:
    suffix = path.suffix.casefold()
    if suffix == ".npy":
        return np.load(str(path), allow_pickle=False)
    try:
        from PIL import Image

        with Image.open(str(path)) as image:
            array = np.asarray(image)
    except Exception:
        import matplotlib.pyplot as plt

        array = np.asarray(plt.imread(str(path)))
    return array


def _to_gray(array: np.ndarray, path: Path) -> np.ndarray:
    if array is None:
        raise ImageRejected(f"{path}: empty image")
    if array.dtype == bool or not np.issubdtype(array.dtype, np.number):
        raise ImageRejected(f"{path}: non-numeric image dtype {array.dtype}")
    if np.iscomplexobj(array):
        raise ImageRejected(f"{path}: complex image dtype")
    if array.ndim == 3:
        if array.shape[2] >= 3:
            rgb = array[..., :3].astype(np.float32)
            array = 0.2989 * rgb[..., 0] + 0.5870 * rgb[..., 1] + 0.1140 * rgb[..., 2]
        elif array.shape[2] == 1:
            array = array[..., 0]
        else:
            raise ImageRejected(f"{path}: unsupported image shape {array.shape}")
    if array.ndim != 2:
        raise ImageRejected(f"{path}: expected a 2D image, got shape {array.shape}")
    if array.size == 0:
        raise ImageRejected(f"{path}: empty image")
    try:
        array = np.ascontiguousarray(array, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ImageRejected(f"{path}: cannot convert to float32 ({exc})") from exc
    return array


def load_gray(path) -> np.ndarray:
    """Load one image as a 2D float32 array.

    A 3D MRC is accepted only when it is a single slice.  Silently taking the
    middle slice of a stack (the old behaviour) is deliberately not allowed.
    """
    path = Path(path)
    suffix = path.suffix.casefold()
    if suffix in (".mrc", ".mrcs"):
        array = _read_mrc(path)
    elif suffix in (".npy", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"):
        array = _read_raster(path)
    else:
        raise ImageRejected(f"{path}: unsupported image suffix {suffix!r}")
    return _to_gray(array, path)


def validate_image(image: np.ndarray, expected_shape, source) -> np.ndarray:
    """Strict shape / numeric / zero-signal gate for registration inputs."""
    if not isinstance(image, np.ndarray):
        raise ImageRejected(f"{source}: not a numpy image")
    expected = (int(expected_shape[0]), int(expected_shape[1]))
    if image.ndim != 2:
        raise ImageRejected(f"{source}: expected 2D image, got shape {image.shape}")
    if tuple(image.shape) != expected:
        raise ImageRejected(
            f"{source}: image shape {tuple(image.shape)} != geometry crop_shape {expected}"
        )
    if image.size == 0:
        raise ImageRejected(f"{source}: empty image")
    _require_finite_image(image, str(source))
    # A constant image (including an all-zero image) has no phase information.
    std = float(np.std(image.astype(np.float64), dtype=np.float64))
    if not math.isfinite(std) or std <= 0.0:
        raise ImageRejected(f"{source}: zero signal (constant image)")
    return np.ascontiguousarray(image, dtype=np.float32)


# ---------------------------------------------------------------------------
# Patch extraction
# ---------------------------------------------------------------------------


def extract_patch(image, center_x, center_y, patch_size=None):
    """Extract a fixed-size square patch centred at (x, y).

    The returned array always has shape ``(patch_size, patch_size)``.  Areas
    outside the image are filled with zero and reported via the third return
    value.  This fixes the old negative-index bug, where a patch wholly to the
    left of the image could silently have a wrong size (or pick up pixels from
    the opposite edge).

    Returns ``(patch, (x0, y0, x1, y1), out_of_bounds)``.  The actual patch
    centre in the same (cropped) frame is ``x0 + (size - 1) / 2,
    y0 + (size - 1) / 2``; ``run_local_for_image`` converts that to the
    uncropped bin4 frame for the CSV.
    """
    size = _resolve_patch_size(patch_size)
    image = np.asarray(image)
    if image.ndim != 2:
        raise ValueError("extract_patch expects a 2D image")
    height, width = image.shape
    # Pixel-grid centre of an even-sized patch is at (size - 1) / 2, not at
    # size / 2.  Using this offset makes the recorded patch centre exactly the
    # point about which FFT/rotate operates, and keeps Step 4's local rotation
    # centre consistent with the measured translation.
    centre_offset = (size - 1) / 2.0
    x0 = int(np.rint(float(center_x) - centre_offset))
    y0 = int(np.rint(float(center_y) - centre_offset))
    x1 = x0 + size
    y1 = y0 + size

    out_of_bounds = x0 < 0 or y0 < 0 or x1 > width or y1 > height
    patch = np.zeros((size, size), dtype=image.dtype)

    sx0 = max(0, x0)
    sy0 = max(0, y0)
    sx1 = min(width, x1)
    sy1 = min(height, y1)
    if sx1 > sx0 and sy1 > sy0:
        patch[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = image[sy0:sy1, sx0:sx1]
    return patch, (x0, y0, x1, y1), out_of_bounds


# ---------------------------------------------------------------------------
# FFT phase correlation
# ---------------------------------------------------------------------------


def preprocess_for_fft(
    image,
    apply_hanning=True,
    apply_lowpass=True,
    lowpass_sigma=None,
):
    """Gaussian low-pass (optional), mean subtraction and Hann window.

    The low-pass switch is explicit: local registration passes its own
    ``LOCAL_LOWPASS`` / ``LOCAL_LOWPASS_SIGMA`` values, so the local prefilter
    controls are actually effective (the old global flags silently overrode
    them).
    """
    proc = np.array(image, dtype=np.float32, copy=True)
    if apply_lowpass:
        sigma = float(LOWPASS_SIGMA if lowpass_sigma is None else lowpass_sigma)
        if sigma > 0.0:
            proc = gaussian_filter(proc, sigma=sigma).astype(np.float32, copy=False)
    mean = float(np.mean(proc, dtype=np.float64))
    if not math.isfinite(mean):
        raise ValueError("image mean is not finite")
    proc -= mean
    if apply_hanning:
        height, width = proc.shape
        window_y = np.hanning(height) if height > 1 else np.ones(1, dtype=np.float64)
        window_x = np.hanning(width) if width > 1 else np.ones(1, dtype=np.float64)
        window = np.outer(window_y, window_x).astype(np.float32)
        proc *= window
    return proc


def _phase_correlation_surface(fixed_proc: np.ndarray, moving_proc: np.ndarray) -> np.ndarray:
    """Return |ifft(F * conj(G))| without any extra normalization.

    The historical sign convention is preserved here.
    """
    fixed_fft = np.fft.fft2(fixed_proc)
    moving_fft = np.fft.fft2(moving_proc)
    cross = fixed_fft * np.conjugate(moving_fft)
    denom = np.abs(cross)
    denom[denom < EPS] = EPS
    cross /= denom
    return np.abs(np.fft.ifft2(cross))


def _signed_peak(index: int, length: int) -> int:
    # Original convention: values strictly above N/2 are negative.
    return index - length if index > length // 2 else index


def phase_correlation_shift_global(fixed_proc, moving_proc):
    """Integer translation correction (tx, ty) for moving -> fixed.

    ``fixed_proc`` / ``moving_proc`` must already be preprocessed.  The peak
    of ``F * conj(G)`` is an integer; ``tx``/``ty`` are the values consumed by
    ``apply_global_transform`` via ``shift((-ty, -tx))``.
    """
    surface = _phase_correlation_surface(fixed_proc, moving_proc)
    peak_y, peak_x = np.unravel_index(int(np.argmax(surface)), surface.shape)
    height, width = surface.shape
    sy = _signed_peak(int(peak_y), height)
    sx = _signed_peak(int(peak_x), width)
    return float(-sx), float(-sy), float(surface[peak_y, peak_x])


def _periodic_quadratic_offset(surface: np.ndarray, peak_y: int, peak_x: int, axis: int) -> float:
    """Three-point parabola offset, using FFT wrap-around neighbours.

    A peak at index 0 must use N-1 as its left neighbour and a peak at N-1 must
    use 0 as its right neighbour.  The old code skipped interpolation at those
    indices, which biased translations whose sub-pixel part crossed the FFT
    boundary.
    """
    size = int(surface.shape[axis])
    if size < 3:
        return 0.0
    if axis == 0:
        minus = float(surface[(peak_y - 1) % size, peak_x])
        center = float(surface[peak_y, peak_x])
        plus = float(surface[(peak_y + 1) % size, peak_x])
    else:
        minus = float(surface[peak_y, (peak_x - 1) % size])
        center = float(surface[peak_y, peak_x])
        plus = float(surface[peak_y, (peak_x + 1) % size])
    denominator = minus - 2.0 * center + plus
    if abs(denominator) < 1e-12:
        return 0.0
    offset = 0.5 * (minus - plus) / denominator
    if not math.isfinite(offset):
        return 0.0
    # A parabola fitted to the three samples must stay within the central bin.
    return float(np.clip(offset, -0.5, 0.5))


def phase_correlation_shift_local(fixed_proc, moving_proc):
    """Sub-pixel translation correction (tx, ty) for moving -> fixed.

    Integer peak, then periodic three-point interpolation on both axes.  The
    sign convention is identical to the global integer routine.
    """
    surface = _phase_correlation_surface(fixed_proc, moving_proc)
    peak_y, peak_x = np.unravel_index(int(np.argmax(surface)), surface.shape)
    height, width = surface.shape

    offset_y = _periodic_quadratic_offset(surface, int(peak_y), int(peak_x), 0)
    offset_x = _periodic_quadratic_offset(surface, int(peak_y), int(peak_x), 1)

    shift_y = float(peak_y) + offset_y
    shift_x = float(peak_x) + offset_x
    if shift_y > height / 2.0:
        shift_y -= height
    elif shift_y < -height / 2.0:
        shift_y += height
    if shift_x > width / 2.0:
        shift_x -= width
    elif shift_x < -width / 2.0:
        shift_x += width

    score = float(surface[peak_y, peak_x])
    return float(-shift_x), float(-shift_y), score


# ---------------------------------------------------------------------------
# Rotation + translation search
# ---------------------------------------------------------------------------


def estimate_rotation_translation_global(
    fixed,
    moving,
    coarse_step=None,
    coarse_range=None,
    refine_range=None,
    refine_step=None,
    max_run_time=None,
):
    """Global rigid search: coarse rotation, fine rotation, integer translation.

    Returns ``(angle, tx, ty, score, timed_out)``.  ``fixed`` is the SPA image
    and ``moving`` the projection image.
    """
    coarse_step = COARSE_STEP if coarse_step is None else coarse_step
    coarse_range = COARSE_RANGE if coarse_range is None else coarse_range
    refine_range = REFINE_RANGE if refine_range is None else refine_range
    refine_step = REFINE_STEP if refine_step is None else refine_step
    max_run_time = GLOBAL_MAX_RUNTIME if max_run_time is None else max_run_time

    fixed = np.asarray(fixed, dtype=np.float32)
    moving = np.asarray(moving, dtype=np.float32)
    if fixed.shape != moving.shape:
        raise ValueError(f"global images differ in shape: {fixed.shape} vs {moving.shape}")

    fixed_proc = preprocess_for_fft(
        fixed,
        apply_hanning=APPLY_HANNING,
        apply_lowpass=APPLY_LOWPASS,
        lowpass_sigma=LOWPASS_SIGMA,
    )
    best = {"angle": 0.0, "tx": 0.0, "ty": 0.0, "score": -math.inf}
    started = time.perf_counter()

    def timed_out() -> bool:
        if max_run_time is None:
            return False
        return (time.perf_counter() - started) > float(max_run_time)

    for angle in _angle_grid(0.0, coarse_range, coarse_step):
        if timed_out():
            return best["angle"], best["tx"], best["ty"], best["score"], True
        moving_rotated = rotate(
            moving, float(angle), reshape=False, order=1, mode="constant", cval=0.0
        )
        moving_proc = preprocess_for_fft(
            moving_rotated,
            apply_hanning=APPLY_HANNING,
            apply_lowpass=APPLY_LOWPASS,
            lowpass_sigma=LOWPASS_SIGMA,
        )
        tx, ty, score = phase_correlation_shift_global(fixed_proc, moving_proc)
        if score > best["score"]:
            best.update(angle=float(angle), tx=tx, ty=ty, score=score)

    for angle in _angle_grid(float(best["angle"]), refine_range, refine_step):
        if timed_out():
            return best["angle"], best["tx"], best["ty"], best["score"], True
        moving_rotated = rotate(
            moving, float(angle), reshape=False, order=1, mode="constant", cval=0.0
        )
        moving_proc = preprocess_for_fft(
            moving_rotated,
            apply_hanning=APPLY_HANNING,
            apply_lowpass=APPLY_LOWPASS,
            lowpass_sigma=LOWPASS_SIGMA,
        )
        tx, ty, score = phase_correlation_shift_global(fixed_proc, moving_proc)
        if score > best["score"]:
            best.update(angle=float(angle), tx=tx, ty=ty, score=score)

    return best["angle"], best["tx"], best["ty"], best["score"], False


def estimate_rotation_translation_local(
    fixed,
    moving,
    coarse_step=None,
    coarse_range=None,
    refine_range=None,
    refine_step=None,
    max_run_time=None,
    patch_hanning=None,
    patch_lowpass=None,
    patch_lowpass_sigma=None,
):
    """Local rigid search on a fixed-size patch.

    Returns ``(angle, tx, ty, score, timed_out)``.  The local prefilter flags
    and sigma are explicit and are used for every trial, not only for
    diagnostics.  A timeout is a failure for the caller even if a partial best
    value exists.
    """
    coarse_step = LOCAL_COARSE_STEP if coarse_step is None else coarse_step
    coarse_range = LOCAL_COARSE_RANGE if coarse_range is None else coarse_range
    refine_range = LOCAL_REFINE_RANGE if refine_range is None else refine_range
    refine_step = LOCAL_REFINE_STEP if refine_step is None else refine_step
    max_run_time = LOCAL_MAX_RUNTIME if max_run_time is None else max_run_time
    patch_hanning = LOCAL_HANNING if patch_hanning is None else patch_hanning
    patch_lowpass = LOCAL_LOWPASS if patch_lowpass is None else patch_lowpass
    patch_lowpass_sigma = (
        LOCAL_LOWPASS_SIGMA if patch_lowpass_sigma is None else patch_lowpass_sigma
    )

    fixed = np.asarray(fixed, dtype=np.float32)
    moving = np.asarray(moving, dtype=np.float32)
    if fixed.shape != moving.shape:
        raise ValueError(f"local patches differ in shape: {fixed.shape} vs {moving.shape}")

    fixed_proc = preprocess_for_fft(
        fixed,
        apply_hanning=bool(patch_hanning),
        apply_lowpass=bool(patch_lowpass),
        lowpass_sigma=patch_lowpass_sigma,
    )
    best = {"angle": 0.0, "tx": 0.0, "ty": 0.0, "score": -math.inf}
    started = time.perf_counter()

    def timed_out() -> bool:
        if max_run_time is None:
            return False
        return (time.perf_counter() - started) > float(max_run_time)

    for angle in _angle_grid(0.0, coarse_range, coarse_step):
        if timed_out():
            return best["angle"], best["tx"], best["ty"], best["score"], True
        moving_rotated = rotate(
            moving, float(angle), reshape=False, order=1, mode="constant", cval=0.0
        )
        moving_proc = preprocess_for_fft(
            moving_rotated,
            apply_hanning=bool(patch_hanning),
            apply_lowpass=bool(patch_lowpass),
            lowpass_sigma=patch_lowpass_sigma,
        )
        tx, ty, score = phase_correlation_shift_local(fixed_proc, moving_proc)
        if score > best["score"]:
            best.update(angle=float(angle), tx=tx, ty=ty, score=score)

    for angle in _angle_grid(float(best["angle"]), refine_range, refine_step):
        if timed_out():
            return best["angle"], best["tx"], best["ty"], best["score"], True
        moving_rotated = rotate(
            moving, float(angle), reshape=False, order=1, mode="constant", cval=0.0
        )
        moving_proc = preprocess_for_fft(
            moving_rotated,
            apply_hanning=bool(patch_hanning),
            apply_lowpass=bool(patch_lowpass),
            lowpass_sigma=patch_lowpass_sigma,
        )
        tx, ty, score = phase_correlation_shift_local(fixed_proc, moving_proc)
        if score > best["score"]:
            best.update(angle=float(angle), tx=tx, ty=ty, score=score)

    return best["angle"], best["tx"], best["ty"], best["score"], False


def apply_global_transform(image, angle, tx, ty):
    """Apply the historical transform: rotate(angle), then shift((-ty, -tx))."""
    angle = float(angle)
    tx = float(tx)
    ty = float(ty)
    rotated = (
        rotate(image, angle, reshape=False, order=1, mode="constant", cval=0.0)
        if angle != 0.0
        else image
    )
    if tx != 0.0 or ty != 0.0:
        return shift(rotated, (-ty, -tx), order=1, mode="constant", cval=0.0)
    return rotated


# ---------------------------------------------------------------------------
# Per-area centre: tube centroids + direct algebraic ellipse centre
# ---------------------------------------------------------------------------


def calculate_tube_centers(tube_particles):
    """Mean particle coordinate per (area_id, tube_id)."""
    tube_centers = {}
    for area_id, tubes in tube_particles.items():
        per_area = {}
        for tube_id, points in tubes.items():
            if not points:
                continue
            array = np.asarray(points, dtype=np.float64)
            if array.ndim != 2 or array.shape[1] != 2 or not np.isfinite(array).all():
                continue
            per_area[int(tube_id)] = (
                float(np.mean(array[:, 0])),
                float(np.mean(array[:, 1])),
            )
        if per_area:
            tube_centers[int(area_id)] = per_area
    return tube_centers


def _angular_coverage_deg(points: np.ndarray) -> float:
    if points.shape[0] < 3:
        return 0.0
    centre = np.mean(points, axis=0)
    angles = np.degrees(np.arctan2(points[:, 1] - centre[1], points[:, 0] - centre[0]))
    angles = np.sort(np.mod(angles, 360.0))
    gaps = np.diff(np.concatenate([angles, angles[:1] + 360.0]))
    if gaps.size == 0:
        return 0.0
    return float(360.0 - float(np.max(gaps)))


def _algebraic_ellipse_center(points: np.ndarray):
    """Direct algebraic conic fit for the ellipse centre.

    This keeps the original method (Fitzgibbon-style direct conic fit) and only
    adds numerical guards.  Points are centred and scaled by their RMS radius
    before the design matrix is formed, which improves the conditioning of the
    normal equations without changing the algebraic ellipse.  The centre is
    returned in the original coordinate frame.

    Fallback checks: finite scatter, condition number, positive conic
    eigenvalues, negative discriminant, positive definite quadratic part and a
    centre reasonably close to the point cloud.  Any failure raises ValueError
    so the caller can fall back to the area centroid.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("ellipse points must be an N x 2 array")
    if points.shape[0] < ELLIPSE_MIN_TUBES:
        raise ValueError("too few points for ellipse fit")
    if not np.isfinite(points).all():
        raise ValueError("non-finite ellipse point")

    mean = np.mean(points, axis=0)
    centred = points - mean
    scale = float(np.sqrt(np.mean(np.sum(centred * centred, axis=1))))
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("degenerate ellipse point cloud (zero scale)")
    q = centred / scale

    x = q[:, 0]
    y = q[:, 1]
    design = np.column_stack(
        [x * x, x * y, y * y, x, y, np.ones_like(x)]
    )
    scatter = design.T @ design
    if not np.isfinite(scatter).all():
        raise ValueError("non-finite ellipse normal matrix")
    condition = float(np.linalg.cond(scatter))
    if not math.isfinite(condition) or condition > ELLIPSE_MAX_COND:
        # Points exactly on a circle make the columns x^2, y^2 and 1 linearly
        # dependent, so the unregularized normal matrix is singular.  A tiny
        # relative ridge keeps the same algebraic ellipse but makes the system
        # solvable; if it is still ill-conditioned, fall back to the centroid.
        ridge = max(float(np.trace(scatter)) / 6.0 * 1e-10, 1e-15)
        scatter = scatter + ridge * np.eye(6, dtype=np.float64)
        condition = float(np.linalg.cond(scatter))
        if not math.isfinite(condition) or condition > ELLIPSE_MAX_COND:
            raise ValueError(f"ill-conditioned ellipse normal matrix (cond={condition:.3e})")

    constraint = np.zeros((6, 6), dtype=np.float64)
    constraint[0, 2] = constraint[2, 0] = 2.0
    constraint[1, 1] = -1.0
    try:
        eigenvalues, eigenvectors = np.linalg.eig(np.linalg.solve(scatter, constraint))
    except np.linalg.LinAlgError as exc:
        raise ValueError("singular ellipse scatter matrix") from exc

    best = None
    for value, vector in zip(eigenvalues, eigenvectors.T):
        if not np.isfinite(value):
            continue
        if abs(float(np.imag(value))) > 1e-8 * max(1.0, abs(float(np.real(value)))):
            continue
        if float(np.real(value)) <= 0.0:
            continue
        coefficients = np.real(vector)
        norm = float(np.linalg.norm(coefficients))
        if norm <= 0.0 or not math.isfinite(norm):
            continue
        coefficients = coefficients / norm
        a_coef, b_coef, c_coef, d_coef, e_coef, f_coef = (
            float(v) for v in coefficients
        )
        if not all(
            math.isfinite(v)
            for v in (a_coef, b_coef, c_coef, d_coef, e_coef, f_coef)
        ):
            continue
        quadratic_det = a_coef * c_coef - 0.25 * b_coef * b_coef
        if quadratic_det <= ELLIPSE_NUMERIC_EPS:
            continue
        denominator = b_coef * b_coef - 4.0 * a_coef * c_coef
        if denominator >= -ELLIPSE_NUMERIC_EPS:
            continue
        cx = (2.0 * c_coef * d_coef - b_coef * e_coef) / denominator
        cy = (2.0 * a_coef * e_coef - b_coef * d_coef) / denominator
        if not (math.isfinite(cx) and math.isfinite(cy)):
            continue
        centre_distance = math.hypot(cx, cy)
        if centre_distance > ELLIPSE_MAX_CENTER_FACTOR:
            continue
        f_at_centre = (
            a_coef * cx * cx
            + b_coef * cx * cy
            + c_coef * cy * cy
            + d_coef * cx
            + e_coef * cy
            + f_coef
        )
        if not math.isfinite(f_at_centre):
            continue
        # Reject near-degenerate conics (for example collinear tube centres):
        # both semi-axes must be real and the minor/major ratio must be sane.
        quadratic = np.array(
            [[a_coef, b_coef / 2.0], [b_coef / 2.0, c_coef]], dtype=np.float64
        )
        q_values = np.linalg.eigvalsh(quadratic)
        semi_sq = -f_at_centre / q_values
        if semi_sq[0] <= 0.0 or semi_sq[1] <= 0.0:
            continue
        axis_ratio = math.sqrt(float(np.min(semi_sq) / np.max(semi_sq)))
        if not math.isfinite(axis_ratio) or axis_ratio < ELLIPSE_MIN_AXIS_RATIO:
            continue
        if best is None or centre_distance < best[0]:
            best = (centre_distance, cx, cy)

    if best is None:
        raise ValueError("no valid ellipse centre in algebraic fit")
    _distance, scaled_cx, scaled_cy = best
    return float(mean[0] + scale * scaled_cx), float(mean[1] + scale * scaled_cy)


def estimate_cylindrical_center_from_tubes(
    tube_centers,
    area_all_points,
    min_points_for_ellipse=None,
    min_covered_deg_for_ellipse=None,
):
    """Estimate one in-plane centre per area.

    The ellipse is fitted to per-tube particle centroids when at least
    ``min_points_for_ellipse`` tubes and enough azimuthal coverage exist.
    Otherwise (or when the fit is numerically unusable) the mean of all
    particle coordinates in that area is used.  Both centres are in the
    uncropped bin4 coordinate frame, because the caller scales STAR
    coordinates before grouping.
    """
    min_points = int(
        ELLIPSE_MIN_TUBES if min_points_for_ellipse is None else min_points_for_ellipse
    )
    min_coverage = float(
        ELLIPSE_MIN_COVERAGE_DEG
        if min_covered_deg_for_ellipse is None
        else min_covered_deg_for_ellipse
    )

    centres = {}
    for area_id, tubes in tube_centers.items():
        tube_points = [
            (float(point[0]), float(point[1]))
            for point in tubes.values()
            if math.isfinite(float(point[0])) and math.isfinite(float(point[1]))
        ]
        all_points = np.asarray(area_all_points.get(area_id, []), dtype=np.float64)

        if all_points.size:
            if all_points.ndim != 2 or all_points.shape[1] != 2 or not np.isfinite(all_points).all():
                centres[int(area_id)] = (math.nan, math.nan, "none")
                continue
            centroid = (float(np.mean(all_points[:, 0])), float(np.mean(all_points[:, 1])))
        elif tube_points:
            array = np.asarray(tube_points, dtype=np.float64)
            centroid = (float(np.mean(array[:, 0])), float(np.mean(array[:, 1])))
        else:
            centres[int(area_id)] = (math.nan, math.nan, "none")
            continue

        if len(tube_points) < min_points:
            centres[int(area_id)] = (centroid[0], centroid[1], "centroid")
            continue

        array = np.asarray(tube_points, dtype=np.float64)
        if _angular_coverage_deg(array) < min_coverage:
            centres[int(area_id)] = (centroid[0], centroid[1], "centroid")
            continue

        try:
            ellipse_cx, ellipse_cy = _algebraic_ellipse_center(array)
        except Exception:
            centres[int(area_id)] = (centroid[0], centroid[1], "centroid")
            continue
        if not (math.isfinite(ellipse_cx) and math.isfinite(ellipse_cy)):
            centres[int(area_id)] = (centroid[0], centroid[1], "centroid")
            continue
        centres[int(area_id)] = (float(ellipse_cx), float(ellipse_cy), "ellipse")
    return centres


# ---------------------------------------------------------------------------
# STAR / area handling
# ---------------------------------------------------------------------------

_X_COLUMNS = ("_rlnCoordinateX", "rlnCoordinateX", "CoordinateX")
_Y_COLUMNS = ("_rlnCoordinateY", "rlnCoordinateY", "CoordinateY")
_AREA_COLUMNS = (
    "_rlnAreaId",
    "_rlnAreaID",
    "rlnAreaId",
    "rlnAreaID",
    "AreaId",
    "AreaID",
    "area_id",
    "area",
)
_TUBE_COLUMNS = (
    "_rlnHelicalTubeID",
    "rlnHelicalTubeID",
    "HelicalTubeID",
    "tube_id",
    "tube",
)


def _find_column(frame, candidates):
    columns = {str(column): column for column in frame.columns}
    for candidate in candidates:
        if candidate in columns:
            return columns[candidate]
    folded = {str(column).casefold(): column for column in frame.columns}
    for candidate in candidates:
        if candidate.casefold() in folded:
            return folded[candidate.casefold()]
    return None


def _integer_column(frame, column, source: str) -> np.ndarray:
    try:
        values = rc.require_finite(frame, [column], source)[:, 0]
    except ValueError:
        raise
    rounded = np.rint(values)
    if not np.allclose(values, rounded, rtol=0.0, atol=1e-9):
        raise StarRejected(f"{source}: non-integer values in {column}")
    return rounded.astype(np.int64)


def read_area_particles(star_path, image_bin=None, star_bin=None):
    """Read one ConvertStar file and group particles by (AreaId, HelicalTubeID).

    ``scipy``/STAR details are handled by ``registration_common.read_particles``
    so an optics-first multi-block STAR is read from its ``data_particles``
    block and never from the first table in the file.
    """
    star_path = Path(star_path)
    image_bin = int(IMAGE_BIN if image_bin is None else image_bin)
    star_bin = int(STAR_BIN if star_bin is None else star_bin)
    if image_bin <= 0 or star_bin <= 0:
        raise StarRejected(f"{star_path}: invalid binning image={image_bin} star={star_bin}")

    result = rc.read_particles(star_path)
    if isinstance(result, tuple) and len(result) == 2:
        _original, frame = result
    else:
        frame = result
    if frame is None or len(frame) == 0:
        raise StarRejected(f"{star_path}: empty particle table")

    x_column = _find_column(frame, _X_COLUMNS)
    y_column = _find_column(frame, _Y_COLUMNS)
    if x_column is None or y_column is None:
        raise StarRejected(f"{star_path}: missing rlnCoordinateX/Y")

    # require_finite is strict: one non-finite coordinate rejects the STAR for
    # local registration (Step 4 then uses the global transform for this image).
    try:
        xy = rc.require_finite(frame, [x_column, y_column], str(star_path))
    except ValueError as exc:
        raise StarRejected(str(exc)) from exc
    x_all = xy[:, 0]
    y_all = xy[:, 1]

    area_column = _find_column(frame, _AREA_COLUMNS)
    if area_column is None:
        # Without an AreaId there is no basis for a per-area local
        # registration.  Do not invent a synthetic area 0: the image keeps its
        # global row and Step 4 falls back to that global transform.
        raise StarRejected(f"{star_path}: missing AreaId column")
    area_all = _integer_column(frame, area_column, str(star_path))

    tube_column = _find_column(frame, _TUBE_COLUMNS)
    if tube_column is None:
        tube_all = np.zeros(frame.shape[0], dtype=np.int64)
    else:
        tube_all = _integer_column(frame, tube_column, str(star_path))

    scale = float(star_bin) / float(image_bin)
    x_all = x_all * scale
    y_all = y_all * scale

    # Negative AreaId values are sentinels for "not assigned to an area"
    # (tests use AreaId=-1).  They are excluded from local registration; the
    # image still has its global row and its ConvertStar hash, so Step 4 falls
    # back to the global transform for those particles.  A STAR consisting only
    # of such rows produces no local rows.
    valid_area = area_all >= 0
    if not bool(np.any(valid_area)):
        raise StarRejected(f"{star_path}: no non-negative AreaId")
    if not bool(np.all(valid_area)):
        x_all = x_all[valid_area]
        y_all = y_all[valid_area]
        area_all = area_all[valid_area]
        tube_all = tube_all[valid_area]

    tube_particles = {}
    area_all_points = {}
    for x, y, area_id, tube_id in zip(x_all, y_all, area_all, tube_all):
        area_key = int(area_id)
        tube_key = int(tube_id)
        point = (float(x), float(y))
        tube_particles.setdefault(area_key, {}).setdefault(tube_key, []).append(point)
        area_all_points.setdefault(area_key, []).append(point)

    if not tube_particles:
        raise StarRejected(f"{star_path}: no finite particle coordinates")
    return tube_particles, area_all_points


# ---------------------------------------------------------------------------
# Strict geometry and pair handling
# ---------------------------------------------------------------------------


def validate_geometry_pairs(geometry):
    """Add checks that are specific to one-to-one registration pairing.

    ``registration_common.load_geometry`` already checks the schema, file
    names, integer crop metadata and image SHA-256 values.  Here we reject
    duplicate projection/SPA names, which would make a pair ambiguous.
    """
    pairs = geometry["pairs"]
    proj_counts = {}
    spa_counts = {}
    for record in pairs.values():
        proj_counts[_norm_name(record["proj"])] = proj_counts.get(_norm_name(record["proj"]), 0) + 1
        spa_counts[_norm_name(record["spa"])] = spa_counts.get(_norm_name(record["spa"]), 0) + 1

    validated = {}
    for image_id in sorted(pairs):
        record = pairs[image_id]
        duplicate_reasons = []
        if proj_counts[_norm_name(record["proj"])] > 1:
            duplicate_reasons.append("duplicate_proj")
        if spa_counts[_norm_name(record["spa"])] > 1:
            duplicate_reasons.append("duplicate_spa")
        validated[image_id] = {
            "proj": str(record["proj"]),
            "spa": str(record["spa"]),
            "raw_shape": (int(record["raw_shape"][0]), int(record["raw_shape"][1])),
            "crop_shape": (int(record["crop_shape"][0]), int(record["crop_shape"][1])),
            "offset": (int(record["offset"][0]), int(record["offset"][1])),
            "tilt_axis_angle": float(record["tilt_axis_angle"]),
            "proj_sha256": str(record["proj_sha256"]).casefold(),
            "spa_sha256": str(record["spa_sha256"]).casefold(),
            "duplicate_reasons": duplicate_reasons,
        }
    return validated


def index_convert_stars():
    """Return {image_id: Path} for ConvertStar, or {} when the folder is absent.

    Every existing, ID-matching STAR is hashed for the manifest, even if the
    image yields no valid area or no local row.  A duplicate/unparseable STAR
    ID is a strict pairing error and is not silently resolved.
    """
    try:
        return rc.files_by_id(Path(CONVERT_DIR), ".star")
    except FileNotFoundError:
        print(f"[WARN] ConvertStar directory not found: `{CONVERT_DIR}`; local table will be empty")
        return {}
    except ValueError as exc:
        raise RegistrationError(f"Strict ConvertStar pairing failed: {exc}") from exc


def hash_convert_stars(star_paths):
    hashes = {}
    for image_id in sorted(star_paths):
        path = Path(star_paths[image_id])
        try:
            hashes[image_id] = rc.sha256(path)
        except OSError as exc:
            raise RegistrationError(f"Cannot hash ConvertStar `{path}`: {exc}") from exc
    return hashes


# ---------------------------------------------------------------------------
# Row builders
# ---------------------------------------------------------------------------


def _global_row(
    image_id,
    proj,
    spa,
    angle=None,
    tx=None,
    ty=None,
    score=None,
    success=False,
    reason="",
):
    return {
        "image_id": str(image_id),
        "proj": str(proj),
        "spa": str(spa),
        "angle_deg": _fmt_float(angle),
        "tx_px": _fmt_float(tx),
        "ty_px": _fmt_float(ty),
        "score": _fmt_score(score),
        "success": bool(success),
        "reason": str(reason),
    }


def _local_row(
    image_id,
    proj_name,
    spa_name,
    area_id,
    center_x,
    center_y,
    center_method,
    angle=None,
    tx=None,
    ty=None,
    score=None,
    success=False,
    reason="",
):
    return {
        "image_id": str(image_id),
        "proj_name": str(proj_name),
        "spa_name": str(spa_name),
        "area_id": int(area_id),
        "center_x": _fmt_float(center_x),
        "center_y": _fmt_float(center_y),
        "center_method": str(center_method),
        "local_angle": _fmt_float(angle),
        "local_tx": _fmt_float(tx),
        "local_ty": _fmt_float(ty),
        "local_score": _fmt_score(score),
        "success": bool(success),
        "reason": str(reason),
    }


# ---------------------------------------------------------------------------
# Local registration for one image
# ---------------------------------------------------------------------------


def _patch_nonempty_ratio(patch) -> float:
    array = np.asarray(patch)
    if array.size == 0:
        return 0.0
    return float(np.count_nonzero(array)) / float(array.size)


def _patch_has_signal(patch) -> bool:
    array = np.asarray(patch)
    if array.ndim != 2 or array.size == 0:
        return False
    if not np.isfinite(array).all():
        return False
    std = float(np.std(array.astype(np.float64), dtype=np.float64))
    return math.isfinite(std) and std > 0.0


def run_local_for_image(
    image_id,
    record,
    proj_image,
    spa_image,
    global_angle,
    global_tx,
    global_ty,
    star_paths,
    patch_size=None,
):
    """Register every valid area of one image against its globally aligned proj.

    Returns ``(rows, note)``.  No rows are fabricated when the image has no
    ConvertStar or no valid area.
    """
    rows = []
    patch_size = _resolve_patch_size(patch_size)
    star_path = star_paths.get(str(image_id))
    if star_path is None:
        return rows, "no_matching_convertstar"

    try:
        tube_particles, area_all_points = read_area_particles(star_path)
    except Exception as exc:
        return rows, f"star_rejected: {_safe_reason(exc)}"

    tube_centers = calculate_tube_centers(tube_particles)
    if not tube_centers:
        return rows, "no_tubes"
    centres = estimate_cylindrical_center_from_tubes(tube_centers, area_all_points)
    if not centres:
        return rows, "no_centres"

    raw_height, raw_width = record["raw_shape"]
    offset_y, offset_x = record["offset"]
    proj_global = apply_global_transform(proj_image, global_angle, global_tx, global_ty)

    valid_areas = 0
    patch_centre_offset = (patch_size - 1) / 2.0
    for area_id in sorted(centres):
        center_x, center_y, center_method = centres[area_id]
        if center_method == "none":
            continue
        if not (math.isfinite(center_x) and math.isfinite(center_y)):
            continue
        if not (0.0 <= center_x < float(raw_width) and 0.0 <= center_y < float(raw_height)):
            # A centre outside the full frame cannot come from a valid
            # particle group; do not invent a local row for it.
            continue
        valid_areas += 1

        # The estimated centre only selects the integer window.  The patch is
        # a discrete pixel grid; the FFT/rotate centre of that grid is
        #   x0 + (patch_size - 1) / 2
        # in the cropped image.  The local CSV must record that actual centre
        # (plus the real integer crop offset) in the uncropped full-frame bin4
        # frame, because Step 4 rotates the local correction about this point.
        crop_x = float(center_x) - float(offset_x)
        crop_y = float(center_y) - float(offset_y)

        patch_spa, bbox, out_of_bounds = extract_patch(
            spa_image, crop_x, crop_y, patch_size
        )
        patch_center_x = float(bbox[0]) + patch_centre_offset + float(offset_x)
        patch_center_y = float(bbox[1]) + patch_centre_offset + float(offset_y)
        if out_of_bounds:
            rows.append(
                _local_row(
                    image_id,
                    record["proj"],
                    record["spa"],
                    area_id,
                    patch_center_x,
                    patch_center_y,
                    center_method,
                    success=False,
                    reason=f"patch_out_of_bounds{bbox}",
                )
            )
            continue

        patch_proj, _, proj_out_of_bounds = extract_patch(
            proj_global, crop_x, crop_y, patch_size
        )
        if proj_out_of_bounds or not _patch_has_signal(patch_spa) or not _patch_has_signal(patch_proj):
            rows.append(
                _local_row(
                    image_id,
                    record["proj"],
                    record["spa"],
                    area_id,
                    patch_center_x,
                    patch_center_y,
                    center_method,
                    success=False,
                    reason="local_zero_signal",
                )
            )
            continue

        try:
            angle, tx, ty, score, timed_out = estimate_rotation_translation_local(
                patch_spa,
                patch_proj,
                coarse_step=LOCAL_COARSE_STEP,
                coarse_range=LOCAL_COARSE_RANGE,
                refine_range=LOCAL_REFINE_RANGE,
                refine_step=LOCAL_REFINE_STEP,
                max_run_time=LOCAL_MAX_RUNTIME,
                patch_hanning=LOCAL_HANNING,
                patch_lowpass=LOCAL_LOWPASS,
                patch_lowpass_sigma=LOCAL_LOWPASS_SIGMA,
            )
        except Exception as exc:
            rows.append(
                _local_row(
                    image_id,
                    record["proj"],
                    record["spa"],
                    area_id,
                    patch_center_x,
                    patch_center_y,
                    center_method,
                    success=False,
                    reason=f"local_error: {_safe_reason(exc)}",
                )
            )
            continue

        finite_result = all(
            math.isfinite(float(value)) for value in (angle, tx, ty, score)
        )
        nonempty_ratio = _patch_nonempty_ratio(patch_spa)

        if timed_out:
            rows.append(
                _local_row(
                    image_id,
                    record["proj"],
                    record["spa"],
                    area_id,
                    patch_center_x,
                    patch_center_y,
                    center_method,
                    angle=angle if finite_result else None,
                    tx=tx if finite_result else None,
                    ty=ty if finite_result else None,
                    score=score if finite_result else None,
                    success=False,
                    reason="local_timeout",
                )
            )
            continue

        if not finite_result:
            rows.append(
                _local_row(
                    image_id,
                    record["proj"],
                    record["spa"],
                    area_id,
                    patch_center_x,
                    patch_center_y,
                    center_method,
                    success=False,
                    reason="local_nonfinite",
                )
            )
            continue

        if score < float(LOCAL_SCORE_THRESHOLD):
            rows.append(
                _local_row(
                    image_id,
                    record["proj"],
                    record["spa"],
                    area_id,
                    patch_center_x,
                    patch_center_y,
                    center_method,
                    angle=angle,
                    tx=tx,
                    ty=ty,
                    score=score,
                    success=False,
                    reason="local_low_score",
                )
            )
            continue

        if nonempty_ratio < float(LOCAL_NON_EMPTY_THRESHOLD):
            rows.append(
                _local_row(
                    image_id,
                    record["proj"],
                    record["spa"],
                    area_id,
                    patch_center_x,
                    patch_center_y,
                    center_method,
                    angle=angle,
                    tx=tx,
                    ty=ty,
                    score=score,
                    success=False,
                    reason="local_low_signal",
                )
            )
            continue

        rows.append(
            _local_row(
                image_id,
                record["proj"],
                record["spa"],
                area_id,
                patch_center_x,
                patch_center_y,
                center_method,
                angle=angle,
                tx=tx,
                ty=ty,
                score=score,
                success=True,
                reason="ok",
            )
        )

    if valid_areas == 0:
        return rows, "no_valid_area"
    return rows, "ok"


# ---------------------------------------------------------------------------
# Whole run
# ---------------------------------------------------------------------------


def _global_failure(
    image_id,
    record,
    reason,
):
    return _global_row(image_id, record["proj"], record["spa"], success=False, reason=reason)


def run_registration(geometry):
    """Compute every global/local row in memory.  Does not write any result."""
    validated = validate_geometry_pairs(geometry)
    star_paths = index_convert_stars()
    star_hashes = hash_convert_stars(star_paths)

    global_rows = []
    local_rows = []
    local_notes = {}

    total = len(validated)
    for index, image_id in enumerate(sorted(validated), start=1):
        record = validated[image_id]
        proj_name = record["proj"]
        spa_name = record["spa"]

        if record["duplicate_reasons"]:
            global_rows.append(
                _global_failure(image_id, record, "+".join(record["duplicate_reasons"]))
            )
            local_notes[image_id] = "ambiguous_pair"
            print(f"[WARN] ({index}/{total}) {image_id}: ambiguous pair {record['duplicate_reasons']}")
            continue

        proj_path = Path(PROJ_DIR) / proj_name
        spa_path = Path(SPA_CROP_DIR) / spa_name

        try:
            if not proj_path.is_file():
                raise FileNotFoundError(str(proj_path))
            if not spa_path.is_file():
                raise FileNotFoundError(str(spa_path))
            proj_sha = rc.sha256(proj_path)
            spa_sha = rc.sha256(spa_path)
        except Exception as exc:
            global_rows.append(_global_failure(image_id, record, f"input_error: {_safe_reason(exc)}"))
            local_notes[image_id] = "input_error"
            print(f"[WARN] ({index}/{total}) {image_id}: {_safe_reason(exc)}")
            continue

        if proj_sha.casefold() != record["proj_sha256"]:
            global_rows.append(_global_failure(image_id, record, "proj_sha_mismatch"))
            local_notes[image_id] = "proj_sha_mismatch"
            print(f"[WARN] ({index}/{total}) {image_id}: projection SHA-256 mismatch")
            continue
        if spa_sha.casefold() != record["spa_sha256"]:
            global_rows.append(_global_failure(image_id, record, "spa_sha_mismatch"))
            local_notes[image_id] = "spa_sha_mismatch"
            print(f"[WARN] ({index}/{total}) {image_id}: SPA SHA-256 mismatch")
            continue

        try:
            proj_image = load_gray(proj_path)
            spa_image = load_gray(spa_path)
            proj_image = validate_image(proj_image, record["crop_shape"], str(proj_path))
            spa_image = validate_image(spa_image, record["crop_shape"], str(spa_path))
        except ImageRejected as exc:
            global_rows.append(_global_failure(image_id, record, f"image_rejected: {_safe_reason(exc)}"))
            local_notes[image_id] = "image_rejected"
            print(f"[WARN] ({index}/{total}) {image_id}: {_safe_reason(exc)}")
            continue
        except Exception as exc:
            global_rows.append(_global_failure(image_id, record, f"image_error: {_safe_reason(exc)}"))
            local_notes[image_id] = "image_error"
            print(f"[WARN] ({index}/{total}) {image_id}: {_safe_reason(exc)}")
            continue

        if proj_image.shape != spa_image.shape:
            global_rows.append(_global_failure(image_id, record, "image_shape_mismatch"))
            local_notes[image_id] = "image_shape_mismatch"
            print(f"[WARN] ({index}/{total}) {image_id}: proj/SPA shapes differ")
            continue

        try:
            angle, tx, ty, score, timed_out = estimate_rotation_translation_global(
                spa_image,
                proj_image,
                coarse_step=COARSE_STEP,
                coarse_range=COARSE_RANGE,
                refine_range=REFINE_RANGE,
                refine_step=REFINE_STEP,
                max_run_time=GLOBAL_MAX_RUNTIME,
            )
        except Exception as exc:
            global_rows.append(_global_failure(image_id, record, f"global_error: {_safe_reason(exc)}"))
            local_notes[image_id] = "global_error"
            print(f"[WARN] ({index}/{total}) {image_id}: global error: {_safe_reason(exc)}")
            continue

        finite_result = all(
            math.isfinite(float(value)) for value in (angle, tx, ty, score)
        )
        if timed_out:
            global_rows.append(_global_failure(image_id, record, "global_timeout"))
            local_notes[image_id] = "global_timeout"
            print(f"[WARN] ({index}/{total}) {image_id}: global search timeout")
            continue
        if not finite_result:
            global_rows.append(_global_failure(image_id, record, "global_nonfinite"))
            local_notes[image_id] = "global_nonfinite"
            print(f"[WARN] ({index}/{total}) {image_id}: global result is non-finite")
            continue
        if score <= float(GLOBAL_MIN_SCORE):
            global_rows.append(_global_failure(image_id, record, "global_low_score"))
            local_notes[image_id] = "global_low_score"
            print(f"[WARN] ({index}/{total}) {image_id}: global score {score:.6f} <= {GLOBAL_MIN_SCORE}")
            continue

        at_limit = (
            abs(abs(float(angle)) - float(abs(COARSE_RANGE))) <= 1e-9
            or abs(abs(float(angle)) - float(abs(COARSE_RANGE) + abs(REFINE_RANGE))) <= 1e-9
        )
        if GLOBAL_REJECT_AT_SEARCH_LIMIT and at_limit:
            global_rows.append(_global_failure(image_id, record, "global_angle_at_search_limit"))
            local_notes[image_id] = "global_angle_at_search_limit"
            print(f"[WARN] ({index}/{total}) {image_id}: global angle at search limit")
            continue

        global_rows.append(
            _global_row(
                image_id,
                proj_name,
                spa_name,
                angle=angle,
                tx=tx,
                ty=ty,
                score=score,
                success=True,
                reason="ok",
            )
        )

        # Local registration uses only this run's in-memory global result.  It
        # never reads a CSV and never uses a failed/blank global transform.
        try:
            rows, note = run_local_for_image(
                image_id,
                record,
                proj_image,
                spa_image,
                angle,
                tx,
                ty,
                star_paths,
                patch_size=LOCAL_PATCH_SIZE,
            )
        except Exception as exc:
            rows = []
            note = f"local_error: {_safe_reason(exc)}"
            print(f"[WARN] ({index}/{total}) {image_id}: local error: {_safe_reason(exc)}")
        local_rows.extend(rows)
        local_notes[image_id] = note

        successful_local = sum(1 for row in rows if row["success"])
        print(
            f"[INFO] ({index}/{total}) {image_id}: global angle={angle:.3f} deg, "
            f"tx={tx:.2f}, ty={ty:.2f}, score={score:.4f}; "
            f"local {successful_local}/{len(rows)} ok ({note})"
        )

    counts = {
        "geometry_pairs": total,
        "global_rows": len(global_rows),
        "global_success": sum(1 for row in global_rows if row["success"]),
        "local_rows": len(local_rows),
        "local_success": sum(1 for row in local_rows if row["success"]),
        "convertstar_hashed": len(star_hashes),
    }
    return global_rows, local_rows, star_hashes, counts, local_notes


# ---------------------------------------------------------------------------
# Manifest and optional QC
# ---------------------------------------------------------------------------


def _settings_snapshot():
    return {
        "file_prefix": FILE_PREFIX,
        "image_bin": IMAGE_BIN,
        "star_bin": STAR_BIN,
        "global": {
            "hanning": bool(APPLY_HANNING),
            "lowpass": bool(APPLY_LOWPASS),
            "lowpass_sigma": float(LOWPASS_SIGMA),
            "coarse_step_deg": float(COARSE_STEP),
            "coarse_range_deg": float(COARSE_RANGE),
            "refine_range_deg": float(REFINE_RANGE),
            "refine_step_deg": float(REFINE_STEP),
            "max_runtime_s": None if GLOBAL_MAX_RUNTIME is None else float(GLOBAL_MAX_RUNTIME),
            "min_score": float(GLOBAL_MIN_SCORE),
            "reject_at_search_limit": bool(GLOBAL_REJECT_AT_SEARCH_LIMIT),
            "translation": "integer",
        },
        "local": {
            "patch_size": int(LOCAL_PATCH_SIZE),
            "hanning": bool(LOCAL_HANNING),
            "lowpass": bool(LOCAL_LOWPASS),
            "lowpass_sigma": float(LOCAL_LOWPASS_SIGMA),
            "coarse_step_deg": float(LOCAL_COARSE_STEP),
            "coarse_range_deg": float(LOCAL_COARSE_RANGE),
            "refine_range_deg": float(LOCAL_REFINE_RANGE),
            "refine_step_deg": float(LOCAL_REFINE_STEP),
            "max_runtime_s": None if LOCAL_MAX_RUNTIME is None else float(LOCAL_MAX_RUNTIME),
            "score_threshold": float(LOCAL_SCORE_THRESHOLD),
            "non_empty_threshold": float(LOCAL_NON_EMPTY_THRESHOLD),
            "subpixel": "periodic three-point parabola",
        },
        "ellipse": {
            "min_tubes": int(ELLIPSE_MIN_TUBES),
            "min_coverage_deg": float(ELLIPSE_MIN_COVERAGE_DEG),
            "centre_fit": "direct algebraic conic (centred/scaled)",
            "max_condition": float(ELLIPSE_MAX_COND),
            "max_centre_offset_rms": float(ELLIPSE_MAX_CENTER_FACTOR),
            "min_axis_ratio": float(ELLIPSE_MIN_AXIS_RATIO),
        },
        "qc_enabled": bool(QC_ENABLED),
    }


def _build_manifest(
    geometry_path,
    geometry_sha256,
    global_path,
    local_path,
    star_hashes,
    counts,
):
    return {
        "schema": 1,
        "image_bin": IMAGE_BIN,
        "star_bin": STAR_BIN,
        "geometry_sha256": geometry_sha256,
        "global_sha256": rc.sha256(global_path),
        "local_sha256": rc.sha256(local_path),
        "star_sha256": {str(key): str(value) for key, value in sorted(star_hashes.items())},
        "settings": _settings_snapshot(),
        "counts": {str(key): int(value) for key, value in counts.items()},
        "geometry_path": str(geometry_path),
        "generated_utc": _utc_now(),
        "script": "03_measure_transforms.py",
    }


def _display_norm(image):
    array = np.asarray(image, dtype=np.float64)
    if array.size == 0:
        return array
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return np.zeros_like(array, dtype=np.float64)
    low, high = np.percentile(finite, [1.0, 99.0])
    if not (math.isfinite(low) and math.isfinite(high)) or high <= low:
        low = float(np.min(finite))
        high = float(np.max(finite))
    if high <= low:
        return np.zeros_like(array, dtype=np.float64)
    return np.clip((array - low) / (high - low), 0.0, 1.0)


def write_qc_overlays(geometry, global_rows, result_dir):
    """Optional three-panel QC: SPA, aligned proj, two-colour overlay.

    Disabled by default.  It only reads the inputs and writes new PNGs under
    ``result_dir/qc``; nothing in the input tree is modified.
    """
    if not QC_ENABLED:
        return
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[WARN] QC requested but matplotlib is unavailable: {_safe_reason(exc)}")
        return

    validated = validate_geometry_pairs(geometry)
    qc_dir = Path(result_dir) / "qc"
    qc_dir.mkdir(parents=True, exist_ok=False)
    written = 0
    for row in global_rows:
        if not row["success"]:
            continue
        if QC_MAX_PAIRS and written >= int(QC_MAX_PAIRS):
            break
        image_id = str(row["image_id"])
        record = validated.get(image_id)
        if record is None:
            continue
        proj_path = Path(PROJ_DIR) / record["proj"]
        spa_path = Path(SPA_CROP_DIR) / record["spa"]
        try:
            proj_image = load_gray(proj_path)
            spa_image = load_gray(spa_path)
            angle = float(row["angle_deg"])
            tx = float(row["tx_px"])
            ty = float(row["ty_px"])
            aligned = apply_global_transform(proj_image, angle, tx, ty)
            if aligned.shape != spa_image.shape:
                continue
            height, width = spa_image.shape
            step = max(1, int(math.ceil(max(height, width) / float(QC_MAX_DIM))))
            spa_view = spa_image[::step, ::step]
            proj_view = aligned[::step, ::step]
            spa_norm = _display_norm(spa_view)
            proj_norm = _display_norm(proj_view)
            overlay = np.dstack([spa_norm, proj_norm, np.zeros_like(spa_norm)])

            figure, axes = plt.subplots(1, 3, figsize=(12, 4.2))
            try:
                axes[0].imshow(spa_norm, cmap="gray")
                axes[0].set_title(f"SPA {image_id}")
                axes[1].imshow(proj_norm, cmap="gray")
                axes[1].set_title(f"aligned proj (a={angle:.3f}, tx={tx:.3f}, ty={ty:.3f})")
                axes[2].imshow(np.clip(overlay, 0.0, 1.0))
                axes[2].set_title("SPA (red) / aligned proj (green)")
                for axis in axes:
                    axis.axis("off")
                figure.tight_layout()
                figure.savefig(qc_dir / f"{image_id}_global_qc.png", dpi=110)
                written += 1
            finally:
                plt.close(figure)
        except Exception as exc:
            print(f"[WARN] QC failed for {image_id}: {_safe_reason(exc)}")
    print(f"[INFO] Wrote {written} lightweight QC overlay(s) to `{qc_dir}`")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(geometry_path=None, result_dir=None):
    """Run the complete registration and publish the two tables + manifest.

    All measurements are held in memory.  The fresh result directory is
    created only after every pair has been processed, so a crash cannot leave
    a plausible-looking partial CSV or a manifest referring to stale data.
    """
    geometry_path = Path(GEOMETRY_PATH if geometry_path is None else geometry_path)
    result_dir = Path(RESULT_DIR if result_dir is None else result_dir)
    rc.require_unused(result_dir)

    if not geometry_path.is_file():
        raise RegistrationError(f"Geometry file not found: {geometry_path}")
    geometry_sha_before = rc.sha256(geometry_path)
    geometry = rc.load_geometry(geometry_path)
    geometry_sha_after = rc.sha256(geometry_path)
    if geometry_sha_before != geometry_sha_after:
        raise RegistrationError(f"Geometry changed while being read: {geometry_path}")

    # Validate local patch size before spending time on global searches.
    _resolve_patch_size(LOCAL_PATCH_SIZE)

    global_rows, local_rows, star_hashes, counts, _notes = run_registration(geometry)

    # Refuse to publish results against a geometry file that changed during a
    # long run; the manifest hashes must describe the inputs actually used.
    if rc.sha256(geometry_path) != geometry_sha_before:
        raise RegistrationError(
            f"Geometry changed during registration; results not published: {geometry_path}"
        )

    # ---- all computation is complete; only now publish the result directory
    rc.new_directory(result_dir)
    if not result_dir.is_dir():
        raise RegistrationError(f"Result directory was not created: {result_dir}")

    global_path = result_dir / GLOBAL_NAME
    local_path = result_dir / LOCAL_NAME
    manifest_path = result_dir / RESULT_MANIFEST_NAME

    try:
        rc.write_csv(global_path, global_rows, list(GLOBAL_FIELDS))
        rc.write_csv(local_path, local_rows, list(LOCAL_FIELDS))
        manifest = _build_manifest(
            geometry_path,
            geometry_sha_before,
            global_path,
            local_path,
            star_hashes,
            counts,
        )
        rc.write_json(manifest_path, manifest)
    except Exception:
        # The directory is deliberately left untouched for inspection; the
        # manifest is written last and is the completeness marker.
        raise

    print("=" * 72)
    print("[INFO] Registration complete")
    print(f"[INFO] Geometry pairs:       {counts['geometry_pairs']}")
    print(f"[INFO] Global rows:          {counts['global_rows']} (success {counts['global_success']})")
    print(f"[INFO] Local rows:           {counts['local_rows']} (success {counts['local_success']})")
    print(f"[INFO] ConvertStar hashed:   {counts['convertstar_hashed']}")
    print(f"[INFO] Global CSV:           `{global_path}`")
    print(f"[INFO] Local CSV:            `{local_path}`")
    print(f"[INFO] Manifest:             `{manifest_path}`")
    print("=" * 72)

    try:
        write_qc_overlays(geometry, global_rows, result_dir)
    except Exception as exc:
        # QC is optional; the registration tables and manifest are already
        # complete and must not be invalidated by a plotting problem.
        print(f"[WARN] Optional QC failed: {_safe_reason(exc)}")

    return {
        "result_dir": str(result_dir),
        "global_csv": str(global_path),
        "local_csv": str(local_path),
        "manifest": str(manifest_path),
        "global_rows": int(counts["global_rows"]),
        "local_rows": int(counts["local_rows"]),
    }


if __name__ == "__main__":
    main()
