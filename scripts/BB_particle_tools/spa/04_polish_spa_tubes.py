"""
SPA-04: geometric polishing of SPA helical-tube particle coordinates.

For each tube, the script:
  * Groups particles by helical tube ID and extracts their coordinates.
  * Optionally performs RANSAC-based pre-cleaning to remove gross outliers.
  * Applies robust distance/angle-based outlier removal along the tube.
  * Fits a 3D spline to the remaining points using a small parameter search
    over smoothing values and endpoint perturbations.
  * Resamples the tube into approximately uniform arc-length spacing in 3D.
    The target sampling interval is defined in Å and converted to pixels.
  * Rebuilds per-particle rows with updated coordinates.
    SPA mode does not recompute Euler angles from tube geometry; instead,
    existing angles are kept, and optional priors can be written.

The script supports:
  * SPA mode (helical tube polishing in projection/micrograph space).
  * Optional automatic period estimation from the data.
  * Optional combined output `*.star` file for the files written in this run.

Version note
------------
The copy preserved in this repository is the historical ROUND3 v10 variant.
A same-named Concat3 v10 script differed in three path/name constants and in
exactly two algorithm parameter lists.  ``--preset round3`` (default) keeps
this file's values; ``--preset concat3`` selects the verified Concat3 lists
``SPLINE_CAND_S=(4,6,8,10,12)`` and the inner endpoint perturbations
``±0.03``.  The preset does **not** claim that the whole historical Concat3
run, its inputs, outputs or particle counts are reproduced.

All paths are explicit.  Importing this module performs no file-system writes.
Existing outputs are never overwritten unless ``--force`` is given; the input
and output directories must differ, and a combined table is built only from
the per-file outputs written in the current run.
"""

import argparse
import glob
import linecache
import math as m
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import starfile
from scipy import interpolate

# ----------------- Runtime configuration -----------------
# Paths have no project defaults; main() fills them from the command line.
INPUT_STAR_DIR = None
OUTPUT_DIR = None
COMBINE_OUTPUT_STAR = False
COMBINED_STAR_NAME = None
FORCE_OVERWRITE = False
PRESET = 'round3'

# Spline / resampling period settings
INTERPO_PERIOD_A = 83                 # base interpolation period (Å)
AUTOESTIMATE_PERIOD_PER_TUBE = True   # Auto-estimate period per tube if is True; else global for all tubes
PRIOR_PERIOD_RANGE = 1                # If auto-estimating, search +/- this range (Å) around initial guess
CURVATURE_AUTO_PERIOD_THRESH = 5      # degree; Threshold of average curvature to trigger auto-estimation
CURVATURE_AUTO_PARTICLENUM_THRESH = 10   # Threshold of number of particles in tube to trigger auto-estimation
SKIP_CHAOS_ANGLE_TUBE = True          # Skip sampling tubes with highly chaotic angles
CHAOS_ANGLE_THRESHOLD = 25            # Degree; threshold of angle stddev to consider tube chaotic

# Verified preset difference between the historical ROUND3 and Concat3 v10
# copies.  Only these two lists differ; paths/names were also different in the
# historical runs and are always explicit on this command line.
PRESET_ROUND3 = {
    'spline_candidates': (4.0, 6.0),
    'endpoint_strengths': (-0.1, -0.05, -0.02, 0.02, 0.05, 0.1),
}
PRESET_CONCAT3 = {
    'spline_candidates': (4.0, 6.0, 8.0, 10.0, 12.0),
    'endpoint_strengths': (-0.1, -0.05, -0.03, 0.03, 0.05, 0.1),
}
SPLINE_CAND_S = PRESET_ROUND3['spline_candidates']  # candidate smoothing params for search
ENDPOINT_STRENGTHS = PRESET_ROUND3['endpoint_strengths']  # endpoint jitter strengths (fraction of local segment)

# STAR combine parameters
ADD_IMAGE_PATH = False
IMAGE_INDEX_DIGIT = 4
IMAGE_PATH_COLUMN = 'rlnMicrographName'
IMAGE_PATH_PREFIX = None
IMAGE_NAME_PREFIX = None
IMAGE_NAME_SUFFIX = None
SET_COORDZ_ZERO = True

# Star coordinate & image parameters
BIN = 1                               # binning factor of input data (for pixel size conversion)
BIN1_PIXEL_SIZE = None                # Å per bin1 pixel; required on the command line
IMG_BOUNDARY = (4000, 4000)           # [x,y], image boundary size for exported stars (to avoid extreme coordinates)
RAW_IMG_SIZE = (4096, 4096)           # [x,y], raw image size before any cropping (for coordinate sanity check)
CLAMP_COORDINATES = True

# Resampling / replacement policy
USE_POSTPROCESS = True
REPLACE_FRACTION_THRESHOLD = 3.0 / 5.0   # if auto-inferred: threshold ~= (local step length) / 2
MAX_PAIRING_FACTOR = 0.6                # pairing window ~= 0.75 * median step length (in 3D arc-length pixels)
EXPLICIT_REPLACE_THRESH = None           # if set, absolute 3D distance threshold (pixels) for replacement
EXPLICIT_PAIRING_S_RANGE = None          # if set, absolute 3D arc-length window (pixels) for pairing

# Outlier / preprocessing
OUTLIER_WINDOW = 7
OUTLIER_THRESH = 5                  # MAD multiplier
APPLY_RANSAC = False                  # RANSAC-based pre-cleaning per tube
RANSAC_DISTANCE_THRESHOLD = 5.0
RANSAC_MIN_INLIER_RATIO = 0.8
RANSAC_DEGREE = 3

# Interpolation mode
# 'endpoint': endpoints / global smoothness come first
# 'datafit' : under fixed period, prefer closer fit to original data (global error minimal)
INTERP_MODE = 'datafit'               # 'datafit' or 'endpoint'

# Angle / prior behavior
SPA_OVERWRITE_ANGLES = False          # SPA: whether to overwrite existing tilt/psi
SPA_WRITE_PRIORS = True               # SPA: whether to write tilt/psi priors

# Global cache for auto-estimated period (Å) so that multiple files share it
_global_auto_interpo_period_A = None


def read_star_fresh(path):
    """Read a STAR file without starfile/linecache stale-content reuse."""
    linecache.clearcache()
    return starfile.read(path)


def write_star_atomic(data, path):
    """Write through a temporary path and atomically replace the destination."""
    parent = os.path.dirname(os.path.abspath(path)) or '.'
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix='.spa_tmp_', suffix='.star', dir=parent)
    os.close(fd)
    os.remove(tmp_path)
    try:
        starfile.write(data, tmp_path, overwrite=True)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def apply_preset(name: str) -> None:
    """Select the verified ROUND3 or Concat3 v10 algorithm preset."""
    global PRESET, SPLINE_CAND_S, ENDPOINT_STRENGTHS

    presets = {
        'round3': PRESET_ROUND3,
        'concat3': PRESET_CONCAT3,
    }
    key = str(name).lower()
    if key not in presets:
        raise ValueError(f'Unknown preset `{name}`; choose round3 or concat3.')
    PRESET = key
    SPLINE_CAND_S = tuple(presets[key]['spline_candidates'])
    ENDPOINT_STRENGTHS = tuple(presets[key]['endpoint_strengths'])
    print(
        f'[preset] {key}: smoothing={SPLINE_CAND_S}, '
        f'endpoint_strengths={ENDPOINT_STRENGTHS}'
    )


# ----------------- Small helpers -----------------
def find_col(df, name):
    """Find column name `name` or `_{name}` in DataFrame."""
    if name in df.columns:
        return name
    alt = '_' + name
    if alt in df.columns:
        return alt
    return None

def compute_arc_length(pts):
    """Compute cumulative arc length for a set of 3D points and return an array."""
    pts = np.asarray(pts, dtype=float)
    if pts.shape[0] < 2:
        return np.zeros(pts.shape[0], dtype=float)
    diffs = np.diff(pts, axis=0)
    seglen = np.linalg.norm(diffs, axis=1)
    return np.concatenate(([0.0], np.cumsum(seglen)))

def normalize_psi_deg(psi_deg):
    """Normalize psi angle into [-180, 180) range."""
    p = float(psi_deg)
    while p >= 180.0:
        p -= 360.0
    while p < -180.0:
        p += 360.0
    return p

def _Ry(tilt_rad: float) -> np.ndarray:
    """Rotation matrix around Y axis, tilt in radians."""
    c = m.cos(tilt_rad)
    s = m.sin(tilt_rad)
    return np.array([[c, 0.0, s],
                     [0.0, 1.0, 0.0],
                     [-s, 0.0, c]], dtype=float)

def _Rz(theta_rad: float) -> np.ndarray:
    """Rotation matrix around Z axis, theta in radians."""
    c = m.cos(theta_rad)
    s = m.sin(theta_rad)
    return np.array([[c, -s, 0.0],
                     [s,  c, 0.0],
                     [0.0, 0.0, 1.0]], dtype=float)

def compute_particle_direction_vector_simple(row: pd.Series) -> np.ndarray:
    """
    Compute orientation unit vector from Relion Euler angles.

    Convention:
      R = Rz(psi) * Ry(tilt) * Rz(rot)
      v_particle = (0, 0, 1)
      v_global = R * v_particle
    """
    try:
        rot = -m.radians(float(row['rlnAngleRot']))
        tilt = -m.radians(float(row['rlnAngleTilt']))
        psi = -m.radians(float(row['rlnAnglePsi']))
    except Exception:
        return np.array([0.0, 0.0, 1.0], dtype=float)

    R = _Rz(psi) @ _Ry(tilt) @ _Rz(rot)
    v_particle = np.array([0.0, 0.0, 1.0], dtype=float)
    v_global = R @ v_particle
    norm = np.linalg.norm(v_global)
    if norm <= 0.0:
        return np.array([0.0, 0.0, 1.0], dtype=float)
    return v_global / norm

def compute_direction_angle_std(dir_arr: np.ndarray) -> float:
    """
    Compute the standard deviation (in degrees) of orientation vectors
    relative to their robust mean direction.

    A larger value means the Euler-angle-derived directions within this tube
    are more inconsistent / chaotic.
    """
    vecs = np.asarray(dir_arr, dtype=float)
    if vecs.ndim != 2 or vecs.shape[1] != 3 or vecs.shape[0] < 2:
        # Not enough valid vectors to define a dispersion measure
        return 0.0

    # Normalize each vector to unit length
    norms = np.linalg.norm(vecs, axis=1)
    mask = norms > 0.0
    if not np.any(mask):
        # All vectors are degenerate
        return 0.0
    vecs = vecs[mask] / norms[mask, None]
    if vecs.shape[0] < 2:
        return 0.0

    # Robust mean direction (already removes angular outliers)
    v_mean = robust_mean_direction(vecs, angle_sigma_vec=3.0)
    v_mean = np.asarray(v_mean, dtype=float).reshape(3,)
    n = np.linalg.norm(v_mean)
    if n == 0.0:
        return 0.0
    v_mean /= n

    # Angle of each vector to the robust mean
    dots = np.clip(vecs @ v_mean, -1.0, 1.0)
    ang_rad = np.arccos(dots)
    ang_deg = np.degrees(ang_rad)

    if ang_deg.size < 2:
        # With 1 sample, std is not meaningful
        return 0.0

    # Use unbiased standard deviation as a simple chaos metric
    return float(np.std(ang_deg, ddof=1))

def robust_mean_direction(vectors: np.ndarray,
                          angle_sigma_vec: float = 1.5) -> np.ndarray:
    """
    Robust mean of direction vectors in 3D with optional angle-based outlier removal.
    """
    vecs = np.asarray(vectors, dtype=float)
    if vecs.ndim != 2 or vecs.shape[1] != 3 or vecs.shape[0] == 0:
        return np.array([0.0, 0.0, 1.0], dtype=float)

    # Normalize each vector
    norms = np.linalg.norm(vecs, axis=1)
    mask_nonzero = norms > 0.0
    if not np.any(mask_nonzero):
        return np.array([0.0, 0.0, 1.0], dtype=float)
    vecs = vecs[mask_nonzero] / norms[mask_nonzero, None]

    if angle_sigma_vec is None or angle_sigma_vec <= 0.0 or vecs.shape[0] < 3:
        v_sum = np.sum(vecs, axis=0)
        norm_sum = np.linalg.norm(v_sum)
        if norm_sum <= 0.0:
            return np.array([0.0, 0.0, 1.0], dtype=float)
        return v_sum / norm_sum

    # coarse mean
    v_sum0 = np.sum(vecs, axis=0)
    norm0 = np.linalg.norm(v_sum0)
    if norm0 <= 0.0:
        return np.array([0.0, 0.0, 1.0], dtype=float)
    v_mean0 = v_sum0 / norm0

    # angular deviation
    dots = np.clip(vecs @ v_mean0, -1.0, 1.0)
    angles_rad = np.arccos(dots)
    angles_deg = np.degrees(angles_rad)

    med = np.median(angles_deg)
    mad = np.median(np.abs(angles_deg - med)) if angles_deg.size > 1 else 0.0
    robust_std = 1.4826 * mad if mad > 0.0 else 0.0

    if robust_std <= 0.0:
        return v_mean0

    thr = med + angle_sigma_vec * robust_std
    keep = angles_deg <= thr
    if not np.any(keep):
        return v_mean0

    vecs_good = vecs[keep]
    v_sum = np.sum(vecs_good, axis=0)
    norm_sum = np.linalg.norm(v_sum)
    if norm_sum <= 0.0:
        return v_mean0
    return v_sum / norm_sum


def clamp_tilt_relion(tilt_deg: float) -> float:
    """Map arbitrary tilt to Relion convention [0,180]."""
    t = float(tilt_deg)
    t = t % 360.0
    if t > 180.0:
        t = 360.0 - t
    return t


def vector_to_tilt_psi(vec):
    """
    Convert a direction vector v (3,) into tilt / psi in degrees, convention:
        v = [sin(theta)*cos(psi), sin(theta)*sin(psi), cos(theta)]
        tilt = -degrees(arccos(vz)), psi = -degrees(atan2(vy, vx))
    Returns (tilt_deg, psi_deg).
    """
    v = np.asarray(vec, dtype=float).reshape(3,)
    norm = np.linalg.norm(v)
    if norm == 0.0:
        v = np.array([0.0, 0.0, 1.0], dtype=float)
    else:
        v = v / norm
    vz = float(np.clip(v[2], -1.0, 1.0))
    tilt = float(np.degrees(np.arccos(vz)))
    psi = float(np.degrees(np.arctan2(v[1], v[0])))

    tilt = -tilt
    psi = -psi + 180.0
    tilt = clamp_tilt_relion(tilt)
    return float(tilt), float(psi)


def circular_mean_deg(angles_deg):
    """Circular mean of angles in degrees; return value normalized to [-180,180)."""
    arr = np.asarray(angles_deg, dtype=float)
    if arr.size == 0:
        return 0.0
    rad = np.deg2rad(arr)
    s = np.nanmean(np.sin(rad))
    c = np.nanmean(np.cos(rad))
    if np.isnan(s) or np.isnan(c):
        return 0.0
    mean_rad = np.arctan2(s, c)
    mean_deg = float(np.degrees(mean_rad))
    return normalize_psi_deg(mean_deg)

def clamp_coordinates_to_boundary(df: pd.DataFrame,
                                  col_x: str,
                                  col_y: str,
                                  raw_img_size,
                                  img_boundary):
    if not CLAMP_COORDINATES:
        return df

    raw_w, raw_h = map(float, raw_img_size)
    bw, bh = map(float, img_boundary)

    # Calculate cutting edge
    x_min = (raw_w - bw) / 2.0
    x_max = x_min + bw
    y_min = (raw_h - bh) / 2.0
    y_max = y_min + bh

    # Clamp
    before_x_out = ((df[col_x] < x_min) | (df[col_x] > x_max)).sum()
    before_y_out = ((df[col_y] < y_min) | (df[col_y] > y_max)).sum()

    df[col_x] = df[col_x].clip(lower=x_min, upper=x_max)
    df[col_y] = df[col_y].clip(lower=y_min, upper=y_max)

    after_x_out = ((df[col_x] < x_min) | (df[col_x] > x_max)).sum()
    after_y_out = ((df[col_y] < y_min) | (df[col_y] > y_max)).sum()

    if before_x_out or before_y_out:
        print(
            f'[boundary] clamped {before_x_out} X and {before_y_out} Y coordinates '
            f'to [{x_min:.1f}, {x_max:.1f}]x[{y_min:.1f}, {y_max:.1f}]'
        )

    return df

# ----------------- Robust fit / scoring (from v6) -----------------
def _compute_fit_score(pts,
                       s,
                       tck,
                       endpoint_frac: float = 0.15,
                       endpoint_weight: float = 0.3) -> float:
    """
    Evaluate how well spline `tck` fits original points `pts` along arc length `s`,
    using a robust median+MAD score with endpoint down-weighting.
    """
    pts = np.asarray(pts, dtype=float)
    s = np.asarray(s, dtype=float)
    n = pts.shape[0]
    if n == 0 or s.shape[0] != n:
        return np.inf

    if s[-1] <= s[0]:
        return np.inf

    # Normalize arc length into spline parameter t in [0, 1]
    t = (s - s[0]) / (s[-1] - s[0])

    # Evaluate spline at t
    try:
        x_new, y_new, z_new = interpolate.splev(t, tck)
    except Exception:
        return np.inf
    c = np.vstack([x_new, y_new, z_new]).T

    # Point-to-curve distances
    d = np.linalg.norm(pts - c, axis=1)
    if not np.all(np.isfinite(d)):
        return np.inf

    if n <= 2:
        med = np.median(d)
        mad = np.median(np.abs(d - med)) if d.size > 1 else 0.0
        return float(med + 1.4826 * mad)

    # Build weights: endpoints down-weighted
    idx = np.arange(n)
    k = max(1, int(endpoint_frac * n))
    k = min(k, n // 2)

    end_mask = (idx < k) | (idx >= n - k)
    mid_mask = ~end_mask

    w = np.ones(n, dtype=float)
    w[end_mask] = float(endpoint_weight)
    if not np.any(mid_mask):
        w[:] = 1.0

    reps = np.clip(np.round(w * 10).astype(int), 1, 10)
    d_rep = np.repeat(d, reps)

    med = np.median(d_rep)
    mad = np.median(np.abs(d_rep - med)) if d_rep.size > 1 else 0.0
    score = med + 1.4826 * mad
    return float(score)


def _compute_endpoint_bend_penalty(pts, s, tck):
    """
    Measure how strongly the curve bends near both tube ends.
    Return a non-negative penalty: larger value means stronger endpoint bending.
    """
    n = pts.shape[0]
    if n < 5 or s[-1] <= s[0]:
        return 0.0

    t = (s - s[0]) / (s[-1] - s[0])
    x_fit, y_fit, z_fit = interpolate.splev(t, tck)
    c = np.vstack([x_fit, y_fit, z_fit]).T

    diffs = np.diff(c, axis=0)
    norms = np.linalg.norm(diffs, axis=1)

    angs = []
    for i in range(1, len(diffs)):
        v1 = diffs[i - 1]
        v2 = diffs[i]
        n1 = norms[i - 1]
        n2 = norms[i]
        if n1 == 0.0 or n2 == 0.0:
            continue
        v1 = v1 / n1
        v2 = v2 / n2
        cosang = np.clip(np.dot(v1, v2), -1.0, 1.0)
        angs.append(np.degrees(np.arccos(cosang)))
    if not angs:
        return 0.0
    angs = np.asarray(angs, dtype=float)

    m_ang = len(angs)
    k = max(2, int(0.15 * m_ang))
    end_idx = np.r_[0:k, m_ang - k:m_ang]
    mid_idx = np.setdiff1d(np.arange(m_ang), end_idx)
    if mid_idx.size == 0:
        return 0.0

    mid_med = np.median(angs[mid_idx])
    end_med = np.median(angs[end_idx])

    if end_med <= mid_med * 1.5:
        return 0.0

    penalty = (end_med / (mid_med + 1e-6) - 1.5)
    return float(max(penalty, 0.0))


def generate_endpoint_perturbations(pts, strength_list=(0.0, 0.3, 0.6)):
    """
    Generate a list of slightly perturbed versions of `pts` by moving endpoints
    along local directions. Interior points are unchanged.
    """
    P = np.asarray(pts, dtype=float)
    n = P.shape[0]
    if n < 3:
        return [P]

    v0 = P[1] - P[0]
    v1 = P[-1] - P[-2]
    n0 = np.linalg.norm(v0)
    n1 = np.linalg.norm(v1)
    if n0 == 0.0 or n1 == 0.0:
        return [P]

    v0 /= n0
    v1 /= n1

    candidates = []
    for alpha in strength_list:
        alpha = float(alpha)
        if alpha == 0.0:
            candidates.append(P.copy())
            continue

        Q = P.copy()
        Q[0] = Q[0] - alpha * v0 * n0
        Q[-1] = Q[-1] + alpha * v1 * n1
        candidates.append(Q)

    return candidates


def fit_best_spline_for_tube(points,
                             candidate_smoothings=(0.0, 1.0, 3.0, 6.0, 10.0),
                             min_points_for_spline=3):
    """
    Search over multiple smoothing parameters and return the spline `tck`
    that best fits original points according to a robust score and
    optional endpoint bend penalty (in 'datafit' mode).
    """
    pts = np.asarray(points, dtype=float)
    n = pts.shape[0]
    if n < min_points_for_spline:
        return None

    s = compute_arc_length(pts)
    total_len = float(s[-1]) if n > 1 else 0.0
    if total_len <= 0.0:
        return None

    if s[-1] > s[0]:
        t = (s - s[0]) / (s[-1] - s[0])
    else:
        t = np.zeros_like(s)

    best_tck = None
    best_score = np.inf

    use_endpoint_penalty = (INTERP_MODE == 'datafit')

    for s_val in candidate_smoothings:
        try:
            tck, _ = interpolate.splprep(pts.T, u=t, s=float(s_val))
        except Exception:
            continue

        base_score = _compute_fit_score(pts, s, tck)
        if not np.isfinite(base_score):
            continue

        if use_endpoint_penalty:
            penalty = _compute_endpoint_bend_penalty(pts, s, tck)
            lam = 0.5
            score = base_score * (1.0 + lam * penalty)
        else:
            score = base_score

        if score < best_score:
            best_score = score
            best_tck = tck

    return best_tck


def fit_spline_with_endpoint_search(points,
                                    candidate_smoothings=(0.0, 1.0, 3.0, 6.0, 10.0),
                                    endpoint_strengths=(0.0, 0.3, 0.6),
                                    min_points_for_spline=3):
    """
    Perform a small search over perturbed endpoints and smoothing parameters,
    then pick the spline that best matches the original points.
    """
    pts = np.asarray(points, dtype=float)
    n = pts.shape[0]
    if n < min_points_for_spline:
        return None

    s_orig = compute_arc_length(pts)
    if s_orig[-1] <= s_orig[0]:
        return None

    best_tck = None
    best_score = np.inf

    perturbed_list = generate_endpoint_perturbations(pts, strength_list=endpoint_strengths)

    for P_pert in perturbed_list:
        tck = fit_best_spline_for_tube(
            P_pert,
            candidate_smoothings=candidate_smoothings,
            min_points_for_spline=min_points_for_spline,
        )
        if tck is None:
            continue

        score = _compute_fit_score(pts, s_orig, tck)
        if not np.isfinite(score):
            continue

        if score < best_score:
            best_score = score
            best_tck = tck

    return best_tck


# ----------------- Outlier / RANSAC (adapted from v6) -----------------
def ransac_curve_inliers(points,
                         degree=3,
                         distance_thresh=3.0,
                         max_trials=200,
                         min_inlier_ratio=0.5,
                         random_state=None):
    """
    Use a simple RANSAC scheme to fit a 3D parametric polynomial curve
    and return a boolean inlier mask.
    """
    pts = np.asarray(points, dtype=float)
    n = pts.shape[0]
    if n < degree + 1:
        return np.ones(n, dtype=bool)

    rng = np.random.RandomState(random_state)

    s = compute_arc_length(pts)
    if s[-1] <= s[0]:
        return np.ones(n, dtype=bool)
    t_all = (s - s[0]) / (s[-1] - s[0])

    best_inliers = None
    best_inlier_count = 0
    sample_size = degree + 1

    for _ in range(int(max_trials)):
        idx = rng.choice(n, size=sample_size, replace=False)
        t_sample = t_all[idx]
        p_sample = pts[idx]

        if np.allclose(t_sample, t_sample[0]):
            continue

        try:
            coef_x = np.polyfit(t_sample, p_sample[:, 0], deg=degree)
            coef_y = np.polyfit(t_sample, p_sample[:, 1], deg=degree)
            coef_z = np.polyfit(t_sample, p_sample[:, 2], deg=degree)
        except Exception:
            continue

        px = np.polyval(coef_x, t_all)
        py = np.polyval(coef_y, t_all)
        pz = np.polyval(coef_z, t_all)
        curve = np.vstack([px, py, pz]).T

        d = np.linalg.norm(pts - curve, axis=1)

        inliers = d <= float(distance_thresh)
        inlier_count = int(inliers.sum())
        if inlier_count > best_inlier_count:
            best_inlier_count = inlier_count
            best_inliers = inliers

            if inlier_count >= int(min_inlier_ratio * n):
                break

    if best_inliers is None:
        return np.ones(n, dtype=bool)

    if best_inlier_count < max(3, int(0.3 * n)):
        return np.ones(n, dtype=bool)

    return best_inliers


def remove_outliers_for_tube(points,
                             dist_sigma=3.0,
                             angle_sigma=3.0):
    """
    Outlier removal for a single tube based on:
      1) neighbor distances (primary),
      2) optional local bending angle if angle_sigma is not None.
    """
    pts = np.asarray(points, dtype=float)
    n = pts.shape[0]
    if n <= 2:
        return np.ones(n, dtype=bool)

    # distance-based part
    diffs = np.diff(pts, axis=0)
    d = np.linalg.norm(diffs, axis=1)
    if d.size == 0:
        return np.ones(n, dtype=bool)

    med = np.median(d)
    mad = np.median(np.abs(d - med)) if d.size > 1 else 0.0
    robust_std = 1.4826 * mad if mad > 0 else 0.0
    if robust_std <= 0.0:
        keep = np.ones(n, dtype=bool)
    else:
        thresh = med + float(dist_sigma) * robust_std
        bad_seg = d > thresh
        keep = np.ones(n, dtype=bool)

        def local_context_score(k):
            neigh = []
            if 0 <= k - 1 < d.size:
                neigh.append(d[k - 1])
            if k < d.size:
                neigh.append(d[k])
            if not neigh:
                return 0.0
            return max(neigh) / med if med > 0 else max(neigh)

        for seg_idx in np.where(bad_seg)[0]:
            i = seg_idx
            j = seg_idx + 1
            if not keep[i] and not keep[j]:
                continue

            score_i = local_context_score(i)
            score_j = local_context_score(j)

            if score_i > score_j * 1.05:
                drop_i, drop_j = True, False
            elif score_j > score_i * 1.05:
                drop_i, drop_j = False, True
            else:
                drop_i = (i != 0)
                drop_j = (j != n - 1)
                if (i != 0 and j != n - 1) and not (drop_i ^ drop_j):
                    drop_i = drop_j = True

            if drop_i:
                keep[i] = False
            if drop_j:
                keep[j] = False

        # endpoint safeguard
        if not keep[0] and n >= 3 and d[0] <= med + 0.5 * robust_std:
            keep[0] = True
        if not keep[n - 1] and n >= 3 and d[-1] <= med + 0.5 * robust_std:
            keep[n - 1] = True

    # angle-based pruning
    if angle_sigma is not None and angle_sigma > 0 and n >= 3:
        angles = np.full(n, np.nan, dtype=float)
        for i in range(1, n - 1):
            v1 = pts[i] - pts[i - 1]
            v2 = pts[i + 1] - pts[i]
            n1 = np.linalg.norm(v1)
            n2 = np.linalg.norm(v2)
            if n1 == 0.0 or n2 == 0.0:
                continue
            v1 /= n1
            v2 /= n2
            cosang = np.clip(np.dot(v1, v2), -1.0, 1.0)
            ang = np.degrees(np.arccos(cosang))
            angles[i] = ang

        valid = np.isfinite(angles[1:-1])
        if np.any(valid):
            ang_valid = angles[1:-1][valid]
            med_ang = np.median(ang_valid)
            mad_ang = np.median(np.abs(ang_valid - med_ang)) if ang_valid.size > 1 else 0.0
            robust_std_ang = 1.4826 * mad_ang if mad_ang > 0 else 0.0

            if robust_std_ang > 0.0:
                base_thresh = med_ang + float(angle_sigma) * robust_std_ang
                endpoint_sigma_factor = 0.5
                endpoint_thresh = med_ang + float(angle_sigma) * endpoint_sigma_factor * robust_std_ang

                for i in range(1, n - 1):
                    if not np.isfinite(angles[i]):
                        continue
                    ang_i = angles[i]

                    k = max(2, int(0.1 * n))
                    if i <= k or i >= n - 1 - k:
                        thresh_i = endpoint_thresh
                    else:
                        thresh_i = base_thresh

                    if ang_i > thresh_i:
                        keep[i] = False

                if keep.sum() < 3:
                    keep[:] = True

    return keep


# ----------------- Resampling core (SPA) -----------------
def resample_curve_spline(points,
                          target_interval_pixels,
                          use_multi_spline_search=None,
                          candidate_smoothings=(0.0, 1.0, 3.0, 6.0, 10.0),
                          min_points_for_spline=3):
    """
    Resample a 3D curve with approximately uniform arc-length spacing.

    INTERP_MODE:
      - 'endpoint': keep endpoints more stable and favor global smoothness
      - 'datafit' : under fixed period, prefer curves that stay closer to
                    original tube samples (smaller global error)
    This version keeps the spline-fit logic, but uses a stricter
    arc-length-based sampling of the fitted spline.
    """
    points = np.asarray(points, dtype=float)
    n = points.shape[0]
    if n == 0:
        return points.copy()

    # Compute arc length along original points
    s = compute_arc_length(points)
    total_len = float(s[-1]) if n > 1 else 0.0
    if total_len <= 0.0:
        return points.copy()

    # Decide number of samples based on target interval
    n_samples = int(max(2, m.floor(total_len / float(target_interval_pixels)) + 1))
    s_new = np.linspace(0.0, total_len, n_samples)

    # If too few points, fall back to simple 1D interpolation on coordinates
    if n < min_points_for_spline:
        resampled = np.zeros((n_samples, 3), dtype=float)
        for dim in range(3):
            resampled[:, dim] = np.interp(s_new, s, points[:, dim])
        return resampled

    # Normalize original arc-length to parameter t in [0, 1]
    if s[-1] > s[0]:
        t = (s - s[0]) / (s[-1] - s[0])
    else:
        t = np.zeros_like(s)

    # Decide whether to run multi-spline search
    if use_multi_spline_search is None:
        use_multi = (INTERP_MODE == 'datafit')
    else:
        use_multi = bool(use_multi_spline_search)

    tck = None

    # First, try full endpoint-perturbation + smoothing search
    if use_multi:
        tck = fit_spline_with_endpoint_search(
            points,
            candidate_smoothings=candidate_smoothings,
            endpoint_strengths=ENDPOINT_STRENGTHS,
            min_points_for_spline=min_points_for_spline,
        )

    # If that failed, try a simpler smoothing search
    if tck is None:
        if use_multi:
            tck = fit_best_spline_for_tube(
                points,
                candidate_smoothings=candidate_smoothings,
                min_points_for_spline=min_points_for_spline,
            )
        # Fallback: single splprep call
        if tck is None:
            try:
                tck, _ = interpolate.splprep(points.T, u=t, s=float(candidate_smoothings[-1]))
            except Exception:
                # As a last resort, use simple interpolation in arc-length
                resampled = np.zeros((n_samples, 3), dtype=float)
                for dim in range(3):
                    resampled[:, dim] = np.interp(s_new, s, points[:, dim])
                return resampled

    # Now we have a spline tck; we want stricter arc-length-based sampling.
    try:
        # Build a dense parameter grid for arc-length calibration.
        # 2000 is usually enough; increase if tubes are very long/curvy.
        u_dense = np.linspace(0.0, 1.0, 2000)
        x_dense, y_dense, z_dense = interpolate.splev(u_dense, tck)
        dense_pts = np.vstack([x_dense, y_dense, z_dense]).T

        # Compute cumulative arc-length along the spline in parameter space
        s_dense = compute_arc_length(dense_pts)
        total_len_spline = float(s_dense[-1]) if s_dense.size > 0 else 0.0
        if total_len_spline <= 0.0:
            # Degenerate; fall back to original simple parameter mapping
            t_new = (s_new - s[0]) / (s[-1] - s[0]) if s[-1] > s[0] else np.zeros_like(s_new)
            x_new, y_new, z_new = interpolate.splev(t_new, tck)
            return np.vstack([x_new, y_new, z_new]).T

        # s_new is defined on [0, total_len] of the original data;
        # we map it to [0, total_len_spline] of the fitted spline by simple scaling.
        # This keeps global density similar if there is slight length mismatch.
        s_new_scaled = s_new * (total_len_spline / max(total_len, 1e-6))

        # Map target arc-lengths back to spline parameter u via interpolation
        u_new = np.interp(s_new_scaled, s_dense, u_dense)

        # Evaluate the spline at these new parameters
        x_new, y_new, z_new = interpolate.splev(u_new, tck)
        resampled = np.vstack([x_new, y_new, z_new]).T
        return resampled

    except Exception:
        # Any failure in the strict sampling falls back to simple parameter mapping
        try:
            t_new = (s_new - s[0]) / (s[-1] - s[0]) if s[-1] > s[0] else np.zeros_like(s_new)
            x_new, y_new, z_new = interpolate.splev(t_new, tck)
            return np.vstack([x_new, y_new, z_new]).T
        except Exception:
            # Final fallback: linear interpolation in arc-length
            resampled = np.zeros((n_samples, 3), dtype=float)
            for dim in range(3):
                resampled[:, dim] = np.interp(s_new, s, points[:, dim])
            return resampled

def postprocess_with_resampled_spline(
    orig_pts: np.ndarray,
    resampled_pts: np.ndarray,
    replace_fraction: float = REPLACE_FRACTION_THRESHOLD,
    max_pairing_factor: float = MAX_PAIRING_FACTOR,
    explicit_replace_thresh: float = EXPLICIT_REPLACE_THRESH,
    explicit_pairing_s_range: float = EXPLICIT_PAIRING_S_RANGE,
    expected_step_pix: float | None = None,
):
    """
    Decide which original points to keep or replace by spline points,
    and which resampled points to insert as extra "gap-fillers".

    Returns:
        final_pts        : (M, 3) final coordinates (only these will be written)
        is_from_orig     : (M,) bool, True if slot corresponds to an original index
        nearest_orig_idx : (M,) int, template row index from df_tube
    """
    import numpy as np
    from numpy import isfinite

    orig_pts = np.asarray(orig_pts, dtype=float)
    resampled_pts = np.asarray(resampled_pts, dtype=float)

    n_orig = orig_pts.shape[0]
    n_res = resampled_pts.shape[0]

    # Degenerate: just return original points
    if n_orig < 1 or n_res < 1:
        final_pts = orig_pts.copy()
        is_from_orig = np.ones(n_orig, dtype=bool)
        nearest_orig_idx = np.arange(n_orig, dtype=int)
        return final_pts, is_from_orig, nearest_orig_idx

    if n_orig < 2 or n_res < 2:
        final_pts = orig_pts.copy()
        is_from_orig = np.ones(n_orig, dtype=bool)
        nearest_orig_idx = np.arange(n_orig, dtype=int)
        return final_pts, is_from_orig, nearest_orig_idx

    # Arc-length along original and resampled curves
    s_orig = compute_arc_length(orig_pts)
    s_res = compute_arc_length(resampled_pts)
    if s_orig[-1] <= s_orig[0] or s_res[-1] <= s_res[0]:
        final_pts = orig_pts.copy()
        is_from_orig = np.ones(n_orig, dtype=bool)
        nearest_orig_idx = np.arange(n_orig, dtype=int)
        return final_pts, is_from_orig, nearest_orig_idx

    # Median step of original points as scale
    d_s_orig = np.diff(s_orig)
    if expected_step_pix is not None and expected_step_pix > 0.0:
        # Use projected spacing from INTERPO_PERIOD_A * cos(theta) / pixel_size
        median_step = float(expected_step_pix)
    elif d_s_orig.size > 0 and np.all(isfinite(d_s_orig)) and np.any(d_s_orig > 0.0):
        median_step = float(np.median(d_s_orig[d_s_orig > 0.0]))
    else:
        # Fallback: approximate scale from 2D distance
        d2 = np.linalg.norm(np.diff(orig_pts, axis=0), axis=1)
        if d2.size == 0 or not np.any(d2 > 0.0):
            final_pts = orig_pts.copy()
            is_from_orig = np.ones(n_orig, dtype=bool)
            nearest_orig_idx = np.arange(n_orig, dtype=int)
            return final_pts, is_from_orig, nearest_orig_idx
        median_step = float(np.median(d2[d2 > 0.0]))

    # Pairing window along arc-length
    if explicit_pairing_s_range is not None and explicit_pairing_s_range > 0:
        pairing_s_range = float(explicit_pairing_s_range)
    else:
        # max_pairing_factor is relative to median arc-length step
        pairing_s_range = float(max_pairing_factor) * median_step

    # Replacement 3D distance threshold
    if explicit_replace_thresh is not None and explicit_replace_thresh > 0:
        replace_dist_thresh = float(explicit_replace_thresh)
    else:
        # replace_fraction is fraction of median step
        replace_dist_thresh = float(replace_fraction) * median_step

    # Map each resampled s to nearest original index (coarse)
    idx_orig_axis = np.arange(n_orig, dtype=float)
    approx_idx = np.interp(s_res, s_orig, idx_orig_axis)
    nearest_idx = np.clip(np.round(approx_idx).astype(int), 0, n_orig - 1)

    # Only allow pairing if arc-length distance is small enough
    nearest_s_orig = s_orig[nearest_idx]
    s_dist = np.abs(nearest_s_orig - s_res)
    pairable_mask = s_dist <= pairing_s_range

    # For each original point, collect candidate resampled indices
    pair_lists = [[] for _ in range(n_orig)]
    for ir in range(n_res):
        if not pairable_mask[ir]:
            continue
        io = int(nearest_idx[ir])
        pair_lists[io].append(ir)

    # Start with a copy of original points: by default all original positions are kept
    final_orig_like = orig_pts.copy()
    used_resampled = np.zeros(n_res, dtype=bool)
    replaced_count = 0

    # Decide per original index whether to keep or replace its coordinate
    for io in range(n_orig):
        cand = pair_lists[io]
        if not cand:
            # No nearby resampled point for this original index
            continue

        # Find closest resampled point in 2D
        res_idx_arr = np.array(cand, dtype=int)
        d2 = np.linalg.norm(resampled_pts[res_idx_arr] - orig_pts[io], axis=1)
        j_min = int(np.argmin(d2))
        ir_best = res_idx_arr[j_min]
        d_best = float(d2[j_min])

        # Keep original if the resampled point is close enough; replace only if it is too far.
        if d_best > replace_dist_thresh:
            final_orig_like[io] = resampled_pts[ir_best]
            used_resampled[ir_best] = True
            replaced_count += 1
        else:
            continue

    # Build base part: positions corresponding to original indices (possibly replaced)
    final_pts_list = []
    is_from_orig_list = []
    nearest_orig_idx_list = []

    for io in range(n_orig):
        final_pts_list.append(final_orig_like[io])
        is_from_orig_list.append(True)
        nearest_orig_idx_list.append(io)

    # Append resampled points that were not used for replacement ("gap fillers")
    insert_mask = ~used_resampled
    inserted_indices = np.where(insert_mask)[0]

    for ir in inserted_indices:
        io = int(nearest_idx[ir])
        # Only insert if the resampled point is far enough from its nearest original
        d_ins = float(np.linalg.norm(resampled_pts[ir] - orig_pts[io]))
        if d_ins <= replace_dist_thresh:
            continue

        final_pts_list.append(resampled_pts[ir])
        is_from_orig_list.append(False)

        # For extra points, use nearest original along arc-length as template index
        nearest_orig_idx_list.append(io)

    final_pts = np.vstack(final_pts_list).astype(float)
    is_from_orig = np.array(is_from_orig_list, dtype=bool)
    nearest_orig_idx = np.array(nearest_orig_idx_list, dtype=int)

    print(
        f"[postprocess] n_orig={n_orig}, n_res={n_res}, "
        f"final={final_pts.shape[0]}, replaced={replaced_count}, "
        f"replace_ratio={replaced_count / max(1, n_orig):.3f}, "
        f"replace_thresh={replace_dist_thresh:.3f}, "
        f"pairing_s_range={pairing_s_range:.3f}, "
        f"median_step={median_step:.3f}"
    )

    return final_pts, is_from_orig, nearest_orig_idx

def build_resampled_rows(
    df_tube: pd.DataFrame,
    final_pts: np.ndarray,
    tube_id,
    colmap,
    is_from_orig: np.ndarray,
    nearest_orig_idx: np.ndarray,
    overwrite_angles: bool = False,
    write_priors: bool = True
) -> pd.DataFrame:
    """
    Build output rows for a single tube based on final resampled points.

    final_pts[i]        : final coordinate (original or replaced or inserted)
    is_from_orig[i]     : True if this slot corresponds to an original index
    nearest_orig_idx[i] : index in df_tube used as metadata template
    """
    final_pts = np.asarray(final_pts, dtype=float)
    is_from_orig = np.asarray(is_from_orig, dtype=bool)
    nearest_orig_idx = np.asarray(nearest_orig_idx, dtype=int)

    n = final_pts.shape[0]
    if n == 0:
        return pd.DataFrame([])

    # Resolve column names
    col_x = colmap['rlnCoordinateX']
    col_y = colmap['rlnCoordinateY']
    col_z = colmap.get('rlnCoordinateZ', None)

    if col_z is None:
        col_z = 'rlnCoordinateZ'
        if col_z not in df_tube.columns:
            df_tube[col_z] = 0.0

    col_tilt = colmap.get('rlnAngleTilt') or 'rlnAngleTilt'
    col_psi = colmap.get('rlnAnglePsi') or 'rlnAnglePsi'
    col_rot = colmap.get('rlnAngleRot') or 'rlnAngleRot'
    col_tilt_prior = colmap.get('rlnAngleTiltPrior') or 'rlnAngleTiltPrior'
    col_psi_prior = colmap.get('rlnAnglePsiPrior') or 'rlnAnglePsiPrior'
    col_tube = colmap.get('rlnHelicalTubeID') or 'rlnHelicalTubeID'

    # Ensure all required columns exist
    for c in (col_x, col_y, col_z):
        if c not in df_tube.columns:
            df_tube[c] = 0.0

    for c in (col_tilt, col_psi, col_rot, col_tilt_prior, col_psi_prior, col_tube):
        if c not in df_tube.columns:
            df_tube[c] = 0.0

    # Tube-level mean direction (for inserted points if needed)
    dir_list = []
    for _, row_src in df_tube.iterrows():
        v = compute_particle_direction_vector_simple(row_src)
        dir_list.append(v)
    if dir_list:
        dir_arr = np.vstack(dir_list).astype(float)
        v_mean = robust_mean_direction(dir_arr, angle_sigma_vec=3.0)
        tube_mean_tilt_deg, tube_mean_psi_deg = vector_to_tilt_psi(v_mean)
    else:
        tube_mean_tilt_deg, tube_mean_psi_deg = 0.0, 0.0

    n_orig = df_tube.shape[0]
    if n_orig == 0:
        return pd.DataFrame([])

    nearest_orig_idx = np.clip(nearest_orig_idx, 0, n_orig - 1)

    rows = []

    for i in range(n):
        src_idx = int(nearest_orig_idx[i])
        # Use nearest original row as template
        row = df_tube.iloc[src_idx].copy()

        # Overwrite coordinates and tube id
        row[col_x] = float(final_pts[i, 0])
        row[col_y] = float(final_pts[i, 1])
        row[col_z] = float(final_pts[i, 2])
        row[col_tube] = tube_id

        if is_from_orig[i]:
            # Slot corresponds to an original index (coordinate may be replaced)
            if overwrite_angles:
                # Keep original rot, but normalize / adjust tilt and psi if needed
                # Here we simply keep original angles; you can modify if desired
                pass

            if write_priors:
                row[col_tilt_prior] = float(row[col_tilt])
                row[col_psi_prior] = float(row[col_psi])
        else:
            # Pure inserted resampled point
            if overwrite_angles:
                row[col_tilt] = float(tube_mean_tilt_deg)
                row[col_psi] = float(tube_mean_psi_deg)

            if write_priors:
                row[col_tilt_prior] = float(row[col_tilt])
                row[col_psi_prior] = float(row[col_psi])

        rows.append(row)

    out_df = pd.DataFrame(rows).reset_index(drop=True)
    return out_df


# ----------------- Period estimation -----------------
def estimate_interpo_period_from_data(particles, col_x, col_y, col_z, col_tube):
    """
    Estimate a reasonable interpolation period (Å) from tube data.

    Only use inter-particle distances that lie within
    [prior_period_pix - 5, prior_period_pix + 5] if a prior INTERPO_PERIOD_A
    is available; this reduces the influence of locally over-sampled particles.
    """
    if col_tube not in particles.columns:
        return None

    if BIN1_PIXEL_SIZE is None or BIN1_PIXEL_SIZE <= 0:
        return None
    pixel_size_A_per_pix = float(BIN1_PIXEL_SIZE) * float(BIN)

    tube_vals = pd.unique(particles[col_tube])
    tube_ids = []
    for v in tube_vals:
        try:
            iv = int(v)
        except Exception:
            continue
        if iv < 0:
            continue
        tube_ids.append(iv)
    tube_ids = sorted(set(tube_ids))

    prior_period_pix = None
    if INTERPO_PERIOD_A is not None and INTERPO_PERIOD_A > 0:
        prior_period_pix = float(INTERPO_PERIOD_A) / pixel_size_A_per_pix
    prior_window_pix = float(PRIOR_PERIOD_RANGE) / pixel_size_A_per_pix if PRIOR_PERIOD_RANGE else 5.0

    per_tube_period_A = []

    for tid in tube_ids:
        df_tube = particles[particles[col_tube] == tid]
        if df_tube.shape[0] < 2:
            continue
        x = df_tube[col_x].to_numpy(float)
        y = df_tube[col_y].to_numpy(float)
        xy = np.vstack([x, y]).T
        d = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        if d.size == 0:
            continue
        if prior_period_pix is not None:
            lo = max(0.0, prior_period_pix - prior_window_pix)
            hi = prior_period_pix + prior_window_pix
            mask = (d >= lo) & (d <= hi)
            d_use = d[mask]
        else:
            d_use = d
        if d_use.size == 0:
            continue

        median_step_2d_pix = float(np.median(d_use))

        dir_list = []
        for _, row in df_tube.iterrows():
            v = compute_particle_direction_vector_simple(row)
            dir_list.append(v)
        if not dir_list:
            continue
        dir_arr = np.vstack(dir_list)
        v_mean = robust_mean_direction(dir_arr, angle_sigma_vec=3.0)
        vx, vy, vz = float(v_mean[0]), float(v_mean[1]), float(v_mean[2])
        cos_theta_mean = float(np.sqrt(vx * vx + vy * vy))
        cos_theta_mean = float(np.clip(cos_theta_mean, 1e-3, 1.0))

        # step_2d_pix = (period_A / pixel_size) * cos_theta
        period_A_tube = (median_step_2d_pix * pixel_size_A_per_pix) / cos_theta_mean
        per_tube_period_A.append(period_A_tube)

    if not per_tube_period_A:
        return None

    interpo_period_A = float(np.median(per_tube_period_A))
    return interpo_period_A

def estimate_tube_curvature(pts: np.ndarray) -> float:
    """
    Estimate a simple curvature score (in degrees) for a 3D tube.

    The score is the median turning angle between consecutive segments.
    Larger value means stronger local bending.
    """
    pts = np.asarray(pts, dtype=float)
    n = pts.shape[0]
    if n < 3:
        return 0.0

    diffs = np.diff(pts, axis=0)
    norms = np.linalg.norm(diffs, axis=1)
    if np.any(norms <= 0.0):
        norms[norms <= 0.0] = 1e-6

    # normalized segment vectors
    v = diffs / norms[:, None]
    angles = []
    for i in range(1, v.shape[0]):
        v1 = v[i - 1]
        v2 = v[i]
        cosang = np.clip(np.dot(v1, v2), -1.0, 1.0)
        ang = np.degrees(np.arccos(cosang))
        angles.append(ang)

    if not angles:
        return 0.0
    ang_arr = np.asarray(angles, dtype=float)
    return float(np.median(ang_arr))

def estimate_period_for_single_tube(
    df_tube: pd.DataFrame,
    col_x: str,
    col_y: str,
    v_mean: np.ndarray,
    pixel_size_A_per_pix: float,
    base_interpo_period_A: float | None = None,
    prior_range_A: float = 5.0,
) -> float | None:
    """
    Estimate interpolation period (Å) for a single tube based on 2D neighbor distances
    and the tube mean direction v_mean.

    If base_interpo_period_A is given, only use distances within
    [base - prior_range_A, base + prior_range_A] in Å to reduce influence
    of locally over-sampled particles.
    """
    if df_tube.shape[0] < 2:
        return None
    if BIN1_PIXEL_SIZE is None or BIN1_PIXEL_SIZE <= 0:
        return None

    x = df_tube[col_x].to_numpy(float)
    y = df_tube[col_y].to_numpy(float)

    xy = np.vstack([x, y]).T
    d_pix = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    if d_pix.size == 0:
        return None

    # convert neighbor distances to Å
    pixel_size_A_per_pix = float(BIN1_PIXEL_SIZE) * float(BIN)
    d_A = d_pix * float(pixel_size_A_per_pix)

    # restrict to a window around base_interpo_period_A if available
    if INTERPO_PERIOD_A is not None and INTERPO_PERIOD_A > 0.0:
        base_A = float(INTERPO_PERIOD_A)
        rng_A = float(PRIOR_PERIOD_RANGE) if PRIOR_PERIOD_RANGE is not None else 5.0
        lo = max(0.0, base_A - rng_A)
        hi = base_A + rng_A
        mask = (d_A >= lo) & (d_A <= hi)
        d_use_A = d_A[mask]
        # if the window is too restrictive, fall back to all distances
        if d_use_A.size == 0:
            d_use_A = d_A
    else:
        d_use_A = d_A

    if d_use_A.size == 0 or not np.any(d_use_A > 0.0):
        return None

    # robust central value of 2D projected step in Å
    median_step_2d_A = float(np.median(d_use_A))

    # project by cos(theta) from mean direction to estimate real period
    v_mean = np.asarray(v_mean, dtype=float).reshape(3, )
    vx, vy, vz = float(v_mean[0]), float(v_mean[1]), float(v_mean[2])
    cos_theta_mean = float(np.sqrt(vx * vx + vy * vy))
    cos_theta_mean = float(np.clip(cos_theta_mean, 1e-3, 1.0))

    # step_2d = period * cos(theta)
    period_A_tube = median_step_2d_A / cos_theta_mean
    if not np.isfinite(period_A_tube) or period_A_tube <= 0.0:
        return None
    return float(period_A_tube)

# ----------------- Main per-file processing -----------------
def process_star_file(path_in, path_out, force=False):
    """Read one .star file, polish each tube, and write output.

    Returns ``(path_out, n_in, n_out)`` or ``None`` when the file is skipped.
    """
    global _global_auto_interpo_period_A

    if os.path.normcase(os.path.abspath(path_in)) == os.path.normcase(
        os.path.abspath(path_out)
    ):
        raise ValueError(f'Refusing to write over the input STAR file: `{path_out}`')
    if os.path.exists(path_out) and not force:
        raise FileExistsError(
            f'Output already exists: `{path_out}`. Use --force or choose a fresh '
            f'output directory.'
        )

    df_in = read_star_fresh(path_in)
    if df_in is None:
        print(f'[warn] Failed to read `{path_in}`; skip')
        return None

    if isinstance(df_in, dict) and 'particles' in df_in:
        particles = df_in['particles']
        is_dict = True
    else:
        particles = df_in
        is_dict = False

    if particles is None or len(particles) == 0:
        print(f'[warn] No particles found in `{path_in}`; skip')
        return None

    particles = particles.copy().reset_index(drop=True)
    n_in = len(particles)

    col_tube = find_col(particles, 'rlnHelicalTubeID') or 'rlnHelicalTubeID'
    col_x = find_col(particles, 'rlnCoordinateX')
    col_y = find_col(particles, 'rlnCoordinateY')
    col_z = find_col(particles, 'rlnCoordinateZ')
    col_rot = find_col(particles, 'rlnAngleRot') or 'rlnAngleRot'
    col_tilt = find_col(particles, 'rlnAngleTilt') or 'rlnAngleTilt'
    col_psi = find_col(particles, 'rlnAnglePsi') or 'rlnAnglePsi'
    col_tilt_prior = find_col(particles, 'rlnAngleTiltPrior')
    col_psi_prior = find_col(particles, 'rlnAnglePsiPrior')

    if col_x is None or col_y is None:
        print(f'[warn] `{path_in}` missing rlnCoordinateX/Y; skip')
        return

    particles[col_x] = pd.to_numeric(particles[col_x], errors='coerce').fillna(0.0)
    particles[col_y] = pd.to_numeric(particles[col_y], errors='coerce').fillna(0.0)
    if col_z is not None:
        particles[col_z] = pd.to_numeric(particles[col_z], errors='coerce').fillna(0.0)
    else:
        col_z = 'rlnCoordinateZ'
        particles[col_z] = 0.0

    if col_tube not in particles.columns:
        print(f'Missing `rlnHelicalTubeID` in `{path_in}`; skipping.')
        return
    if col_rot is None:
        col_rot = 'rlnAngleRot'
    if col_rot not in particles.columns:
        particles[col_rot] = 0.0
    if col_tilt not in particles.columns:
        particles[col_tilt] = 0.0
    if col_psi not in particles.columns:
        particles[col_psi] = 0.0

    if BIN1_PIXEL_SIZE is not None and BIN1_PIXEL_SIZE > 0:
        pixel_size = float(BIN1_PIXEL_SIZE) * float(BIN)
    else:
        pixel_size = 1.54

    # auto-estimate interpolation period if INTERPO_PERIOD_A is None
    if INTERPO_PERIOD_A is None and _global_auto_interpo_period_A is None:
        est_A = estimate_interpo_period_from_data(particles, col_x, col_y, col_z, col_tube)
        if est_A is not None and est_A > 0:
            _global_auto_interpo_period_A = est_A
            print(f'[auto-period] Estimated interpolation period = {_global_auto_interpo_period_A:.3f} Angstrom')
        else:
            print('[auto-period] Estimation failed, fallback to default 80 Angstrom')
            _global_auto_interpo_period_A = 80.0

    if INTERPO_PERIOD_A is None and _global_auto_interpo_period_A is not None:
        base_interpo_period_A = _global_auto_interpo_period_A
    else:
        base_interpo_period_A = float(INTERPO_PERIOD_A)

    tube_vals = pd.unique(particles[col_tube]) if col_tube in particles.columns else []
    tube_ids = []
    for v in tube_vals:
        try:
            iv = int(v)
        except Exception:
            continue
        if iv < 0:
            continue
        tube_ids.append(iv)
    tube_ids = sorted(set(tube_ids))

    out_rows = []

    for tid in tube_ids:
        df_tube = particles[particles[col_tube] == tid].copy()
        if df_tube.shape[0] < 2:
            continue

        x = df_tube[col_x].to_numpy(dtype=float)
        y = df_tube[col_y].to_numpy(dtype=float)
        z = df_tube[col_z].to_numpy(dtype=float)
        pts = np.vstack([x, y, z]).T

        # optional RANSAC pre-cleaning
        if APPLY_RANSAC:
            ransac_inliers = ransac_curve_inliers(
                pts,
                degree=int(RANSAC_DEGREE),
                distance_thresh=float(RANSAC_DISTANCE_THRESHOLD),
                max_trials=200,
                min_inlier_ratio=float(RANSAC_MIN_INLIER_RATIO),
                random_state=0,
            )
            pts_ransac = pts[ransac_inliers]
            if pts_ransac.shape[0] >= 3:
                if pts_ransac.shape[0] < pts.shape[0]:
                    print(f'[tube-ransac] Tube {tid}: kept {pts_ransac.shape[0]} / {pts.shape[0]} points after RANSAC')
                pts = pts_ransac
                df_tube = df_tube.iloc[ransac_inliers].reset_index(drop=True)
            else:
                print(f'[tube-ransac] Tube {tid}: RANSAC left too few points, skip RANSAC pruning')

        # robust outlier removal
        if pts.shape[0] >= 3:
            keep_mask = remove_outliers_for_tube(pts,
                                                 dist_sigma=OUTLIER_THRESH,
                                                 angle_sigma=OUTLIER_THRESH)
            pts_kept = pts[keep_mask]
            if pts_kept.shape[0] < 3:
                print(f'[tube-outlier] Tube {tid}: too few points after outlier removal; skip')
                continue
            if pts_kept.shape[0] < pts.shape[0]:
                print(f'[tube-outlier] Tube {tid}: kept {pts_kept.shape[0]} / {pts.shape[0]} points after filtering')
            pts = pts_kept
            df_tube = df_tube.iloc[keep_mask].reset_index(drop=True)

        dir_list = []
        for _, row in df_tube.iterrows():
            v = compute_particle_direction_vector_simple(row)
            dir_list.append(v)
        dir_arr = np.vstack(dir_list) if dir_list else np.zeros((0, 3), dtype=float)
        n_particles_tube = df_tube.shape[0]

        # --- Tube-level orientation chaos filter ---
        # If enabled and the orientation dispersion is above threshold,
        # skip spline sampling for this tube and keep original rows.
        is_chaotic_tube = False
        if SKIP_CHAOS_ANGLE_TUBE and n_particles_tube > 3 and dir_arr.shape[0] > 1:
            angle_std_deg = compute_direction_angle_std(dir_arr)
            if angle_std_deg > float(CHAOS_ANGLE_THRESHOLD):
                is_chaotic_tube = True
                print(
                    f"[tube {tid}] chaotic orientations: std={angle_std_deg:.2f} deg "
                    f"> {CHAOS_ANGLE_THRESHOLD:.2f}, skip sampling and keep original"
                )

        if is_chaotic_tube:
            # Directly append original df_tube without any resampling
            out_rows.append(df_tube)
            continue

        # Tube-level mean direction from particle Euler angles
        v_mean = robust_mean_direction(dir_arr, angle_sigma_vec=3.0)
        vx, vy, vz = float(v_mean[0]), float(v_mean[1]), float(v_mean[2])
        # Projection factor cos(theta) between tube axis and image plane
        cos_theta_mean = float(np.sqrt(vx * vx + vy * vy))
        cos_theta_mean = float(np.clip(cos_theta_mean, 1e-3, 1.0))

        # --- curvature- and count-gated per-tube period estimation ---
        curvature_deg = estimate_tube_curvature(pts)

        period_A_for_tube = float(INTERPO_PERIOD_A) if INTERPO_PERIOD_A is not None else None
        # Only trigger auto-estimation when:
        # 1) enabled globally,
        # 2) tube is sufficiently curved,
        # 3) tube has enough particles to provide a stable estimate.
        if (
                AUTOESTIMATE_PERIOD_PER_TUBE
                and curvature_deg >= CURVATURE_AUTO_PERIOD_THRESH
                and n_particles_tube >= CURVATURE_AUTO_PARTICLENUM_THRESH
        ):
            est_tube_A = estimate_period_for_single_tube(
                df_tube=df_tube,
                col_x=col_x,
                col_y=col_y,
                v_mean=v_mean,
                pixel_size_A_per_pix=pixel_size,
                base_interpo_period_A=base_interpo_period_A,
                prior_range_A=float(PRIOR_PERIOD_RANGE) if PRIOR_PERIOD_RANGE else 5.0,
            )

            if est_tube_A is not None and est_tube_A > 0.0:
                period_A_for_tube = est_tube_A
                print(
                    f"[tube {tid}] curvature={curvature_deg:.2f} deg, "
                    f"n={n_particles_tube}, use auto-estimated period="
                    f"{period_A_for_tube:.3f} Angstrom (base={base_interpo_period_A:.3f} Angstrom)"
                )
            else:
                if INTERPO_PERIOD_A is not None:
                    period_A_for_tube = float(INTERPO_PERIOD_A)
                    print(
                        f"[tube {tid}] auto-period failed, fallback to base="
                        f"{period_A_for_tube:.3f} Angstrom"
                    )
                else:
                    print(
                        f"[tube {tid}] auto-period failed and no global prior; "
                        f"keep default spacing logic."
                    )
        else:
            if INTERPO_PERIOD_A is not None:
                period_A_for_tube = float(INTERPO_PERIOD_A)
            print(
                f"[tube {tid}] skip auto-period: curv={curvature_deg:.2f} deg, "
                f"n={n_particles_tube}, AUTO={AUTOESTIMATE_PERIOD_PER_TUBE}"
            )
        # use (possibly) tube-specific period to compute target spacing
        target_interval_pixels = (period_A_for_tube * cos_theta_mean) / pixel_size

        # resample curve with spline search
        resampled_pts = resample_curve_spline(
            pts,
            target_interval_pixels=target_interval_pixels,
            use_multi_spline_search=True,
            candidate_smoothings=SPLINE_CAND_S,
            min_points_for_spline=3,
        )
        if resampled_pts.shape[0] == 0:
            continue

        if USE_POSTPROCESS:
            final_pts, is_from_orig, nearest_orig_idx = postprocess_with_resampled_spline(
                orig_pts=pts,
                resampled_pts=resampled_pts,
                replace_fraction=REPLACE_FRACTION_THRESHOLD,
                max_pairing_factor=MAX_PAIRING_FACTOR,
                explicit_replace_thresh=EXPLICIT_REPLACE_THRESH,
                explicit_pairing_s_range=EXPLICIT_PAIRING_S_RANGE,
                expected_step_pix=target_interval_pixels,
            )
        else:
            # Simple mode: use all resampled points as new ones
            final_pts = np.asarray(resampled_pts, dtype=float)
            n_final = final_pts.shape[0]
            is_from_orig = np.zeros(n_final, dtype=bool)

            s_final = compute_arc_length(final_pts)
            s_orig = compute_arc_length(pts)
            idx_axis = np.arange(df_tube.shape[0], dtype=float)
            approx_idx = np.interp(s_final, s_orig, idx_axis)
            nearest_orig_idx = np.clip(
                np.round(approx_idx).astype(int),
                0,
                df_tube.shape[0] - 1
            )
        # build output rows using full df_tube and angle mapping
        colmap = {
            'rlnCoordinateX': col_x,
            'rlnCoordinateY': col_y,
            'rlnCoordinateZ': col_z,
            'rlnAngleRot': col_rot,
            'rlnAngleTilt': col_tilt,
            'rlnAnglePsi': col_psi,
            'rlnAngleTiltPrior': col_tilt_prior or 'rlnAngleTiltPrior',
            'rlnAnglePsiPrior': col_psi_prior or 'rlnAnglePsiPrior',
            'rlnHelicalTubeID': col_tube,
        }

        df_resampled = build_resampled_rows(
            df_tube=df_tube,
            final_pts=final_pts,
            tube_id=tid,
            colmap=colmap,
            is_from_orig=is_from_orig,
            nearest_orig_idx=nearest_orig_idx,
            overwrite_angles=SPA_OVERWRITE_ANGLES,
            write_priors=SPA_WRITE_PRIORS,
        )
        out_rows.append(df_resampled)

    if out_rows:
        particles_out = pd.concat(out_rows, ignore_index=True)
        print(f'[polish] `{os.path.basename(path_in)}` -> {len(particles_out)} polished particles')
    else:
        print(f'[polish] `{os.path.basename(path_in)}`: no tubes processed; copy original')
        particles_out = particles.copy()

    # Clamp coordinates
    particles_out = clamp_coordinates_to_boundary(
        particles_out,
        col_x=col_x,
        col_y=col_y,
        raw_img_size=RAW_IMG_SIZE,
        img_boundary=IMG_BOUNDARY,
    )

    if is_dict and isinstance(df_in, dict):
        df_out = dict(df_in)
        df_out['particles'] = particles_out
    else:
        df_out = particles_out

    write_star_atomic(df_out, path_out)
    print(f'[polish] wrote `{os.path.basename(path_out)}`: {n_in} -> {len(particles_out)} particles')
    return path_out, n_in, len(particles_out)


def combine_polished_stars_with_imagepath(
    star_paths,
    combined_path: str,
    force: bool = False,
    addimagepath=None,
    imageindexdigit=None,
    imagepathcolumn=None,
    imagepathprefix=None,
    imagenameprefix=None,
    imagenamesuffix=None,
    setcoordzzero=None,
):
    """
    Concatenate the per-file polished STAR tables written in *this run*.

    ``star_paths`` is explicit; the output directory is not globbed, so stale
    STAR files from an earlier run cannot be folded into the combined table.
    """
    import re

    if addimagepath is None:
        addimagepath = ADD_IMAGE_PATH
    if imageindexdigit is None:
        imageindexdigit = IMAGE_INDEX_DIGIT
    if imagepathcolumn is None:
        imagepathcolumn = IMAGE_PATH_COLUMN
    if imagepathprefix is None:
        imagepathprefix = IMAGE_PATH_PREFIX
    if imagenameprefix is None:
        imagenameprefix = IMAGE_NAME_PREFIX
    if imagenamesuffix is None:
        imagenamesuffix = IMAGE_NAME_SUFFIX
    if setcoordzzero is None:
        setcoordzzero = SET_COORDZ_ZERO

    def extract_image_index_from_filename(star_path: str) -> str:
        """Extract image index robustly from STAR filename."""
        stem = os.path.splitext(os.path.basename(star_path))[0]

        # Prefer pattern right after imagenameprefix, e.g. sample_0001
        if imagenameprefix:
            patt = re.escape(str(imagenameprefix)) + r"(\d+)"
            mm = re.search(patt, stem)
            if mm:
                return mm.group(1)

        # Fallback: first digit group anywhere in stem
        mm = re.search(r"(\d+)", stem)
        if mm:
            return mm.group(1)
        return ""

    star_files = [path for path in star_paths if os.path.exists(path)]
    if not star_files:
        print('[combine] No polished stars from this run; skip combining.')
        return 0

    if os.path.exists(combined_path) and not force:
        raise FileExistsError(
            f'Combined output already exists: `{combined_path}`. Use --force or '
            f'choose a fresh path.'
        )
    for path in star_files:
        if os.path.normcase(os.path.abspath(path)) == os.path.normcase(
            os.path.abspath(combined_path)
        ):
            raise ValueError('The combined output must not overwrite an input STAR.')

    if addimagepath:
        missing = [
            name for name, value in (
                ('--image-path-prefix', imagepathprefix),
                ('--image-name-prefix', imagenameprefix),
                ('--image-name-suffix', imagenamesuffix),
            ) if value is None
        ]
        if missing:
            raise ValueError(
                '--add-image-path requires ' + ', '.join(missing) + '.'
            )

    all_parts: list[pd.DataFrame] = []
    failed_index_count = 0

    for star_path in star_files:
        df = read_star_fresh(star_path)
        if isinstance(df, dict) and 'particles' in df:
            df = df['particles']
        if not isinstance(df, pd.DataFrame) or df.empty:
            continue

        if addimagepath:
            df = df.copy()
            if imagepathcolumn not in df.columns:
                df[imagepathcolumn] = ''

            image_index = extract_image_index_from_filename(star_path)
            if imageindexdigit > 0 and image_index:
                image_index = image_index[:imageindexdigit]

            if image_index:
                image_path = f"{imagepathprefix}{imagenameprefix}{image_index}{imagenamesuffix}"
                # Keep existing non-empty values; only fill missing/blank values.
                cur_vals = df[imagepathcolumn].astype(str)
                missing_mask = cur_vals.str.strip().eq('') | cur_vals.str.lower().eq('nan')
                if missing_mask.any():
                    df.loc[missing_mask, imagepathcolumn] = image_path
            else:
                failed_index_count += 1
                print(f"[combine][warn] Cannot extract image index from `{os.path.basename(star_path)}`, keep existing `{imagepathcolumn}` values.")

        all_parts.append(df)

    if not all_parts:
        print('[combine] No non-empty polished tables; skip combining.')
        return 0

    combined = pd.concat(all_parts, ignore_index=True)

    if setcoordzzero:
        combined['rlnCoordinateZ'] = 0.0

    print(f"[combine] Writing combined star to `{combined_path}` ...")
    write_star_atomic(combined, combined_path)
    if failed_index_count > 0:
        print(f"[combine][warn] index extraction failed for {failed_index_count} file(s).")
    print(f"[combine] Combined star written ({len(combined)} particles).")
    return len(combined)


def build_parser():
    parser = argparse.ArgumentParser(
        prog='04_polish_spa_tubes.py',
        description=(
            'SPA-04: geometric polishing of SPA helical-tube coordinates from '
            'per-micrograph sorted STAR tables. The default parameters are the '
            'historical ROUND3 v10 variant; --preset concat3 selects the two '
            'verified Concat3 parameter lists. This is not RELION Bayesian '
            'polishing, and it does not reproduce a whole historical run.'
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--input-dir', required=True, metavar='DIR',
                        help='Directory of per-micrograph sorted particle STAR files.')
    parser.add_argument('--output-dir', required=True, metavar='DIR',
                        help='Directory for polished STAR files (must differ from --input-dir).')
    parser.add_argument('--pixel-size', type=float, required=True, metavar='A',
                        help='Angstrom per bin-1 pixel used for period/distance conversion.')
    parser.add_argument('--bin', type=int, default=1,
                        help='Binning factor of the input coordinates (pixel size = BIN * --pixel-size).')
    parser.add_argument('--preset', choices=('round3', 'concat3'), default='round3',
                        help='Verified v10 parameter preset. Paths and names are always explicit.')

    parser.add_argument('--period-a', type=float, default=83.0,
                        help='Base interpolation period in Angstroms.')
    parser.add_argument('--no-auto-period', dest='auto_period', action='store_false',
                        help='Disable per-tube automatic period estimation.')
    parser.set_defaults(auto_period=True)
    parser.add_argument('--prior-period-range', type=float, default=1.0,
                        help='+/- search range in Angstroms around the base period.')

    parser.add_argument('--raw-image-size', nargs=2, type=int, default=(4096, 4096),
                        metavar=('W', 'H'), help='Raw image size for boundary clamping.')
    parser.add_argument('--image-boundary', nargs=2, type=int, default=(4000, 4000),
                        metavar=('W', 'H'), help='Clamped XY boundary size.')
    parser.add_argument('--no-clamp', dest='clamp', action='store_false',
                        help='Do not clamp coordinates to the image boundary.')
    parser.set_defaults(clamp=True)

    parser.add_argument('--combine', action='store_true',
                        help='Concatenate the per-file outputs written in this run.')
    parser.add_argument('--combined', default=None, metavar='STAR',
                        help='Combined output STAR path (required with --combine).')
    parser.add_argument('--keep-z', dest='set_z_zero', action='store_false',
                        help='Keep rlnCoordinateZ in the combined output (default: zero it).')
    parser.set_defaults(set_z_zero=True)

    parser.add_argument('--add-image-path', action='store_true',
                        help='Fill blank rlnMicrographName values from the STAR file name.')
    parser.add_argument('--image-index-digit', type=int, default=4,
                        help='Truncate the extracted image index to this many digits; 0 keeps all.')
    parser.add_argument('--image-path-column', default='rlnMicrographName',
                        help='Column whose blank values receive the reconstructed path.')
    parser.add_argument('--image-path-prefix', default=None,
                        help='Prefix before the image name (required with --add-image-path).')
    parser.add_argument('--image-name-prefix', default=None,
                        help='Image name prefix (required with --add-image-path).')
    parser.add_argument('--image-name-suffix', default=None,
                        help='Image name suffix, e.g. _EER.mrc (required with --add-image-path).')

    parser.add_argument('--overwrite-angles', action='store_true',
                        help='Overwrite Tilt/Psi on inserted points with the tube mean.')
    parser.add_argument('--no-priors', dest='write_priors', action='store_false',
                        help='Do not write AngleTiltPrior/AnglePsiPrior.')
    parser.set_defaults(write_priors=True)
    parser.add_argument('--force', action='store_true',
                        help='Allow replacing existing output STAR files.')
    return parser


def configure(args):
    global INPUT_STAR_DIR, OUTPUT_DIR, COMBINE_OUTPUT_STAR, COMBINED_STAR_NAME
    global FORCE_OVERWRITE, BIN, BIN1_PIXEL_SIZE, INTERPO_PERIOD_A
    global AUTOESTIMATE_PERIOD_PER_TUBE, PRIOR_PERIOD_RANGE
    global RAW_IMG_SIZE, IMG_BOUNDARY, CLAMP_COORDINATES
    global ADD_IMAGE_PATH, IMAGE_INDEX_DIGIT, IMAGE_PATH_COLUMN
    global IMAGE_PATH_PREFIX, IMAGE_NAME_PREFIX, IMAGE_NAME_SUFFIX
    global SET_COORDZ_ZERO, SPA_OVERWRITE_ANGLES, SPA_WRITE_PRIORS

    INPUT_STAR_DIR = os.path.abspath(args.input_dir)
    OUTPUT_DIR = os.path.abspath(args.output_dir)
    COMBINE_OUTPUT_STAR = bool(args.combine)
    COMBINED_STAR_NAME = os.path.abspath(args.combined) if args.combined else None
    FORCE_OVERWRITE = bool(args.force)
    BIN = int(args.bin)
    BIN1_PIXEL_SIZE = float(args.pixel_size)
    INTERPO_PERIOD_A = float(args.period_a)
    AUTOESTIMATE_PERIOD_PER_TUBE = bool(args.auto_period)
    PRIOR_PERIOD_RANGE = float(args.prior_period_range)
    RAW_IMG_SIZE = tuple(int(v) for v in args.raw_image_size)
    IMG_BOUNDARY = tuple(int(v) for v in args.image_boundary)
    CLAMP_COORDINATES = bool(args.clamp)
    ADD_IMAGE_PATH = bool(args.add_image_path)
    IMAGE_INDEX_DIGIT = int(args.image_index_digit)
    IMAGE_PATH_COLUMN = args.image_path_column
    IMAGE_PATH_PREFIX = args.image_path_prefix
    IMAGE_NAME_PREFIX = args.image_name_prefix
    IMAGE_NAME_SUFFIX = args.image_name_suffix
    SET_COORDZ_ZERO = bool(args.set_z_zero)
    SPA_OVERWRITE_ANGLES = bool(args.overwrite_angles)
    SPA_WRITE_PRIORS = bool(args.write_priors)

    apply_preset(args.preset)


def main(argv=None):
    global _global_auto_interpo_period_A

    parser = build_parser()
    args = parser.parse_args(argv)
    configure(args)

    try:
        if not os.path.isdir(INPUT_STAR_DIR):
            raise ValueError(f'Input directory not found: `{INPUT_STAR_DIR}`')
        canonical = lambda name: os.path.normcase(os.path.realpath(name))
        if canonical(INPUT_STAR_DIR) == canonical(OUTPUT_DIR):
            raise ValueError('--output-dir must differ from --input-dir.')
        if not np.isfinite(BIN1_PIXEL_SIZE) or BIN1_PIXEL_SIZE <= 0:
            raise ValueError('--pixel-size must be a positive finite number.')
        if BIN <= 0:
            raise ValueError('--bin must be positive.')
        if COMBINE_OUTPUT_STAR and not COMBINED_STAR_NAME:
            raise ValueError('--combine requires --combined STAR.')
        if os.path.isdir(OUTPUT_DIR) and not FORCE_OVERWRITE:
            existing = [
                name for name in os.listdir(OUTPUT_DIR)
                if name.lower().endswith('.star')
            ]
            if existing:
                raise FileExistsError(
                    f'Output directory `{OUTPUT_DIR}` already contains {len(existing)} '
                    f'STAR file(s). Use a fresh directory or --force.'
                )

        files = sorted(glob.glob(os.path.join(INPUT_STAR_DIR, '*.star')))
        if not files:
            raise ValueError(f'No .star files found in `{INPUT_STAR_DIR}`.')
        print(f'Found {len(files)} .star files in `{INPUT_STAR_DIR}`')

        planned = []
        for path_in in files:
            fn = os.path.basename(path_in)
            path_out = os.path.join(OUTPUT_DIR, fn)
            if os.path.exists(path_out) and not FORCE_OVERWRITE:
                raise FileExistsError(
                    f'Output already exists: `{path_out}`. Use --force or a fresh directory.'
                )
            planned.append((path_in, path_out))

        if COMBINE_OUTPUT_STAR:
            combined = canonical(COMBINED_STAR_NAME)
            input_dir = canonical(INPUT_STAR_DIR)
            try:
                inside_input = os.path.commonpath((os.path.dirname(combined), input_dir)) == input_dir
            except ValueError:
                inside_input = False  # Different Windows drive/volume.
            if inside_input:
                raise ValueError('--combined must not be written into --input-dir.')
            if combined in {canonical(path_out) for _, path_out in planned}:
                raise ValueError('--combined must not collide with a per-micrograph output.')
            if os.path.lexists(COMBINED_STAR_NAME) and not FORCE_OVERWRITE:
                raise FileExistsError(f'Combined output already exists: `{COMBINED_STAR_NAME}`.')
            if ADD_IMAGE_PATH and any(v is None for v in (IMAGE_PATH_PREFIX, IMAGE_NAME_PREFIX, IMAGE_NAME_SUFFIX)):
                raise ValueError('--add-image-path requires all three image path/name components.')

        os.makedirs(OUTPUT_DIR, exist_ok=True)

        _global_auto_interpo_period_A = None
        written_paths = []
        total_in = 0
        total_out = 0
        for path_in, path_out in planned:
            print(f'[file] Processing `{os.path.basename(path_in)}`')
            result = process_star_file(path_in, path_out, force=FORCE_OVERWRITE)
            if result is None:
                continue
            written_paths.append(result[0])
            total_in += result[1]
            total_out += result[2]

        combined_count = 0
        if COMBINE_OUTPUT_STAR:
            combined_count = combine_polished_stars_with_imagepath(
                star_paths=written_paths,
                combined_path=COMBINED_STAR_NAME,
                force=FORCE_OVERWRITE,
                addimagepath=ADD_IMAGE_PATH,
                imageindexdigit=IMAGE_INDEX_DIGIT,
                imagepathcolumn=IMAGE_PATH_COLUMN,
                imagepathprefix=IMAGE_PATH_PREFIX,
                imagenameprefix=IMAGE_NAME_PREFIX,
                imagenamesuffix=IMAGE_NAME_SUFFIX,
                setcoordzzero=SET_COORDZ_ZERO,
            )

        print(
            f'SUMMARY files_in={len(planned)} files_out={len(written_paths)} '
            f'particles_in={total_in} particles_out={total_out} '
            f'combined_particles={combined_count} preset={PRESET}'
        )
        return 0

    except (FileExistsError, ValueError, RuntimeError, KeyError, OSError) as exc:
        print(f'ERROR: {exc}')
        return 2


if __name__ == '__main__':
    sys.exit(main())
