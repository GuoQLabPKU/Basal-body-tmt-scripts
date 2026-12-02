"""STA-06: geometric polishing and re-sampling of STA tube tables.

Original header: ``TUBE_POLISH_STA_v4.py``.

Polishes helical tube particle coordinates for STA workflow.

For each tube, the script:
  * Groups particles by helicaltubeID and extracts their coordinates.
  * Optionally performs RANSAC-based pre-cleaning to remove gross outliers.
  * Applies robust distance/angle-based outlier removal along the tube.
  * Fits a 3D spline to the remaining points using a small parameter search
    over smoothing values and endpoint perturbations.
  * Resamples the tube into approximately uniform arc-length spacing, where
    the target sampling interval is defined in Å and converted to pixels.
  * Rebuilds per-particle rows with updated coordinates and updates tilt/psi
    and their priors based on local tube directions, while keeping a
    circular-mean rot per tube.

The script supports:
  * STA mode (3D spacing in volume space).
  * Optional automatic period estimation from the data.
  * Optional combined output ``*.star`` file for all processed inputs.

Provenance
----------
Original source: ``BB_STA/6TUBE_POLISH_STA_v4.py``
(STA-06, byte-identical source SHA-256
``5fea07c5f4957ae98f2283021302b65692b35f93a2393d659f4f88a5b1cca89d``).
That production version was nominally 82 Å, bin 4 and 1.54 Å per original
pixel.  This is geometric polishing, not RELION Bayesian polishing.

Command line
------------
::

    python 06_polish_sta_tubes.py --input-dir <split-star-dir> --output-dir <polished-dir>
    python 06_polish_sta_tubes.py --input-dir <dir> --output-dir <dir> \
        --period 82 --bin 4 --bin1-pixel-size 1.54 --no-combine
    python 06_polish_sta_tubes.py --input-dir <dir> --validate-only

The module is import-safe and writes nothing at import time.  Existing outputs
are skipped unless ``--overwrite`` is given.

Scientific behaviour retained and one documented correction
-----------------------------------------------------------
* Outlier removal, spline search, endpoint perturbations, resampling and
  tilt/psi/prior construction are unchanged.
* The source assigned ``tube_forward_hint`` only inside the ``>= 3 points``
  branch.  A two-point tube therefore raised ``UnboundLocalError`` when it was
  the first short tube, or silently reused the previous tube's direction when
  it followed a longer tube.  The hint is now computed for every tube with at
  least two points, before the outlier branch.  A synthetic test covers both a
  two-point tube and the no-stale-value case.
* Known limitation retained from the source: after replacement/insertion, the
  post-processing step orders points by cumulative arc length of the stacked
  array, which is not a proof of correct insertion along the tube axis.  This
  candidate does not change that ordering; the limitation is stated in the
  README and should be reviewed before production use.
"""
import argparse
import math as m
import os

import numpy as np
import pandas as pd
from scipy import interpolate

try:  # running as a script from this directory
    from _common import (
        OutputCollisionError,
        OutputExistsError,
        StarContractError,
        add_overwrite_argument,
        add_validate_argument,
        iter_star_files,
        rebuild_star,
        read_star,
        require_columns,
        validate_output_plan,
        write_star,
    )
except ImportError:  # imported as part of a package-like layout
    from ._common import (  # type: ignore
        OutputCollisionError,
        OutputExistsError,
        StarContractError,
        add_overwrite_argument,
        add_validate_argument,
        iter_star_files,
        rebuild_star,
        read_star,
        require_columns,
        validate_output_plan,
        write_star,
    )

DEFAULT_PATTERN = '*.star'
DEFAULT_COMBINED_NAME = 'polished_combined.star'

# ----------------- User-editable defaults (no project path or batch name) -----------------
# Spline / resampling settings
INTERPO_PERIOD_A = 82                # base interpolation period (Å); None to auto-estimate
BIN = 4
BIN1_PIXEL_SIZE = 1.54                # Å per bin1 pixel
SPLINE_CAND_S = (10.0, 12.0, 14.0, 16.0, 18.0)  # candidate smoothing params for search
ENDPOINT_STRENGTHS = (0.0, 0.05, 0.1, 0.15)  # endpoint jitter strengths (fraction of local segment)

# Resampling / replacement policy(3D arc-length space)
USE_POSTPROCESS = True
REPLACE_FRACTION_THRESHOLD = 1.0 / 4.0   # if auto-inferred: threshold ~= (local step length) / 4
MAX_PAIRING_FACTOR = 0.75                # pairing window ~= 0.75 * median step length (in 3D arc-length pixels)
EXPLICIT_REPLACE_THRESH = None           # if set, absolute 3D distance threshold (pixels) for replacement
EXPLICIT_PAIRING_S_RANGE = None          # if set, absolute 3D arc-length window (pixels) for pairing

# Outlier / preprocessing
OUTLIER_WINDOW = 7
OUTLIER_THRESH = 3.0                  # MAD multiplier
OUTLIER_REMOVAL_ENABLED = True        # CLI --no-outlier-removal sets this to False
APPLY_RANSAC = False                  # RANSAC-based pre-cleaning per tube
RANSAC_DISTANCE_THRESHOLD = 5.0
RANSAC_MIN_INLIER_RATIO = 0.8
RANSAC_DEGREE = 3

# Interpolation mode
# 'endpoint': endpoints / global smoothness come first
# 'datafit' : under fixed period, prefer closer fit to original data (global error minimal)
INTERP_MODE = 'datafit'               # 'datafit' or 'endpoint'

# Global cache for auto-estimated period (Å) so that multiple files share it
_global_auto_interpo_period_A = None

# ----------------- Small helpers -----------------
def find_col(df, name):
    """Find column name `name` or `_{name}` in DataFrame."""
    if name in df.columns:
        return name
    alt = '_' + name
    if alt in df.columns:
        return alt
    return None


def forward_hint(points):
    """Return the end-to-end direction hint for a tube with at least two points."""
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return None
    return pts[-1] - pts[0]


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


def robust_mean_direction(vectors: np.ndarray,
                          angle_sigma_vec: float = 3.0) -> np.ndarray:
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


# ----------------- Resampling core (3D STA only) -----------------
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
    """
    points = np.asarray(points, dtype=float)
    n = points.shape[0]
    if n == 0:
        return points.copy()

    s = compute_arc_length(points)
    total_len = float(s[-1]) if n > 1 else 0.0
    if total_len <= 0.0:
        return points.copy()

    n_samples = int(max(2, m.floor(total_len / float(target_interval_pixels)) + 1))
    s_new = np.linspace(0.0, total_len, n_samples)

    if n < min_points_for_spline:
        resampled = np.zeros((n_samples, 3), dtype=float)
        for dim in range(3):
            resampled[:, dim] = np.interp(s_new, s, points[:, dim])
        return resampled

    if s[-1] > s[0]:
        t = (s - s[0]) / (s[-1] - s[0])
        t_new = (s_new - s[0]) / (s[-1] - s[0])
    else:
        t = np.zeros_like(s)
        t_new = np.zeros_like(s_new)

    if use_multi_spline_search is None:
        use_multi = (INTERP_MODE == 'datafit')
    else:
        use_multi = bool(use_multi_spline_search)

    tck = None

    if use_multi:
        tck = fit_spline_with_endpoint_search(
            points,
            candidate_smoothings=candidate_smoothings,
            endpoint_strengths=ENDPOINT_STRENGTHS,
            min_points_for_spline=min_points_for_spline,
        )

    if tck is None:
        if use_multi:
            tck = fit_best_spline_for_tube(
                points,
                candidate_smoothings=candidate_smoothings,
                min_points_for_spline=min_points_for_spline,
            )
        if tck is None:
            try:
                tck, _ = interpolate.splprep(points.T, u=t, s=float(candidate_smoothings[-1]))
            except Exception:
                resampled = np.zeros((n_samples, 3), dtype=float)
                for dim in range(3):
                    resampled[:, dim] = np.interp(s_new, s, points[:, dim])
                return resampled

    try:
        x_new, y_new, z_new = interpolate.splev(t_new, tck)
        resampled = np.vstack([x_new, y_new, z_new]).T
        return resampled
    except Exception:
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
    tube_forward_hint: np.ndarray | None = None,  # 新增: 管子整体正向提示
):
    """
    使用 resampled_pts 对 orig_pts 做替换和插点, 并在末尾强制:
      - 点序列整体方向与 tube_forward_hint 一致(若提供).

    tube_forward_hint:
      - 推荐传入原始 tube 的 (last_point - first_point) 或其单位向量;
      - 若为 None, 则不做"整体方向反转"检查.
    """
    from numpy import isfinite

    orig_pts = np.asarray(orig_pts, dtype=float)
    resampled_pts = np.asarray(resampled_pts, dtype=float)

    n_orig = orig_pts.shape[0]
    n_res = resampled_pts.shape[0]

    if n_orig < 1 or n_res < 1:
        return resampled_pts.copy()
    if n_orig < 2 or n_res < 2:
        return resampled_pts.copy()

    s_orig = compute_arc_length(orig_pts)
    s_res = compute_arc_length(resampled_pts)
    if s_orig[-1] <= s_orig[0] or s_res[-1] <= s_res[0]:
        return resampled_pts.copy()

    d_s_orig = np.diff(s_orig)
    if d_s_orig.size > 0 and np.all(isfinite(d_s_orig)) and np.any(d_s_orig > 0.0):
        s_step = float(np.median(d_s_orig[d_s_orig > 0.0]))
    else:
        s_step = float((s_orig[-1] - s_orig[0]) / max(1, n_orig - 1))

    if explicit_pairing_s_range is not None and explicit_pairing_s_range > 0:
        pairing_s_range = float(explicit_pairing_s_range)
    else:
        pairing_s_range = float(max_pairing_factor) * s_step

    if explicit_replace_thresh is not None and explicit_replace_thresh > 0:
        replace_thresh = float(explicit_replace_thresh)
    else:
        replace_thresh = float(replace_fraction) * s_step

    idx_orig_axis = np.arange(n_orig, dtype=float)
    approx_idx = np.interp(s_res, s_orig, idx_orig_axis)
    nearest_idx = np.clip(np.round(approx_idx).astype(int), 0, n_orig - 1)

    nearest_s_orig = s_orig[nearest_idx]
    s_dist = np.abs(nearest_s_orig - s_res)
    pairable_mask = s_dist <= pairing_s_range

    pair_lists = [[] for _ in range(n_orig)]
    for ir in range(n_res):
        if not pairable_mask[ir]:
            continue
        io = nearest_idx[ir]
        pair_lists[io].append(ir)

    final_orig_like = orig_pts.copy()
    used_resampled = np.zeros(n_res, dtype=bool)

    for io in range(n_orig):
        cand = pair_lists[io]
        if not cand:
            continue
        cand = np.asarray(cand, dtype=int)
        sd = s_dist[cand]
        j = int(cand[np.argmin(sd)])
        used_resampled[j] = True
        d = np.linalg.norm(orig_pts[io] - resampled_pts[j])
        if d > replace_thresh:
            final_orig_like[io] = resampled_pts[j]

    insert_mask = ~used_resampled
    inserted_pts = resampled_pts[insert_mask]

    if inserted_pts.shape[0] == 0:
        s_all = compute_arc_length(final_orig_like)
        order = np.argsort(s_all)
        final_pts = final_orig_like[order]
    else:
        all_pts = np.vstack([final_orig_like, inserted_pts])
        s_all = compute_arc_length(all_pts)
        order = np.argsort(s_all)
        final_pts = all_pts[order]

    # ---- 从源头修正: 保证整体方向与 tube_forward_hint 一致 ----
    if tube_forward_hint is not None and final_pts.shape[0] >= 2:
        v_hint = np.asarray(tube_forward_hint, dtype=float).reshape(3,)
        if np.linalg.norm(v_hint) > 0.0:
            v_hint = v_hint / np.linalg.norm(v_hint)
            v_curve = final_pts[-1] - final_pts[0]
            if np.linalg.norm(v_curve) > 0.0:
                v_curve = v_curve / np.linalg.norm(v_curve)
                # 若点积 < 0, 表示整根管子被反向了, 直接翻转
                if float(np.dot(v_curve, v_hint)) < 0.0:
                    final_pts = final_pts[::-1, :]

    return final_pts

def build_resampled_rows(template_row,
                         resampled_pts,
                         tube_id,
                         colmap,
                         overwrite_angles: bool = True,
                         write_priors: bool = True):
    """
    Build a DataFrame of resampled rows using a template row (first particle in the tube).
    """
    resampled_pts = np.asarray(resampled_pts, dtype=float)
    n = len(resampled_pts)
    if n == 0:
        return pd.DataFrame([])

    if isinstance(template_row, pd.Series):
        base = pd.DataFrame([template_row] * n).reset_index(drop=True)
    else:
        base = pd.concat([template_row] * n, ignore_index=True)

    col_x = colmap['rlnCoordinateX']
    col_y = colmap['rlnCoordinateY']
    col_z = colmap.get('rlnCoordinateZ', None)

    if col_z is None:
        col_z = 'rlnCoordinateZ'
        if col_z not in base.columns:
            base[col_z] = 0.0

    col_tilt = colmap.get('rlnAngleTilt') or 'rlnAngleTilt'
    col_psi = colmap.get('rlnAnglePsi') or 'rlnAnglePsi'
    col_rot = colmap.get('rlnAngleRot') or 'rlnAngleRot'
    col_tilt_prior = colmap.get('rlnAngleTiltPrior') or 'rlnAngleTiltPrior'
    col_psi_prior = colmap.get('rlnAnglePsiPrior') or 'rlnAnglePsiPrior'
    col_tube = colmap.get('rlnHelicalTubeID') or 'rlnHelicalTubeID'

    for c in (col_x, col_y, col_z):
        if c not in base.columns:
            base[c] = 0.0

    for c in (col_tilt, col_psi, col_rot, col_tilt_prior, col_psi_prior, col_tube):
        if c not in base.columns:
            base[c] = 0.0

    base[col_x] = resampled_pts[:, 0]
    base[col_y] = resampled_pts[:, 1]
    base[col_z] = resampled_pts[:, 2]

    if write_priors or overwrite_angles:
        dirs = np.zeros((n, 3), dtype=float)
        for i in range(n - 1):
            dirs[i] = resampled_pts[i + 1] - resampled_pts[i]
        if n == 1:
            dirs[0] = np.array([0.0, 0.0, 1.0], dtype=float)
        else:
            if np.allclose(dirs[n - 2], 0.0):
                dirs[n - 1] = np.array([0.0, 0.0, 1.0], dtype=float)
            else:
                dirs[n - 1] = dirs[n - 2]

        tube_forward = resampled_pts[-1] - resampled_pts[0]
        if np.linalg.norm(tube_forward) > 0.0:
            tube_forward = tube_forward / np.linalg.norm(tube_forward)
            for i in range(n):
                v = dirs[i]
                if np.linalg.norm(v) == 0.0:
                    continue
                v_unit = v / np.linalg.norm(v)
                if float(np.dot(v_unit, tube_forward)) < 0.0:
                    dirs[i] = -v  # 翻转与整体方向相反的切线

        tilts = []
        psis = []
        for i in range(n):
            tilt_i, psi_i = vector_to_tilt_psi(dirs[i])
            tilts.append(tilt_i)
            psis.append(psi_i)

        if write_priors:
            base[col_tilt_prior] = tilts
            base[col_psi_prior] = psis

        if overwrite_angles:
            base[col_tilt] = tilts
            base[col_psi] = psis
    else:
        # keep all angles and priors as copied
        pass

    # rot is kept as copied from template here; if desired,
    # caller can set a tube-level circular mean before calling this function.
    base[col_tube] = tube_id
    return base


# ----------------- Period estimation (similar to v6) -----------------
def estimate_interpo_period_from_data(particles, col_x, col_y, col_z, col_tube):
    """
    Estimate a reasonable interpolation period (Å) from tube data.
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

    per_tube_medians_pix = []
    for tid in tube_ids:
        df_tube = particles[particles[col_tube] == tid]
        if df_tube.shape[0] < 2:
            continue
        x = df_tube[col_x].to_numpy(dtype=float)
        y = df_tube[col_y].to_numpy(dtype=float)
        if col_z is not None and col_z in df_tube.columns:
            z = df_tube[col_z].to_numpy(dtype=float)
        else:
            z = np.zeros_like(x)
        pts = np.vstack([x, y, z]).T
        diffs = np.diff(pts, axis=0)
        d = np.linalg.norm(diffs, axis=1)
        if d.size == 0:
            continue
        med_tube = np.median(d)
        if np.isfinite(med_tube) and med_tube > 0:
            per_tube_medians_pix.append(float(med_tube))

    if not per_tube_medians_pix:
        return None

    global_median_pix = float(np.median(per_tube_medians_pix))
    interpo_period_A = global_median_pix * pixel_size_A_per_pix
    return interpo_period_A


# ----------------- Main per-file processing -----------------
def process_star_file(path_in, path_out, overwrite=False):
    """Read one .star file, polish each tube, and write output.

    Returns the output particles table (for optional combining), or ``None``
    when the file was skipped.
    """
    global _global_auto_interpo_period_A

    df_in, particles, table_key = read_star(path_in)
    particles = particles.copy().reset_index(drop=True)

    col_tube = find_col(particles, 'rlnHelicalTubeID') or 'rlnHelicalTubeID'
    col_x = find_col(particles, 'rlnCoordinateX')
    col_y = find_col(particles, 'rlnCoordinateY')
    col_z = find_col(particles, 'rlnCoordinateZ')
    col_rot = find_col(particles, 'rlnAngleRot') or 'rlnAngleRot'
    col_tilt = find_col(particles, 'rlnAngleTilt') or 'rlnAngleTilt'
    col_psi = find_col(particles, 'rlnAnglePsi') or 'rlnAnglePsi'
    col_tilt_prior = find_col(particles, 'rlnAngleTiltPrior')
    col_psi_prior = find_col(particles, 'rlnAnglePsiPrior')

    require_columns(particles, (col_x, col_y), f'{path_in} (STA-06)')

    particles[col_x] = pd.to_numeric(particles[col_x], errors='coerce').fillna(0.0)
    particles[col_y] = pd.to_numeric(particles[col_y], errors='coerce').fillna(0.0)
    if col_z is not None:
        particles[col_z] = pd.to_numeric(particles[col_z], errors='coerce').fillna(0.0)
    else:
        col_z = 'rlnCoordinateZ'
        particles[col_z] = 0.0

    if col_tube not in particles.columns:
        particles[col_tube] = -1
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
            print(f'[auto-period] Estimated interpolation period = {_global_auto_interpo_period_A:.3f} Å')
        else:
            print('[auto-period] Estimation failed, fallback to default 80 Å')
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
        if OUTLIER_REMOVAL_ENABLED and pts.shape[0] >= 3:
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

        # The hint must exist for every tube with >= 2 points.  In the source it
        # was assigned only inside the >= 3 point outlier branch, so a two-point
        # tube either raised UnboundLocalError or reused the previous tube's
        # direction.  Compute it unconditionally from the current tube.
        tube_forward_hint = forward_hint(pts)

        target_interval_pixels = base_interpo_period_A / pixel_size

        if target_interval_pixels <= 0.0:
            continue

        # resample curve with spline search
        resampled_pts = resample_curve_spline(
            pts,
            target_interval_pixels=target_interval_pixels,
            use_multi_spline_search=(INTERP_MODE == 'datafit'),
            candidate_smoothings=SPLINE_CAND_S,
            min_points_for_spline=3,
        )
        if resampled_pts.shape[0] == 0:
            continue

        if USE_POSTPROCESS:
            pts_final = postprocess_with_resampled_spline(
                orig_pts=pts,
                resampled_pts=resampled_pts,
                tube_forward_hint=tube_forward_hint,
            )
        else:
            pts_final = resampled_pts


        # build output rows
        template_row = df_tube.iloc[0]

        colmap = {
            'rlnCoordinateX': col_x,
            'rlnCoordinateY': col_y,
            'rlnCoordinateZ': col_z,
            'rlnAngleRot': col_rot,
            'rlnHelicalTubeID': col_tube,
            'rlnAngleTilt': col_tilt,
            'rlnAnglePsi': col_psi,
            'rlnAngleTiltPrior': col_tilt_prior,
            'rlnAnglePsiPrior': col_psi_prior,
        }

        df_resampled = build_resampled_rows(
            template_row=template_row,
            resampled_pts=pts_final,
            tube_id=tid,
            colmap=colmap,
            overwrite_angles=True,  # Always overwrite tilt/psi from 3D tube geometry
            write_priors=True,      # Always write angle priors
        )
        out_rows.append(df_resampled)

    if out_rows:
        particles_out = pd.concat(out_rows, ignore_index=True)
        print(f'[polish] `{os.path.basename(path_in)}` -> {len(particles_out)} polished particles')
    else:
        print(f'[polish] `{os.path.basename(path_in)}`: no tubes processed; copy original')
        particles_out = particles.copy()

    df_out = rebuild_star(df_in, particles_out, table_key)
    written = write_star(df_out, path_out, overwrite=overwrite)
    print(f'[polish] wrote `{written}`')
    return particles_out


def validate_inputs(input_path, pattern=DEFAULT_PATTERN):
    """Check the per-tomogram STAR schema and tube counts; write nothing."""
    files = iter_star_files(input_path, pattern)
    if not files:
        raise StarContractError(f'no STAR files matched {pattern!r} in {input_path}')
    total = 0
    for path in files:
        _obj, df, _key = read_star(path)
        col_x = find_col(df, 'rlnCoordinateX')
        col_y = find_col(df, 'rlnCoordinateY')
        require_columns(df, (col_x, col_y), f'{path} (STA-06)')
        col_tube = find_col(df, 'rlnHelicalTubeID')
        if col_tube is None:
            raise StarContractError(f'{path}: missing rlnHelicalTubeID')
        n_tubes = 0
        short_tubes = 0
        for value in pd.unique(df[col_tube]):
            try:
                tid = int(value)
            except Exception:
                continue
            if tid < 0:
                continue
            n_tubes += 1
            if int((df[col_tube] == tid).sum()) < 3:
                short_tubes += 1
        print(
            f'[validate] {path.name}: particles={len(df)} tubes={n_tubes} '
            f'tubes_lt3={short_tubes} xy=ok'
        )
        total += len(df)
    print(f'[validate] {len(files)} file(s), {total} particle row(s); no output written')
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='STA-06: polish and re-sample per-tomogram STA tubes.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--input-dir', '--input', dest='input_dir', required=True, help='directory of per-tomogram STAR files (or one STAR file)')
    parser.add_argument('--output-dir', help='output directory (required unless --validate-only is used)')
    parser.add_argument('--pattern', default=DEFAULT_PATTERN, help='input glob (default: %(default)s)')
    parser.add_argument('--period', type=float, default=82.0, help='interpolation period in Angstrom (default: %(default)s)')
    parser.add_argument('--auto-period', action='store_true', help='estimate the period from median tube step instead of --period')
    parser.add_argument('--bin', type=int, default=4, help='current binning (default: %(default)s)')
    parser.add_argument('--bin1-pixel-size', type=float, default=1.54, help='Angstrom per bin1 pixel (default: %(default)s)')
    parser.add_argument('--interp-mode', choices=('datafit', 'endpoint'), default='datafit', help='spline search objective (default: %(default)s)')
    parser.add_argument('--no-postprocess', dest='postprocess', action='store_false', help='use the raw spline samples without replacement/insertion')
    parser.add_argument('--no-outlier-removal', dest='outlier_removal', action='store_false', help='disable robust outlier pruning')
    parser.add_argument('--ransac', dest='ransac', action='store_true', help='enable optional RANSAC pre-cleaning')
    parser.add_argument('--combined-name', default=DEFAULT_COMBINED_NAME, help='combined output name or path (default: %(default)s)')
    add_overwrite_argument(parser)
    add_validate_argument(parser)
    parser.set_defaults(combine=True)
    parser.add_argument('--no-combine', dest='combine', action='store_false', help='do not write the combined STAR')
    args = parser.parse_args(argv)

    try:
        files = iter_star_files(args.input_dir, args.pattern)
    except (FileNotFoundError, StarContractError) as exc:
        parser.error(str(exc))

    if args.validate_only:
        try:
            return validate_inputs(args.input_dir, args.pattern)
        except (StarContractError, ValueError) as exc:
            print(f'[error] {exc}')
            return 2

    if not args.output_dir:
        parser.error('--output-dir is required unless --validate-only is used')
    if not files:
        print(f'No STAR files matched {args.pattern!r} in {args.input_dir}')
        return 2

    per_file_outputs = [os.path.join(args.output_dir, path.name) for path in files]
    combined_path = None
    if args.combine:
        combined_path = args.combined_name
        if not os.path.isabs(combined_path) and os.path.dirname(combined_path) == '':
            combined_path = os.path.join(args.output_dir, combined_path)
    try:
        validate_output_plan(
            inputs=files,
            per_file_outputs=per_file_outputs,
            combined_output=combined_path,
            overwrite=args.overwrite,
            allow_existing=True,
            context='STA-06',
        )
    except (OutputCollisionError, OutputExistsError) as exc:
        print(f'[error] {exc}')
        return 2

    global INTERPO_PERIOD_A, BIN, BIN1_PIXEL_SIZE, INTERP_MODE
    global USE_POSTPROCESS, APPLY_RANSAC, OUTLIER_REMOVAL_ENABLED
    global _global_auto_interpo_period_A

    INTERPO_PERIOD_A = None if args.auto_period else float(args.period)
    BIN = int(args.bin)
    BIN1_PIXEL_SIZE = float(args.bin1_pixel_size)
    INTERP_MODE = args.interp_mode
    USE_POSTPROCESS = bool(args.postprocess)
    APPLY_RANSAC = bool(args.ransac)
    # The source did not expose a global outlier switch; use a module attribute
    # read by process_star_file, defaulting to the source behaviour (enabled).
    OUTLIER_REMOVAL_ENABLED = bool(args.outlier_removal)
    _global_auto_interpo_period_A = None

    print(
        f'Found {len(files)} .star files in `{args.input_dir}`; '
        f'period={INTERPO_PERIOD_A} Angstrom, bin={BIN}, '
        f'bin1_pixel_size={BIN1_PIXEL_SIZE}, combine={args.combine}'
    )
    combined_parts = []
    failed = 0
    for path in files:
        out_path = os.path.join(args.output_dir, path.name)
        if os.path.exists(out_path) and not args.overwrite:
            print(f'[skip] existing output (use --overwrite to replace): {out_path}')
            continue
        print(f'[file] Processing `{path.name}`')
        try:
            particles_out = process_star_file(str(path), out_path, overwrite=args.overwrite)
        except (StarContractError, OutputExistsError, ValueError) as exc:
            failed += 1
            print(f'[error] {path.name}: {exc}')
            continue
        if particles_out is not None:
            combined_parts.append(particles_out)

    if args.combine and combined_parts and failed == 0:
        combined = pd.concat(combined_parts, ignore_index=True)
        print(f'[combine] Writing combined star to `{combined_path}` ...')
        try:
            write_star(combined, combined_path, overwrite=args.overwrite)
        except OutputExistsError as exc:
            print(f'[error] combined output: {exc}')
            return 1
        print('[combine] Combined star written.')
    elif args.combine and failed:
        print('[combine] skipped: per-file failure(s) would make the combined STAR incomplete')
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
