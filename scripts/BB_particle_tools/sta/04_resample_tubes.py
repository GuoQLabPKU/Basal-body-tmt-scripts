"""STA-04: spline/linear resampling of sorted helical tubes.

Resample helical-tube particle coordinates along each tube using parametric spline
or linear interpolation, produce evenly-spaced sampling (in pixels) according to
an interpolation period (脜 -> pixels). Compute direction vectors between consecutive
resampled points and convert them to rlnAngleTiltPrior / rlnAnglePsiPrior using the
same convention as 3TubeSorter_GAPSTOP_v2.py:
    v = [sin(theta)*cos(psi), sin(theta)*sin(psi), cos(theta)]
tilt = degrees(arccos(vz)), psi = degrees(atan2(vy, vx)) normalized to [-180,180).
Also set rlnAngleTilt / rlnAnglePsi to the prior values and set rlnAngleRot to the
circular mean over original tube sample points.

Provenance
----------
Original source: ``BB_STA/4SplitTube_Resampling_Spline_v6.py``
(STA-04, byte-identical source SHA-256
``23d195b31700ce19aac0b7daec8f1dfdd1007d2db60f041468b1637c2f24800f``).
The production configuration of that file was nominally 80 脜 and bin 6.

Command line
------------
::

    python 04_resample_tubes.py --input-dir <sorted-dir> --output-dir <out-dir>
    python 04_resample_tubes.py --input-dir <sorted-dir> --output-dir <out-dir> \
        --star-mode 1 --period 80 --bin 6 --bin1-pixel-size 1.54
    python 04_resample_tubes.py --input-dir <sorted-dir> --validate-only

The module is import-safe and writes nothing at import time.  Existing outputs
are skipped unless ``--overwrite`` is given.  Lengths and periods are in 脜;
coordinates are in current-bin pixels; the pixel size is
``bin1_pixel_size * bin`` 脜 per pixel.

Scientific behaviour retained and one documented correction
-----------------------------------------------------------
* Resampling, endpoint-perturbation search, robust fit score, outlier removal,
  RANSAC option, angle/prior conversion and circular-mean rot are unchanged.
* Legacy per-tube ``卤10%`` period scaling remains ON by default
  (``AUTO_PERIOD_CLAMP_RATIO = 0.1``); use ``--no-adaptive-period`` for the
  unclamped nominal period.  This scaling is applied to the already computed
  target interval.
* ``--star-mode 2`` (SPA-style) computes ``cos_theta`` from the robust mean
  particle direction and must multiply the target interval by it.  The source
  computed that factor and then immediately overwrote it in the per-tube
  scaling block.  The fix below preserves the factor; ``--star-mode 1`` output
  is bit-for-bit on the same formula path as before.  A synthetic test covers
  this case.
"""
import argparse
import os
import math as m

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

# --- Configuration (defaults; no project path or batch name is baked in) ---
# Interpolation parameters
star_mode = 1                 # 1 for STA; 2 for SPA
interpo_period = 80.0         # Default interpolation period (脜); can be auto-estimated
bin = 6                       # Current bin
bin1_pixel_size = 1.54        # Bin1 pixel size (脜)

# Spline parameters
spline_smoothing = 25         # splprep smoothing parameter; 0 -> exact interpolation
min_points_for_spline = 2     # Minimum points to use spline; otherwise linear fallback

# Preprocessing / extension options
APPLY_RANSAC_OUTLIERS_REMOVAL = False   # Enable RANSAC-based pre-cleaning for each tube
RANSAC_DISTANCE_THRESHOLD = 5.0        # RANSAC inlier distance threshold (pixels)
RANSAC_MIN_INLIER_RATION = 0.8         # Minimal inlier ratio for early acceptance
RANSAC_DEGREE = 3                      # Polynomial degree for RANSAC tube-axis fitting

OUTLIER_REMOVAL_ENABLED = True         # Enable robust distance/angle-based outlier removal
OUTLIER_DIST_SIGMA = 2                 # Robust sigma multiplier for neighbor distance pruning
OUTLIER_ANGLE_SIGMA = 2                # Robust sigma multiplier for local bending angle pruning; None to disable

AUTO_INTERPO_PERIOD = False            # Auto-learn interpolation period from data (脜)
AUTO_PERIOD_CLAMP_RATIO = 0.1          # Per-tube period allowed deviation ratio from global (卤10%)
ADAPTIVE_PERIOD = True                 # Apply the legacy 卤10% per-tube scaling

# Interpolation mode
# 'endpoint': endpoints / global smoothness come first
# 'datafit' : given period, prefer closer fit to original data (global error minimal)
INTERP_MODE = 'datafit'  # 'datafit' or 'endpoint'

# Global cache for auto-estimated period (脜) so that multiple files share it
_global_auto_interpo_period_A = None

def find_col(df, name):
    """Find column name `name` or `_{name}` in DataFrame."""
    if name in df.columns:
        return name
    alt = '_' + name
    if alt in df.columns:
        return alt
    return None


def compute_target_interval_pixels(
    base_period_A,
    pixel_size_A_per_px,
    star_mode_value,
    cos_theta_mean=None,
    median_step_px=None,
    adaptive=True,
    clamp_ratio=AUTO_PERIOD_CLAMP_RATIO,
):
    """Return the target sampling interval in current-bin pixels.

    This is the single place that combines the three period factors:

    1. nominal ``period_A / pixel_size``;
    2. the SPA projection factor ``cos_theta`` for ``star_mode == 2``;
    3. the legacy per-tube ``卤clamp_ratio`` adjustment driven by the median
       neighbour distance of the tube.

    The legacy code computed (1) and (2), then replaced the result with
    ``(1) * alpha`` in the per-tube block, dropping (2).  Applying ``alpha``
    multiplicatively keeps the legacy STA result and restores the SPA factor.
    """
    period = float(base_period_A)
    pixel_size = float(pixel_size_A_per_px)
    if pixel_size <= 0.0:
        raise ValueError('pixel size must be positive')
    global_interval = period / pixel_size

    target = global_interval
    if int(star_mode_value) == 2:
        if cos_theta_mean is None:
            raise ValueError('star_mode=2 requires a finite cos_theta_mean')
        cos_theta = float(np.clip(float(cos_theta_mean), 1e-3, 1.0))
        target *= cos_theta

    if adaptive and median_step_px is not None:
        step = float(median_step_px)
        if np.isfinite(step) and step > 0.0 and global_interval > 0.0:
            ratio = float(clamp_ratio)
            low = 1.0 - ratio
            high = 1.0 + ratio
            alpha = float(np.clip(step / global_interval, low, high))
            target *= alpha
    return float(target)


def compute_arc_length(pts):
    """Compute cumulative arc length for a set of 3D points and return an array."""
    pts = np.asarray(pts, dtype=float)
    if pts.shape[0] < 2:
        return np.zeros(pts.shape[0], dtype=float)
    diffs = np.diff(pts, axis=0)
    seglen = np.linalg.norm(diffs, axis=1)
    return np.concatenate(([0.0], np.cumsum(seglen)))


def _compute_fit_score(pts, s, tck):
    """
    Evaluate the spline `tck` on the same normalized arc-length parameter
    and compute a robust global fit score: median distance + MAD.
    Lower score means better fit to original tube points.
    """
    pts = np.asarray(pts, dtype=float)
    n = pts.shape[0]
    if n == 0:
        return np.inf

    # Map arc length s into normalized parameter t in [0, 1]
    if s[-1] <= s[0]:
        return np.inf
    t = (s - s[0]) / (s[-1] - s[0])

    # Evaluate spline at t
    x_new, y_new, z_new = interpolate.splev(t, tck)
    c = np.vstack([x_new, y_new, z_new]).T

    # Point-to-curve distances
    diffs = pts - c
    d = np.linalg.norm(diffs, axis=1)

    # Robust score: median + scaled MAD
    med = np.median(d)
    mad = np.median(np.abs(d - med)) if d.size > 1 else 0.0
    score = med + 1.4826 * mad
    return float(score)

def generate_endpoint_perturbations(pts, strength_list=(0.0, 0.3, 0.6)):
    """
    Generate a list of slightly perturbed versions of `pts` by moving endpoints
    along local directions. This is a heuristic to explore different endpoint
    configurations without changing the interior points.

    Parameters
    ----------
    pts : array-like, shape (N, 3)
        Original 3D points on one tube.
    strength_list : iterable of floats
        Factors for how strong to move endpoints, in units of local segment
        length (e.g. 0.3 means move by 0.3 * |p1 - p0|).

    Returns
    -------
    candidates : list of ndarray
        Each entry has shape (N, 3), same length as `pts`.
    """
    P = np.asarray(pts, dtype=float)
    n = P.shape[0]
    if n < 3:
        # Too few points; do not perturb
        return [P]

    # Local directions at both ends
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
            # no change
            candidates.append(P.copy())
            continue

        # Move endpoints along local directions
        Q = P.copy()
        Q[0] = Q[0] - alpha * v0 * n0   # move slightly inward
        Q[-1] = Q[-1] + alpha * v1 * n1  # move slightly outward

        candidates.append(Q)

    return candidates

def fit_spline_with_endpoint_search(points,
                                    candidate_smoothings=(0.0, 1.0, 3.0, 6.0, 10.0),
                                    endpoint_strengths=(0.0, 0.3, 0.6)):
    """
    For a single tube, perform a small search over perturbed endpoints and
    smoothing parameters, then pick the spline that best matches the original
    unperturbed points according to `_compute_fit_score`.

    This is a constrained resampling heuristic: explicitly try multiple
    endpoint configurations and choose the one whose spline stays closest to
    the real data points overall (in a robust sense).

    Returns
    -------
    best_tck : tuple or None
        Spline representation returned by `splprep`, or None if all fits fail.
    """
    pts = np.asarray(points, dtype=float)
    n = pts.shape[0]
    if n < min_points_for_spline:
        return None

    # Arc-length on original points
    s_orig = compute_arc_length(pts)
    if s_orig[-1] <= s_orig[0]:
        return None

    best_tck = None
    best_score = np.inf

    # Try different endpoint perturbations
    perturbed_list = generate_endpoint_perturbations(pts, strength_list=endpoint_strengths)

    for P_pert in perturbed_list:
        # For each perturbed version, we still call fit_best_spline_for_tube
        # to search multiple smoothing parameters + endpoint penalty.
        tck = fit_best_spline_for_tube(P_pert,
                                       candidate_smoothings=candidate_smoothings)
        if tck is None:
            continue

        # IMPORTANT: evaluate fit score against ORIGINAL points / arc-length,
        # not the perturbed ones. This enforces "stay close to the real data".
        score = _compute_fit_score(pts, s_orig, tck)
        if not np.isfinite(score):
            continue

        if score < best_score:
            best_score = score
            best_tck = tck

    return best_tck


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

    # Adjacent vectors along the fitted curve
    diffs = np.diff(c, axis=0)
    norms = np.linalg.norm(diffs, axis=1)

    # Adjacent-segment angles (in degrees)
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

    m = len(angs)
    k = max(2, int(0.15 * m))  # Use ~15% of segments at each end as "endpoint" region
    end_idx = np.r_[0:k, m - k:m]
    mid_idx = np.setdiff1d(np.arange(m), end_idx)
    if mid_idx.size == 0:
        return 0.0

    mid_med = np.median(angs[mid_idx])
    end_med = np.median(angs[end_idx])

    # If endpoint bending is not significantly larger than mid region, no penalty
    if end_med <= mid_med * 1.5:
        return 0.0

    # Penalty grows with the ratio of endpoint bending to mid bending
    penalty = (end_med / (mid_med + 1e-6) - 1.5)
    return float(max(penalty, 0.0))

def fit_best_spline_for_tube(points,
                             candidate_smoothings=(0.0, 1.0, 3.0, 6.0, 10.0)):
    """
    Given 3D points of a tube, search over multiple smoothing parameters and
    return the spline `tck` that best fits original points according to a
    robust score (and optional endpoint bend penalty).

    Return None if fitting fails or not enough points.
    """
    pts = np.asarray(points, dtype=float)
    n = pts.shape[0]
    if n < min_points_for_spline:
        return None

    # Arc-length parameter
    s = compute_arc_length(pts)
    total_len = float(s[-1]) if n > 1 else 0.0
    if total_len <= 0.0:
        return None

    t = (s - s[0]) / (s[-1] - s[0]) if s[-1] > s[0] else np.zeros_like(s)

    best_tck = None
    best_score = np.inf

    # Only in 'datafit' mode we add endpoint bend penalty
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
            lam = 0.5  # strength of endpoint penalty
            score = base_score * (1.0 + lam * penalty)
        else:
            score = base_score

        if score < best_score:
            best_score = score
            best_tck = tck

    return best_tck


def resample_curve_spline(points,
                          target_interval_pixels,
                          use_multi_spline_search=None,
                          candidate_smoothings=(0.0, 1.0, 3.0, 6.0, 10.0)):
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

    # Number of target samples determined purely by period, not changed here
    n_samples = int(max(2, m.floor(total_len / float(target_interval_pixels)) + 1))
    s_new = np.linspace(0.0, total_len, n_samples)

    # Too few points -> direct linear interpolation
    if n < min_points_for_spline:
        resampled = np.zeros((n_samples, 3), dtype=float)
        for dim in range(3):
            resampled[:, dim] = np.interp(s_new, s, points[:, dim])
        return resampled

    # Normalize arc-length to parameter t in [0, 1]
    if s[-1] > s[0]:
        t = (s - s[0]) / (s[-1] - s[0])
        t_new = (s_new - s[0]) / (s[-1] - s[0])
    else:
        t = np.zeros_like(s)
        t_new = np.zeros_like(s_new)

    # Decide whether to use multi-spline search based on mode or explicit flag
    if use_multi_spline_search is None:
        use_multi = (INTERP_MODE == 'datafit')
    else:
        use_multi = bool(use_multi_spline_search)

    tck = None

    if use_multi:
        # Use endpoint-perturbed + multi-smoothing search
        tck = fit_spline_with_endpoint_search(
            points,
            candidate_smoothings=candidate_smoothings,
            endpoint_strengths=(0.0, 0.2, 0.4, 0.6),
        )

    # Fallback: single smoothing (original global behavior)
    if tck is None:
        if use_multi:
            # Try original multi-spline search without endpoint perturbation
            tck = fit_best_spline_for_tube(points,
                                           candidate_smoothings=candidate_smoothings)
        if tck is None:
            try:
                tck, _ = interpolate.splprep(points.T, u=t, s=float(spline_smoothing))
            except Exception:
                # If spline fails, fall back to linear interpolation
                resampled = np.zeros((n_samples, 3), dtype=float)
                for dim in range(3):
                    resampled[:, dim] = np.interp(s_new, s, points[:, dim])
                return resampled

    # Evaluate final spline at t_new
    try:
        x_new, y_new, z_new = interpolate.splev(t_new, tck)
        resampled = np.vstack([x_new, y_new, z_new]).T
        return resampled
    except Exception:
        # Last-resort fallback to linear interpolation
        resampled = np.zeros((n_samples, 3), dtype=float)
        for dim in range(3):
            resampled[:, dim] = np.interp(s_new, s, points[:, dim])
        return resampled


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

    Convention is the same as in `starfile_SPA_v4.py`:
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

    Parameters:
      vectors: array of shape [N, 3], assumed normalized or near-normalized.
      angle_sigma_vec: multiplier for robust angular threshold in degrees.
                       If <= 0, return simple normalized mean.

    Returns:
      v_mean: unit vector (3,), fallback to [0,0,1] if degenerate.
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
        # Simple normalized mean
        v_sum = np.sum(vecs, axis=0)
        norm_sum = np.linalg.norm(v_sum)
        if norm_sum <= 0.0:
            return np.array([0.0, 0.0, 1.0], dtype=float)
        return v_sum / norm_sum

    # 1) coarse mean
    v_sum0 = np.sum(vecs, axis=0)
    norm0 = np.linalg.norm(v_sum0)
    if norm0 <= 0.0:
        return np.array([0.0, 0.0, 1.0], dtype=float)
    v_mean0 = v_sum0 / norm0

    # 2) angular deviation w.r.t v_mean0
    dots = np.clip(vecs @ v_mean0, -1.0, 1.0)
    angles_rad = np.arccos(dots)        # [N]
    angles_deg = np.degrees(angles_rad)

    med = np.median(angles_deg)
    mad = np.median(np.abs(angles_deg - med)) if angles_deg.size > 1 else 0.0
    robust_std = 1.4826 * mad if mad > 0.0 else 0.0

    if robust_std <= 0.0:
        # All directions nearly identical
        return v_mean0

    thr = med + angle_sigma_vec * robust_std
    keep = angles_deg <= thr
    if not np.any(keep):
        # all flagged, fall back
        return v_mean0

    vecs_good = vecs[keep]
    v_sum = np.sum(vecs_good, axis=0)
    norm_sum = np.linalg.norm(v_sum)
    if norm_sum <= 0.0:
        return v_mean0
    return v_sum / norm_sum

def clamp_tilt_relion(tilt_deg: float) -> float:
    """
    Map arbitrary tilt to Relion convention [0,180].
    """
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
    Returns (tilt_deg, psi_deg), psi normalized to [-180,180).
    """
    v = np.asarray(vec, dtype=float).reshape(3,)
    norm = np.linalg.norm(v)
    if norm == 0.0:
        # Degenerate vector: set to +Z
        v = np.array([0.0, 0.0, 1.0], dtype=float)
    else:
        v = v / norm
    vz = float(np.clip(v[2], -1.0, 1.0))
    # tilt / psi sign convention consistent with 3TubeSorter_GAPSTOP_v2.py
    tilt = float(np.degrees(np.arccos(vz)))
    psi = float(np.degrees(np.arctan2(v[1], v[0])))

    tilt = - tilt
    psi = -psi + 180
    tilt = clamp_tilt_relion(tilt)
    #psi = normalize_psi_deg(psi)

    return float(tilt), float(psi)


def circular_mean_deg(angles_deg):
    """
    Circular mean of angles in degrees; return value normalized to [-180,180).
    Returns 0 for empty input.
    """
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


def build_resampled_rows(template_row,
                         resampled_pts,
                         tube_id,
                         area_id,
                         mean_rot,
                         colmap,
                         overwrite_angles: bool = True,
                         write_priors: bool = True):
    """
    Build a DataFrame of resampled rows using a template row (first particle in the tube).
    When overwrite_angles is False, keep rlnAngleTilt / rlnAnglePsi from template.
    When write_priors is False, do not modify rlnAngleTiltPrior / rlnAnglePsiPrior.
    """
    resampled_pts = np.asarray(resampled_pts, dtype=float)
    n = len(resampled_pts)
    if n == 0:
        return pd.DataFrame([])

    # Duplicate the template row n times as a base
    if isinstance(template_row, pd.Series):
        base = pd.DataFrame([template_row] * n).reset_index(drop=True)
    else:
        # Assume already a single-row DataFrame
        base = pd.concat([template_row] * n, ignore_index=True)

    # ---- Column name handling ----
    col_x = colmap['rlnCoordinateX']
    col_y = colmap['rlnCoordinateY']
    col_z = colmap.get('rlnCoordinateZ', None)

    if col_z is None:
        # If there is no Z column, create one filled with zeros
        col_z = 'rlnCoordinateZ'
        if col_z not in base.columns:
            base[col_z] = 0.0

    col_tilt = colmap.get('rlnAngleTilt') or 'rlnAngleTilt'
    col_psi = colmap.get('rlnAnglePsi') or 'rlnAnglePsi'
    col_rot = colmap.get('rlnAngleRot') or 'rlnAngleRot'
    col_tilt_prior = colmap.get('rlnAngleTiltPrior') or 'rlnAngleTiltPrior'
    col_psi_prior = colmap.get('rlnAnglePsiPrior') or 'rlnAnglePsiPrior'
    col_tube = colmap.get('rlnHelicalTubeID') or 'rlnHelicalTubeID'
    col_area = colmap.get('rlnAreaID') or 'rlnAreaID'

    # Ensure coordinate columns exist
    for c in (col_x, col_y, col_z):
        if c not in base.columns:
            base[c] = 0.0

    # Ensure angle-related columns exist
    for c in (col_tilt, col_psi, col_rot, col_tilt_prior, col_psi_prior, col_tube, col_area):
        if c not in base.columns:
            base[c] = 0.0

    # ---- Write coordinates ----
    base[col_x] = resampled_pts[:, 0]
    base[col_y] = resampled_pts[:, 1]
    base[col_z] = resampled_pts[:, 2]

    # ---- Compute direction vectors (differences between adjacent points) ----
    if write_priors or overwrite_angles:
        # compute directions only if any angle or prior needs update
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
            if isinstance(template_row, pd.Series):
                if col_tilt in template_row:
                    base[col_tilt] = template_row[col_tilt]
                if col_psi in template_row:
                    base[col_psi] = template_row[col_psi]
    else:
        # keep all angles and priors as copied from template_row
        pass

    # rot is set to the circular mean for this tube
    base[col_rot] = float(mean_rot)

    # tube / area
    base[col_tube] = tube_id
    base[col_area] = area_id

    return base

def ransac_curve_inliers(points,
                         degree=3,
                         distance_thresh=3.0,
                         max_trials=200,
                         min_inlier_ratio=0.5,
                         random_state=None):
    """
    Use a simple RANSAC scheme to fit a 3D parametric polynomial curve
    x(t), y(t), z(t) and return a boolean inlier mask.

    Parameters:
      - points: (N,3) array of 3D coordinates.
      - degree: polynomial degree (2~3 is usually enough for tube axis).
      - distance_thresh: max distance (pixels) from curve to be treated as inlier.
      - max_trials: maximum number of RANSAC iterations.
      - min_inlier_ratio: if one model reaches this inlier ratio, we early-stop.

    Returns:
      - mask: boolean array of shape (N,), True for inliers.
    """
    pts = np.asarray(points, dtype=float)
    n = pts.shape[0]
    if n < degree + 1:
        # Too few points for RANSAC; keep all
        return np.ones(n, dtype=bool)

    rng = np.random.RandomState(random_state)

    # Use arc-length parameter and normalize to [0,1]
    s = compute_arc_length(pts)
    if s[-1] <= s[0]:
        return np.ones(n, dtype=bool)
    t_all = (s - s[0]) / (s[-1] - s[0])

    best_inliers = None
    best_inlier_count = 0

    sample_size = degree + 1  # Need at least degree+1 points to fit polynomial

    for _ in range(int(max_trials)):
        # Randomly sample indices for polynomial fitting
        idx = rng.choice(n, size=sample_size, replace=False)
        t_sample = t_all[idx]
        p_sample = pts[idx]

        # Degenerate t distribution -> skip
        if np.allclose(t_sample, t_sample[0]):
            continue

        # Fit 3 polynomials x(t), y(t), z(t)
        try:
            coef_x = np.polyfit(t_sample, p_sample[:, 0], deg=degree)
            coef_y = np.polyfit(t_sample, p_sample[:, 1], deg=degree)
            coef_z = np.polyfit(t_sample, p_sample[:, 2], deg=degree)
        except Exception:
            continue

        # Evaluate curve for all t
        px = np.polyval(coef_x, t_all)
        py = np.polyval(coef_y, t_all)
        pz = np.polyval(coef_z, t_all)
        curve = np.vstack([px, py, pz]).T

        # Distances to curve
        d = np.linalg.norm(pts - curve, axis=1)

        inliers = d <= float(distance_thresh)
        inlier_count = int(inliers.sum())
        if inlier_count > best_inlier_count:
            best_inlier_count = inlier_count
            best_inliers = inliers

            if inlier_count >= int(min_inlier_ratio * n):
                # Early stop if we already have enough inliers
                break

    if best_inliers is None:
        # RANSAC completely failed; keep all
        return np.ones(n, dtype=bool)

    # Safety: ensure we do not wipe out nearly all points
    if best_inlier_count < max(3, int(0.3 * n)):
        return np.ones(n, dtype=bool)

    return best_inliers


# python
def remove_outliers_for_tube(points, dist_sigma=3.0, angle_sigma=3.0):
    """
    Outlier removal for a single tube based on:
      1) neighbor distances (primary),
      2) optional local bending angle (curvature-like) if angle_sigma is not None.

    More conservative handling at tube ends to avoid wiping out terminal features.

    angle_sigma:
      - None: do not use angle-based pruning
      - >0:   treat local bending angles that are much larger than the robust
              typical bending as outliers (in units of robust sigma).
    """
    pts = np.asarray(points, dtype=float)
    n = pts.shape[0]
    if n <= 2:
        return np.ones(n, dtype=bool)

    # --- 1. distance-based part (almost same as before) ---
    diffs = np.diff(pts, axis=0)
    d = np.linalg.norm(diffs, axis=1)  # length N-1
    if d.size == 0:
        return np.ones(n, dtype=bool)

    med = np.median(d)
    mad = np.median(np.abs(d - med)) if d.size > 1 else 0.0
    robust_std = 1.4826 * mad if mad > 0 else 0.0
    if robust_std <= 0.0:
        keep = np.ones(n, dtype=bool)
    else:
        thresh = med + float(dist_sigma) * robust_std
        bad_seg = d > thresh  # shape N-1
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

    # --- 2. optional angle / curvature-based pruning ---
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

                # At endpoints we apply stricter angle threshold to remove extreme bends
                endpoint_sigma_factor = 0.5
                endpoint_thresh = med_ang + float(angle_sigma) * endpoint_sigma_factor * robust_std_ang

                for i in range(1, n - 1):
                    if not np.isfinite(angles[i]):
                        continue
                    ang_i = angles[i]

                    # Endpoint region: first/last 10% of points (at least 2)
                    k = max(2, int(0.1 * n))
                    if i <= k or i >= n - 1 - k:
                        thresh_i = endpoint_thresh
                    else:
                        thresh_i = base_thresh

                    if ang_i > thresh_i:
                        keep[i] = False

                # Safety: if almost everything got pruned, revert to distance-only result
                if keep.sum() < 3:
                    keep[:] = True

    return keep


def estimate_interpo_period_from_data(particles, col_x, col_y, col_z, col_tube):
    """
    Estimate a reasonable interpolation period (脜) from tube data.

    Steps:
      1) group by tube_id
      2) compute per-tube neighbor 3D distances
      3) compute robust central tendency (median of per-tube medians in pixels)
      4) convert from pixels to 脜 using global pixel size
    """
    if col_tube not in particles.columns:
        return None

    # Pixel size conversion: 脜 per current-bin pixel
    if bin1_pixel_size is None or bin1_pixel_size <= 0:
        return None
    pixel_size_A_per_pix = float(bin1_pixel_size) * float(bin)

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
        # robust per-tube distance
        med_tube = np.median(d)
        if np.isfinite(med_tube) and med_tube > 0:
            per_tube_medians_pix.append(float(med_tube))

    if not per_tube_medians_pix:
        return None

    global_median_pix = float(np.median(per_tube_medians_pix))
    interpo_period_A = global_median_pix * pixel_size_A_per_pix
    return interpo_period_A


def process_star_file(path_in, path_out, overwrite=False):
    """Read one .star file, resample each tube, and write output.

    Returns the output particles table (for optional combining), or ``None``
    when the file was skipped.
    """
    global _global_auto_interpo_period_A

    df_in, particles, table_key = read_star(path_in)
    particles = particles.copy().reset_index(drop=True)

    # Find column names (support underscored variants)
    col_tube = find_col(particles, 'rlnHelicalTubeID') or 'rlnHelicalTubeID'
    col_area = find_col(particles, 'rlnAreaID') or 'rlnAreaID'
    col_x = find_col(particles, 'rlnCoordinateX')
    col_y = find_col(particles, 'rlnCoordinateY')
    col_z = find_col(particles, 'rlnCoordinateZ')
    col_rot = find_col(particles, 'rlnAngleRot') or 'rlnAngleRot'
    col_tilt = find_col(particles, 'rlnAngleTilt') or 'rlnAngleTilt'
    col_psi = find_col(particles, 'rlnAnglePsi') or 'rlnAnglePsi'

    require_columns(particles, (col_x, col_y), f'{path_in} (STA-04)')

    # Convert coordinates to numeric
    particles[col_x] = pd.to_numeric(particles[col_x], errors='coerce').fillna(0.0)
    particles[col_y] = pd.to_numeric(particles[col_y], errors='coerce').fillna(0.0)
    if col_z is not None:
        particles[col_z] = pd.to_numeric(particles[col_z], errors='coerce').fillna(0.0)
    else:
        col_z = 'rlnCoordinateZ'
        particles[col_z] = 0.0

    # Ensure tube/area/rot columns exist
    if col_tube not in particles.columns:
        particles[col_tube] = -1
    if col_area not in particles.columns:
        particles[col_area] = 0
    if col_rot is None:
        col_rot = 'rlnAngleRot'
    if col_rot not in particles.columns:
        particles[col_rot] = 0.0

    # Pixel size conversion: 脜 -> pixels
    if bin1_pixel_size is not None and bin1_pixel_size > 0:
        pixel_size = float(bin1_pixel_size) * float(bin)
    else:
        pixel_size = 1.54

    # --- Auto-estimate interpo_period if enabled and not yet known ---
    if AUTO_INTERPO_PERIOD and _global_auto_interpo_period_A is None:
        est_A = estimate_interpo_period_from_data(particles, col_x, col_y, col_z, col_tube)
        if est_A is not None and est_A > 0:
            _global_auto_interpo_period_A = est_A
            print(f'[auto-period] Estimated global interpolation period = {_global_auto_interpo_period_A:.3f} 脜')
        else:
            print('[auto-period] Estimation failed, fallback to configured interpo_period')
            _global_auto_interpo_period_A = None

    # Decide base period in 脜 for this run
    if AUTO_INTERPO_PERIOD and _global_auto_interpo_period_A is not None:
        base_interpo_period_A = _global_auto_interpo_period_A
    else:
        base_interpo_period_A = float(interpo_period)

    out_rows = []

    # Collect tube ids (exclude -1 / NaN), ascending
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

    # Process each tube
    for tid in tube_ids:
        df_tube = particles[particles[col_tube] == tid]
        if df_tube.shape[0] < 2:
            continue

        area_vals = pd.unique(df_tube[col_area]) if col_area in df_tube.columns else [0]
        # Use first area id in this tube (usually a single area per tube)
        try:
            area_id = int(area_vals[0])
        except Exception:
            area_id = 0

        x = df_tube[col_x].to_numpy(dtype=float)
        y = df_tube[col_y].to_numpy(dtype=float)
        z = df_tube[col_z].to_numpy(dtype=float)
        pts = np.vstack([x, y, z]).T

        # Optional: RANSAC-based pre-cleaning
        if APPLY_RANSAC_OUTLIERS_REMOVAL:
            ransac_inliers = ransac_curve_inliers(
                pts,
                degree=int(RANSAC_DEGREE),
                distance_thresh=float(RANSAC_DISTANCE_THRESHOLD),
                max_trials=200,
                min_inlier_ratio=float(RANSAC_MIN_INLIER_RATION),
                random_state=0,
            )
            pts_ransac = pts[ransac_inliers]
            if pts_ransac.shape[0] >= 3:
                if pts_ransac.shape[0] < pts.shape[0]:
                    print(f'[tube-ransac] Tube {tid}: kept {pts_ransac.shape[0]} / {pts.shape[0]} points after RANSAC')
                pts = pts_ransac
            else:
                print(f'[tube-ransac] Tube {tid}: RANSAC left too few points, skip RANSAC pruning')

        # --- Optional outlier removal per tube ---
        if OUTLIER_REMOVAL_ENABLED and pts.shape[0] >= 4:
            keep_mask = remove_outliers_for_tube(pts, dist_sigma=OUTLIER_DIST_SIGMA,angle_sigma=OUTLIER_ANGLE_SIGMA)
            pts_kept = pts[keep_mask]
            if pts_kept.shape[0] < 3:
                # Too few points remain; skip this tube
                print(f'[tube-outlier] Tube {tid}: too few points after outlier removal; skip')
                continue
            if pts_kept.shape[0] < pts.shape[0]:
                print(f'[tube-outlier] Tube {tid}: kept {pts_kept.shape[0]} / {pts.shape[0]} points after filtering')
            pts = pts_kept

        cos_theta_mean = None
        if star_mode == 2:
            # compute per-particle direction vectors
            dir_list = []
            for _, row in df_tube.iterrows():
                v = compute_particle_direction_vector_simple(row)
                dir_list.append(v)
            dir_arr = np.vstack(dir_list) if dir_list else np.zeros((0, 3), dtype=float)

            # robust mean direction based on angles
            v_mean = robust_mean_direction(dir_arr, angle_sigma_vec=3.0)
            vx, vy, vz = float(v_mean[0]), float(v_mean[1]), float(v_mean[2])

            # projection factor : cos_theta ~ sqrt(vx^2 + vy^2)
            cos_theta_mean = float(np.sqrt(vx * vx + vy * vy))
            cos_theta_mean = float(np.clip(cos_theta_mean, 1e-3, 1.0))

        # --- Per-tube period adjustment (legacy 卤10%, applied multiplicatively here) ---
        # The legacy block replaced the SPA cos(theta) factor instead of scaling it;
        # compute_target_interval_pixels() keeps both factors.
        diffs_tube = np.diff(pts, axis=0)
        d_tube = np.linalg.norm(diffs_tube, axis=1)
        if d_tube.size > 0 and np.all(np.isfinite(d_tube)):
            med_tube_pix = float(np.median(d_tube))
        else:
            med_tube_pix = None

        target_interval_pixels = compute_target_interval_pixels(
            base_period_A=base_interpo_period_A,
            pixel_size_A_per_px=pixel_size,
            star_mode_value=star_mode,
            cos_theta_mean=cos_theta_mean,
            median_step_px=med_tube_pix,
            adaptive=ADAPTIVE_PERIOD,
        )
        if target_interval_pixels <= 0.0:
            continue

        # --- Compute mean rot angle for this tube (circular mean) ---
        rot_vals = df_tube[col_rot].to_numpy(dtype=float)
        mean_rot = circular_mean_deg(rot_vals)
        if star_mode != 2:
            mean_rot = mean_rot
        # Use the first particle row as template
        template_row = df_tube.iloc[0]

        # Resample curve
        resampled_pts = resample_curve_spline(pts, target_interval_pixels=target_interval_pixels)
        if resampled_pts.shape[0] == 0:
            continue

        colmap = {
            'rlnCoordinateX': col_x,
            'rlnCoordinateY': col_y,
            'rlnCoordinateZ': col_z,
            'rlnAngleRot': col_rot,
            'rlnHelicalTubeID': col_tube,
            'rlnAreaID': col_area,
            'rlnAngleTilt': find_col(particles, 'rlnAngleTilt'),
            'rlnAnglePsi': find_col(particles, 'rlnAnglePsi'),
            'rlnAngleTiltPrior': find_col(particles, 'rlnAngleTiltPrior'),
            'rlnAnglePsiPrior': find_col(particles, 'rlnAnglePsiPrior'),
        }

        df_resampled = build_resampled_rows(
            template_row=template_row,
            resampled_pts=resampled_pts,
            tube_id=tid,
            area_id=area_id,
            mean_rot=mean_rot,
            colmap=colmap,
            overwrite_angles=(star_mode != 2),  # SPA: do not overwrite tilt/psi
            write_priors=(star_mode != 2),  # SPA: do not write priors either
        )
        out_rows.append(df_resampled)

    if out_rows:
        particles_out = pd.concat(out_rows, ignore_index=True)
        print(f'[resample] `{os.path.basename(path_in)}` -> {len(particles_out)} resampled particles')
    else:
        print(f'[resample] `{os.path.basename(path_in)}`: no tubes processed; copy original')
        particles_out = particles.copy()

    df_out = rebuild_star(df_in, particles_out, table_key)
    written = write_star(df_out, path_out, overwrite=overwrite)
    print(f'[resample] wrote `{written}`')
    return particles_out



def validate_inputs(input_path, pattern=DEFAULT_PATTERN):
    """Check the sorted-tube schema and report tube counts; write nothing."""
    files = iter_star_files(input_path, pattern)
    if not files:
        raise StarContractError(f'no STAR files matched {pattern!r} in {input_path}')
    total = 0
    for path in files:
        _obj, df, _key = read_star(path)
        col_x = find_col(df, 'rlnCoordinateX') or 'rlnCoordinateX'
        col_y = find_col(df, 'rlnCoordinateY') or 'rlnCoordinateY'
        require_columns(df, (col_x, col_y), f'{path} (STA-04)')
        col_tube = find_col(df, 'rlnHelicalTubeID')
        if col_tube is None:
            raise StarContractError(f'{path}: missing rlnHelicalTubeID')
        n_tubes = 0
        for value in pd.unique(df[col_tube]):
            try:
                if int(value) >= 0:
                    n_tubes += 1
            except Exception:
                continue
        print(f'[validate] {path.name}: particles={len(df)} tubes={n_tubes} xy=ok')
        total += len(df)
    print(f'[validate] {len(files)} file(s), {total} particle row(s); no output written')
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='STA-04: resample sorted helical tubes and update coordinates/orientations.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--input-dir', '--input', dest='input_dir', required=True, help='directory of sorted STAR files (or one STAR file)')
    parser.add_argument('--output-dir', help='output directory (required unless --validate-only is used)')
    parser.add_argument('--pattern', default=DEFAULT_PATTERN, help='input glob (default: %(default)s)')
    parser.add_argument('--star-mode', type=int, choices=(1, 2), default=1, help='1: STA spacing; 2: SPA projection by cos(theta)')
    parser.add_argument('--period', type=float, default=80.0, help='interpolation period in Angstrom (default: %(default)s)')
    parser.add_argument('--auto-period', action='store_true', help='estimate the period from median tube step instead of --period')
    parser.add_argument('--bin', type=int, default=6, help='current binning (default: %(default)s)')
    parser.add_argument('--bin1-pixel-size', type=float, default=1.54, help='Angstrom per bin1 pixel (default: %(default)s)')
    parser.add_argument('--interp-mode', choices=('datafit', 'endpoint'), default='datafit', help='spline search objective (default: %(default)s)')
    parser.add_argument('--no-adaptive-period', dest='adaptive_period', action='store_false', help='disable the legacy per-tube +/-10%% period scaling')
    parser.add_argument('--no-outlier-removal', dest='outlier_removal', action='store_false', help='disable robust distance/angle outlier pruning')
    parser.add_argument('--ransac', dest='ransac', action='store_true', help='enable optional RANSAC pre-cleaning')
    parser.add_argument('--combine', action='store_true', help='also write one combined STAR of all outputs')
    parser.add_argument('--combined-name', default='resampled_combined.star', help='combined output name or path (default: %(default)s)')
    add_overwrite_argument(parser)
    add_validate_argument(parser)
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
            context='STA-04',
        )
    except (OutputCollisionError, OutputExistsError) as exc:
        print(f'[error] {exc}')
        return 2

    global star_mode, interpo_period, bin, bin1_pixel_size
    global AUTO_INTERPO_PERIOD, ADAPTIVE_PERIOD, INTERP_MODE
    global OUTLIER_REMOVAL_ENABLED, APPLY_RANSAC_OUTLIERS_REMOVAL
    global _global_auto_interpo_period_A

    star_mode = int(args.star_mode)
    interpo_period = float(args.period)
    bin = int(args.bin)
    bin1_pixel_size = float(args.bin1_pixel_size)
    AUTO_INTERPO_PERIOD = bool(args.auto_period)
    ADAPTIVE_PERIOD = bool(args.adaptive_period)
    INTERP_MODE = args.interp_mode
    OUTLIER_REMOVAL_ENABLED = bool(args.outlier_removal)
    APPLY_RANSAC_OUTLIERS_REMOVAL = bool(args.ransac)
    _global_auto_interpo_period_A = None

    print(
        f'Found {len(files)} .star files in `{args.input_dir}`; '
        f'star_mode={star_mode}, period={interpo_period} Angstrom, bin={bin}, '
        f'bin1_pixel_size={bin1_pixel_size}, adaptive_period={ADAPTIVE_PERIOD}'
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
        combined_particles = pd.concat(combined_parts, ignore_index=True)
        print(f'[combine] Writing combined star to `{combined_path}` ...')
        try:
            write_star(combined_particles, combined_path, overwrite=args.overwrite)
        except OutputExistsError as exc:
            print(f'[error] combined output: {exc}')
            return 1
        print('[combine] Combined star written.')
    elif args.combine and failed:
        print('[combine] skipped: per-file failure(s) would make the combined STAR incomplete')
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())

