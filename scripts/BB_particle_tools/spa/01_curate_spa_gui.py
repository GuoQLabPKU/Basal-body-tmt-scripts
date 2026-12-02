"""
SPA-01: interactive lasso curation of SPA particle STAR tables plus a headless
resume/merge audit.

The interactive window shows one micrograph at a time, overlays the particles
stored in a RELION STAR file, and writes:

  * one ``<micrograph>_mod.star`` per edited micrograph (optics block kept);
  * optionally one lasso polygon (``<micrograph>_lasso_mask.npy``) per micrograph;
  * after the GUI closes, one merged STAR file.

This is a manual selection tool.  It is **not** the upstream 2DTM lasso step,
and the saved polygon is stored in display coordinates (after ``IMG_BIN``
binning), not in raw particle pixels.

Resume behaviour matters here.  ``--modified-dir`` may already contain
per-micrograph STAR files from an earlier session.  The GUI loads only the rows
that survived that earlier session.  When a merged table is written, the
default code below removes the historical deletions for **every** micrograph in
the selected batch, not only the micrographs opened in this session.  Before a
real run, ``--check-only`` prints the legacy and history-aware merge counts so
that the old "history kept per micrograph, merged table re-adds old rows" risk
can be checked without opening a window.

All paths are explicit.  Importing this module performs no file-system writes.
Existing outputs are never overwritten unless ``--force`` is given, and no
output path may overwrite the input STAR.
"""

import argparse
import gc
import linecache
import os
import sys
import tempfile
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import starfile

# ================== runtime configuration ==================
# Paths have no project defaults; main() fills them from the command line.
INPUT_STAR = None
MOTION_DIR_PATH = None
MODI_STAR_DIR = None
MODI_STAR_MERGED = None
MASK_DIR = None
FORCE_OVERWRITE = False
CHECK_ONLY = False
ALLOW_HISTORY_MISMATCH = False
EXPECT_MERGED_COUNT = None

# Batch selection: 0 means all micrographs in one batch.
IMG_BATCH_NUM = 0
IMG_BATCH_INDEX = 1

# Particle visualization
PARTICLE_BIN = 1
SPHERE_BOX_SIZE = 20
LASSO_ALWAYS_ON = True
CONTINUE_MODE = True

# Mask read/write
APPLY_MASK = True

# Image processing config (display only; these do not change particle coordinates)
IMG_BIN = 6
IMG_FILTER = True
LOW_PASS_SIGMA = 0.07
HIGH_PASS_SIGMA = 0.0005

# Image contrast / display config
CONTRAST_STD = 3.0
INVERT_IMAGE = False
GAMMA = 0.9

# ============== global storage for modified particles ==============
MODIFIED_MICROS = {}
STAR_DF_ORIGINAL = None
STAR_CONTAINER_TYPE = None  # 'dict' or 'df'
VISITED_MICROS = set()


# ================== helpers ==================
def read_star_fresh(path):
    """Read a STAR file without starfile/linecache stale-content reuse."""
    linecache.clearcache()
    return starfile.read(path)


def write_star_atomic(data, path):
    """
    Write a STAR file through a temporary path and replace the destination.

    This avoids ``starfile``'s ``<name>~`` backup files and leaves the old
    destination untouched if writing fails.
    """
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


def build_particle_key(df: pd.DataFrame) -> pd.Series:
    """Build the historical (micrograph, X, Y) key used to resume a session."""
    required = ['rlnMicrographName', 'rlnCoordinateX', 'rlnCoordinateY']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f'Missing key columns for particle matching: {missing}')
    return (
        df['rlnMicrographName'].astype(str)
        + '|'
        + df['rlnCoordinateX'].astype(str)
        + '|'
        + df['rlnCoordinateY'].astype(str)
    )


def read_particles_from_star(star_path):
    """Read star file and cache original df + container type."""
    global STAR_DF_ORIGINAL, STAR_CONTAINER_TYPE

    df = read_star_fresh(star_path)

    if isinstance(df, dict) and 'particles' in df:
        particles = df['particles']
        container_type = 'dict'
    else:
        particles = df
        container_type = 'df'

    if particles is None or len(particles) == 0:
        raise ValueError('No particles table found in the input star file.')

    STAR_DF_ORIGINAL = df
    STAR_CONTAINER_TYPE = container_type
    return df, particles, container_type


def _same_path(path_a, path_b) -> bool:
    return os.path.normcase(os.path.abspath(path_a)) == os.path.normcase(
        os.path.abspath(path_b)
    )


def write_star_safely_local(original_df, particles, container_type, path,
                            force=False, protected_path=None):
    """
    Write a STAR file without dropping the optics block.

    The output must not resolve to the input STAR.  An existing output is an
    error unless ``force`` is true; this keeps a resumed session from silently
    replacing a previous result.
    """
    if protected_path is not None and _same_path(path, protected_path):
        raise ValueError(f'Refusing to overwrite the input STAR file: `{path}`')

    if os.path.exists(path) and not force:
        raise FileExistsError(
            f'Output already exists: `{path}`. Use --force to replace it, '
            f'or choose a fresh output path.'
        )

    if container_type == 'dict' and isinstance(original_df, dict):
        df_out = original_df.copy()
        df_out['particles'] = particles
    else:
        df_out = particles

    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    write_star_atomic(df_out, path)


def select_particles_by_batch(particles: pd.DataFrame,
                              batch_num: int,
                              batch_index: int) -> pd.DataFrame:
    """
    Select a subset of particles by batching micrographs.

    If ``batch_num`` is 0, all micrographs are returned unchanged.  Otherwise
    the micrograph names are sorted, split into batches of at most ``batch_num``
    micrographs, and the 1-based ``batch_index`` batch is returned.
    """
    if 'rlnMicrographName' not in particles.columns:
        raise ValueError('Column `rlnMicrographName` not found in particles.')

    if batch_num is None or batch_num <= 0:
        print('Batch selection disabled (batch_num=0), using all micrographs.')
        return particles.copy()

    if batch_index <= 0:
        raise ValueError(f'IMG_BATCH_INDEX must be >= 1, got {batch_index}.')

    micro_names = (
        particles['rlnMicrographName']
        .astype(str)
        .drop_duplicates()
        .sort_values()
        .to_numpy()
    )
    total_micros = len(micro_names)
    if total_micros == 0:
        print('No micrographs found in particles, nothing to batch.')
        return particles.iloc[0:0].copy()

    # total number of batches
    n_batches = (total_micros + batch_num - 1) // batch_num

    if batch_index > n_batches:
        print(
            f'IMG_BATCH_INDEX={batch_index} is larger than total batches={n_batches}, '
            f'return empty particles.'
        )
        return particles.iloc[0:0].copy()

    # 1-based -> 0-based
    idx0 = (batch_index - 1) * batch_num
    idx1 = min(idx0 + batch_num, total_micros)

    batch_micro_names = set(micro_names[idx0:idx1])
    print(
        f'Batch selection: total_micros={total_micros}, '
        f'batch_num={batch_num}, batch_index={batch_index}/{n_batches}, '
        f'this_batch_micros={len(batch_micro_names)}.'
    )

    mask = particles['rlnMicrographName'].astype(str).isin(batch_micro_names)
    sub = particles.loc[mask].copy()
    print(
        f'Particles in this batch: {len(sub)} / {len(particles)} '
        f'(micrographs {idx0 + 1}..{idx1}).'
    )
    return sub


def read_mrc_image(path):
    """Read a 2D micrograph from .mrc file and return float32 numpy array."""
    import mrcfile

    if not os.path.exists(path):
        raise FileNotFoundError(f'Micrograph file not found: {path}')
    with mrcfile.open(path, permissive=True) as mrc:
        data = mrc.data.copy()

    if data.ndim == 3:
        # assume shape (nz, ny, nx), take first slice
        img = data[0].astype(np.float32)
    else:
        img = data.astype(np.float32)
    return img


def gaussian_filter_fft(img, low_sigma=None, high_sigma=None):
    """Apply Gaussian low-pass / high-pass filter in Fourier domain."""
    ny, nx = img.shape
    fy = np.fft.fftfreq(ny)
    fx = np.fft.fftfreq(nx)
    fy, fx = np.meshgrid(fy, fx, indexing='ij')
    r = np.sqrt(fx ** 2 + fy ** 2)

    H = np.ones_like(img, dtype=np.float32)

    if low_sigma is not None and low_sigma > 0:
        # low-pass: exp(-(r / sigma)^2 / 2)
        lp = np.exp(-0.5 * (r / float(low_sigma)) ** 2, dtype=np.float32)
        H *= lp

    if high_sigma is not None and high_sigma > 0:
        # high-pass: 1 - exp(-(r / sigma)^2 / 2)
        hp = 1.0 - np.exp(-0.5 * (r / float(high_sigma)) ** 2, dtype=np.float32)
        H *= hp

    F = np.fft.fft2(img)
    F_filtered = F * H
    img_filtered = np.fft.ifft2(F_filtered).real.astype(np.float32)
    return img_filtered


def bin_image(img, bin_factor):
    """Simple block-averaging binning with integer bin_factor."""
    if bin_factor <= 1:
        return img.astype(np.float32)
    ny, nx = img.shape
    by = ny // bin_factor
    bx = nx // bin_factor
    img_crop = img[:by * bin_factor, :bx * bin_factor]
    img_bin = img_crop.reshape(by, bin_factor, bx, bin_factor).mean(axis=(1, 3))
    return img_bin.astype(np.float32)


def normalize_contrast(img, n_std=CONTRAST_STD, invert=INVERT_IMAGE, gamma=GAMMA):
    """
    Normalize contrast for visualization.
    1) use mean ± n_std * std as display window;
    2) clip and map to [0, 1];
    3) optional invert (1 - x) and gamma correction.
    """
    mean = float(np.mean(img))
    std = float(np.std(img))
    if std == 0.0:
        img_norm = np.zeros_like(img, dtype=np.float32)
    else:
        lo = mean - n_std * std
        hi = mean + n_std * std
        img_norm = (img - lo) / (hi - lo)

    img_norm = np.clip(img_norm, 0.0, 1.0)

    if invert:
        img_norm = 1.0 - img_norm

    if gamma is not None and gamma > 0 and gamma != 1.0:
        img_norm = np.power(img_norm, 1.0 / float(gamma))

    return img_norm.astype(np.float32)


def normalize_name(name: str) -> str:
    """Return a filesystem-friendly base name without extension."""
    base = os.path.basename(str(name))
    base_no_ext, _ = os.path.splitext(base)
    return base_no_ext.replace(' ', '_')


def apply_global_lasso_masks(particles: pd.DataFrame,
                             mask_dir=None,
                             apply_mask=True) -> pd.DataFrame:
    """
    Apply pre-saved lasso masks as a global preprocessing on all micrographs.

    Global rule:
      - KEEP particles that are INSIDE the polygon mask.
      - DROP particles that are OUTSIDE the polygon mask.
      - If a micrograph has no mask, keep all of its particles.

    Coordinate convention:
      - Lasso mask (saved by GUI) is in display coordinates after image binning:
          x_disp = x_raw * (PARTICLE_BIN / IMG_BIN)
          y_disp = y_raw * (PARTICLE_BIN / IMG_BIN)
      - Here we must use the SAME transformation to map particle coordinates
        before testing whether points are inside the polygon.
    """
    if not apply_mask or not mask_dir:
        print('Mask preprocessing disabled (no --mask-dir or --no-mask), skip.')
        return particles

    from matplotlib.path import Path

    required_cols = ['rlnMicrographName', 'rlnCoordinateX', 'rlnCoordinateY']
    for c in required_cols:
        if c not in particles.columns:
            print(f'Missing required column `{c}` for global mask preprocessing, skip.')
            return particles

    # default: keep all, then drop those outside polygon
    keep_flags = np.ones(len(particles), dtype=bool)

    micro_names = particles['rlnMicrographName'].astype(str).unique()
    total_before = len(particles)
    total_after = 0

    # scale factor should be identical to GUI display logic
    scale = float(PARTICLE_BIN) / float(IMG_BIN)

    for micro_name in micro_names:
        base_mask = load_lasso_mask(micro_name, mask_dir)
        mask_this_micro = (particles['rlnMicrographName'].astype(str) == str(micro_name))
        idx_all = np.nonzero(mask_this_micro.to_numpy())[0]

        if idx_all.size == 0:
            continue

        if base_mask is None:
            # no mask for this micrograph: keep all its particles
            total_after += idx_all.size
            continue

        # polygon is saved in display (x_disp, y_disp) coordinates
        poly = np.asarray(base_mask, dtype=float)
        if poly.ndim != 2 or poly.shape[1] != 2:
            print(f'Invalid mask shape for `{micro_name}`, ignore mask for this micrograph.')
            total_after += idx_all.size
            continue

        # build particle coordinates in the SAME display coordinate system
        sub = particles.iloc[idx_all]
        x_raw = sub['rlnCoordinateX'].to_numpy(dtype=float)
        y_raw = sub['rlnCoordinateY'].to_numpy(dtype=float)
        x_disp = x_raw * scale
        y_disp = y_raw * scale
        pts_xy_disp = np.column_stack([x_disp, y_disp])  # (x_disp, y_disp)

        path = Path(poly)

        # inside == True -> keep; outside -> drop
        inside = path.contains_points(pts_xy_disp)
        keep_local = inside.astype(bool)

        keep_flags[idx_all] = keep_local
        kept_num = int(keep_local.sum())
        total_after += kept_num

        print(
            f'Global mask for `{micro_name}`: keep {kept_num} / {idx_all.size} particles '
            f'(inside polygon).'
        )

    particles_masked = particles.loc[keep_flags].copy()
    print(
        f'Global mask preprocessing done: keep {len(particles_masked)} / {total_before} particles.'
    )
    return particles_masked


def load_particles_for_micrograph_continue(
    particles: pd.DataFrame,
    micro_name,
    modified_dir=None,
    continue_mode=True,
):
    """
    Load particles for one micrograph with optional CONTINUE_MODE.

    Returns
    -------
    part_this_micro : DataFrame
        Rows currently alive for this micrograph (all input rows when there is
        no earlier per-micrograph STAR).
    global_index : np.ndarray
        Positions of those rows in the current ``particles`` table.
    all_index : np.ndarray
        Positions of *all* rows for this micrograph in ``particles``.  The
        difference ``all_index`` minus ``global_index`` is the historical
        deletion set that must also be removed from the merged table.
    """
    micro_name_str = str(micro_name)

    if 'rlnMicrographName' not in particles.columns:
        raise ValueError('Column `rlnMicrographName` not found in particles.')

    # 1) all rows for this micrograph in the *input* big table
    mask_this_micro = (particles['rlnMicrographName'].astype(str) == micro_name_str)
    idx_all = np.nonzero(mask_this_micro.to_numpy())[0]
    part_all = particles.iloc[idx_all].copy()

    if len(part_all) == 0:
        raise ValueError(f'No particles found for micrograph `{micro_name_str}`.')

    # default: use all particles and their indices
    part_this_micro = part_all.reset_index(drop=True)
    global_index = idx_all.copy()

    # 2) CONTINUE_MODE: try to load existing modified star and restrict to alive rows
    if continue_mode and modified_dir:
        base = normalize_name(micro_name_str)
        modi_name = f'{base}_mod.star'
        modi_path = os.path.join(modified_dir, modi_name)

        if os.path.exists(modi_path):
            try:
                df_mod = read_star_fresh(modi_path)
                # accept both dict (Relion 3/4) and flat DataFrame
                if isinstance(df_mod, dict) and 'particles' in df_mod:
                    part_mod = df_mod['particles']
                else:
                    part_mod = df_mod

                if not isinstance(part_mod, pd.DataFrame):
                    print(
                        f'Modified star `{modi_path}` does not contain a particles '
                        f'table, ignore CONTINUE_MODE for this micrograph.'
                    )
                    return part_this_micro, global_index, idx_all

                # filter to the same micrograph, in case the file has more than one
                if 'rlnMicrographName' in part_mod.columns:
                    part_mod = part_mod[
                        part_mod['rlnMicrographName'].astype(str) == micro_name_str
                    ].copy()

                if len(part_mod) == 0:
                    print(
                        f'Modified star `{modi_path}` has no particles for '
                        f'`{micro_name_str}`, fallback to original particles.'
                    )
                    return part_this_micro, global_index, idx_all

                required = ['rlnCoordinateX', 'rlnCoordinateY', 'rlnMicrographName']
                if not all(c in part_all.columns for c in required):
                    print(
                        'Missing coordinate columns in original particles, '
                        'cannot map modified star back, skip CONTINUE_MODE.'
                    )
                    return part_this_micro, global_index, idx_all

                if not all(c in part_mod.columns for c in required):
                    print(
                        'Missing coordinate columns in modified star, '
                        'cannot map back, skip CONTINUE_MODE.'
                    )
                    return part_this_micro, global_index, idx_all

                key_all = build_particle_key(part_all)
                key_mod = build_particle_key(part_mod)

                # Map key_mod -> positions in part_all.  A key may occur more
                # than once; consume one available position per modified row
                # instead of collapsing duplicates.
                available = defaultdict(list)
                for pos, key in enumerate(key_all.tolist()):
                    available[key].append(pos)

                mapped_local_idx = []
                for key in key_mod.tolist():
                    if available.get(key):
                        mapped_local_idx.append(available[key].pop(0))

                if not mapped_local_idx:
                    print(
                        f'No matching particles between original table and '
                        f'modified star `{modi_path}`, skip CONTINUE_MODE.'
                    )
                    return part_this_micro, global_index, idx_all

                # shrink to "currently alive" subset
                part_this_micro = part_all.iloc[mapped_local_idx].reset_index(drop=True)
                global_index = idx_all[mapped_local_idx]

                print(
                    f'Load modified particles for `{micro_name_str}`: '
                    f'kept {len(part_this_micro)} / {len(part_all)} particles '
                    f'({len(part_all) - len(part_this_micro)} historical deletions).'
                )
                return part_this_micro, global_index, idx_all

            except Exception:
                import traceback
                traceback.print_exc()
                print(
                    f'Failed to read or parse modified star `{modi_path}`, '
                    f'fallback to original particles.'
                )

    # 3) Default path: no CONTINUE_MODE or no valid modified star
    return part_this_micro, global_index, idx_all


def write_single_micrograph_star(
    particles: pd.DataFrame,
    micro_name,
    global_index: np.ndarray,
    alive_mask: np.ndarray
):
    """
    Write a per-micrograph star file with optics kept.
    Use STAR_DF_ORIGINAL / STAR_CONTAINER_TYPE as template and replace particles.

    Parameters:
      particles: full particles table (same as loaded from the main star)
      micro_name: current micrograph name
      global_index: np.ndarray [N_micro], integer POSITIONS in `particles` for this micrograph
      alive_mask: np.ndarray [N_micro], True for kept particles
    """
    global STAR_DF_ORIGINAL, STAR_CONTAINER_TYPE

    if STAR_DF_ORIGINAL is None or STAR_CONTAINER_TYPE is None:
        raise RuntimeError(
            'STAR_DF_ORIGINAL / STAR_CONTAINER_TYPE is not initialized. '
            'Please call `read_particles_from_star` before writing.'
        )

    # always treat indices as positional indices
    global_index = np.asarray(global_index, dtype=int)
    alive_mask = np.asarray(alive_mask, dtype=bool)

    # If lengths mismatch, attempt to recover by mapping all rows for this micrograph
    if global_index.shape[0] != alive_mask.shape[0]:
        if 'rlnMicrographName' in particles.columns:
            idx_all = np.nonzero(
                particles['rlnMicrographName'].astype(str) == str(micro_name)
            )[0]
            if idx_all.shape[0] == alive_mask.shape[0]:
                # adjusted mapping: alive_mask corresponds to all rows of this micrograph
                global_index = idx_all.copy()
                print(
                    f'Adjusted global_index to current particles POSITIONS for `{micro_name}` '
                    f'because lengths differed.'
                )
            else:
                raise ValueError(
                    f'Length mismatch: global_index has {global_index.shape[0]} elements '
                    f'but alive_mask has {alive_mask.shape[0]} elements, and remap to '
                    f'current particles for `{micro_name}` failed (found {len(idx_all)} rows).'
                )
        else:
            raise ValueError(
                f'Length mismatch: global_index has {global_index.shape[0]} elements '
                f'but alive_mask has {alive_mask.shape[0]} elements.'
            )

    os.makedirs(MODI_STAR_DIR, exist_ok=True)

    # ensure positional indices are within bounds
    n_rows = len(particles)
    if global_index.size > 0 and (global_index.max() >= n_rows or global_index.min() < 0):
        raise IndexError(
            f'global_index contains out-of-range POSITIONS for current particles table '
            f'for `{micro_name}` (len={n_rows}).'
        )

    # map alive_mask to positional indices
    keep_idx = global_index[alive_mask]

    # IMPORTANT: use iloc (positional) instead of loc (label-based),
    # because particles index may be non-contiguous after global masking.
    sub_df = particles.iloc[keep_idx].copy()
    if len(sub_df) == 0:
        print(f'No alive particles for `{micro_name}`, skip writing per-micrograph star.')
        return

    base = normalize_name(micro_name)
    out_name = f'{base}_mod.star'
    out_path = os.path.join(MODI_STAR_DIR, out_name)

    write_star_safely_local(
        STAR_DF_ORIGINAL,
        sub_df,
        STAR_CONTAINER_TYPE,
        out_path,
        force=FORCE_OVERWRITE,
        protected_path=INPUT_STAR,
    )
    print(f'Write single-micrograph star with optics kept: `{out_path}`.')


def write_lasso_mask(poly_xy: np.ndarray, micro_name, mask_dir):
    """
    Write current lasso polygon (x, y) as a 2D mask file under ``mask_dir``.
    Save as a numpy `.npy` array with shape [N, 2].
    """
    if not mask_dir:
        raise ValueError('No --mask-dir was given, cannot write a lasso mask.')
    if poly_xy.ndim != 2 or poly_xy.shape[1] != 2:
        raise ValueError('poly_xy must have shape [N, 2].')

    os.makedirs(mask_dir, exist_ok=True)

    base = normalize_name(micro_name)
    mask_name = f'{base}_lasso_mask.npy'
    mask_path = os.path.join(mask_dir, mask_name)

    np.save(mask_path, poly_xy.astype(np.float32))
    print(f'Write lasso mask for micrograph `{micro_name}` to `{mask_path}`.')


def load_lasso_mask(micro_name, mask_dir):
    """
    Load lasso mask polygon for a given micrograph if exists.

    Returns:
      poly_xy: ndarray [N, 2] in (x, y) or None if not found.
    """
    if not mask_dir:
        return None
    base = normalize_name(micro_name)
    mask_name = f'{base}_lasso_mask.npy'
    mask_path = os.path.join(mask_dir, mask_name)

    if not os.path.exists(mask_path):
        return None

    try:
        poly_xy = np.load(mask_path)
        if poly_xy.ndim != 2 or poly_xy.shape[1] != 2:
            print(f'Invalid mask shape in `{mask_path}`, ignore.')
            return None
        print(f'Apply mask from `{mask_path}` for micrograph `{micro_name}`.')
        return poly_xy.astype(float)
    except Exception:
        print(f'Failed to load mask from `{mask_path}`, ignore.')
        return None


# ================== show one micrograph (lasso + undo + mapping) ==================
def show_micrograph_with_particles(particles: pd.DataFrame, micro_name):
    """
    Show one micrograph with particles overlay and lasso selection.

    Mouse:
      - left drag: draw lasso polygon
      - left release: finish lasso and update selection
    Keys:
      - l: toggle lasso enable/disable
      - delete: delete selected particles (only in current visible set)
      - i: invert selection rule (inside vs outside)
      - u: undo last delete
      - n: write single micrograph star with optics kept (manual trigger)
      - m: write current lasso polygon as 2D mask

    On close:
      - cache current alive_mask into MODIFIED_MICROS
      - if modified, auto-save per-micrograph star (same logic as key `n`)
    """
    import matplotlib.pyplot as plt

    global MODIFIED_MICROS, VISITED_MICROS

    # try to free previous figures / pixmaps as much as possible
    plt.close('all')
    gc.collect()

    # mark this micrograph as visited in this session
    VISITED_MICROS.add(str(micro_name))

    # ---- resolve micrograph path and load image ----
    micro_path = str(micro_name)
    if not os.path.isabs(micro_path):
        if MOTION_DIR_PATH:
            micro_path = os.path.join(MOTION_DIR_PATH, micro_path)
    print(f'Use micrograph: {micro_path}')

    img = read_mrc_image(micro_path)
    if IMG_FILTER:
        img = gaussian_filter_fft(
            img,
            low_sigma=LOW_PASS_SIGMA,
            high_sigma=HIGH_PASS_SIGMA
        )

    img = bin_image(img, IMG_BIN)
    img_disp = normalize_contrast(img)

    # ---- basic safety checks for columns ----
    if 'rlnCoordinateX' not in particles.columns or 'rlnCoordinateY' not in particles.columns:
        raise ValueError('Columns `rlnCoordinateX` / `rlnCoordinateY` not found in particles.')
    if 'rlnMicrographName' not in particles.columns:
        raise ValueError('Column `rlnMicrographName` not found in particles.')

    # ---- load particles for this micrograph (respect CONTINUE_MODE) ----
    # part_this_micro: rows currently alive for this micrograph
    # global_index: positions in `particles` for those rows
    # all_index: positions in `particles` for every row of this micrograph
    part_this_micro, global_index, all_index = load_particles_for_micrograph_continue(
        particles,
        micro_name,
        modified_dir=MODI_STAR_DIR,
        continue_mode=CONTINUE_MODE,
    )
    if len(part_this_micro) == 0:
        print(f'No particles to display for micrograph `{micro_name}`.')
        return

    n_full = len(part_this_micro)

    # ---- build full coordinate array in display space ----
    coords_x = part_this_micro['rlnCoordinateX'].to_numpy(dtype=float)
    coords_y = part_this_micro['rlnCoordinateY'].to_numpy(dtype=float)

    scale = float(PARTICLE_BIN) / float(IMG_BIN)
    x_disp = coords_x * scale
    y_disp = coords_y * scale

    # points_full stored as (row, col) = (y, x), shape [N_full, 2]
    points_full = np.column_stack([y_disp, x_disp])

    # ---- optional: apply pre-saved lasso mask BEFORE interactive editing ----
    # applied_mask_indices: indices in FULL points array that are kept by the mask
    applied_mask_indices = None
    if APPLY_MASK:
        poly_xy = load_lasso_mask(micro_name, MASK_DIR)
        if poly_xy is not None and len(points_full) > 0:
            from matplotlib.path import Path

            # build a Path in (x, y) space
            path = Path(poly_xy.astype(float))
            pts_xy_full = points_full[:, ::-1]  # (x, y)
            mask_keep = path.contains_points(pts_xy_full)
            applied_mask_indices = np.nonzero(mask_keep)[0]

            print(
                f'Apply mask for `{micro_name}`: '
                f'keep {len(applied_mask_indices)} / {len(points_full)} particles.'
            )
        else:
            print(
                f'No valid mask found for `{micro_name}`, '
                f'or no particles, skip pre-mask.'
            )
    else:
        print('APPLY_MASK is False, skip pre-mask.')

    # ---- build local visible points according to applied_mask_indices ----
    # points_local: points actually shown and edited, shape [N_local, 2]
    if applied_mask_indices is not None:
        points_local = points_full[applied_mask_indices]
    else:
        points_local = points_full

    # ---- local alive mask for current visible points ----
    # alive_mask_local: bool array of length N_local (points_local), all True initially
    alive_mask_local = np.ones(len(points_local), dtype=bool)
    initial_alive_mask_local = alive_mask_local.copy()

    # ---- figure and scatter initialization ----
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(img_disp, cmap='gray', origin='upper', vmin=0.0, vmax=1.0)
    scat = ax.scatter(
        [], [],  # offsets will be set by refresh function
        s=SPHERE_BOX_SIZE,
        facecolors='none',
        edgecolors='yellow',
        linewidths=0.6
    )
    ax.set_title(f'Micrograph: {os.path.basename(str(micro_name))}')
    ax.axis('off')
    plt.tight_layout()

    # ---- lasso / selection state ----
    lasso_line, = ax.plot([], [], 'r-', linewidth=1.0)
    lasso_pts = []
    selected_idx = np.array([], dtype=int)  # indices in "visible local" array
    invert_mode = False
    delete_history = []  # list of np.ndarray of local ids deleted each time
    lasso_enabled = bool(LASSO_ALWAYS_ON)
    last_lasso_poly = None  # ndarray [N, 2] in (x, y)

    def build_final_alive_full() -> np.ndarray:
        """
        Map local alive_mask_local (on visible points) back to a full-length
        alive mask for this micrograph.

        Returns:
          alive_full: bool array of length N_full (= len(part_this_micro)).
        """
        n_full_local = len(points_full)
        alive_full = np.zeros(n_full_local, dtype=bool)

        if applied_mask_indices is not None:
            # pre-mask: only indices in applied_mask_indices were ever visible
            if len(applied_mask_indices) != len(alive_mask_local):
                raise ValueError(
                    'Length mismatch in build_final_alive_full: '
                    f'applied_mask_indices={len(applied_mask_indices)}, '
                    f'alive_mask_local={len(alive_mask_local)}'
                )
            alive_full[applied_mask_indices] = alive_mask_local
        else:
            # no pre-mask, local == full
            if n_full_local != len(alive_mask_local):
                raise ValueError(
                    'Length mismatch in build_final_alive_full (no mask): '
                    f'n_full={n_full_local}, alive_mask_local={len(alive_mask_local)}'
                )
            alive_full[:] = alive_mask_local

        return alive_full

    def alive_full_for_merge() -> np.ndarray:
        """
        Expand the local alive mask to all rows of this micrograph.

        Rows absent from ``part_this_micro`` are historical deletions from an
        earlier resume and must stay absent from the merged table as well.
        """
        alive_local = build_final_alive_full()
        if len(alive_local) != len(global_index):
            raise ValueError(
                'Length mismatch when expanding alive mask: '
                f'alive_local={len(alive_local)}, global_index={len(global_index)}'
            )

        positions = np.searchsorted(all_index, global_index)
        if positions.size and not np.array_equal(all_index[positions], global_index):
            raise ValueError('global_index is not a subset of all_index for this micrograph.')

        alive_full = np.zeros(len(all_index), dtype=bool)
        alive_full[positions] = alive_local
        return alive_full

    def refresh_scatter_and_colors(clear_selection: bool = False):
        """
        Refresh scatter offsets and colors according to current alive_mask_local
        and current selection (selected_idx). Only visible (alive) local points
        are drawn.
        """
        nonlocal selected_idx

        visible_ids = np.nonzero(alive_mask_local)[0]
        if clear_selection:
            selected_idx = np.array([], dtype=int)

        if visible_ids.size == 0:
            scat.set_offsets(np.empty((0, 2)))
            scat.set_color([])
        else:
            pts_vis = points_local[visible_ids]
            offsets = pts_vis[:, ::-1]  # (x, y)
            scat.set_offsets(offsets)

            colors = np.full(len(visible_ids), 'yellow', dtype=object)
            if selected_idx.size > 0:
                # selected_idx is relative to visible list
                colors[selected_idx] = 'red'
            scat.set_color(colors)

        fig.canvas.draw_idle()

    def on_button_press(event):
        """Start recording lasso polygon when left mouse button is pressed."""
        nonlocal lasso_pts
        if not lasso_enabled:
            return
        if event.inaxes != ax or event.button != 1:
            return
        lasso_pts = []
        lasso_line.set_data([], [])
        fig.canvas.draw_idle()

    def on_motion(event):
        """Record lasso polygon points when mouse is moving with left button pressed."""
        if not lasso_enabled:
            return
        if event.inaxes != ax or event.button != 1:
            return
        if event.xdata is None or event.ydata is None:
            return
        lasso_pts.append([event.xdata, event.ydata])
        xs, ys = zip(*lasso_pts)
        lasso_line.set_data(xs, ys)
        fig.canvas.draw_idle()

    def on_button_release(event):
        """
        Finish lasso and update selection indices in visible local space.
        The selection is applied only on currently alive local points.
        """
        nonlocal selected_idx, last_lasso_poly
        if not lasso_enabled:
            return
        if event.inaxes != ax or event.button != 1:
            return
        if len(lasso_pts) < 3:
            return

        poly = np.array(lasso_pts + [lasso_pts[0]], dtype=float)
        lasso_line.set_data(poly[:, 0], poly[:, 1])
        last_lasso_poly = poly.copy()

        # Build path in (x, y)
        from matplotlib.path import Path

        path = Path(poly)

        # Work only on visible local points (alive == True)
        visible_ids = np.nonzero(alive_mask_local)[0]
        if visible_ids.size == 0:
            selected_idx = np.array([], dtype=int)
            refresh_scatter_and_colors(clear_selection=True)
            return

        pts_vis = points_local[visible_ids]
        pts_xy = pts_vis[:, ::-1]  # (x, y)
        mask = path.contains_points(pts_xy)

        # Invert mode: outside becomes True
        if invert_mode:
            mask = ~mask

        # selection indices are relative to visible list
        selected_idx = np.nonzero(mask)[0]
        print(
            f'Selected {len(selected_idx)} points '
            f'(invert={invert_mode}, visible_total={len(visible_ids)}).'
        )

        refresh_scatter_and_colors(clear_selection=False)

    def on_key_press(event):
        """
        Handle key events:
          delete: delete selected local points
          u: undo last delete
          i: toggle invert mode
          l: toggle lasso enable/disable
          m: write current lasso polygon as mask
          n: write per-micrograph star with optics kept (manual)
        """
        nonlocal alive_mask_local, initial_alive_mask_local, selected_idx, invert_mode, lasso_enabled, last_lasso_poly

        if event.key == 'delete':
            if selected_idx.size == 0:
                return
            visible_ids = np.nonzero(alive_mask_local)[0]
            if visible_ids.size == 0:
                return
            to_kill = visible_ids[selected_idx]
            alive_mask_local[to_kill] = False
            delete_history.append(to_kill.copy())
            print(f'Delete {len(to_kill)} local particles.')
            refresh_scatter_and_colors(clear_selection=True)

        elif event.key == 'u':
            if not delete_history:
                print('No delete history to undo.')
                return
            last = delete_history.pop()
            alive_mask_local[last] = True
            print(f'Undo delete of {len(last)} particles.')
            refresh_scatter_and_colors(clear_selection=True)

        elif event.key == 'i':
            invert_mode = not invert_mode
            print(f'Invert selection mode set to: {invert_mode}')

        elif event.key == 'l':
            lasso_enabled = not lasso_enabled
            print(f'Lasso enabled: {lasso_enabled}')
            if not lasso_enabled:
                lasso_line.set_data([], [])
                fig.canvas.draw_idle()

        elif event.key == 'm':
            if last_lasso_poly is None:
                print('No lasso polygon to save as mask.')
                return
            write_lasso_mask(last_lasso_poly, micro_name, MASK_DIR)

        elif event.key == 'n':
            # manual write single-micrograph star
            alive_full = alive_full_for_merge()
            print(
                f'Manual write star for `{micro_name}`: '
                f'keep {int(alive_full.sum())} / {len(alive_full)} particles.'
            )
            MODIFIED_MICROS[str(micro_name)] = {
                'global_index': all_index.copy(),
                'alive_mask': alive_full.copy(),
            }
            write_single_micrograph_star(
                particles=particles,
                micro_name=micro_name,
                global_index=all_index,
                alive_mask=alive_full
            )

    def on_close(event):
        global MODIFIED_MICROS

        # full-length alive mask for this micrograph (includes pre-mask effect)
        alive_full = alive_full_for_merge()
        has_change = not np.array_equal(alive_mask_local, initial_alive_mask_local)

        MODIFIED_MICROS[str(micro_name)] = {
            'global_index': all_index.copy(),
            'alive_mask': alive_full.copy(),
        }

        if has_change:
            print(
                f'Particles modified for `{micro_name}`, '
                f'auto-save per-micrograph star '
                f'({int(alive_full.sum())} / {len(alive_full)} kept).'
            )
            write_single_micrograph_star(
                particles=particles,
                micro_name=micro_name,
                global_index=all_index,
                alive_mask=alive_full
            )
        else:
            print(f'No particle change detected for `{micro_name}`, skip auto-save.')

    # ---- connect events and start GUI ----
    cid_press = fig.canvas.mpl_connect('button_press_event', on_button_press)
    cid_motion = fig.canvas.mpl_connect('motion_notify_event', on_motion)
    cid_release = fig.canvas.mpl_connect('button_release_event', on_button_release)
    cid_key = fig.canvas.mpl_connect('key_press_event', on_key_press)
    cid_close = fig.canvas.mpl_connect('close_event', on_close)

    refresh_scatter_and_colors(clear_selection=True)
    plt.show()


# ================== GUI helper ==================
def select_micrograph_gui(particles):
    """
    Persistent GUI:
      - A scrollable list of buttons, each button is one micrograph.
      - Clicking a button calls show_micrograph_with_particles to open a figure.
      - GUI window stays open until user closes it.
    """
    import tkinter as tk
    from tkinter import ttk

    global VISITED_MICROS

    if 'rlnMicrographName' not in particles.columns:
        raise ValueError('Column `rlnMicrographName` not found in particles.')

    micro_names = sorted(particles['rlnMicrographName'].astype(str).unique())
    if not micro_names:
        print('No micrographs found in particles.')
        return

    root = tk.Tk()
    root.title('Select micrograph')

    frame = ttk.Frame(root)
    frame.pack(fill=tk.BOTH, expand=True)

    canvas = tk.Canvas(frame)
    scrollbar = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=canvas.yview)
    btn_frame = ttk.Frame(canvas)

    btn_frame.bind(
        '<Configure>',
        lambda e: canvas.configure(scrollregion=canvas.bbox('all'))
    )

    canvas.create_window((0, 0), window=btn_frame, anchor='nw')
    canvas.configure(yscrollcommand=scrollbar.set)

    canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

    # store the button widget for each micrograph name, so we can update text later
    buttons_by_name = {}

    def make_button_text(name: str) -> str:
        base = os.path.basename(name)
        if name in VISITED_MICROS:
            return f'[VIEWED] {base}'
        else:
            return base

    def on_select(name):
        # open micrograph window (inside this function, name will be added to VISITED_MICROS)
        show_micrograph_with_particles(particles, name)

        # after opening, update the button text according to VISITED_MICROS
        btn = buttons_by_name.get(name)
        if btn is not None:
            btn.config(text=make_button_text(name))

    for name in micro_names:
        text = make_button_text(name)
        btn = ttk.Button(btn_frame, text=text, command=lambda n=name: on_select(n))
        btn.pack(fill=tk.X, padx=4, pady=2)
        buttons_by_name[name] = btn

    close_btn = ttk.Button(btn_frame, text='Quit', command=root.destroy)
    close_btn.pack(fill=tk.X, padx=4, pady=4)

    root.mainloop()


# ================== resume / merge audit ==================
def collect_history_deletions(particles: pd.DataFrame, modified_dir):
    """
    Read every per-micrograph ``*_mod.star`` that exists for the current batch
    and compute which input rows are absent from it.

    Returns a dict with:
      removed_positions : sorted ndarray of positions in ``particles``
      files             : number of modified stars read
      history_rows      : number of rows in those modified stars
      history_extra     : modified rows that do not match any input row
      duplicate_keys    : input (micro, X, Y) keys that occur more than once
    """
    stats = {
        'files': 0,
        'history_rows': 0,
        'history_extra': 0,
        'duplicate_keys': 0,
        'removed_positions': np.array([], dtype=int),
    }
    if not modified_dir or not os.path.isdir(modified_dir):
        return stats
    if 'rlnMicrographName' not in particles.columns:
        raise ValueError('Column `rlnMicrographName` not found in particles.')

    removed_positions = []
    micro_series = particles['rlnMicrographName'].astype(str)
    micro_to_indices = defaultdict(list)
    for pos, micro_name in enumerate(micro_series.tolist()):
        micro_to_indices[micro_name].append(pos)

    for micro_name in sorted(micro_to_indices):
        base = normalize_name(micro_name)
        modi_path = os.path.join(modified_dir, f'{base}_mod.star')
        if not os.path.exists(modi_path):
            continue

        df_mod = read_star_fresh(modi_path)
        if isinstance(df_mod, dict) and 'particles' in df_mod:
            part_mod = df_mod['particles']
        else:
            part_mod = df_mod
        if not isinstance(part_mod, pd.DataFrame):
            raise ValueError(f'`{modi_path}` does not contain a particles table.')

        n_mod_before = len(part_mod)
        if 'rlnMicrographName' in part_mod.columns:
            part_mod = part_mod[
                part_mod['rlnMicrographName'].astype(str) == micro_name
            ].copy()
        idx_all = np.asarray(micro_to_indices[micro_name], dtype=int)
        if len(part_mod) == 0:
            stats['files'] += 1
            if n_mod_before == 0:
                # An empty modified star is a legitimate "all rows deleted".
                removed_positions.extend(idx_all.tolist())
            else:
                # Rows exist but belong to another micrograph: do not silently
                # delete this micrograph; report the mismatch instead.
                stats['history_extra'] += n_mod_before
            continue

        part_all = particles.iloc[idx_all]
        key_all = build_particle_key(part_all).tolist()
        key_mod = build_particle_key(part_mod).tolist()

        stats['files'] += 1
        stats['history_rows'] += len(key_mod)

        counts_all = Counter(key_all)
        counts_mod = Counter(key_mod)
        stats['duplicate_keys'] += sum(1 for n in counts_all.values() if n > 1)
        stats['history_extra'] += sum(
            max(0, n - counts_all.get(key, 0)) for key, n in counts_mod.items()
        )

        positions_by_key = defaultdict(list)
        for local_pos, key in enumerate(key_all):
            positions_by_key[key].append(local_pos)

        # Keep the first ``counts_mod[key]`` occurrences and mark the rest as
        # historical deletions.  This is deterministic and preserves duplicate
        # counts rather than collapsing them.
        for key, n_all in counts_all.items():
            n_keep = min(n_all, counts_mod.get(key, 0))
            for local_pos in positions_by_key[key][n_keep:]:
                removed_positions.append(int(idx_all[local_pos]))

    stats['removed_positions'] = np.array(sorted(set(removed_positions)), dtype=int)
    return stats


def print_audit_summary(particles, history_stats, expected_count=None):
    """Print a deterministic, machine-readable audit summary and return an exit code."""
    removed = history_stats['removed_positions']
    legacy_count = len(particles)
    aware_count = len(particles) - len(removed)

    if isinstance(STAR_DF_ORIGINAL, dict):
        input_count = len(STAR_DF_ORIGINAL.get('particles', []))
    else:
        input_count = len(STAR_DF_ORIGINAL)

    print(f'AUDIT input_particles={input_count}')
    print(f'AUDIT batch_particles={len(particles)}')
    print(f'AUDIT history_files={history_stats["files"]}')
    print(f'AUDIT history_rows={history_stats["history_rows"]}')
    print(f'AUDIT history_deleted={len(removed)}')
    print(f'AUDIT history_extra={history_stats["history_extra"]}')
    print(f'AUDIT duplicate_keys={history_stats["duplicate_keys"]}')
    print(f'AUDIT legacy_merge_particles={legacy_count}')
    print(f'AUDIT history_aware_merge_particles={aware_count}')
    print(f'AUDIT legacy_readd={legacy_count - aware_count}')

    status = 'ok'
    if history_stats['history_extra'] > 0 and not ALLOW_HISTORY_MISMATCH:
        status = 'history_mismatch'
    if expected_count is not None and aware_count != expected_count:
        status = 'count_mismatch'
        print(f'AUDIT expected_merged_particles={expected_count}')
    print(f'AUDIT status={status}')
    return 0 if status == 'ok' else 2


def audit_resume_and_merge(particles, expected_count=None):
    """
    Headless check of the resume/merge contract.

    It never writes.  It reports:
      - how many particles the old merge logic would keep (all input rows);
      - how many the history-aware merge keeps (input rows minus historical
        deletions found in per-micrograph stars);
      - modified rows that cannot be matched back to the input (a mixing risk).
    """
    if CONTINUE_MODE and MODI_STAR_DIR:
        history_stats = collect_history_deletions(particles, MODI_STAR_DIR)
    else:
        history_stats = {
            'files': 0,
            'history_rows': 0,
            'history_extra': 0,
            'duplicate_keys': 0,
            'removed_positions': np.array([], dtype=int),
        }
    return print_audit_summary(particles, history_stats, expected_count)


# ================== write modified star files ==================
def write_modified_stars(particles: pd.DataFrame):
    """
    Merge all modified micrographs into one star file.

    Start from the current (already mask-filtered) particles table and remove:
      1) historical deletions read from every per-micrograph modified star;
      2) deletions made in the GUI during this session.

    Step 1 is what keeps a resumed session from re-introducing rows that were
    deleted in an earlier session but whose micrograph was not opened again.
    """
    global STAR_DF_ORIGINAL, STAR_CONTAINER_TYPE

    if STAR_DF_ORIGINAL is None or STAR_CONTAINER_TYPE is None:
        raise RuntimeError(
            'STAR_DF_ORIGINAL / STAR_CONTAINER_TYPE is not initialized. '
            'Please call read_particles_from_star() before writing.'
        )

    if not MODI_STAR_MERGED:
        raise ValueError('No merged output path was configured.')
    if os.path.exists(MODI_STAR_MERGED) and not FORCE_OVERWRITE:
        raise FileExistsError(
            f'Merged output already exists: `{MODI_STAR_MERGED}`. '
            f'Use --force to replace it, or choose a fresh path.'
        )
    if _same_path(MODI_STAR_MERGED, INPUT_STAR):
        raise ValueError('The merged output must not overwrite the input STAR.')

    keep_flags = np.ones(len(particles), dtype=bool)

    history_stats = {
        'files': 0,
        'history_rows': 0,
        'history_extra': 0,
        'duplicate_keys': 0,
        'removed_positions': np.array([], dtype=int),
    }
    if CONTINUE_MODE and MODI_STAR_DIR:
        history_stats = collect_history_deletions(particles, MODI_STAR_DIR)
        if history_stats['history_extra'] > 0 and not ALLOW_HISTORY_MISMATCH:
            raise ValueError(
                f'{history_stats["history_extra"]} rows in the per-micrograph '
                f'modified stars do not match the current input table. Refusing to '
                f'mix old and new particle sets; reconcile the inputs or pass '
                f'--allow-history-mismatch.'
            )
        if history_stats['removed_positions'].size:
            keep_flags[history_stats['removed_positions']] = False
            print(
                f'Apply historical deletions: remove '
                f'{len(history_stats["removed_positions"])} particles from '
                f'{history_stats["files"]} per-micrograph stars.'
            )
        else:
            print('No historical per-micrograph deletions found.')

    for micro_name, info in MODIFIED_MICROS.items():
        global_index = np.asarray(info['global_index'])
        alive_mask = np.asarray(info['alive_mask'], dtype=bool)

        # If mismatch, attempt to remap using current particles rows for this micrograph
        if global_index.shape[0] != alive_mask.shape[0]:
            if 'rlnMicrographName' in particles.columns:
                idx_all = np.nonzero(
                    particles['rlnMicrographName'].astype(str) == str(micro_name)
                )[0]
                if idx_all.shape[0] == alive_mask.shape[0]:
                    global_index = idx_all.copy()
                    print(
                        f'Adjusted MODIFIED_MICROS global_index for `{micro_name}` '
                        f'to match current particles table.'
                    )
                else:
                    raise ValueError(
                        f'Length mismatch in MODIFIED_MICROS for `{micro_name}`: '
                        f'global_index has {info["global_index"].shape[0]} elements, '
                        f'alive_mask has {alive_mask.shape[0]} elements, and remap failed '
                        f'(found {len(idx_all)} rows for this micrograph).'
                    )
            else:
                raise ValueError(
                    f'Length mismatch in MODIFIED_MICROS for `{micro_name}`: '
                    f'global_index has {info["global_index"].shape[0]} elements, '
                    f'alive_mask has {alive_mask.shape[0]} elements.'
                )

        # Ensure indices are valid
        if global_index.size > 0 and (global_index.max() >= len(particles) or global_index.min() < 0):
            raise IndexError(
                f'global_index for `{micro_name}` contains out-of-range indices for current particles.'
            )

        # Remove particles that were deleted by user (alive_mask == False)
        removed_idx = global_index[~alive_mask]
        if removed_idx.size > 0:
            keep_flags[removed_idx] = False
            print(
                f'Apply modifications for `{micro_name}`: remove {len(removed_idx)} particles.'
            )
        else:
            print(f'Apply modifications for `{micro_name}`: no particles removed.')

    sub_df = particles.loc[keep_flags].copy()
    if len(sub_df) == 0:
        print('No alive particles after merging, skip writing merged star.')
        return

    write_star_safely_local(
        STAR_DF_ORIGINAL,
        sub_df,
        STAR_CONTAINER_TYPE,
        MODI_STAR_MERGED,
        force=FORCE_OVERWRITE,
        protected_path=INPUT_STAR,
    )
    print(f'Write merged modified star: `{MODI_STAR_MERGED}` ({len(sub_df)} particles).')


# ================== CLI ==================
def build_parser():
    parser = argparse.ArgumentParser(
        prog='01_curate_spa_gui.py',
        description=(
            'SPA-01: interactive lasso curation of RELION SPA particle STAR tables, '
            'plus a headless resume/merge audit. This is a manual curation tool, '
            'not the upstream 2DTM lasso step.'
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--input', required=True, metavar='STAR',
                        help='Input RELION particle STAR file.')
    parser.add_argument('--motion-dir', default=None, metavar='DIR',
                        help='Directory prepended to relative rlnMicrographName values.')
    parser.add_argument('--modified-dir', default=None, metavar='DIR',
                        help='Directory containing/writing per-micrograph *_mod.star files.')
    parser.add_argument('--merged', default=None, metavar='STAR',
                        help='Merged output STAR file written after the GUI closes.')
    parser.add_argument('--mask-dir', default=None, metavar='DIR',
                        help='Directory containing/writing per-micrograph lasso mask .npy files.')
    parser.add_argument('--out-dir', dest='modified_dir', metavar='DIR',
                        help='Alias for --modified-dir.')
    parser.add_argument('--batch-size', type=int, default=0, metavar='N',
                        help='Micrographs per batch; 0 selects all micrographs.')
    parser.add_argument('--batch-index', type=int, default=1, metavar='K',
                        help='1-based batch index.')
    parser.add_argument('--no-continue', dest='continue_mode', action='store_false',
                        help='Ignore existing per-micrograph modified stars.')
    parser.set_defaults(continue_mode=True)
    parser.add_argument('--no-mask', dest='apply_mask', action='store_false',
                        help='Do not apply saved lasso masks.')
    parser.set_defaults(apply_mask=True)
    parser.add_argument('--img-bin', type=int, default=6,
                        help='Display binning factor used when saving/loading masks.')
    parser.add_argument('--particle-bin', type=int, default=1,
                        help='Binning of particle coordinates relative to raw images.')
    parser.add_argument('--no-filter', dest='img_filter', action='store_false',
                        help='Disable the Fourier low/high-pass display filter.')
    parser.set_defaults(img_filter=True)
    parser.add_argument('--low-pass-sigma', type=float, default=0.07,
                        help='Low-pass sigma in cycles/pixel (display only).')
    parser.add_argument('--high-pass-sigma', type=float, default=0.0005,
                        help='High-pass sigma in cycles/pixel (display only).')
    parser.add_argument('--contrast-std', type=float, default=3.0,
                        help='Display window half-width in standard deviations.')
    parser.add_argument('--gamma', type=float, default=0.9,
                        help='Display gamma (1.0 disables gamma correction).')
    parser.add_argument('--invert', action='store_true',
                        help='Invert display contrast.')
    parser.add_argument('--check-only', action='store_true',
                        help='Run the headless resume/merge audit; do not open a GUI or write.')
    parser.add_argument('--expect-merged-count', type=int, default=None, metavar='N',
                        help='Audit fails unless the history-aware merged count equals N.')
    parser.add_argument('--allow-history-mismatch', action='store_true',
                        help='Allow modified stars containing rows absent from the input.')
    parser.add_argument('--force', action='store_true',
                        help='Allow replacing existing output STAR files.')
    return parser


def configure(args):
    global INPUT_STAR, MOTION_DIR_PATH, MODI_STAR_DIR, MODI_STAR_MERGED
    global MASK_DIR, FORCE_OVERWRITE, CHECK_ONLY, ALLOW_HISTORY_MISMATCH
    global EXPECT_MERGED_COUNT, IMG_BATCH_NUM, IMG_BATCH_INDEX, CONTINUE_MODE
    global APPLY_MASK, IMG_BIN, PARTICLE_BIN, IMG_FILTER
    global LOW_PASS_SIGMA, HIGH_PASS_SIGMA, CONTRAST_STD, INVERT_IMAGE, GAMMA

    INPUT_STAR = os.path.abspath(args.input)
    MOTION_DIR_PATH = os.path.abspath(args.motion_dir) if args.motion_dir else None
    MODI_STAR_DIR = os.path.abspath(args.modified_dir) if args.modified_dir else None
    MODI_STAR_MERGED = os.path.abspath(args.merged) if args.merged else None
    MASK_DIR = os.path.abspath(args.mask_dir) if args.mask_dir else None
    FORCE_OVERWRITE = bool(args.force)
    CHECK_ONLY = bool(args.check_only)
    ALLOW_HISTORY_MISMATCH = bool(args.allow_history_mismatch)
    EXPECT_MERGED_COUNT = args.expect_merged_count
    IMG_BATCH_NUM = int(args.batch_size)
    IMG_BATCH_INDEX = int(args.batch_index)
    CONTINUE_MODE = bool(args.continue_mode)
    APPLY_MASK = bool(args.apply_mask) and MASK_DIR is not None
    IMG_BIN = int(args.img_bin)
    PARTICLE_BIN = int(args.particle_bin)
    IMG_FILTER = bool(args.img_filter)
    LOW_PASS_SIGMA = float(args.low_pass_sigma)
    HIGH_PASS_SIGMA = float(args.high_pass_sigma)
    CONTRAST_STD = float(args.contrast_std)
    INVERT_IMAGE = bool(args.invert)
    GAMMA = float(args.gamma)


def main(argv=None):
    global STAR_DF_ORIGINAL, STAR_CONTAINER_TYPE, VISITED_MICROS

    parser = build_parser()
    args = parser.parse_args(argv)
    configure(args)

    if not CHECK_ONLY:
        if not MODI_STAR_DIR or not MODI_STAR_MERGED:
            parser.error('--modified-dir (or --out-dir) and --merged are required unless --check-only is used.')
        if not args.motion_dir or not os.path.isdir(args.motion_dir):
            parser.error('--motion-dir must be an existing micrograph directory for interactive curation.')

    try:
        df, particles, container_type = read_particles_from_star(INPUT_STAR)

        # 1) batch by micrographs: only keep one batch for this run
        particles = select_particles_by_batch(
            particles,
            batch_num=IMG_BATCH_NUM,
            batch_index=IMG_BATCH_INDEX,
        )

        if len(particles) == 0:
            print('Selected batch has no particles, exit.')
            return 1

        # 2) global mask preprocessing (affects all subsequent operations)
        particles = apply_global_lasso_masks(
            particles,
            mask_dir=MASK_DIR,
            apply_mask=APPLY_MASK,
        )

        if len(particles) == 0:
            print('No particles remain after mask preprocessing, exit.')
            return 1

        # 3) headless audit: no GUI, no writes
        if CHECK_ONLY:
            return audit_resume_and_merge(particles, EXPECT_MERGED_COUNT)

        # 4) preflight output paths before opening the GUI
        if os.path.exists(MODI_STAR_MERGED) and not FORCE_OVERWRITE:
            raise FileExistsError(
                f'Merged output already exists: `{MODI_STAR_MERGED}`. '
                f'Use --force or choose a fresh path.'
            )
        if _same_path(MODI_STAR_MERGED, INPUT_STAR):
            raise ValueError('The merged output must not overwrite the input STAR.')
        if CONTINUE_MODE and MODI_STAR_DIR:
            existing_mods = []
            for micro_name in particles['rlnMicrographName'].astype(str).unique():
                candidate = os.path.join(
                    MODI_STAR_DIR, f'{normalize_name(micro_name)}_mod.star'
                )
                if os.path.exists(candidate):
                    existing_mods.append(candidate)
            if existing_mods and not FORCE_OVERWRITE:
                raise FileExistsError(
                    f'{len(existing_mods)} per-micrograph output(s) already exist in '
                    f'`{MODI_STAR_DIR}`. A resumed editing session must use --force '
                    f'(or --no-continue to ignore the previous session).'
                )

        # 5) interactive GUI
        select_micrograph_gui(particles)

        # 6) after GUI closed, write modified stars (only for modified/visited micrographs)
        if MODIFIED_MICROS:
            write_modified_stars(particles)
        else:
            print('No micrograph modified, nothing to write.')

        # 7) summary of visited micrographs in this run
        if VISITED_MICROS:
            visited_list = sorted(VISITED_MICROS)
            print(f'Total visited micrographs in this run: {len(visited_list)}')
        else:
            print('No micrograph was opened in this run.')
        return 0

    except (FileExistsError, ValueError, RuntimeError, KeyError, OSError) as exc:
        print(f'ERROR: {exc}')
        return 2


if __name__ == '__main__':
    sys.exit(main())
