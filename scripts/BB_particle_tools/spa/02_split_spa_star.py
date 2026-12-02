"""
SPA-02: convert, simplify and split a RELION SPA particle STAR table.

Basic modules:
  1) shift:   apply per-particle origin (Angstrom) shift -> new 2D coordinates
  2) simplify: keep only essential columns (+ optional extend_loop) in particles block
  3) drop/add optics: drop optics block or add nominal microscope parameters to particles
  4) drop_oldZ: drop rlnOriginZAngst column in particles block if present
  5) split_star: split star file into multiple star files by rlnMicrographName

Input should be:
  - Relion 3/4 style: dict with keys 'optics' and 'particles'
  - Relion 2 style: flat DataFrame with all particle columns (including optics parameters if present)

Units contract
--------------
``--pixel-size`` is the conversion factor for the *coordinate frame in the
table*: ``new_coord = coord - rlnOriginXAngst / --pixel-size``.  It is not
silently read from the optics block.  In the historical ROUND3 table the optics
block reports ``rlnImagePixelSize = 3.08`` while particle coordinates and the
Angstrom origins are still in the bin-1 frame converted with 1.54; the two
numbers answer different questions.  The script therefore prints every reported
pixel size and requires the operator to state the conversion value.

All paths are explicit.  Importing this module performs no file-system writes.
Existing outputs are never overwritten unless ``--force`` is given, and no
output path may overwrite the input STAR.
"""

import argparse
import linecache
import math as m
import os
import sys
import tempfile
import traceback

import numpy as np
import pandas as pd
import starfile
from scipy.spatial import cKDTree

# ==================== Runtime configuration ====================
# Paths have no project defaults; main() fills them from the command line.
INPUT_STAR = None
OUTPUT_STAR = None
SPLIT_OUTDIR = None
FORCE_OVERWRITE = False

# Pixel size of the input star (Å/pixel); used to convert OriginAngst to pixel shift
PIXEL_SIZE = None

# ---- Basic modules ----
PERFORM_SHIFT = True
PERFORM_SIMPLIFY = True
# Additional columns to keep in simplify step (if present in particles table)
EXTEND_LOOP = [
    'rlnHelicalTubeID',
    'rlnAreaID',
    'rlnAngleTiltPrior',
    'rlnAnglePsiPrior'
]

PERFORM_DROP_OPTICS = True
PERFORM_ADD_OPTICS = True
PERFORM_DROP_OLDORIGIN = False
PERFORM_ADD_Z0 = True
OVERWRITE_OPTICS = False

# ---- Split-by-micrograph module ----
PERFORM_STAR_SPLIT_SPA = False
USE_MODIFIED_STAR = True
SPLIT_OUT_PREFIX = ''
SPLIT_OUT_SUFFIX = ''

# ---- Distance metrics module (2D->3D projected) ----
PERFORM_CHECK_DISTANCE = False
DIS_NEIGOR_NUM = 3
PLOT_RANGE = 300.0
PERIOD_PRIOR_3D = 83.0
PERFORM_REMOVE_DUPLICATE = False
DUP_DIS_THRESHOLD = 5.0

# ---- Nominal microscope parameters used by add_optics ----
VOLTAGE = 300.0
CS = 2.7
AMPLITUDE_CONTRAST = 0.07
DETECTOR_PIXEL_SIZE = None  # default: same as --pixel-size

# Essential columns kept in simplify step (if they exist)
ESSENTIAL_LOOP = [
    'rlnMicrographName',
    'rlnCoordinateX',
    'rlnCoordinateY',
    'rlnCoordinateZ',
    'rlnAngleRot',
    'rlnAngleTilt',
    'rlnAnglePsi'
]
# ============================================================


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


def read_star_safely(path):
    """Read star file and return (df, particles_df, container_type)."""
    try:
        df = read_star_fresh(path)
    except Exception as exc:
        traceback.print_exc()
        raise ValueError(f'Cannot read the input star file `{path}`: {exc}') from exc

    particles = None
    container_type = None

    if isinstance(df, dict) and 'particles' in df:
        # Relion 3/4 style with optics/particles
        particles = df['particles']
        container_type = 'dict'
    else:
        # Flat DataFrame: only particles
        particles = df
        container_type = 'df'

    if particles is None or len(particles) == 0:
        raise ValueError(f'No particles table found in the input star file `{path}`.')

    return df, particles, container_type


def _numeric_values(series):
    return pd.to_numeric(series, errors='coerce').dropna().to_numpy(dtype=float)


def print_optics_and_origin_contract(star_original, particles, pixel_size_local,
                                     shift_enabled):
    """
    Print the pixel / physical-origin / optics contract without changing any
    value.  The operator-supplied pixel size remains the conversion authority.
    """
    print(f'CONTRACT pixel_size_arg={pixel_size_local:g} A/px')
    print(f'CONTRACT shift_enabled={bool(shift_enabled)}')

    reported = {}
    if isinstance(star_original, dict) and 'optics' in star_original:
        optics = star_original['optics']
        if isinstance(optics, pd.DataFrame):
            for col in ('rlnImagePixelSize', 'rlnMicrographOriginalPixelSize',
                        'rlnDetectorPixelSize'):
                if col in optics.columns:
                    vals = _numeric_values(optics[col])
                    if vals.size:
                        reported[f'optics.{col}'] = vals
    for col in ('rlnImagePixelSize', 'rlnDetectorPixelSize'):
        if col in particles.columns:
            vals = _numeric_values(particles[col])
            if vals.size:
                reported[f'particles.{col}'] = vals

    for name, vals in reported.items():
        uniq = np.unique(np.round(vals, 6))
        shown = ', '.join(f'{v:g}' for v in uniq[:8])
        if uniq.size > 8:
            shown += ', ...'
        print(f'CONTRACT {name}={shown}')

    optics_values = np.empty(0, dtype=float)
    if isinstance(star_original, dict) and 'optics' in star_original:
        optics = star_original['optics']
        if isinstance(optics, pd.DataFrame) and 'rlnImagePixelSize' in optics.columns:
            optics_values = _numeric_values(optics['rlnImagePixelSize'])
    if optics_values.size and not np.allclose(optics_values, pixel_size_local):
        print(
            'CONTRACT WARNING: optics rlnImagePixelSize differs from --pixel-size. '
            'The optics value describes image sampling; it is not used for the '
            'Angstrom-origin conversion. Confirm which frame the coordinates use.'
        )

    ang_origin_cols = [c for c in (
        'rlnOriginXAngst', 'rlnOriginYAngst', 'rlnOriginZAngst'
    ) if c in particles.columns]
    legacy_origin_cols = [c for c in (
        'rlnOriginX', 'rlnOriginY', 'rlnOriginZ'
    ) if c in particles.columns]
    print(f'CONTRACT origin_angstrom_columns={",".join(ang_origin_cols) or "none"}')
    print(f'CONTRACT legacy_origin_columns={",".join(legacy_origin_cols) or "none"}')

    if shift_enabled and not ang_origin_cols:
        print(
            'CONTRACT WARNING: shift is enabled but no rlnOrigin*Angst column is '
            'present; no coordinate shift will be applied.'
        )
    if ang_origin_cols and legacy_origin_cols:
        print(
            'CONTRACT WARNING: both Angstrom and legacy origin columns are present. '
            'Only rlnOrigin*Angst is folded into coordinates; legacy origin columns '
            'are left untouched unless --drop-old-origin is used. Check for a '
            'double-shift risk downstream.'
        )


def apply_shift_to_particles(particles, pixel_size_local):
    """
    Apply origin (Angstrom) shift to particle coordinates (Relion 3/4 style).

    new_coord = coord - origin_angst / pixel_size

    Only updates X/Y/Z coordinates; rlnOriginXAngst/Y/ZAngst are set to 0 if present.
    """
    for axis in ['X', 'Y', 'Z']:
        coord_col = f'rlnCoordinate{axis}'
        origin_col = f'rlnOrigin{axis}Angst'
        if coord_col in particles.columns and origin_col in particles.columns:
            print(f'Shift {axis}: {origin_col} / {pixel_size_local:g} A/px')
            particles[coord_col] = particles[coord_col] - particles[origin_col] / pixel_size_local
            particles[origin_col] = 0.0

    return particles


def simplify_particles_table(particles, essential_loop_local, extend_loop_local):
    """
    Keep only:
      - essential_loop_local columns (if they exist)
      - extend_loop_local columns (if they exist)
    Columns that do not exist in particles are ignored.
    """
    keep_cols = []

    for col in essential_loop_local:
        if col in particles.columns:
            keep_cols.append(col)

    if extend_loop_local:
        for col in extend_loop_local:
            if col in particles.columns and col not in keep_cols:
                keep_cols.append(col)

    if not keep_cols:
        print('No matching essential/extend columns found; skip simplify.')
        return particles

    return particles[keep_cols]


def drop_optics_block(df, is_dict):
    """
    Drop optics block and return:
      - new_df: star object with optics removed (dict or DataFrame)
      - is_dict_like: True if the returned object should be treated as dict-like
    """
    if not is_dict:
        # Already a flat DataFrame or not dict-like
        return df, False

    if not isinstance(df, dict):
        return df, False

    new_df = df.copy()
    if 'optics' in new_df:
        del new_df['optics']
    return new_df, True


def add_optics_to_particles(particles, voltage=None, cs=None,
                            amplitude_contrast=None, detector_pixel_size=None,
                            overwrite=False):
    """
    Add nominal microscope parameters to the particles table.

    Existing columns are kept unless ``overwrite`` is true; if an existing value
    differs from the requested nominal value, a warning is printed.  This avoids
    silently replacing real acquisition optics with defaults.
    """
    voltage = VOLTAGE if voltage is None else float(voltage)
    cs = CS if cs is None else float(cs)
    amplitude_contrast = (
        AMPLITUDE_CONTRAST if amplitude_contrast is None else float(amplitude_contrast)
    )
    detector_pixel_size = (
        PIXEL_SIZE if detector_pixel_size is None else float(detector_pixel_size)
    )

    values = {
        'rlnVoltage': voltage,
        'rlnSphericalAberration': cs,
        'rlnAmplitudeContrast': amplitude_contrast,
        'rlnDetectorPixelSize': detector_pixel_size,
    }
    for col, value in values.items():
        if col in particles.columns and not overwrite:
            existing = _numeric_values(particles[col])
            if existing.size and not np.allclose(existing, value):
                print(
                    f'WARNING: existing `{col}` differs from the nominal value '
                    f'{value:g}; keeping existing column (use --overwrite-optics '
                    f'to replace it).'
                )
            continue
        particles[col] = value
    return particles


def drop_old_origin(particles):
    """
    Drop old origin columns if they exist to clean up the table.
    """
    for col in ['rlnOriginX', 'rlnOriginY', 'rlnOriginZ',
                'rlnOriginXAngst', 'rlnOriginYAngst', 'rlnOriginZAngst']:
        if col in particles.columns:
            particles = particles.drop(columns=[col])
    return particles


def add_coordinate_z_zero(particles):
    """
    Add rlnCoordinateZ=0 only when the column is absent.

    An existing Z column is preserved; overwriting it would destroy real 3D
    coordinates on an SPA table that was derived from a 3D data set.
    """
    if not isinstance(particles, pd.DataFrame):
        return particles
    if 'rlnCoordinateZ' in particles.columns:
        print('rlnCoordinateZ already present; keeping existing values.')
        return particles
    particles['rlnCoordinateZ'] = 0.0
    return particles


def write_star_safely(original_df, particles, container_type, path,
                      force=False, protected_path=None):
    """
    Write star:
      - If container_type == 'dict': keep original_df structure, replace 'particles'.
      - If container_type == 'df': write particles DataFrame directly.

    Existing output is an error unless ``force`` is true.  The output must not
    resolve to the input STAR.
    """
    if protected_path is not None and path_identity(path) == path_identity(protected_path):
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


def normalize_name(name):
    """
    Normalize micrograph/tomo name into a filesystem-friendly short name.

    Rule:
      - Take basename without directories.
      - Replace spaces with underscore.
    """
    base = str(name).replace('\\', '/').rsplit('/', 1)[-1]
    base_no_ext, _ = os.path.splitext(base)
    return base_no_ext.replace(' ', '_')


def path_identity(path):
    return os.path.normcase(os.path.realpath(os.path.abspath(path)))


def extract_particles_block(df):
    """
    Helper to get particles table and container type from df.
    Returns (particles_df, container_type):
    - container_type: 'dict' if df is dict-like with 'particles', 'df' otherwise.
    """
    if isinstance(df, dict) and 'particles' in df:
        return df['particles'], 'dict'
    return df, 'df'


def attach_particles_block(original_df, particles_subset, container_type):
    """
    Attach a particles table back into original_df according to container_type.
    - If container_type == 'dict': returns a new dict with 'particles' replaced by particles_subset.
    - If container_type == 'df': returns particles_subset directly.
    """
    if container_type == 'dict' and isinstance(original_df, dict):
        df_out = original_df.copy()
        df_out['particles'] = particles_subset
        return df_out
    return particles_subset


def split_star_by_micrograph(df, prefix, suffix, outdir, force=False,
                             protected_path=None, additional_protected_paths=(), dry_run=False):
    """Plan (or write) one safe STAR output per distinct micrograph key."""
    particles, container_type = extract_particles_block(df)
    if not isinstance(particles, pd.DataFrame) or 'rlnMicrographName' not in particles:
        raise ValueError('Splitting requires a particle table with rlnMicrographName.')
    keys = particles['rlnMicrographName']
    if keys.isna().any():
        raise ValueError('Cannot split particles with a missing rlnMicrographName.')
    groups = sorted(keys.unique().tolist(), key=str)
    planned = []
    seen = set()
    protected = {path_identity(value) for value in (protected_path, *additional_protected_paths)
                 if value is not None}
    for group in groups:
        base = normalize_name(group)
        outfile = f'{prefix}{base}{suffix}.star'
        if not base or any(ch in outfile for ch in '<>:"/\\|?*\x00'):
            raise ValueError(f'Split output must use a plain filename: {outfile!r}.')
        outpath = os.path.join(outdir, outfile)
        identity = path_identity(outpath)
        if identity in protected:
            raise ValueError(f'Split output collides with an input or main output: `{outpath}`.')
        if identity.casefold() in seen:
            raise ValueError(f'Two micrographs normalize to the same split output name: `{outpath}`.')
        if os.path.lexists(outpath) and not force:
            raise FileExistsError(f'Split output already exists: `{outpath}`. Use a fresh --split-dir.')
        seen.add(identity.casefold())
        planned.append((group, outpath))

    if dry_run:
        return [outpath for _, outpath in planned]
    os.makedirs(outdir, exist_ok=True)
    for group, outpath in planned:
        sub_particles = particles[keys == group].copy()
        write_star_atomic(attach_particles_block(df, sub_particles, container_type), outpath)
    print(f'Star split complete, generated {len(planned)} files.')
    return [outpath for _, outpath in planned]


# ==================== Geometry helpers (copied from assembly logic) ====================

def Ry(tilt):
    """Rotation matrix around Y axis, tilt in radians."""
    return np.matrix([[m.cos(tilt), 0, m.sin(tilt)],
                      [0, 1, 0],
                      [-m.sin(tilt), 0, m.cos(tilt)]])


def Rz(theta):
    """Rotation matrix around Z axis, theta in radians."""
    return np.matrix([[m.cos(theta), -m.sin(theta), 0],
                      [m.sin(theta), m.cos(theta), 0],
                      [0, 0, 1]])


def compute_particle_direction_vector(row):
    """
    Compute approximate 3D orientation unit vector for a particle
    from Relion Euler angles (rlnAngleRot, rlnAngleTilt, rlnAnglePsi).

    Convention:
      R = Rz(psi) * Ry(tilt) * Rz(rot)
      v_particle = (0, 0, 1) in particle coordinates.
      v_global = R * v_particle.
    """
    try:
        rot = -m.radians(float(row['rlnAngleRot']))
        tilt = -m.radians(float(row['rlnAngleTilt']))
        psi = -m.radians(float(row['rlnAnglePsi']))
    except Exception:
        return np.array([0.0, 0.0, 1.0])

    R = Rz(psi) * Ry(tilt) * Rz(rot)
    v_particle = np.array([[0.0], [0.0], [1.0]])
    v_global = R * v_particle
    v_global = np.array(v_global, dtype=float).reshape(3)

    norm = np.linalg.norm(v_global)
    if norm == 0.0:
        return np.array([0.0, 0.0, 1.0])
    return v_global / norm


# ==================== 2D->3D projected distance check & duplicate removal ====================
def _get_tube_group_key(particles: pd.DataFrame) -> str:
    """
    Determine which column to use as tube grouping key.
    Prefer `rlnHelicalTubeID` if present, otherwise fall back to `rlnMicrographName`.
    """
    if 'rlnHelicalTubeID' in particles.columns:
        return 'rlnHelicalTubeID'
    if 'rlnMicrographName' in particles.columns:
        return 'rlnMicrographName'
    print('No `rlnHelicalTubeID` or `rlnMicrographName` column, cannot group by tube.')
    return ''


def check_distance_projected(df, period_prior, neibor_num, hist_range,
                             pixel_size_local):
    """
    Check inter-particle distances along tubes using 2D projected coordinates,
    corrected by particle orientation to approximate 3D distances.

    Only one plot is produced:
      - histogram of corrected 3D nearest-neighbor distances, with a vertical
        line marking the prior period.
    """
    particles, _ = extract_particles_block(df)

    required_cols = [
        'rlnCoordinateX', 'rlnCoordinateY',
        'rlnAngleRot', 'rlnAngleTilt', 'rlnAnglePsi'
    ]
    for c in required_cols:
        if c not in particles.columns:
            print(f'Missing required column `{c}` for distance check, skip.')
            return

    tube_key = _get_tube_group_key(particles)
    if not tube_key:
        return

    groups = particles.groupby(tube_key)

    all_dist_3d = []
    eps = 1e-3

    for _, gdf in groups:
        if len(gdf) < 2:
            # Not enough particles on this tube
            continue

        coords = gdf[['rlnCoordinateX', 'rlnCoordinateY']].to_numpy(dtype=float)
        n_points = coords.shape[0]

        k = min(neibor_num + 1, n_points)
        tree = cKDTree(coords)
        dist2d, _ = tree.query(coords, k=k)

        # Remove self-distance at index 0
        if dist2d.ndim == 1:
            continue
        dist2d = dist2d[:, 1:]  # shape [N, k-1]

        # Orientation-based correction to approximate 3D distance
        dir_vecs = np.stack(
            [compute_particle_direction_vector(row) for _, row in gdf.iterrows()],
            axis=0
        )  # [N, 3]
        vx = dir_vecs[:, 0]
        vy = dir_vecs[:, 1]
        cos_theta = np.sqrt(vx ** 2 + vy ** 2)
        cos_theta = np.clip(cos_theta, eps, 1.0)  # avoid divide by zero

        dist3d = dist2d * pixel_size_local / cos_theta[:, None]
        all_dist_3d.append(dist3d)

    if not all_dist_3d:
        print('No valid tubes for distance check, skip.')
        return

    all_dist_3d = np.concatenate(all_dist_3d, axis=0).flatten()
    if all_dist_3d.size == 0:
        print('No distances were computed, skip plotting.')
        return

    import matplotlib.pyplot as plt

    plt.figure()
    plt.hist(all_dist_3d, bins=160, range=(0.0, float(hist_range)), color='black')
    plt.axvline(float(period_prior), color='red', linestyle='--', label='3D prior')
    plt.xlabel('Corrected 3D distance (Å)')
    plt.ylabel('Count')
    plt.title('Nearest-neighbor distance (projected-corrected, per tube)')
    plt.legend()
    plt.tight_layout()
    plt.show()


def remove_duplicates_projected(df, dup_threshold_ang, neibor_num,
                                pixel_size_local):
    """
    Remove duplicate particles based on 3D-like distances reconstructed
    from 2D coordinates and per-particle orientation.

    Strategy:
      - group by tube (prefer rlnHelicalTubeID, otherwise rlnMicrographName)
      - for each tube, build KD-tree in 2D, query k nearest neighbors
      - convert 2D distances to approximate 3D using orientation cos(theta)
      - if distance_3d < dup_threshold_ang, compare rlnMaxValueProbDistribution
        and mark the lower one for removal.
    """
    particles, container_type = extract_particles_block(df)

    required_cols = [
        'rlnCoordinateX', 'rlnCoordinateY',
        'rlnAngleRot', 'rlnAngleTilt', 'rlnAnglePsi',
        'rlnMaxValueProbDistribution'
    ]
    for c in required_cols:
        if c not in particles.columns:
            print(f'Missing required column `{c}` for duplicate removal, skip.')
            return df

    tube_key = _get_tube_group_key(particles)
    if not tube_key:
        return df

    groups = particles.groupby(tube_key)
    cleaned_groups = []
    eps = 1e-3
    dup_thre = float(dup_threshold_ang)

    for _, gdf in groups:
        gdf = gdf.reset_index(drop=True)
        n_points = len(gdf)
        if n_points < 2:
            cleaned_groups.append(gdf)
            continue

        coords = gdf[['rlnCoordinateX', 'rlnCoordinateY']].to_numpy(dtype=float)
        k = min(neibor_num + 1, n_points)
        tree = cKDTree(coords)
        dist2d, ind = tree.query(coords, k=k)

        if dist2d.ndim == 1:
            cleaned_groups.append(gdf)
            continue

        dist2d = dist2d[:, 1:]  # [N, k-1]
        ind = ind[:, 1:]

        dir_vecs = np.stack(
            [compute_particle_direction_vector(row) for _, row in gdf.iterrows()],
            axis=0
        )
        vx = dir_vecs[:, 0]
        vy = dir_vecs[:, 1]
        cos_theta = np.sqrt(vx ** 2 + vy ** 2)
        cos_theta = np.clip(cos_theta, eps, 1.0)

        dist3d = dist2d * pixel_size_local / cos_theta[:, None]

        remove_index = []

        for i in range(n_points):
            dist_list = dist3d[i, :]
            ind_list = ind[i, :]

            dup_mask = dist_list <= dup_thre
            dup_inds = ind_list[dup_mask]

            if dup_inds.size == 0:
                continue

            for j_idx in dup_inds:
                if j_idx == i:
                    continue
                prob_i = gdf.at[i, 'rlnMaxValueProbDistribution']
                prob_j = gdf.at[j_idx, 'rlnMaxValueProbDistribution']
                if prob_j < prob_i:
                    remove_index.append(j_idx)
                else:
                    remove_index.append(i)

        remove_index = np.unique(remove_index)
        if remove_index.size != 0:
            gdf_clean = gdf.drop(gdf.index[remove_index])
        else:
            gdf_clean = gdf
        cleaned_groups.append(gdf_clean)

    particles_clean = pd.concat(cleaned_groups, ignore_index=True)
    df_clean = attach_particles_block(df, particles_clean, container_type)
    return df_clean


# ==================== main ====================
def build_parser():
    parser = argparse.ArgumentParser(
        prog='02_split_spa_star.py',
        description=(
            'SPA-02: fold Angstrom origins into particle coordinates, simplify '
            'the particles loop and split one RELION SPA STAR table by micrograph.'
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--input', required=True, metavar='STAR',
                        help='Input RELION particle STAR file.')
    parser.add_argument('--output', required=True, metavar='STAR',
                        help='Output modified STAR file (must not equal --input).')
    parser.add_argument('--pixel-size', type=float, required=True, metavar='A',
                        help='Conversion factor for rlnOrigin*Angst -> pixels (A/px).')
    parser.add_argument('--detector-pixel-size', type=float, default=None, metavar='A',
                        help='Nominal rlnDetectorPixelSize written by --add-optics; '
                             'defaults to --pixel-size.')
    parser.add_argument('--voltage', type=float, default=300.0,
                        help='Nominal voltage (kV) written by --add-optics.')
    parser.add_argument('--cs', type=float, default=2.7,
                        help='Nominal spherical aberration (mm) written by --add-optics.')
    parser.add_argument('--amplitude-contrast', type=float, default=0.07,
                        help='Nominal amplitude contrast written by --add-optics.')

    parser.add_argument('--no-shift', dest='perform_shift', action='store_false',
                        help='Do not fold rlnOrigin*Angst into coordinates.')
    parser.set_defaults(perform_shift=True)
    parser.add_argument('--no-simplify', dest='perform_simplify', action='store_false',
                        help='Keep all particle columns.')
    parser.set_defaults(perform_simplify=True)
    parser.add_argument('--no-add-optics', dest='perform_add_optics', action='store_false',
                        help='Do not add nominal optics columns to the particles table.')
    parser.set_defaults(perform_add_optics=True)
    parser.add_argument('--overwrite-optics', action='store_true',
                        help='Replace existing optics columns with the nominal values.')
    parser.add_argument('--keep-optics', dest='perform_drop_optics', action='store_false',
                        help='Keep the optics block in the output STAR.')
    parser.set_defaults(perform_drop_optics=True)
    parser.add_argument('--drop-old-origin', dest='perform_drop_oldorigin',
                        action='store_true',
                        help='Drop legacy rlnOriginX/Y/Z columns (Angstrom and pixel).')
    parser.set_defaults(perform_drop_oldorigin=False)
    parser.add_argument('--no-add-z0', dest='perform_add_z0', action='store_false',
                        help='Do not add rlnCoordinateZ=0 when the column is absent.')
    parser.set_defaults(perform_add_z0=True)

    parser.add_argument('--split-dir', default=None, metavar='DIR',
                        help='Write one STAR per micrograph into this directory.')
    parser.add_argument('--split-source', choices=('modified', 'original'),
                        default='modified',
                        help='Split the processed table or the original input table.')
    parser.add_argument('--split-prefix', default='',
                        help='Prefix for split output file names.')
    parser.add_argument('--split-suffix', default='',
                        help='Suffix for split output file names.')

    parser.add_argument('--check-distance', action='store_true',
                        help='Plot the projected nearest-neighbour distance histogram.')
    parser.add_argument('--neighbors', type=int, default=3,
                        help='Number of nearest neighbours for distance/duplicate checks.')
    parser.add_argument('--period-prior', type=float, default=83.0,
                        help='Prior 3D helical rise in Angstroms (plot line only).')
    parser.add_argument('--plot-range', type=float, default=300.0,
                        help='Histogram range in Angstroms.')
    parser.add_argument('--remove-duplicates', action='store_true',
                        help='Remove projected 3D duplicates (default: off).')
    parser.add_argument('--dup-threshold', type=float, default=5.0,
                        help='3D duplicate distance threshold in Angstroms.')

    parser.add_argument('--force', action='store_true',
                        help='Allow replacing existing output files.')
    return parser


def main(argv=None):
    global INPUT_STAR, OUTPUT_STAR, SPLIT_OUTDIR, FORCE_OVERWRITE
    global PIXEL_SIZE, PERFORM_SHIFT, PERFORM_SIMPLIFY, PERFORM_DROP_OPTICS
    global PERFORM_ADD_OPTICS, PERFORM_DROP_OLDORIGIN, PERFORM_ADD_Z0
    global OVERWRITE_OPTICS, PERFORM_STAR_SPLIT_SPA, USE_MODIFIED_STAR
    global SPLIT_OUT_PREFIX, SPLIT_OUT_SUFFIX, PERFORM_CHECK_DISTANCE
    global DIS_NEIGOR_NUM, PLOT_RANGE, PERIOD_PRIOR_3D
    global PERFORM_REMOVE_DUPLICATE, DUP_DIS_THRESHOLD
    global VOLTAGE, CS, AMPLITUDE_CONTRAST, DETECTOR_PIXEL_SIZE

    parser = build_parser()
    args = parser.parse_args(argv)

    INPUT_STAR = os.path.abspath(args.input)
    OUTPUT_STAR = os.path.abspath(args.output)
    SPLIT_OUTDIR = os.path.abspath(args.split_dir) if args.split_dir else None
    FORCE_OVERWRITE = bool(args.force)
    PIXEL_SIZE = float(args.pixel_size)
    PERFORM_SHIFT = bool(args.perform_shift)
    PERFORM_SIMPLIFY = bool(args.perform_simplify)
    PERFORM_DROP_OPTICS = bool(args.perform_drop_optics)
    PERFORM_ADD_OPTICS = bool(args.perform_add_optics)
    PERFORM_DROP_OLDORIGIN = bool(args.perform_drop_oldorigin)
    PERFORM_ADD_Z0 = bool(args.perform_add_z0)
    OVERWRITE_OPTICS = bool(args.overwrite_optics)
    PERFORM_STAR_SPLIT_SPA = SPLIT_OUTDIR is not None
    USE_MODIFIED_STAR = args.split_source == 'modified'
    SPLIT_OUT_PREFIX = args.split_prefix
    SPLIT_OUT_SUFFIX = args.split_suffix
    PERFORM_CHECK_DISTANCE = bool(args.check_distance)
    DIS_NEIGOR_NUM = int(args.neighbors)
    PLOT_RANGE = float(args.plot_range)
    PERIOD_PRIOR_3D = float(args.period_prior)
    PERFORM_REMOVE_DUPLICATE = bool(args.remove_duplicates)
    DUP_DIS_THRESHOLD = float(args.dup_threshold)
    VOLTAGE = float(args.voltage)
    CS = float(args.cs)
    AMPLITUDE_CONTRAST = float(args.amplitude_contrast)
    DETECTOR_PIXEL_SIZE = (
        float(args.detector_pixel_size)
        if args.detector_pixel_size is not None else PIXEL_SIZE
    )

    try:
        if not np.isfinite(PIXEL_SIZE) or PIXEL_SIZE <= 0:
            raise ValueError(f'--pixel-size must be a positive finite number, got {PIXEL_SIZE}.')
        if path_identity(OUTPUT_STAR) == path_identity(INPUT_STAR):
            raise ValueError('--output must not equal --input.')
        if os.path.exists(OUTPUT_STAR) and not FORCE_OVERWRITE:
            raise FileExistsError(
                f'Output already exists: `{OUTPUT_STAR}`. Use --force or choose a fresh path.'
            )
        if SPLIT_OUTDIR is not None:
            if os.path.normcase(SPLIT_OUTDIR) == os.path.normcase(os.path.dirname(INPUT_STAR)):
                raise ValueError('--split-dir must not be the input STAR directory.')
            if os.path.isdir(SPLIT_OUTDIR) and not FORCE_OVERWRITE:
                existing = [
                    name for name in os.listdir(SPLIT_OUTDIR)
                    if name.lower().endswith('.star')
                ]
                if existing:
                    raise FileExistsError(
                        f'--split-dir `{SPLIT_OUTDIR}` already contains {len(existing)} '
                        f'STAR file(s). Use a fresh directory or --force.'
                    )

        # 1) Read star and extract particle table
        star_original, particles, container_type = read_star_safely(INPUT_STAR)
        print_optics_and_origin_contract(
            star_original, particles, PIXEL_SIZE, PERFORM_SHIFT
        )

        # 2) Core processing on particles only
        particles_proc = particles.copy()

        # ---- 1) shift module ----
        if PERFORM_SHIFT:
            print('Apply origin shift to particle coordinates (Relion 3/4 style).')
            particles_proc = apply_shift_to_particles(particles_proc, PIXEL_SIZE)
        else:
            print('Skip shift module.')

        # ---- 2) simplify module ----
        if PERFORM_SIMPLIFY:
            print('Simplify particles table to essential + extend columns.')
            particles_proc = simplify_particles_table(
                particles_proc, ESSENTIAL_LOOP, EXTEND_LOOP
            )
        else:
            print('Skip simplify module.')

        # ---- 3) add_optics module ----
        if PERFORM_ADD_OPTICS:
            print('Add nominal optics parameters to particles table.')
            particles_proc = add_optics_to_particles(
                particles_proc,
                voltage=VOLTAGE,
                cs=CS,
                amplitude_contrast=AMPLITUDE_CONTRAST,
                detector_pixel_size=DETECTOR_PIXEL_SIZE,
                overwrite=OVERWRITE_OPTICS,
            )
        else:
            print('Skip add_optics module.')

        # ---- 4) drop_oldorigin module ----
        if PERFORM_DROP_OLDORIGIN:
            print('Drop old origin columns from particles table.')
            particles_proc = drop_old_origin(particles_proc)
        else:
            print('Skip drop_oldorigin module.')

        # ---- 4.5) add rlnCoordinateZ column (zeros) ----
        if PERFORM_ADD_Z0:
            print('Add rlnCoordinateZ column with zeros (if absent).')
            particles_proc = add_coordinate_z_zero(particles_proc)
        else:
            print('Skip add rlnCoordinateZ module.')

        # 3) Attach processed particles back into a star structure
        df_modified = attach_particles_block(star_original, particles_proc, container_type)

        # ---- 5) drop_optics module ----
        if PERFORM_DROP_OPTICS:
            print('Drop optics block from modified star (if present).')
            df_modified, _ = drop_optics_block(df_modified, isinstance(star_original, dict))
        else:
            print('Skip drop_optics module.')

        # ---- 6) distance check (2D->3D projected) ----
        if PERFORM_CHECK_DISTANCE:
            print('Perform projected 3D distance check (histogram only).')
            try:
                check_distance_projected(
                    df_modified,
                    PERIOD_PRIOR_3D,
                    DIS_NEIGOR_NUM,
                    PLOT_RANGE,
                    PIXEL_SIZE,
                )
            except Exception:
                traceback.print_exc()
                print('Distance check failed, continue without stopping.')
        else:
            print('Skip distance check module.')

        # make a working copy that may be updated by duplicate removal
        df_for_output = df_modified

        # ---- 7) remove duplicates (2D->3D projected) ----
        if PERFORM_REMOVE_DUPLICATE:
            print('Remove duplicates based on projected 3D distance.')
            try:
                df_for_output = remove_duplicates_projected(
                    df_for_output,
                    DUP_DIS_THRESHOLD,
                    DIS_NEIGOR_NUM,
                    PIXEL_SIZE,
                )
            except Exception as exc:
                raise ValueError(f'Explicitly requested duplicate removal failed: {exc}') from exc
        else:
            print('Skip remove_duplicates module.')

        # ---- Prepare final particles table for writing ----
        # Keep the *processed* star structure, including the optics-drop decision.
        if isinstance(df_for_output, dict) and 'particles' in df_for_output:
            particles_final = df_for_output['particles']
            final_container_type = 'dict'
            star_for_write = df_for_output
        else:
            particles_final = df_for_output
            final_container_type = 'df'
            star_for_write = df_for_output

        # Preflight the complete output plan before the first write.
        if PERFORM_STAR_SPLIT_SPA:
            base_df_for_split = df_for_output if USE_MODIFIED_STAR else star_original
            split_star_by_micrograph(
                base_df_for_split, SPLIT_OUT_PREFIX, SPLIT_OUT_SUFFIX, SPLIT_OUTDIR,
                force=FORCE_OVERWRITE, protected_path=INPUT_STAR,
                additional_protected_paths=(OUTPUT_STAR,), dry_run=True,
            )

        # ---- Write modified star ----
        print(f'Writing modified star to `{OUTPUT_STAR}` ...')
        write_star_safely(
            star_for_write,
            particles_final,
            final_container_type,
            OUTPUT_STAR,
            force=FORCE_OVERWRITE,
            protected_path=INPUT_STAR,
        )
        print(f'Modified star written ({len(particles_final)} particles).')

        # ---- Split star module ----
        if PERFORM_STAR_SPLIT_SPA:
            print('Split star by micrograph name.')
            split_star_by_micrograph(
                base_df_for_split, SPLIT_OUT_PREFIX, SPLIT_OUT_SUFFIX, SPLIT_OUTDIR,
                force=FORCE_OVERWRITE, protected_path=INPUT_STAR,
                additional_protected_paths=(OUTPUT_STAR,),
            )
        else:
            print('Skip split_star module.')

        return 0

    except (FileExistsError, ValueError, RuntimeError, KeyError, OSError) as exc:
        print(f'ERROR: {exc}')
        return 2


if __name__ == '__main__':
    sys.exit(main())
