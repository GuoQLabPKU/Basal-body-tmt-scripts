"""
SPA-03: order SPA particles along each helical tube.

The script reads one STAR file per micrograph (normally the split output of
SPA-02), groups particles by ``rlnHelicalTubeID``, and orders each tube using
the mean direction implied by ``rlnAngleTilt`` / ``rlnAnglePsi``.  When the
geometric curve runs opposite to that mean direction, the whole tube is
reversed.

Only the row order changes.  Particle coordinates, angles, priors and all
other columns are copied unchanged; no particle is added, removed or
repositioned.  A multi-block RELION STAR keeps its blocks: the ``optics``
block is passed through verbatim, and only the particle block(s) are sorted.
A block that looks like particles but lacks a required column is rejected
instead of being silently skipped.

All paths are explicit.  Importing this module performs no file-system writes.
Existing outputs are never overwritten unless ``--force`` is given, and the
output directory must differ from the input directory.
"""

import argparse
import linecache
import math
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import starfile

# ==================== Runtime configuration ====================
# Paths have no project defaults; main() fills them from the command line.
SPA_INPUT_STAR_DIR = None
SPA_OUTPUT_STAR_DIR = None
FORCE_OVERWRITE = False
FILE_PATTERN = '*.star'

REQUIRED_PARTICLE_COLUMNS = [
    'rlnHelicalTubeID',
    'rlnCoordinateX',
    'rlnCoordinateY',
    'rlnAngleTilt',
    'rlnAnglePsi',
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


def ensure_output_dir(path: str) -> None:
    """Create output directory if it does not exist."""
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def euler_tilt_psi_to_dir(tilt_deg: float, psi_deg: float) -> np.ndarray:
    """
    Convert RELION-style (tilt, psi) to a 3D unit direction vector.

    Here we assume:
    - tilt: angle from Z axis
    - psi:  rotation around Z axis (in-plane)
    This is a simplified convention commonly used in SPA for direction vectors.
    """
    tilt_rad = math.radians(float(tilt_deg))
    psi_rad = math.radians(float(psi_deg))
    # spherical coordinates: tilt is polar angle, psi is azimuth
    vz = math.cos(tilt_rad)
    r_xy = math.sin(tilt_rad)
    vx = r_xy * math.cos(psi_rad)
    vy = r_xy * math.sin(psi_rad)
    v = np.array([vx, vy, vz], dtype=float)
    n = np.linalg.norm(v)
    if n == 0.0:
        return np.array([0.0, 0.0, 0.0], dtype=float)
    return v / n


def robust_mean_direction_from_tilt_psi(tilt_list, psi_list,
                                        angle_sigma_deg: float = 3.0) -> np.ndarray:
    """
    Compute a robust mean direction vector from lists of (tilt, psi) angles.

    Steps:
    1. Convert each (tilt, psi) to a unit direction vector.
    2. Compute a coarse mean.
    3. Compute angle between each vector and the coarse mean.
    4. Use median + MAD-based robust std to reject outliers.
    5. Recompute mean on inliers.

    Returns:
        3D unit vector; if too few valid vectors, falls back to simple mean or zero vector.
    """
    vecs = []
    for tilt, psi in zip(tilt_list, psi_list):
        v = euler_tilt_psi_to_dir(tilt, psi)
        if np.linalg.norm(v) > 0.0:
            vecs.append(v)
    if len(vecs) == 0:
        return np.array([0.0, 0.0, 0.0], dtype=float)

    arr = np.asarray(vecs, dtype=float)
    # coarse mean
    v_mean0 = arr.mean(axis=0)
    n0 = np.linalg.norm(v_mean0)
    if n0 == 0.0:
        return np.array([0.0, 0.0, 0.0], dtype=float)
    v_mean0 /= n0

    # angles (in degrees) between each vector and coarse mean
    dots = np.clip(np.einsum('ij,j->i', arr, v_mean0), -1.0, 1.0)
    angles = np.degrees(np.arccos(dots))

    if arr.shape[0] < 3:
        # not enough samples for robust statistics; just return coarse mean
        return v_mean0

    # median and MAD-based robust std estimation
    median_angle = np.median(angles)
    mad = np.median(np.abs(angles - median_angle))
    if mad <= 1e-6:
        # almost no spread, all directions are similar
        return v_mean0
    robust_std = 1.4826 * mad  # scale factor for normal distribution
    thr = median_angle + angle_sigma_deg * robust_std

    inlier_mask = angles <= thr
    arr_inliers = arr[inlier_mask]
    if arr_inliers.shape[0] < 3:
        # fall back if too few inliers
        return v_mean0

    v_mean = arr_inliers.mean(axis=0)
    n = np.linalg.norm(v_mean)
    if n == 0.0:
        return v_mean0
    return v_mean / n


def align_tube_order_with_mean_direction(df_tube: pd.DataFrame,
                                         col_x: str,
                                         col_y: str,
                                         col_tilt: str,
                                         col_psi: str) -> pd.DataFrame:
    """
    Align particle order along a tube so that the geometric order
    is consistent with the mean direction defined by (tilt, psi).

    Strategy:
    1. Compute robust mean direction vector from all particles of the tube.
    2. Take XY projection of the mean direction.
    3. Choose the dominant axis (X or Y) of the projected direction.
    4. Sort particles along that axis (ascending).
    5. Compare curve direction (first to last) in XY with mean direction.
       If dot product < 0, reverse the whole tube.

    Only row order changes; every column value is preserved.
    """
    if df_tube.shape[0] < 2:
        return df_tube

    # compute robust mean direction from tilt/psi
    tilt_list = df_tube[col_tilt].to_numpy(dtype=float)
    psi_list = df_tube[col_psi].to_numpy(dtype=float)
    v_mean = robust_mean_direction_from_tilt_psi(tilt_list, psi_list)
    v_mean_xy = np.array([v_mean[0], v_mean[1]], dtype=float)
    norm_mean_xy = np.linalg.norm(v_mean_xy)
    if norm_mean_xy == 0.0:
        # cannot define a stable mean direction in XY; keep original order
        return df_tube
    v_mean_xy /= norm_mean_xy

    # choose dominant axis for initial sorting: whichever has larger absolute component
    if abs(v_mean_xy[0]) >= abs(v_mean_xy[1]):
        primary_axis = col_x
    else:
        primary_axis = col_y

    # sort along the chosen axis
    df_sorted = df_tube.sort_values(by=[primary_axis], kind='mergesort').reset_index(drop=True)

    # compute curve direction from first to last point in XY
    x_vals = df_sorted[col_x].to_numpy(dtype=float)
    y_vals = df_sorted[col_y].to_numpy(dtype=float)
    p_first = np.array([x_vals[0], y_vals[0]], dtype=float)
    p_last = np.array([x_vals[-1], y_vals[-1]], dtype=float)
    v_curve_xy = p_last - p_first
    norm_curve_xy = np.linalg.norm(v_curve_xy)
    if norm_curve_xy == 0.0:
        # degenerate case: all points at same XY; nothing to do
        return df_sorted
    v_curve_xy /= norm_curve_xy

    # if geometric direction is opposite to mean direction, reverse the tube
    dot_xy = float(np.dot(v_curve_xy, v_mean_xy))
    if dot_xy < 0.0:
        df_sorted = df_sorted.iloc[::-1].reset_index(drop=True)

    return df_sorted


def _missing_columns(df: pd.DataFrame):
    return [c for c in REQUIRED_PARTICLE_COLUMNS if c not in df.columns]


def _is_optics_like(block_name, df: pd.DataFrame) -> bool:
    """Return True for a non-particle block such as the RELION optics table."""
    name = str(block_name).lower()
    if 'optics' in name:
        return True
    # A one-row block carrying optics metadata is not a particle table.
    if len(df) <= 1 and (
        'rlnOpticsGroupName' in df.columns
        or 'rlnImagePixelSize' in df.columns
        or 'rlnVoltage' in df.columns
    ):
        return True
    return False


def sort_particles_dataframe(df: pd.DataFrame, block_name='data_particles') -> pd.DataFrame:
    """Sort one particle DataFrame by tube, preserving all column values."""
    missing = _missing_columns(df)
    if missing:
        raise KeyError(
            f'Block `{block_name}` looks like a particle table but is missing '
            f'required column(s): {missing}'
        )

    col_tube = 'rlnHelicalTubeID'
    col_x = 'rlnCoordinateX'
    col_y = 'rlnCoordinateY'
    col_tilt = 'rlnAngleTilt'
    col_psi = 'rlnAnglePsi'

    tube_ids = df[col_tube].to_numpy()
    unique_tube_ids = np.unique(tube_ids)

    sorted_dfs = []
    for tid in unique_tube_ids:
        if pd.isna(tid):
            # Keep unassigned rows rather than silently dropping them.
            df_tube = df[df[col_tube].isna()].copy()
            print(
                f'Block `{block_name}`: keeping {len(df_tube)} row(s) with a '
                f'missing rlnHelicalTubeID without sorting.'
            )
            sorted_dfs.append(df_tube)
            continue
        df_tube = df[df[col_tube] == tid].copy()
        df_tube_sorted = align_tube_order_with_mean_direction(
            df_tube=df_tube,
            col_x=col_x,
            col_y=col_y,
            col_tilt=col_tilt,
            col_psi=col_psi,
        )
        sorted_dfs.append(df_tube_sorted)

    # concatenate all tubes back together; keep tube IDs grouped but order is now sorted inside each tube
    df_sorted_all = pd.concat(sorted_dfs, axis=0, ignore_index=True)

    # Defensive check: sorting must not add, drop or alter any particle row.
    if len(df_sorted_all) != len(df):
        raise RuntimeError(
            f'Block `{block_name}` changed row count during sorting: '
            f'{len(df)} -> {len(df_sorted_all)}'
        )
    return df_sorted_all


def sort_star_object(data, source='<memory>'):
    """
    Sort every particle-like block in a STAR object.

    Returns a new object with the same container shape:
      - flat DataFrame -> DataFrame
      - dict -> dict with the same block names and unchanged non-particle blocks
    """
    if isinstance(data, pd.DataFrame):
        return sort_particles_dataframe(data, source)

    if not isinstance(data, dict):
        raise ValueError('Unsupported STAR structure.')

    sorted_blocks = {}
    n_particle_blocks = 0
    n_rows_in = 0
    n_rows_out = 0

    for block_name, block in data.items():
        if not isinstance(block, pd.DataFrame):
            sorted_blocks[block_name] = block
            continue

        missing = _missing_columns(block)
        if not missing:
            n_rows_in += len(block)
            sorted_block = sort_particles_dataframe(block, block_name)
            n_rows_out += len(sorted_block)
            sorted_blocks[block_name] = sorted_block
            n_particle_blocks += 1
        elif _is_optics_like(block_name, block):
            sorted_blocks[block_name] = block
        else:
            raise KeyError(
                f'Block `{block_name}` looks like a particle table but is missing '
                f'required column(s): {missing}. Refusing to pass it through '
                f'unsorted; select or rename the block explicitly.'
            )

    if n_particle_blocks == 0:
        raise ValueError('No particle block with the required columns was found.')
    if n_rows_in != n_rows_out:
        raise RuntimeError(
            f'Sorting changed total particle rows: {n_rows_in} -> {n_rows_out}'
        )
    return sorted_blocks


def sort_spa_tubes_in_star(path_in: str, path_out: str,
                           force: bool = False) -> int:
    """
    Load a SPA particle star file, sort particles along each helical tube
    according to the mean direction from (tilt, psi), and save a new star file.

    Returns the number of particles written.
    """
    if os.path.normcase(os.path.abspath(path_in)) == os.path.normcase(
        os.path.abspath(path_out)
    ):
        raise ValueError(f'Refusing to write over the input STAR file: `{path_out}`')
    if os.path.exists(path_out) and not force:
        raise FileExistsError(
            f'Output already exists: `{path_out}`. Use --force or choose a fresh '
            f'output directory.'
        )

    print(f'Sorting SPA tubes in star: {path_in}')
    data = read_star_fresh(path_in)

    if isinstance(data, pd.DataFrame):
        sorted_data = sort_star_object(data, os.path.basename(path_in))
    elif isinstance(data, dict):
        sorted_data = sort_star_object(data, os.path.basename(path_in))
    else:
        raise ValueError(f'Unsupported STAR structure in `{path_in}`.')

    # Count total number of particles written
    if isinstance(sorted_data, pd.DataFrame):
        total_particles = len(sorted_data)
    else:
        total_particles = sum(
            len(block) for block in sorted_data.values()
            if isinstance(block, pd.DataFrame) and not _missing_columns(block)
        )

    if total_particles == 0:
        print(f'Skipping {path_in}: contains zero particles.')
        return 0

    write_star_atomic(sorted_data, path_out)
    print(f'Wrote sorted star: {path_out} ({total_particles} particles).')
    return total_particles


def build_parser():
    parser = argparse.ArgumentParser(
        prog='03_sort_spa_tubes.py',
        description=(
            'SPA-03: order particles along each helical tube from tilt/psi. '
            'Only row order changes; coordinates and all other columns are '
            'preserved. Multi-block STAR files keep their optics block.'
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--input-dir', required=True, metavar='DIR',
                        help='Directory containing one particle STAR per micrograph.')
    parser.add_argument('--output-dir', required=True, metavar='DIR',
                        help='Directory for sorted STAR files (must differ from --input-dir).')
    parser.add_argument('--pattern', default='*.star',
                        help='Input filename pattern inside --input-dir.')
    parser.add_argument('--force', action='store_true',
                        help='Allow replacing existing output STAR files.')
    return parser


def main(argv=None):
    global SPA_INPUT_STAR_DIR, SPA_OUTPUT_STAR_DIR, FORCE_OVERWRITE, FILE_PATTERN

    parser = build_parser()
    args = parser.parse_args(argv)

    SPA_INPUT_STAR_DIR = os.path.abspath(args.input_dir)
    SPA_OUTPUT_STAR_DIR = os.path.abspath(args.output_dir)
    FORCE_OVERWRITE = bool(args.force)
    FILE_PATTERN = args.pattern

    try:
        if not os.path.isdir(SPA_INPUT_STAR_DIR):
            raise ValueError(f'Input directory not found: `{SPA_INPUT_STAR_DIR}`')
        if os.path.normcase(SPA_INPUT_STAR_DIR) == os.path.normcase(SPA_OUTPUT_STAR_DIR):
            raise ValueError('--output-dir must differ from --input-dir.')
        if os.path.isdir(SPA_OUTPUT_STAR_DIR) and not FORCE_OVERWRITE:
            existing = [
                name for name in os.listdir(SPA_OUTPUT_STAR_DIR)
                if name.lower().endswith('.star')
            ]
            if existing:
                raise FileExistsError(
                    f'Output directory `{SPA_OUTPUT_STAR_DIR}` already contains '
                    f'{len(existing)} STAR file(s). Use a fresh directory or --force.'
                )

        files = sorted(
            name for name in os.listdir(SPA_INPUT_STAR_DIR)
            if name.lower().endswith('.star')
        )
        if FILE_PATTERN not in ('*.star', '*'):
            import fnmatch
            files = [name for name in files if fnmatch.fnmatch(name, FILE_PATTERN)]
        if not files:
            raise ValueError(
                f'No STAR files matching `{FILE_PATTERN}` found in `{SPA_INPUT_STAR_DIR}`.'
            )

        # Check every target before writing anything.
        planned = []
        for name in files:
            path_in = os.path.join(SPA_INPUT_STAR_DIR, name)
            path_out = os.path.join(SPA_OUTPUT_STAR_DIR, name)
            if os.path.exists(path_out) and not FORCE_OVERWRITE:
                raise FileExistsError(
                    f'Output already exists: `{path_out}`. Use --force or a fresh directory.'
                )
            planned.append((path_in, path_out))

        ensure_output_dir(SPA_OUTPUT_STAR_DIR)

        total = 0
        written = 0
        for path_in, path_out in planned:
            total += sort_spa_tubes_in_star(path_in, path_out, force=FORCE_OVERWRITE)
            written += 1

        print(f'SUMMARY files_in={written} files_out={written} particles_out={total}')
        return 0

    except (FileExistsError, ValueError, RuntimeError, KeyError, OSError) as exc:
        print(f'ERROR: {exc}')
        return 2


if __name__ == '__main__':
    sys.exit(main())
