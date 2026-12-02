"""STA-01: 3D tubular particle filtering and tube-ID assignment.

This script performs 3D tubular particle filtering and tube ID assignment
for STA (subtomogram averaging) star files. It is designed to identify
helical/tubular particle arrangements directly in XYZ coordinate space,
assign consistent `rlnHelicalTubeID` values, and optionally merge fragmented
tubes based on 3D geometry.

Provenance
----------
Original source: ``BB_STA/1Cluster_STA_Tube_v2(optional).py``
(STA-01, byte-identical source SHA-256
``b55c8927ddbd7710c036bba76b9598b715bd422c891c479f9334de3290e40343``).
Author: Luosj with aid of GitHub-Copilot.

Command line
------------
::

    python 01_cluster_tubes.py --input <star-dir> --output-dir <out-dir>
    python 01_cluster_tubes.py --input <star-dir> --output-dir <out-dir> --combine
    python 01_cluster_tubes.py --input <star-dir> --validate-only

The module is import-safe: importing it creates no directory and writes no
file.  Inputs and outputs are explicit; existing outputs are skipped unless
``--overwrite`` is given.

Scientific defaults retained
----------------------------
DBSCAN neighbourhood 40 px, minimum 2 samples, maximum RMS distance to the
tube axis 6 px, minimum tube length 20 px, core radius 3 x median, axis
z-score 3, and optional fragment joining at 16 px / 20 degrees.  Distances are
in the coordinate units of the input STAR (normally binned pixels).
"""
import argparse
import os
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

try:  # running as a script from this directory
    from _common import (
        OutputCollisionError,
        OutputExistsError,
        StarContractError,
        add_overwrite_argument,
        add_validate_argument,
        iter_star_files,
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
        read_star,
        require_columns,
        validate_output_plan,
        write_star,
    )

# ---- Defaults (no project path or batch name is baked in) ----
DEFAULT_PATTERN = '*.star'
DEFAULT_OUTPUT_SUFFIX = '_filtered_3D.star'
DEFAULT_COMBINED_NAME = 'filtered_combined.star'

def _sklearn_estimators():
    """Import scikit-learn lazily so ``--help`` and validation stay light."""
    try:
        from sklearn.cluster import DBSCAN
        from sklearn.decomposition import PCA
    except Exception as exc:  # pragma: no cover - depends on the environment
        raise RuntimeError(
            'STA-01 requires scikit-learn for DBSCAN/PCA. Install it in the '
            'runtime environment or use --validate-only for schema checks.'
        ) from exc
    return DBSCAN, PCA


# ---- Tunable filtering parameters (!!!Main knobs to tune!!!) ----
# DBSCAN clustering parameters in 3D
DBSCAN3D_EPS = 40.0            # In pixel!! Neighborhood radius in 3D; larger => clusters are easier to merge
DBSCAN3D_MIN_SAMPLES = 2       # In pixel!! Minimum samples per DBSCAN cluster; smaller => more clusters

# Tubular geometry parameters in 3D
TUBE3D_MAX_RMSD_TO_AXIS = 6.0        # Max allowed distance to main axis in 3D
TUBE3D_MIN_LENGTH_ALONG_AXIS = 20.0  # Min length along main axis in 3D

# Cluster / core size parameters
MIN_POINTS_PER_CLUSTER = 2           # Clusters or cores smaller than this are considered unreliable

# ---- In-cluster outlier control parameters ----
CORE_RMSD_FACTOR = 3               # Tighter core radius = factor * median distance inside initial core
AXIS_ZSCORE_THRESHOLD = 3          # Max z-score along the main axis in 3D

# ---- Concat tube parameter ----
CONCAT_TUBES_FRAGMENT = 1
CONCAT_MAX_DISTANCE_3D = 16        # Max distance to consider two tubes as connected in 3D
CONCAT_MAX_ANGLE_DEG_3D = 20.0      # Max angle (degrees) to consider two tubes as connected in 3D

# ---------------------------------------------------------------------
# ---------------------------------------------------------------------
# Below are the main functions for 3D tube geometry estimation, tube extension, and core extraction.
@dataclass
class Tube3D:
    """
    Container for one 3D helical tube.
    This object stores:
        - tube_id: numeric ID from rlnHelicalTubeID
        - df: sub-DataFrame containing only rows of this tube
        - n_particles: number of particles in this tube
        - p_start3d, p_end3d: 3D endpoints estimated along the main axis
        - direction3d: normalized 3D direction vector of the tube (from p_start3d to p_end3d)
        - index_list: original row indices in the global DataFrame
    """
    tube_id: int
    df: pd.DataFrame
    n_particles: int
    p_start3d: np.ndarray
    p_end3d: np.ndarray
    direction3d: np.ndarray
    index_list: List[int]

def load_star(path: str) -> pd.DataFrame:
    """Load a star file as a single particles DataFrame."""
    _obj, particles, _key = read_star(path)
    return particles.copy()

def _fit_tube_geometry_3d(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Estimate 3D tube geometry from particle coordinates using PCA.
    Steps:
        1. Take XYZ coordinates from the DataFrame.
        2. Center data and run PCA with up to 3 components.
        3. Use the first principal component as main axis direction.
        4. Project all points onto this axis and take min / max projected points as tube endpoints.
        5. Normalize the direction from start to end.
    Returns:
        p_start3d: (3,) start point in 3D.
        p_end3d: (3,) end point in 3D.
        direction3d: (3,) normalized direction vector.
    """
    if not {'rlnCoordinateX', 'rlnCoordinateY', 'rlnCoordinateZ'}.issubset(df.columns):
        raise ValueError("Missing 3D coordinate columns for tube geometry.")

    xyz = df[['rlnCoordinateX', 'rlnCoordinateY', 'rlnCoordinateZ']].to_numpy(float)
    n = xyz.shape[0]
    if n == 1:
        # Degenerate tube: use the single point and a default direction
        p = xyz[0]
        return p, p, np.array([1.0, 0.0, 0.0], dtype=float)

    xyz_centered = xyz - xyz.mean(axis=0, keepdims=True)
    n_components = min(3, n)
    _DBSCAN, PCA = _sklearn_estimators()
    pca = PCA(n_components=n_components)
    pca.fit(xyz_centered)

    main_axis_dir = pca.components_[0]
    proj = pca.transform(xyz_centered)
    axis_coord = proj[:, 0]

    # endpoints along the main axis
    idx_min = int(np.argmin(axis_coord))
    idx_max = int(np.argmax(axis_coord))
    p_start3d = xyz[idx_min]
    p_end3d = xyz[idx_max]

    vec = p_end3d - p_start3d
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        direction3d = np.array([1.0, 0.0, 0.0], dtype=float)
    else:
        direction3d = vec / norm

    return p_start3d, p_end3d, direction3d

def build_tubes_from_df_3d(
    df: pd.DataFrame,
    id_col: str = 'rlnHelicalTubeID',
) -> Dict[int, Tube3D]:
    """
    Build Tube3D objects from a DataFrame, grouped by rlnHelicalTubeID.
    Each group is converted into a Tube3D with 3D endpoints and direction estimated from its coordinates using PCA.
    """
    tubes: Dict[int, Tube3D] = {}
    if id_col not in df.columns:
        return tubes

    for tid, sub in df.groupby(id_col):
        if pd.isna(tid):
            continue
        sub_copy = sub.copy()
        idx_list = sub_copy.index.tolist()
        p_start3d, p_end3d, direction3d = _fit_tube_geometry_3d(sub_copy)
        tubes[int(tid)] = Tube3D(
            tube_id=int(tid),
            df=sub_copy,
            n_particles=len(sub_copy),
            p_start3d=p_start3d,
            p_end3d=p_end3d,
            direction3d=direction3d,
            index_list=idx_list,
        )
    return tubes

def _distance_point_to_line_extension_3d(
    point: np.ndarray,
    line_start: np.ndarray,
    line_end: np.ndarray,
) -> float:
    """
    Compute minimal distance from a 3D point to the infinite line defined by (line_start, line_end).
    If line_start == line_end, fall back to Euclidean distance to start.
    """
    seg = line_end - line_start
    seg_norm = float(np.linalg.norm(seg))
    if seg_norm == 0.0:
        return float(np.linalg.norm(point - line_start))

    seg_unit = seg / seg_norm
    v = point - line_start
    proj_len = float(np.dot(v, seg_unit))
    proj_vec = proj_len * seg_unit
    perp_vec = v - proj_vec
    return float(np.linalg.norm(perp_vec))

def _tube_direction_cosine_3d(t1: Tube3D, t2: Tube3D) -> float:
    """
    Compute direction cosine between two 3D tube directions.
    Use abs(dot(v1, v2)):
        - value in [0, 1]
        - 1 means perfectly parallel or anti-parallel
        - 0 means perpendicular
    Treat parallel and anti-parallel directions as equally consistent.
    """
    v1 = np.asarray(t1.direction3d, dtype=float)
    v2 = np.asarray(t2.direction3d, dtype=float)
    # ensure unit vectors numerically
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 == 0.0 or n2 == 0.0:
        return 0.0
    v1u = v1 / n1
    v2u = v2 / n2
    dot = float(np.clip(np.dot(v1u, v2u), -1.0, 1.0))
    return abs(dot)

def can_extend_tube_3d(
    base: Tube3D,
    candidate: Tube3D,
    max_dist: float,
    max_angle_rad: float,
) -> bool:
    """
    Decide whether 'candidate' 3D tube can be considered as an extension of 'base' 3D tube.
    Checks:
        1. orientation difference < max_angle_rad (more relaxed in 3D).
        2. at least one endpoint of candidate is close to the infinite 3D line of base (distance <= max_dist).
    """
    # direction check (parallel or anti-parallel allowed)
    dir_cos = _tube_direction_cosine_3d(base, candidate)
    cos_th = float(np.cos(max_angle_rad))
    if dir_cos < cos_th:
        return False

    # distance to infinite line of base tube in 3D
    d1 = _distance_point_to_line_extension_3d(
        candidate.p_start3d, base.p_start3d, base.p_end3d
    )
    d2 = _distance_point_to_line_extension_3d(
        candidate.p_end3d, base.p_start3d, base.p_end3d
    )
    return (d1 <= max_dist) or (d2 <= max_dist)

def renumber_tube_ids_sequential(
    df: pd.DataFrame,
    id_col: str = 'rlnHelicalTubeID',
    start_id: int = 1,
) -> pd.DataFrame:
    """
    Renumber tube IDs in a DataFrame to sequential integers starting from start_id.
    Only non-NaN IDs are renumbered; NaN remains unchanged.
    """
    if df.empty or id_col not in df.columns:
        return df

    df = df.copy()
    mask_valid = df[id_col].notna()
    if not mask_valid.any():
        return df

    # collect unique valid IDs and sort
    unique_ids = (
        df.loc[mask_valid, id_col]
        .astype(int)
        .unique()
        .tolist()
    )
    unique_ids = sorted(unique_ids)

    # build mapping: old_id -> new_id (start_id, start_id+1, ...)
    new_id_map: Dict[int, int] = {}
    current = start_id
    for old_id in unique_ids:
        new_id_map[old_id] = current
        current += 1

    # apply mapping to valid rows
    def _map_id(x):
        if pd.isna(x):
            return x
        old = int(x)
        return new_id_map.get(old, old)

    df.loc[mask_valid, id_col] = df.loc[mask_valid, id_col].map(_map_id)
    return df

def extend_tubes_3d_only(
    df: pd.DataFrame,
    id_col: str = 'rlnHelicalTubeID',
    max_dist: float = 4.0,
    max_angle_deg: float = 10.0,
) -> pd.DataFrame:
    """
    Pure 3D tube-extension for one DataFrame that already has rlnHelicalTubeID.
    Strategy:
        - build Tube3D objects from df.
        - sort tubes by n_particles descending so that larger tubes absorb smaller ones.
        - for each pair (base, candidate), if candidate can be regarded as
          an extension of base (3D distance and angle tests), reassign the
          candidate tube id to base tube id.
    This function modifies tube IDs only and does not drop any particles.
    """
    if df.empty or id_col not in df.columns:
        return df

    df = df.copy()
    # Work only on rows with finite tube id
    mask_valid_id = df[id_col].notna()
    if not mask_valid_id.any():
        return df
    df_valid = df.loc[mask_valid_id].copy()

    tubes = build_tubes_from_df_3d(df_valid, id_col=id_col)
    if not tubes:
        return df

    angle_th = float(np.deg2rad(max_angle_deg))

    # sort tube IDs by particle count descending
    sorted_ids = sorted(tubes.keys(), key=lambda k: tubes[k].n_particles, reverse=True)

    # mapping: old_id -> new_id (after merging)
    id_map: Dict[int, int] = {tid: tid for tid in sorted_ids}

    for i, base_id in enumerate(sorted_ids):
        base_rep_id = id_map[base_id]
        base_tube = tubes[base_rep_id]
        for cand_id in sorted_ids[i + 1:]:
            # skip if candidate already merged into some other base
            if id_map[cand_id] != cand_id:
                continue

            cand_tube = tubes[cand_id]
            if can_extend_tube_3d(
                base=base_tube,
                candidate=cand_tube,
                max_dist=max_dist,
                max_angle_rad=angle_th,
            ):
                id_map[cand_id] = base_id

    # apply id_map to DataFrame
    def _map_id(x: float) -> float:
        if pd.isna(x):
            return x
        old = int(x)
        return float(id_map.get(old, old))

    df.loc[mask_valid_id, id_col] = df_valid[id_col].map(_map_id)

    # --- optional: renumber tube IDs sequentially from 1 ---
    df = renumber_tube_ids_sequential(df, id_col=id_col, start_id=1)

    return df

def extract_tubular_core_3d(
    xyz: np.ndarray,
) -> np.ndarray:
    """
    Inside one DBSCAN cluster in 3D, extract a geometrically consistent tubular core subset.
    The steps are:
        1. Perform PCA on XYZ coordinates and obtain the main axis (first component).
        2. Compute the perpendicular distance of each point to the main axis in 3D.
        3. Use a broad distance threshold to form an initial core.
        4. Use the median distance in the core to tighten the radius.
        5. Use z-score along the main axis coordinate to remove extreme points.
        6. Require a minimal length along the main axis for the remaining points.
    Attention: This function does not use any orientation or Euler angles and only relies on geometry.(Not as SPA version)
    Returns:
        A boolean mask of shape (n_points,), True for points belonging to the tubular core subset.
    """
    n = xyz.shape[0]
    if n < MIN_POINTS_PER_CLUSTER:
        # Not enough points to define a tube
        return np.zeros(n, dtype=bool)

    # Choose PCA components based on number of samples to avoid sklearn errors
    n_components = min(3, n)
    if n_components < 2:
        # With < 2 components we cannot define a meaningful main axis
        return np.zeros(n, dtype=bool)

    # Step 1: PCA on centered XYZ to estimate the main axis
    xyz_centered = xyz - xyz.mean(axis=0, keepdims=True)
    _DBSCAN, PCA = _sklearn_estimators()
    pca = PCA(n_components=n_components)
    pca.fit(xyz_centered)

    # Use the first principal component as main axis
    proj = pca.transform(xyz_centered)
    main_axis_coord = proj[:, 0]
    main_axis_dir = pca.components_[0]  # unit vector for main axis in 3D

    # Step 2: distance of each point to the main axis in 3D
    v = xyz_centered
    proj_len = np.dot(v, main_axis_dir)
    proj_vec = np.outer(proj_len, main_axis_dir)
    residual = xyz_centered - proj_vec
    dists = np.linalg.norm(residual, axis=1)

    # Step 3: broad geometric core by absolute radius threshold
    core_mask = dists <= TUBE3D_MAX_RMSD_TO_AXIS
    if core_mask.sum() < MIN_POINTS_PER_CLUSTER:
        return np.zeros(n, dtype=bool)

    # Step 4: tighten radial core using median distance inside core
    core_dists = dists[core_mask]
    median_dist = float(np.median(core_dists))
    tight_radius = CORE_RMSD_FACTOR * median_dist
    tight_core_mask = core_mask.copy()
    tight_core_mask[core_mask] = core_dists <= tight_radius
    if tight_core_mask.sum() < MIN_POINTS_PER_CLUSTER:
        return np.zeros(n, dtype=bool)

    # Step 5: remove extreme points along the main axis using z-score
    axis_vals_core = main_axis_coord[tight_core_mask]
    axis_mean = float(axis_vals_core.mean())
    axis_std = float(axis_vals_core.std()) if axis_vals_core.size > 1 else 0.0

    axis_core_mask = tight_core_mask.copy()
    if axis_std > 0.0:
        zscores = (main_axis_coord - axis_mean) / axis_std
        axis_core_mask &= (np.abs(zscores) <= AXIS_ZSCORE_THRESHOLD)

    if axis_core_mask.sum() < MIN_POINTS_PER_CLUSTER:
        return np.zeros(n, dtype=bool)

    # Step 6: check the length along the main axis using final core subset
    axis_vals_final = main_axis_coord[axis_core_mask]
    length = float(axis_vals_final.max() - axis_vals_final.min())
    if length < TUBE3D_MIN_LENGTH_ALONG_AXIS:
        return np.zeros(n, dtype=bool)

    return axis_core_mask

def preprocess_sta_per_dataframe(
    df_sta: pd.DataFrame,
) -> pd.DataFrame:
    """
    For one STA particles table in 3D (typically one tomogram or one star file):
        - Cluster particles in 3D (X, Y, Z) using DBSCAN.
        - For each DBSCAN cluster, extract a tubular core subset based only on 3D geometry.
        - Assign a pseudo rlnHelicalTubeID for each tubular core subset.
        - Add rlnSourceType column as STA_tubular3D for later fusion.
    Attention: This function ignores all orientation information and only uses coordinates.
    """
    df_sta = df_sta.copy()

    required_cols = {'rlnCoordinateX', 'rlnCoordinateY', 'rlnCoordinateZ'}
    if not required_cols.issubset(df_sta.columns):
        raise ValueError('Input star must contain rlnCoordinateX, rlnCoordinateY and rlnCoordinateZ')

    xyz = df_sta[['rlnCoordinateX', 'rlnCoordinateY', 'rlnCoordinateZ']].to_numpy(float)

    # DBSCAN clustering in 3D
    DBSCAN, _PCA = _sklearn_estimators()
    clustering = DBSCAN(eps=DBSCAN3D_EPS, min_samples=DBSCAN3D_MIN_SAMPLES).fit(xyz)
    labels = clustering.labels_
    df_sta['__cluster3d_id__'] = labels

    # Initialize tube id and bad flag
    df_sta['rlnHelicalTubeID'] = np.nan
    df_sta['rlnBadFlag'] = True

    next_tube_id = 1

    # Process each DBSCAN cluster (skip label -1 which is noise)
    for cid in sorted(set(labels)):
        if cid == -1:
            continue

        mask_cluster = df_sta['__cluster3d_id__'] == cid
        sub = df_sta.loc[mask_cluster]
        if len(sub) < MIN_POINTS_PER_CLUSTER:
            continue

        xyz_sub = sub[['rlnCoordinateX', 'rlnCoordinateY', 'rlnCoordinateZ']].to_numpy(float)

        core_mask_local = extract_tubular_core_3d(xyz=xyz_sub)
        if core_mask_local.sum() < MIN_POINTS_PER_CLUSTER:
            continue

        core_index = sub.index[core_mask_local]
        df_sta.loc[core_index, 'rlnHelicalTubeID'] = float(next_tube_id)
        df_sta.loc[core_index, 'rlnBadFlag'] = False

        next_tube_id += 1

    # Keep only good particles (assigned to some 3D tube)
    df_good = df_sta[~df_sta['rlnBadFlag']].copy()
    df_good['rlnSourceType'] = 'STA_tubular3D'
    df_good = df_good.drop(columns=['__cluster3d_id__', 'rlnBadFlag'])

    # --- 3D tube extension (more relaxed direction consistency) ---
    if CONCAT_TUBES_FRAGMENT == 1:
        #print('  Extending fragmented tubes in 3D...')
        df_good = extend_tubes_3d_only(
            df=df_good,
            id_col='rlnHelicalTubeID',
            max_dist=CONCAT_MAX_DISTANCE_3D,  # tune for your pixel / voxel scale
            max_angle_deg=CONCAT_MAX_ANGLE_DEG_3D,  # more relaxed direction threshold in 3D
        )

    return df_good

def preprocess_sta_for_one_star(
    input_star_path: str,
    output_star_path: str,
    overwrite: bool = False,
):
    """
    Load one 3D star file, run 3D tubular filtering, and save filtered particles.
    This function is called per-file by the batch function below.
    Returns the written path, or ``None`` when no particle passed filtering.
    """
    print(f'Processing star (3D): {input_star_path}')
    df = load_star(input_star_path)

    out_list: list[pd.DataFrame] = []

    # If rlnTomoName or rlnMicrographName exists, process per group; otherwise process whole table
    group_col = None
    if 'rlnTomoName' in df.columns:
        group_col = 'rlnTomoName'
    elif 'rlnMicrographName' in df.columns:
        group_col = 'rlnMicrographName'

    if group_col is not None:
        for name, sub in df.groupby(group_col):
            print(f'  group: {name}, N={len(sub)}')
            df_filtered = preprocess_sta_per_dataframe(sub)
            print(f'    kept {len(df_filtered)} particles after 3D tubular filtering')
            out_list.append(df_filtered)
    else:
        print(f'  no grouping column found, process whole table as single batch, N={len(df)}')
        df_filtered = preprocess_sta_per_dataframe(df)
        print(f'  kept {len(df_filtered)} particles after 3D tubular filtering')
        out_list.append(df_filtered)

    if not out_list:
        print('  no particles passed 3D filtering; skip writing')
        return None

    df_all = pd.concat(out_list, ignore_index=True)
    written = write_star(df_all, output_star_path, overwrite=overwrite)
    print(f'  3D filtered particles written to: {written}')
    return str(written)


def validate_inputs(input_path: str, pattern: str = DEFAULT_PATTERN) -> int:
    """Read every input, check the required 3D schema, and write nothing."""
    files = iter_star_files(input_path, pattern)
    if not files:
        raise StarContractError(f'no STAR files matched {pattern!r} in {input_path}')
    total = 0
    for path in files:
        _obj, df, _key = read_star(path)
        require_columns(
            df,
            ('rlnCoordinateX', 'rlnCoordinateY', 'rlnCoordinateZ'),
            f'{path} (STA-01 needs 3D XYZ)',
        )
        groups = 0
        if 'rlnTomoName' in df.columns:
            groups = int(df['rlnTomoName'].nunique(dropna=True))
        elif 'rlnMicrographName' in df.columns:
            groups = int(df['rlnMicrographName'].nunique(dropna=True))
        print(
            f'[validate] {path.name}: particles={len(df)} '
            f'groups={groups if groups else 1} xyz=ok'
        )
        total += len(df)
    print(f'[validate] {len(files)} file(s), {total} particle row(s); no output written')
    return 0


def preprocess_sta_batch(
    input_dir: str,
    output_dir: str,
    pattern: str = DEFAULT_PATTERN,
    overwrite: bool = False,
) -> tuple[list[str], int]:
    """
    Batch process all 3D star files in input_dir using 3D tubular filtering and write filtered ones into output_dir.

    Returns ``(written_paths, failed_count)``.  Existing outputs are skipped,
    not counted as failures.
    """
    in_files = iter_star_files(input_dir, pattern)
    if not in_files:
        print(f'No star files found in: {input_dir}')
        return [], 0

    print(f'Found {len(in_files)} star files in {input_dir}')

    written_paths: list[str] = []
    failed = 0
    for in_path in in_files:
        base = os.path.splitext(os.path.basename(in_path))[0]
        out_path = os.path.join(output_dir, base + DEFAULT_OUTPUT_SUFFIX)
        if os.path.exists(out_path) and not overwrite:
            print(f'[skip] existing output (use --overwrite to replace): {out_path}')
            continue
        try:
            written = preprocess_sta_for_one_star(
                input_star_path=str(in_path),
                output_star_path=out_path,
                overwrite=overwrite,
            )
        except (StarContractError, OutputExistsError, ValueError) as exc:
            failed += 1
            print(f'[skip] {in_path}: {exc}')
            continue
        if written:
            written_paths.append(written)

    print(f'Finished 3D batch preprocessing, {len(written_paths)} filtered files written.')
    return written_paths, failed


def combine_filtered_sta(
    filtered_files: list[str],
    combined_output: str,
    overwrite: bool = False,
) -> None:
    """
    Combine multiple non-empty 3D filtered star files into a single star file.
    Empty star files are skipped to avoid introducing unexpected columns.
    """
    if not filtered_files:
        print('No filtered files to combine; skip combining.')
        return

    print(f'Combining {len(filtered_files)} 3D filtered files...')

    df_list: list[pd.DataFrame] = []
    for f in filtered_files:
        try:
            df = load_star(f)
        except Exception as e:
            print(f'  failed to read 3D filtered file: {f}, error: {e}')
            continue
        if len(df) == 0 or getattr(df, 'empty', False):
            print(f'  skip empty 3D filtered file: {f}')
            continue
        df_list.append(df)

    if not df_list:
        print('No non-empty 3D filtered DataFrames collected; skip writing combined file.')
        return

    df_all = pd.concat(df_list, ignore_index=True)
    written = write_star(df_all, combined_output, overwrite=overwrite)
    print(f'Combined 3D filtered particles written to: {written}')


def _add_cluster_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--input', '--input-dir', dest='input', required=True, help='input STAR file or directory')
    parser.add_argument(
        '--output-dir',
        help='output directory (required unless --validate-only is used)',
    )
    parser.add_argument('--pattern', default=DEFAULT_PATTERN, help='input glob (default: %(default)s)')
    parser.add_argument('--eps', type=float, default=DBSCAN3D_EPS, help='DBSCAN radius in input units (default: %(default)s)')
    parser.add_argument('--min-samples', type=int, default=DBSCAN3D_MIN_SAMPLES, help='DBSCAN minimum samples (default: %(default)s)')
    parser.add_argument('--max-rmsd-to-axis', type=float, default=TUBE3D_MAX_RMSD_TO_AXIS, help='maximum radial RMS distance in input units (default: %(default)s)')
    parser.add_argument('--min-length-along-axis', type=float, default=TUBE3D_MIN_LENGTH_ALONG_AXIS, help='minimum tube length in input units (default: %(default)s)')
    parser.add_argument('--min-points-per-cluster', type=int, default=MIN_POINTS_PER_CLUSTER, help='minimum points per tube/core (default: %(default)s)')
    parser.add_argument('--core-rmsd-factor', type=float, default=CORE_RMSD_FACTOR, help='tight-core radius factor (default: %(default)s)')
    parser.add_argument('--axis-zscore', type=float, default=AXIS_ZSCORE_THRESHOLD, help='axial z-score cut (default: %(default)s)')
    parser.add_argument('--no-concat-fragments', dest='concat_fragments', action='store_false', help='disable joining of fragmented tubes')
    parser.add_argument('--concat-max-distance', type=float, default=CONCAT_MAX_DISTANCE_3D, help='fragment join distance in input units (default: %(default)s)')
    parser.add_argument('--concat-max-angle', type=float, default=CONCAT_MAX_ANGLE_DEG_3D, help='fragment join angle in degrees (default: %(default)s)')
    parser.add_argument('--combine', action='store_true', help='also write one combined STAR of all filtered files')
    parser.add_argument('--combined-name', default=DEFAULT_COMBINED_NAME, help='combined output name or path (default: %(default)s)')
    add_overwrite_argument(parser)
    add_validate_argument(parser)


def _apply_cluster_arguments(args: argparse.Namespace) -> None:
    """Copy CLI values into the module-level tuning knobs used by the functions."""
    global DBSCAN3D_EPS, DBSCAN3D_MIN_SAMPLES
    global TUBE3D_MAX_RMSD_TO_AXIS, TUBE3D_MIN_LENGTH_ALONG_AXIS
    global MIN_POINTS_PER_CLUSTER, CORE_RMSD_FACTOR, AXIS_ZSCORE_THRESHOLD
    global CONCAT_TUBES_FRAGMENT, CONCAT_MAX_DISTANCE_3D, CONCAT_MAX_ANGLE_DEG_3D

    DBSCAN3D_EPS = float(args.eps)
    DBSCAN3D_MIN_SAMPLES = int(args.min_samples)
    TUBE3D_MAX_RMSD_TO_AXIS = float(args.max_rmsd_to_axis)
    TUBE3D_MIN_LENGTH_ALONG_AXIS = float(args.min_length_along_axis)
    MIN_POINTS_PER_CLUSTER = int(args.min_points_per_cluster)
    CORE_RMSD_FACTOR = float(args.core_rmsd_factor)
    AXIS_ZSCORE_THRESHOLD = float(args.axis_zscore)
    CONCAT_TUBES_FRAGMENT = 1 if args.concat_fragments else 0
    CONCAT_MAX_DISTANCE_3D = float(args.concat_max_distance)
    CONCAT_MAX_ANGLE_DEG_3D = float(args.concat_max_angle)


def main(argv=None) -> int:
    """Entry point for 3D preprocessing in XYZ space."""
    parser = argparse.ArgumentParser(
        description='STA-01: cluster 3D particles into tubular cores and assign rlnHelicalTubeID.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _add_cluster_arguments(parser)
    args = parser.parse_args(argv)

    try:
        files = iter_star_files(args.input, args.pattern)
    except (FileNotFoundError, StarContractError) as exc:
        parser.error(str(exc))

    if args.validate_only:
        try:
            return validate_inputs(args.input, args.pattern)
        except (FileNotFoundError, StarContractError) as exc:
            print(f'[error] {exc}')
            return 2

    if not args.output_dir:
        parser.error('--output-dir is required unless --validate-only is used')
    if not files:
        print(f'No STAR files matched {args.pattern!r} in {args.input}')
        return 2

    try:
        _sklearn_estimators()
    except RuntimeError as exc:
        print(f'[error] {exc}')
        return 2

    per_file_outputs = [
        os.path.join(args.output_dir, os.path.splitext(os.path.basename(str(p)))[0] + DEFAULT_OUTPUT_SUFFIX)
        for p in files
    ]
    combined_output = None
    if args.combine:
        combined_output = args.combined_name
        if not os.path.isabs(combined_output) and os.path.dirname(combined_output) == '':
            combined_output = os.path.join(args.output_dir, combined_output)
    try:
        validate_output_plan(
            inputs=files,
            per_file_outputs=per_file_outputs,
            combined_output=combined_output,
            overwrite=args.overwrite,
            allow_existing=True,
            context='STA-01',
        )
    except (OutputCollisionError, OutputExistsError) as exc:
        print(f'[error] {exc}')
        return 2

    _apply_cluster_arguments(args)
    filtered_files, failed = preprocess_sta_batch(
        input_dir=args.input,
        output_dir=args.output_dir,
        pattern=args.pattern,
        overwrite=args.overwrite,
    )

    if args.combine:
        if failed:
            print('[combine] skipped: per-file failure(s) would make the combined STAR incomplete')
        elif not filtered_files:
            print('[combine] skipped: no filtered outputs were produced')
            return 1
        else:
            try:
                combine_filtered_sta(
                    filtered_files=filtered_files,
                    combined_output=combined_output,
                    overwrite=args.overwrite,
                )
            except OutputExistsError as exc:
                print(f'[skip] combined output: {exc}')
                return 1
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
