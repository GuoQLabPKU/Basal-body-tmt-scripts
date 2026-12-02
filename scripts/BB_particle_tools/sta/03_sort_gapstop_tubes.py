"""STA-03: order particles within GAPSTOP-labelled tubes.

Preprocessing to correct particle orientations based on rlnAreaID group mean
anglevector, then sort helical tubes and write output .star files.

Provenance
----------
Original source: ``BB_STA/3TubeSorter_GAPSTOP_v2.py``
(STA-03, byte-identical source SHA-256
``10c99fb4d5305f7e0f3f6b2e35bc7f67b51ac3d8a8543e5564b9aca9e72399f9``).

Command line
------------
::

    python 03_sort_gapstop_tubes.py --input-dir <labelled-dir> --output-dir <sorted-dir>
    python 03_sort_gapstop_tubes.py --input-dir <labelled-dir> --validate-only

The module is import-safe and writes nothing at import time.  Existing outputs
are skipped unless ``--overwrite`` is given.  Distances are in input STAR
coordinate units and Euler angles are in degrees.

Scientific behaviour retained
-----------------------------
* Before sorting, particles whose ``(tilt, psi)`` direction vector is opposite
  the group mean for their ``rlnAreaID`` receive the group-average tilt/psi.
  ``rlnAngleRot`` is preserved and is not used for the group average.
* A tube is ordered from the endpoint whose local particle direction points
  away from the other endpoint; ties fall back to the first two maximum-distance
  points, exactly as in the source.
* ``rlnHelicalTubeID == -1`` (unlabelled) particles are removed from the
  output.  This is not a pure row sort.
* ``np.matrix`` was replaced by ``numpy.ndarray`` with ``@``; the arithmetic is
  identical and is covered by a synthetic regression test.
"""
import argparse
import math as m
import os
import time

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

try:  # running as a script from this directory
    from _common import (
        OutputCollisionError,
        OutputExistsError,
        StarContractError,
        add_overwrite_argument,
        add_validate_argument,
        find_column,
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
        find_column,
        iter_star_files,
        read_star,
        require_columns,
        validate_output_plan,
        write_star,
    )

DEFAULT_PATTERN = '*.star'


def Ry(tilt):
    """Rotation matrix around Y, tilt in radians (same convention as source)."""
    return np.array([[m.cos(tilt), 0.0, m.sin(tilt)],
                     [0.0, 1.0, 0.0],
                     [-m.sin(tilt), 0.0, m.cos(tilt)]])


def Rz(theta):
    """Rotation matrix around Z, theta in radians (same convention as source)."""
    return np.array([[m.cos(theta), -m.sin(theta), 0.0],
                     [m.sin(theta), m.cos(theta), 0.0],
                     [0.0, 0.0, 1.0]])


def sort_tube(df_tube):
    """Order one tube along its main axis; return a reset-index DataFrame."""
    tube_tmp = []
    df_tube = df_tube.reset_index(drop=True)
    if len(df_tube) < 2:
        # A single point has no axis and cannot be ordered.
        return df_tube
    for k in range(0, len(df_tube)):
        row = df_tube.iloc[k]
        tube_tmp.append([row['rlnCoordinateX'],
                         row['rlnCoordinateY'],
                         row.get('rlnCoordinateZ', 0.0)])
    tube_point = np.array(tube_tmp)
    if len(tube_point) == 0:
        return df_tube
    distance = squareform(pdist(tube_point))
    loc = (np.where(distance == np.max(distance)))[0]
    if len(loc) < 2:
        loc = np.array([loc[0], loc[0]])
    point_index = [loc[0], loc[1]]
    point1 = tube_point[min(point_index)]
    point2 = tube_point[max(point_index)]
    # Choose the reference particle for the orientation test (first of the two endpoints).
    rot = -m.radians(float(df_tube['rlnAngleRot'].iloc[min(point_index)]))
    tilt = -m.radians(float(df_tube['rlnAngleTilt'].iloc[min(point_index)]))
    psi = -m.radians(float(df_tube['rlnAnglePsi'].iloc[min(point_index)]))
    R = Rz(psi) @ Ry(tilt) @ Rz(rot)
    point_link_vec = (point2 - point1)
    norm_plv = np.linalg.norm(point_link_vec)
    if norm_plv == 0:
        point_link_vec = np.array([0.0, 0.0, 1.0])
    else:
        point_link_vec = point_link_vec / norm_plv
    min_point_vec = R @ np.array([[0.0], [0.0], [1.0]])
    min_point_vec = np.array(min_point_vec).reshape(3,)
    vec_dot = np.dot(point_link_vec, min_point_vec)
    if vec_dot > 0:
        min_point_index = min(point_index)
    else:
        min_point_index = max(point_index)
    dist_minp_list_ori = distance[min_point_index, :]
    dist_minp_list_rise = sorted(dist_minp_list_ori)
    sorted_index = []
    for p in dist_minp_list_rise:
        index_tmp = np.where(dist_minp_list_ori == p)
        sorted_index.append(index_tmp[0][0])
    df_tube = df_tube.loc[sorted_index]
    df_tube = df_tube.reset_index(drop=True)
    return df_tube


# ----------------- Euler / matrix helpers (compatible with STA2SPA conversion) -----------------
def euler_to_matrix(phi, theta, psi, degrees=True):
    """Return rotation matrix R = Rz(phi) @ Ry(theta) @ Rz(psi)."""
    if degrees:
        phi = np.radians(phi)
        theta = np.radians(theta)
        psi = np.radians(psi)
    Rz_phi = np.array([
        [np.cos(phi), -np.sin(phi), 0.0],
        [np.sin(phi), np.cos(phi), 0.0],
        [0.0, 0.0, 1.0]
    ])
    Ry_theta = np.array([
        [np.cos(theta), 0.0, np.sin(theta)],
        [0.0, 1.0, 0.0],
        [-np.sin(theta), 0.0, np.cos(theta)]
    ])
    Rz_psi = np.array([
        [np.cos(psi), -np.sin(psi), 0.0],
        [np.sin(psi), np.cos(psi), 0.0],
        [0.0, 0.0, 1.0]
    ])
    return Rz_phi @ Ry_theta @ Rz_psi


def matrix_to_euler(R, degrees=True):
    """Inverse of euler_to_matrix. Handle gimbal lock similarly to STA2SPA."""
    R = np.asarray(R, dtype=float)
    if abs(R[2, 2]) > 0.9999:
        theta = 0.0
        phi = np.arctan2(R[1, 0], R[0, 0])
        psi = 0.0
    else:
        theta = np.arccos(np.clip(R[2, 2], -1.0, 1.0))
        phi = np.arctan2(R[1, 2], R[0, 2])
        psi = np.arctan2(R[2, 1], -R[2, 0])
    if degrees:
        return float(np.degrees(phi)), float(np.degrees(theta)), float(np.degrees(psi))
    return float(phi), float(theta), float(psi)


def Rx(angle_deg, degrees=True):
    """Rotation matrix around X."""
    if degrees:
        a = np.radians(angle_deg)
    else:
        a = angle_deg
    return np.array([
        [1.0, 0.0, 0.0],
        [0.0, np.cos(a), -np.sin(a)],
        [0.0, np.sin(a), np.cos(a)]
    ])


# ---------------------------------------------------------------------------------------------------

def preprocess_area_orientations(df_particles):
    """
    Correct orientations per rlnAreaID group using mean anglevector derived from
    rlnAngleTilt (theta) and rlnAnglePsi (psi). For particles whose vector is
    opposite to the group mean (dot < 0), assign group-average theta and psi.
    Returns modified DataFrame and number of corrected particles.
    """
    if df_particles is None or len(df_particles) == 0:
        return df_particles, 0

    def find_col(df, name):
        if name in df.columns:
            return name
        alt = '_' + name
        if alt in df.columns:
            return alt
        return None

    col_rot = find_col(df_particles, 'rlnAngleRot')  # optional, preserved if present
    col_tilt = find_col(df_particles, 'rlnAngleTilt')
    col_psi = find_col(df_particles, 'rlnAnglePsi')
    col_area = find_col(df_particles, 'rlnAreaID')

    # Require tilt, psi and area; without area there is no group definition.
    if col_tilt is None or col_psi is None or col_area is None:
        return df_particles, 0

    # copy and ensure numeric
    df = df_particles.copy().reset_index(drop=True)
    df[col_tilt] = pd.to_numeric(df[col_tilt], errors='coerce').fillna(0.0)
    df[col_psi] = pd.to_numeric(df[col_psi], errors='coerce').fillna(0.0)
    if col_rot is not None:
        df[col_rot] = pd.to_numeric(df[col_rot], errors='coerce').fillna(0.0)

    corrected_count = 0
    try:
        groups = df.groupby(col_area, sort=True, dropna=True)
    except TypeError:
        groups = df.groupby(col_area, sort=True)

    for area_id, group in groups:
        try:
            if pd.isna(area_id):
                continue
            if float(area_id) == -1:
                continue
        except Exception:
            pass

        idxs = group.index.tolist()
        if not idxs:
            continue

        # v = [sin(theta)*cos(psi), sin(theta)*sin(psi), cos(theta)]
        vecs = []
        for i in idxs:
            theta_deg = float(df.at[i, col_tilt])
            psi_deg = float(df.at[i, col_psi])
            th = np.radians(theta_deg)
            ps = np.radians(psi_deg)
            vx = np.sin(th) * np.cos(ps)
            vy = np.sin(th) * np.sin(ps)
            vz = np.cos(th)
            vecs.append([vx, vy, vz])
        vecs = np.asarray(vecs, dtype=float)

        mean_v = np.sum(vecs, axis=0)
        norm = np.linalg.norm(mean_v)
        if norm == 0.0:
            continue
        mean_v = mean_v / norm

        # Recover group-average tilt (theta) and psi from the mean vector.
        mvx, mvy, mvz = mean_v.tolist()
        mvz = float(np.clip(mvz, -1.0, 1.0))
        mean_theta = float(np.degrees(np.arccos(mvz)))         # rlnAngleTilt
        mean_psi = float(np.degrees(np.arctan2(mvy, mvx)))     # rlnAnglePsi

        # normalize mean_psi into [-180, 180)
        if mean_psi >= 180.0:
            mean_psi -= 360.0
        if mean_psi < -180.0:
            mean_psi += 360.0

        # assign mean tilt/psi to particles with opposite direction (dot < 0)
        for local_idx, i in enumerate(idxs):
            v = vecs[local_idx]
            dot = float(np.dot(mean_v, v))
            if dot < 0.0:
                df.at[i, col_tilt] = mean_theta
                df.at[i, col_psi] = mean_psi
                corrected_count += 1

    # write back only the angle columns (preserve other columns and original names)
    df_output = df_particles.copy()
    for c in (col_tilt, col_psi):
        df_output[c] = df[c]
    if col_rot is not None:
        df_output[col_rot] = df[col_rot]
    return df_output, corrected_count


def process_one_file(input_path, output_path, fix_area_orientations=True, overwrite=False):
    """Read, optionally correct area-group orientations, sort tubes, and write."""
    obj, df, key = read_star(input_path)
    require_columns(df, ('rlnCoordinateX', 'rlnCoordinateY'), f'{input_path} (STA-03)')
    for base in ('rlnAngleRot', 'rlnAngleTilt', 'rlnAnglePsi'):
        require_columns(df, (find_column(df, base) or base,), f'{input_path} (STA-03)')

    if isinstance(obj, dict) and key is not None:
        df_particles = df
    else:
        df_particles = df

    if fix_area_orientations:
        df_particles, corrected = preprocess_area_orientations(df_particles)
        if corrected > 0:
            print(f'  Preprocessing: corrected orientations for {corrected} particles based on rlnAreaID groups')
        else:
            print('  Preprocessing: no orientation corrections applied')

    tube_col = 'rlnHelicalTubeID'
    if tube_col not in df_particles.columns and ('_' + tube_col) in df_particles.columns:
        tube_col = '_' + tube_col
    if tube_col not in df_particles.columns:
        raise StarContractError(f'{input_path}: missing rlnHelicalTubeID')
    try:
        tube_ids = sorted([
            int(x) for x in pd.unique(df_particles[tube_col])
            if not pd.isna(x) and int(x) != -1
        ])
    except Exception as exc:
        raise StarContractError(f'{input_path}: cannot read tube ids: {exc}') from exc

    print(f'  Particle count: {len(df_particles)}; labelled tubes: {len(tube_ids)}')

    sorted_tube_list = []
    for tid in tube_ids:
        try:
            df_tube = df_particles[df_particles[tube_col] == tid].copy()
            if len(df_tube) == 0:
                continue
            df_sorted = sort_tube(df_tube)
            df_sorted[tube_col] = tid
            sorted_tube_list.append(df_sorted)
        except Exception as exc:
            print(f'    Failed processing tube {tid}: {exc}')
            continue

    if sorted_tube_list:
        df_out_particles = pd.concat(sorted_tube_list, ignore_index=True, sort=False)
    else:
        df_out_particles = df_particles.copy()
    try:
        df_out_particles = df_out_particles[df_out_particles[tube_col] != -1].reset_index(drop=True)
    except Exception:
        pass

    if isinstance(obj, dict) and key is not None:
        df_out = dict(obj)
        df_out[key] = df_out_particles
    else:
        df_out = df_out_particles

    written = write_star(df_out, output_path, overwrite=overwrite)
    print(f'  Saved: {written}')
    return str(written)


def validate_inputs(input_path, pattern=DEFAULT_PATTERN):
    """Check schema and tube labels without writing anything."""
    files = iter_star_files(input_path, pattern)
    if not files:
        raise StarContractError(f'no STAR files matched {pattern!r} in {input_path}')
    total = 0
    for path in files:
        _obj, df, _key = read_star(path)
        require_columns(df, ('rlnCoordinateX', 'rlnCoordinateY'), f'{path} (STA-03)')
        for base in ('rlnAngleRot', 'rlnAngleTilt', 'rlnAnglePsi'):
            require_columns(df, (find_column(df, base) or base,), f'{path} (STA-03)')
        tube_col = 'rlnHelicalTubeID'
        if tube_col not in df.columns and ('_' + tube_col) in df.columns:
            tube_col = '_' + tube_col
        if tube_col not in df.columns:
            raise StarContractError(f'{path}: missing rlnHelicalTubeID')
        valid = int(((df[tube_col] != -1) & df[tube_col].notna()).sum())
        print(f'[validate] {path.name}: particles={len(df)} labelled={valid} xyz=ok')
        total += len(df)
    print(f'[validate] {len(files)} file(s), {total} particle row(s); no output written')
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='STA-03: conditionally correct area-group orientations and sort labelled tubes.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--input-dir', '--input', dest='input_dir', required=True, help='directory of labelled STAR files (or one STAR file)')
    parser.add_argument('--output-dir', help='output directory (required unless --validate-only is used)')
    parser.add_argument('--pattern', default=DEFAULT_PATTERN, help='input glob (default: %(default)s)')
    parser.add_argument('--skip-area-orientation-fix', action='store_true', help='sort only; do not apply the rlnAreaID group-angle correction')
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
    try:
        validate_output_plan(
            inputs=files,
            per_file_outputs=per_file_outputs,
            overwrite=args.overwrite,
            allow_existing=True,
            context='STA-03',
        )
    except (OutputCollisionError, OutputExistsError) as exc:
        print(f'[error] {exc}')
        return 2

    start_all = time.time()
    processed = 0
    failed = 0
    for path in files:
        out_path = os.path.join(args.output_dir, path.name)
        if os.path.exists(out_path) and not args.overwrite:
            print(f'[skip] existing output (use --overwrite to replace): {out_path}')
            continue
        t0 = time.time()
        print(f'\nProcessing file: `{path}` ...')
        try:
            process_one_file(
                str(path),
                out_path,
                fix_area_orientations=not args.skip_area_orientation_fix,
                overwrite=args.overwrite,
            )
        except Exception as exc:
            failed += 1
            print(f'  Failed: {exc}')
            continue
        processed += 1
        print(f'Finished file `{path.name}`, elapsed {time.time() - t0:.2f}s')

    print(
        f'\nAll done: processed {processed}/{len(files)} files, '
        f'{failed} failed, total elapsed {time.time() - start_all:.2f}s'
    )
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
