"""REG-04: Apply the measured shifts and rotations to the particle STARs.

Inputs: ConvertStar/, Registration_geometry.json and Registration_results/
from the same run.
Writes: corrected STARs and polish_summary.csv in PolishStar/.

Run from the registration work/ folder:
    python -B ../04_apply_transforms.py

If there is no accepted local result, the script uses the global transform.
It drops particles outside the SPA image bounds.
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from registration_common import (
    ANGLES, CONVERT_DIR, GEOMETRY_PATH, GLOBAL_FIELDS, GLOBAL_NAME, IMAGE_BIN,
    LOCAL_FIELDS, LOCAL_NAME, RESULT_DIR, RESULT_MANIFEST_NAME, STAR_BIN,
    as_bool, files_by_id, finite_float, image_id, load_geometry, new_directory,
    particles_key, read_csv, read_particles, require_finite, require_unused, rz,
    sha256, with_particles, write_csv, write_star,
)

POLISH_DIR = Path('PolishStar')
APPLY_LOCAL_CORRECTION = True
APPLY_LOCAL_ANGLE_THRESHOLD = 0.1  # deg
APPLY_LOCAL_SHIFT_THRESHOLD = 1.0  # bin4 px at IMAGE_BIN = 4
APPLY_LOCAL_SCORE_THRESHOLD = 0.015
EULER_ANGLE_THRESHOLD = 0.25  # deg, global angle only
# None uses the measured full SPA frame. An intentional upper bound can be set as (width, height) in bin1 px.
IMAGE_BOUNDS_BIN1 = None
COMBINE_STAR = False
COMBINED_NAME = 'combined_polished.star'
SUMMARY_NAME = 'polish_summary.csv'
XY = ('rlnCoordinateX', 'rlnCoordinateY')
SUMMARY_FIELDS = ('image_id', 'source', 'output', 'mode', 'input_particles', 'output_particles',
                  'out_of_frame', 'retained_with_local', 'local_areas_applied')


def _check_pair(row, geometry, label, name_keys):
    key = row['image_id']
    if key not in geometry:
        raise ValueError(f'{label}: unknown image ID {key!r}')
    pair = geometry[key]
    if (row[name_keys[0]], row[name_keys[1]]) != (pair['proj'], pair['spa']):
        raise ValueError(f'{label}: filenames do not match projection metadata for {key}')
    return key


def _results(result_dir, geometry_path, geometry):
    result_dir = Path(result_dir)
    manifest_path = result_dir / RESULT_MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    if not isinstance(manifest, dict) or manifest.get('schema') != 1:
        raise ValueError(f'{manifest_path}: unknown registration schema')
    if manifest.get('geometry_sha256') != sha256(geometry_path):
        raise ValueError('Projection geometry changed after registration; run step 3 again.')
    if manifest.get('star_bin', STAR_BIN) != STAR_BIN:
        raise ValueError('STAR bin changed after registration; run step 3 again.')
    paths = {name: result_dir / name for name in (GLOBAL_NAME, LOCAL_NAME)}
    for name, field in ((GLOBAL_NAME, 'global_sha256'), (LOCAL_NAME, 'local_sha256')):
        if manifest.get(field) != sha256(paths[name]):
            raise ValueError(f'{paths[name]} was changed or belongs to a different registration run')
    fingerprints = manifest.get('star_sha256')
    if not isinstance(fingerprints, dict):
        raise ValueError(f'{manifest_path}: missing fingerprints for input STAR files')

    global_rows = {}
    for row in read_csv(paths[GLOBAL_NAME], GLOBAL_FIELDS):
        key = _check_pair(row, geometry, GLOBAL_NAME, ('proj', 'spa'))
        if key in global_rows:
            raise ValueError(f'{GLOBAL_NAME}: duplicate image ID {key}')
        ok = as_bool(row['success'], f'{GLOBAL_NAME}: {key}')
        if ok:
            angle, tx, ty, score = (finite_float(row[k], f'global {key}: {k}')
                                    for k in ('angle_deg', 'tx_px', 'ty_px', 'score'))
            if score <= 0:
                raise ValueError(f'{GLOBAL_NAME}: non-positive score marked as success for {key}')
            global_rows[key] = (angle, tx, ty)
        else:
            global_rows[key] = row['reason'] or 'failed global registration'
    if set(global_rows) != set(geometry):
        raise ValueError(f'{GLOBAL_NAME}: expected one result for every projection pair')

    local_rows = {}
    if APPLY_LOCAL_CORRECTION:
        seen = set()
        for row in read_csv(paths[LOCAL_NAME], LOCAL_FIELDS):
            key = _check_pair(row, geometry, LOCAL_NAME, ('proj_name', 'spa_name'))
            aid = int(row['area_id'])
            if (key, aid) in seen:
                raise ValueError(f'{LOCAL_NAME}: duplicate image and area {key}/{aid}')
            seen.add((key, aid))
            if not as_bool(row['success'], f'local {key}/{aid}'):
                continue
            if isinstance(global_rows[key], str):
                raise ValueError(f'{LOCAL_NAME}: successful local row without valid global registration for {key}')
            angle, tx, ty, score, cx, cy = (
                finite_float(row[k], f'local {key}/{aid}: {k}')
                for k in ('local_angle', 'local_tx', 'local_ty', 'local_score', 'center_x', 'center_y')
            )
            if (abs(angle) >= APPLY_LOCAL_ANGLE_THRESHOLD and math.hypot(tx, ty) >= APPLY_LOCAL_SHIFT_THRESHOLD
                    and score >= APPLY_LOCAL_SCORE_THRESHOLD):
                local_rows.setdefault(key, {})[aid] = (angle, tx, ty, cx, cy)
    return global_rows, local_rows, fingerprints


def _transform_xy(xy, center, angle, tx, ty, scale):
    # scipy.ndimage.rotate(+angle) maps Cartesian (x, y with y down) using Rz(-angle).
    return (xy - center) @ rz(-angle)[:2, :2].T + center - scale * np.array([tx, ty])


def _frame(pair):
    raw_h, raw_w = pair['raw_shape']
    crop_h, crop_w = pair['crop_shape']
    oy, ox = pair['offset']
    scale = IMAGE_BIN / STAR_BIN
    # The global image search rotates about the center of the *cropped* image.
    center = scale * np.array([ox + (crop_w - 1) / 2, oy + (crop_h - 1) / 2])
    limit = np.array([raw_w, raw_h], dtype=float) * IMAGE_BIN
    if IMAGE_BOUNDS_BIN1 is not None:
        requested = np.asarray(IMAGE_BOUNDS_BIN1, dtype=float)
        if requested.shape != (2,) or not np.isfinite(requested).all() or np.any(requested <= 0) or np.any(requested > limit):
            raise ValueError('IMAGE_BOUNDS_BIN1 must be positive (width, height) inside the full image')
        limit = requested
    return center, limit / STAR_BIN, scale


def polish_particles(frame, pair, global_parameters, local_parameters, source):
    xy = require_finite(frame, XY, source)
    euler = require_finite(frame, ANGLES, source)
    center, bound, scale = _frame(pair)
    angle, tx, ty = global_parameters
    output_xy = _transform_xy(xy, center, angle, tx, ty, scale)
    applied = np.zeros(len(frame), dtype=bool)
    used_areas = 0
    if local_parameters and 'rlnAreaID' in frame.columns:
        ids = require_finite(frame, ('rlnAreaID',), source)[:, 0]
        if np.any(ids != np.trunc(ids)):
            raise ValueError(f'{source}: rlnAreaID must contain integers')
        for aid, (la, lx, ly, cx, cy) in local_parameters.items():
            mask = ids == aid
            if mask.any():
                output_xy[mask] = _transform_xy(output_xy[mask], scale * np.array([cx, cy]), la, lx, ly, scale)
                applied[mask] = True
                used_areas += 1
    if not np.isfinite(output_xy).all():
        raise ValueError(f'{source}: coordinate transformation produced non-finite values')
    inside = ((output_xy >= 0) & (output_xy < bound)).all(axis=1)
    out = frame.copy()
    out[list(XY)] = output_xy
    if abs(angle) >= EULER_ANGLE_THRESHOLD:
        # Rnew = Rpart @ Rz(angle) is a change in Psi only. No Euler round trip at either pole.
        out[ANGLES[2]] = (euler[:, 2] + angle + 180.0) % 360.0 - 180.0
    out['rlnAngleTiltPrior'] = out[ANGLES[1]]
    out['rlnAnglePsiPrior'] = out[ANGLES[2]]
    filtered = out.loc[inside].reset_index(drop=True)
    return filtered, {'mode': 'global+local' if used_areas else 'global',
                      'input_particles': len(frame), 'output_particles': len(filtered),
                      'out_of_frame': int(np.count_nonzero(~inside)),
                      'retained_with_local': int(np.count_nonzero(applied & inside)),
                      'local_areas_applied': used_areas}


def combine_products(products):
    """Use only this run's particle tables, with a single consistent set of other blocks."""
    first, first_frame = products[0]
    first_key = particles_key(first)
    first_other = {} if first_key is None else {k: v for k, v in first.items() if k != first_key}
    selected = []
    for original, frame in products:
        key = particles_key(original)
        other = {} if key is None else {k: v for k, v in original.items() if k != key}
        if ((key is None) != (first_key is None) or first_other.keys() != other.keys()
                or list(frame.columns) != list(first_frame.columns)
                or any(not isinstance(other[k], pd.DataFrame) or not other[k].equals(first_other[k]) for k in other)):
            raise ValueError('Incompatible STAR columns or optics blocks; use per-image outputs (COMBINE_STAR=False).')
        selected.append(frame)
    return with_particles(first, pd.concat(selected, ignore_index=True))


def main():
    geometry_path = Path(GEOMETRY_PATH)
    geometry = load_geometry(geometry_path)['pairs']
    inputs = files_by_id(CONVERT_DIR, '.star')
    if not inputs:
        raise ValueError(f'No particle STARs in {CONVERT_DIR}')
    require_unused(POLISH_DIR)
    global_rows, local_rows, fingerprints = _results(RESULT_DIR, geometry_path, geometry)
    missing = [k for k in inputs if k not in global_rows]
    failed = [f'{k}: {global_rows[k]}' for k in inputs if isinstance(global_rows.get(k), str)]
    if missing or failed:
        raise ValueError(f'Missing or failed global registration for input STARs: {missing + failed}')
    for key, path in inputs.items():
        if fingerprints.get(key) != sha256(path):
            raise ValueError(f'{path}: differs from the STAR used in step 3; run step 3 again.')

    ready = []
    summary = []
    for key, source in inputs.items():
        original, frame = read_particles(source)
        if frame.empty or 'rlnMicrographName' not in frame:
            raise ValueError(f'{source}: empty particle table or missing rlnMicrographName')
        if {image_id(name) for name in frame['rlnMicrographName'].unique()} != {key}:
            raise ValueError(f'{source}: rlnMicrographName IDs do not agree with the STAR filename')
        corrected, stats = polish_particles(frame, geometry[key], global_rows[key], local_rows.get(key, {}), source)
        ready.append((original, corrected))
        summary.append({'image_id': key, 'source': source.name, 'output': source.name if len(corrected) else '', **stats})

    merged = combine_products(ready) if COMBINE_STAR else None
    if COMBINE_STAR:
        name = Path(COMBINED_NAME)
        if name.name != COMBINED_NAME or name.suffix.lower() != '.star' or name.name.casefold() in {p.name.casefold() for p in inputs.values()}:
            raise ValueError('COMBINED_NAME must be a distinct .star filename')
    outdir = Path(POLISH_DIR)
    new_directory(outdir)
    for info, (original, corrected) in zip(summary, ready):
        if info['output']:
            write_star(outdir / info['output'], with_particles(original, corrected))
        print(f"{info['image_id']}: {info['mode']}; {info['input_particles']} -> {info['output_particles']} particles")
    if COMBINE_STAR and any(info['output'] for info in summary):
        write_star(outdir / COMBINED_NAME, merged)
    write_csv(outdir / SUMMARY_NAME, summary, SUMMARY_FIELDS)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(f'STAR correction: {exc}') from exc
