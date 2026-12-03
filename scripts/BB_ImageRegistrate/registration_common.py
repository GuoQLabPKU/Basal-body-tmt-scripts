"""Shared file and coordinate conventions for the four registration steps."""

import csv
import hashlib
import json
import math
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import starfile

FILE_PREFIX = 'pair_'
STA_BIN = 2
STAR_BIN = 1
IMAGE_BIN = 4
MDOC_DIR = Path('mdocs')
CONVERT_DIR = Path('ConvertStar')
PROJ_DIR = Path('PROJ_croppedtt')
SPA_CROP_DIR = Path('SPA_croppedtt')
GEOMETRY_PATH = Path('Registration_geometry.json')
RESULT_DIR = Path('Registration_results')
GLOBAL_NAME = 'Global_rotation_translation_results.csv'
LOCAL_NAME = 'Local_rotation_translation_results.csv'
RESULT_MANIFEST_NAME = 'registration_manifest.json'
XYZ = ('rlnCoordinateX', 'rlnCoordinateY', 'rlnCoordinateZ')
ANGLES = ('rlnAngleRot', 'rlnAngleTilt', 'rlnAnglePsi')
GLOBAL_FIELDS = ('image_id', 'proj', 'spa', 'angle_deg', 'tx_px', 'ty_px', 'score', 'success', 'reason')
LOCAL_FIELDS = ('image_id', 'proj_name', 'spa_name', 'area_id', 'center_x', 'center_y',
                'center_method', 'local_angle', 'local_tx', 'local_ty', 'local_score', 'success', 'reason')


def image_id(path):
    # STAR paths may use slash or backslash regardless of the host OS.
    name = re.split(r'[/\\]', str(path))[-1]
    matches = re.findall(re.escape(FILE_PREFIX) + r'([0-9]{4})(?![0-9])', name)
    if len(matches) != 1:
        raise ValueError(f'Expected one {FILE_PREFIX}<four digits> in filename: {name}')
    return matches[0]


def files_by_id(directory, suffix):
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f'Input directory does not exist: {directory}')
    result = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.casefold() != suffix.casefold():
            continue
        key = image_id(path)
        if key in result:
            raise ValueError(f'Duplicate image ID {key}: {result[key].name}, {path.name}')
        result[key] = path
    return result


_TILT_LINE = re.compile(r'^\s*(?:\[\s*T\s*=\s*)?Tilt\s+axis\s+angle\s*[:=]\s*([^,\s;#\]]*)', re.I)


def tilt_angles(directory, ids):
    """Accept SerialEM [T = Tilt axis angle = ..., ...] and plain named fields."""
    paths = files_by_id(directory, '.mdoc')
    result = {}
    for key in sorted(set(ids)):
        if key not in paths:
            raise FileNotFoundError(f'No MDOC for {FILE_PREFIX}{key} in {directory}')
        path = paths[key]
        values = []
        for lineno, line in enumerate(path.read_text(encoding='utf-8-sig', errors='replace').splitlines(), 1):
            match = _TILT_LINE.match(line)
            if match:
                values.append(finite_float(match.group(1), f'{path}:{lineno}: Tilt axis angle'))
        if not values:
            raise ValueError(f'No named Tilt axis angle in {path}')
        if not all(math.isclose(v, values[0], abs_tol=1e-6, rel_tol=0.0) for v in values):
            raise ValueError(f'Conflicting Tilt axis angle values in {path}')
        result[key] = values[0]
    return result


def particles_key(original):
    if isinstance(original, pd.DataFrame):
        return None
    if not isinstance(original, dict):
        raise ValueError('STAR is not a table or a set of named blocks')
    keys = [k for k in original if k.casefold() == 'particles']
    if len(keys) != 1 or not isinstance(original[keys[0]], pd.DataFrame):
        raise ValueError('Expected exactly one data_particles loop; optics is not a particle table')
    return keys[0]


def read_particles(path):
    original = starfile.read(path)
    try:
        key = particles_key(original)
    except ValueError as exc:
        raise ValueError(f'{path}: {exc}') from exc
    return original, original if key is None else original[key]


def with_particles(original, frame):
    key = particles_key(original)
    return frame if key is None else {**original, key: frame}


def require_finite(frame, cols, source):
    missing = [c for c in cols if c not in frame.columns]
    if missing:
        raise ValueError(f'{source}: missing {", ".join(missing)}')
    try:
        values = frame.loc[:, list(cols)].to_numpy(dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError(f'{source}: non-numeric data in {", ".join(cols)}') from exc
    bad = np.argwhere(~np.isfinite(values))
    if bad.size:
        row, col = (int(v) for v in bad[0])
        raise ValueError(f'{source}: non-finite value in particle row {row + 1}, {cols[col]}')
    return values


def finite_float(value, source):
    try:
        x = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f'{source}: expected a number, got {value!r}') from exc
    if not math.isfinite(x):
        raise ValueError(f'{source}: non-finite number {value!r}')
    return x


def as_bool(value, source):
    v = str(value).strip().lower()
    if v in ('true', '1'):
        return True
    if v in ('false', '0'):
        return False
    raise ValueError(f'{source}: expected True or False, got {value!r}')


def rz(angle_deg):
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def zyz_to_matrix(phi, theta, psi):
    a = math.radians(theta)
    c, s = math.cos(a), math.sin(a)
    return rz(phi) @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ rz(psi)


def matrix_to_zyz(R):
    """Return a ZYZ representation of the same matrix, including both poles."""
    sin_tilt = math.hypot(R[0, 2], R[1, 2])
    cos_tilt = float(R[2, 2])
    theta = math.atan2(sin_tilt, cos_tilt)
    if sin_tilt > 1e-12:
        phi = math.atan2(R[1, 2], R[0, 2])
        psi = math.atan2(R[2, 1], -R[2, 0])
    else:
        # At theta=0 the sum is observable; at pi it is the difference.
        sign = 1 if cos_tilt >= 0 else -1
        phi = math.atan2(sign * R[1, 0], sign * R[0, 0])
        psi = 0.0
    return tuple(math.degrees(x) for x in (phi, theta, psi))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def require_unused(*paths):
    for path in paths:
        if os.path.lexists(path):
            raise FileExistsError(f'Output already exists: {path}. Run in a new directory.')


def new_directory(path):
    path = Path(path)
    require_unused(path)
    path.mkdir(parents=True, exist_ok=False)


def write_star(path, data):
    # Write to a new temporary directory; publish only a completed STAR.
    path = Path(path)
    require_unused(path)
    with TemporaryDirectory(prefix='.star-write-', dir=path.parent) as tmp:
        temp = Path(tmp) / path.name
        starfile.write(data, temp)
        require_unused(path)
        temp.rename(path)


def write_json(path, obj):
    with Path(path).open('x', encoding='utf-8', newline='\n') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n')


def write_csv(path, rows, fieldnames):
    with Path(path).open('x', encoding='utf-8', newline='') as f:
        out = csv.DictWriter(f, fieldnames=fieldnames)
        out.writeheader()
        out.writerows(rows)


def read_csv(path, required):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        table = csv.DictReader(f)
        names = table.fieldnames or []
        if len(set(names)) != len(names) or not set(required).issubset(names):
            raise ValueError(f'{path}: missing or duplicate CSV columns; expected {", ".join(required)}')
        rows = list(table)
        if any(None in row or any(v is None for v in row.values()) for row in rows):
            raise ValueError(f'{path}: malformed CSV row')
    return rows


def load_geometry(path=GEOMETRY_PATH):
    """Read the crop manifest; shapes and offsets are in Y, X order."""
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if not isinstance(data, dict) or data.get('schema') != 1 or data.get('image_bin') != IMAGE_BIN:
        raise ValueError(f'{path}: unknown geometry schema or wrong image_bin (expected {IMAGE_BIN})')
    pairs = data.get('pairs')
    if not isinstance(pairs, dict) or not pairs:
        raise ValueError(f'{path}: no image pairs in geometry')
    for key, record in pairs.items():
        if not re.fullmatch(r'[0-9]{4}', key) or not isinstance(record, dict):
            raise ValueError(f'{path}: invalid image pair {key!r}')
        for field in ('proj', 'spa'):
            name = record.get(field)
            if (not isinstance(name, str) or re.search(r'[/\\:]', name) or not name.lower().endswith('.mrc')
                    or image_id(name) != key or not re.fullmatch(r'[0-9a-f]{64}', str(record.get(f'{field}_sha256')))):
                raise ValueError(f'{path}: invalid {field} filename or SHA-256 for {key}')
        for field, minimum in [('raw_shape', 1), ('crop_shape', 1), ('offset', 0)]:
            value = record.get(field)
            if (not isinstance(value, list) or len(value) != 2 or
                    any(type(v) is not int or v < minimum for v in value)):
                raise ValueError(f'{path}: invalid {field} for {key}')
        if any(o + c > n for o, c, n in zip(record['offset'], record['crop_shape'], record['raw_shape'])):
            raise ValueError(f'{path}: crop exceeds raw frame for {key}')
        finite_float(record.get('tilt_axis_angle'), f'{path}: {key} tilt_axis_angle')
    return data
