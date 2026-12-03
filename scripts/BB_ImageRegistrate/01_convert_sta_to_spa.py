"""REG-01: Convert STA particle coordinates and orientations to the SPA frame.

Inputs: particle STARs in Split_star/ and matching tilt-axis MDOCs in mdocs/.
Writes: one converted STAR per pair in ConvertStar/.

Run from the registration work/ folder:
    python -B ../01_convert_sta_to_spa.py

Set STA_SIZE (XYZ in STA pixels) and check OPTICS_DEFAULTS below. Set STA_BIN
and STAR_BIN in registration_common.py for your input and output coordinates.
"""

from __future__ import annotations

import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    # Import the shared helper next to this script even when the module is
    # loaded by path (tests) instead of being executed from this folder.
    sys.path.insert(0, str(_SCRIPT_DIR))

from registration_common import (  # noqa: E402  (path set above)
    CONVERT_DIR,
    FILE_PREFIX,
    MDOC_DIR,
    STA_BIN,
    STAR_BIN,
    files_by_id,
    image_id,
    matrix_to_zyz,
    new_directory,
    read_particles,
    require_finite,
    rz,
    tilt_angles,
    with_particles,
    write_star,
    zyz_to_matrix,
)

# ========== Configuration (relative paths resolve from the CWD) ==========
# FILE_PREFIX, STA_BIN and STAR_BIN come from registration_common (pair_, 2, 1);
# convert() accepts explicit sta_bin/star_bin overrides for tests.
INPUT_DIR = Path('Split_star')               # per-tomogram STA particle STAR files
OUTPUT_DIR = CONVERT_DIR                     # must NOT exist yet; written by this run
MDOC_DIRECTORY = MDOC_DIR                    # SerialEM .mdoc files, one per image ID
PATH_PREFIX = ''          # micrograph root written into rlnMicrographName
INDEX_FILE = None                            # optional text file: <start> <end> <subfolder>
DEFAULT_SUBFOLDER = 'Micrographs'            # used when PATH_PREFIX is set and no index range hits
MICROGRAPH_SUFFIX = '_EER.mrc'               # appended after FILE_PREFIX<id>
STA_SIZE = (2048, 2048, 1200)                # STA volume size [X, Y, Z]; rotation centre = size / 2
SET_Z_TO_ZERO = True                         # True: discard Z (2D particles); False: keep it

OPTICS_DEFAULTS = {
    'rlnVoltage': 300.0,
    'rlnSphericalAberration': 2.7,
    'rlnAmplitudeContrast': 0.07,
    'rlnDetectorPixelSize': 1.5,
}
# ========================================================================

COORDINATE_COLUMNS = ('rlnCoordinateX', 'rlnCoordinateY', 'rlnCoordinateZ')
ANGLE_COLUMNS = ('rlnAngleRot', 'rlnAngleTilt', 'rlnAnglePsi')
NUMERIC_COLUMNS = COORDINATE_COLUMNS + ANGLE_COLUMNS
MICROGRAPH_COLUMN = 'rlnMicrographName'

_UNSET = object()


@dataclass(frozen=True)
class _Plan:
    """Validated inputs for one conversion run."""

    input_dir: Path
    output_dir: Path
    star_files: dict
    tilt_angles: dict
    center: np.ndarray
    scale: float
    path_prefix: str
    index_entries: list
    default_subfolder: str
    micrograph_suffix: str
    set_z_to_zero: bool
    optics: dict


def _normalize_prefix(value, field='PATH_PREFIX'):
    """Return a clean forward-slash prefix; an empty value is allowed."""
    text = str(value or '').strip().replace('\\', '/')
    if not text:
        return ''
    if text.startswith('//'):
        raise ValueError(f'{field} may not be a UNC path: {value!r}')
    drive = ''
    match = re.match(r'^([A-Za-z]:)', text)
    if match:
        drive = match.group(1)
        text = text[len(drive):]
        if not text.startswith('/'):
            raise ValueError(f'{field} drive path must be absolute: {value!r}')
    absolute = text.startswith('/')
    segments = [segment for segment in text.split('/') if segment not in ('', '.')]
    if any(segment == '..' for segment in segments):
        raise ValueError(f'{field} may not contain "..": {value!r}')
    body = '/'.join(segments)
    if not body:
        raise ValueError(f'{field} has no directory segment; use an empty prefix: {value!r}')
    if drive:
        return f'{drive}/{body}'
    return f'/{body}' if absolute else body


def _normalize_subfolder(value, source):
    """Return a clean relative subfolder used inside the micrograph prefix."""
    text = str(value).strip().replace('\\', '/')
    if text.startswith('/') or re.match(r'^[A-Za-z]:', text):
        raise ValueError(f'{source}: micrograph subfolder must be relative: {value!r}')
    segments = [segment for segment in text.split('/') if segment not in ('', '.')]
    if any(segment == '..' for segment in segments):
        raise ValueError(f'{source}: micrograph subfolder may not contain "..": {value!r}')
    if not segments:
        raise ValueError(f'{source}: empty micrograph subfolder')
    return '/'.join(segments)


def _join_star_path(prefix, subfolder, filename):
    head = prefix
    if subfolder:
        head = f'{head}/{subfolder}' if head else subfolder
    return f'{head}/{filename}' if head else filename


def _micrograph_filename(image_id_value, suffix):
    return f'{FILE_PREFIX}{image_id_value}{suffix}'


def read_index_file(path):
    """Parse ``<start> <end> <subfolder>`` lines and reject overlapping ranges."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'INDEX_FILE does not exist: {path}')
    entries = []
    with path.open('r', encoding='utf-8-sig') as handle:
        for lineno, raw in enumerate(handle, 1):
            line = raw.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split(None, 2)
            if len(parts) != 3:
                raise ValueError(f'{path}:{lineno}: expected "<start> <end> <subfolder>", got {line!r}')
            try:
                start, end = int(parts[0]), int(parts[1])
            except ValueError as exc:
                raise ValueError(f'{path}:{lineno}: start/end must be integers: {line!r}') from exc
            if not 0 <= start <= end <= 9999:
                raise ValueError(
                    f'{path}:{lineno}: image ID range must satisfy 0 <= start <= end <= 9999: {line!r}')
            entries.append((start, end, _normalize_subfolder(parts[2], f'{path}:{lineno}')))
    if not entries:
        raise ValueError(f'{path}: no image ID ranges found')
    entries.sort()
    for (start_a, end_a, folder_a), (start_b, end_b, folder_b) in zip(entries, entries[1:]):
        if start_b <= end_a:
            raise ValueError(
                f'{path}: overlapping image ID ranges {start_a}-{end_a} ({folder_a}) '
                f'and {start_b}-{end_b} ({folder_b})')
    return entries


def _index_subfolder(image_id_value, entries):
    number = int(image_id_value)
    for start, end, folder in entries:
        if start <= number <= end:
            return folder
    return ''


def _validate_sta_size(value):
    try:
        numbers = tuple(float(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'STA_SIZE must be three positive numbers, got {value!r}') from exc
    if len(numbers) != 3 or not all(math.isfinite(item) and item > 0 for item in numbers):
        raise ValueError(f'STA_SIZE must be three positive finite numbers, got {value!r}')
    return np.asarray(numbers, dtype=float)


def _validate_bins(sta_bin, star_bin):
    try:
        sta_bin_value, star_bin_value = float(sta_bin), float(star_bin)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'STA_BIN/STAR_BIN must be numbers, got {sta_bin!r}/{star_bin!r}') from exc
    if not (math.isfinite(sta_bin_value) and sta_bin_value > 0):
        raise ValueError(f'STA_BIN must be a positive number, got {sta_bin!r}')
    if not (math.isfinite(star_bin_value) and star_bin_value > 0):
        raise ValueError(f'STAR_BIN must be a positive number, got {star_bin!r}')
    return sta_bin_value, star_bin_value


def _validate_optics(values):
    if not isinstance(values, dict) or not values:
        raise ValueError(f'OPTICS_DEFAULTS must be a non-empty dict, got {values!r}')
    cleaned = {}
    for column, value in values.items():
        if not isinstance(column, str) or not column.startswith('rln'):
            raise ValueError(f'OPTICS_DEFAULTS key is not a RELION column: {column!r}')
        if column in NUMERIC_COLUMNS or column == MICROGRAPH_COLUMN:
            raise ValueError(f'OPTICS_DEFAULTS may not overwrite {column}')
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'OPTICS_DEFAULTS[{column!r}] is not a number: {value!r}') from exc
        if not math.isfinite(number):
            raise ValueError(f'OPTICS_DEFAULTS[{column!r}] is not finite: {value!r}')
        cleaned[column] = number
    return cleaned


def _preflight(input_dir, output_dir, mdoc_dir, path_prefix, index_file, sta_size,
               default_subfolder, micrograph_suffix, set_z_to_zero, optics,
               sta_bin, star_bin):
    """Validate configuration and inputs before anything is written."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    mdoc_dir = Path(mdoc_dir)

    if not input_dir.is_dir():
        raise NotADirectoryError(f'INPUT_DIR does not exist or is not a directory: {input_dir}')
    if not mdoc_dir.is_dir():
        raise NotADirectoryError(f'MDOC_DIRECTORY does not exist or is not a directory: {mdoc_dir}')
    if os.path.lexists(output_dir):
        raise FileExistsError(
            f'OUTPUT_DIR already exists (file or directory): {output_dir}. Run in a new directory.')
    output_resolved = output_dir.resolve()
    for source in (input_dir, mdoc_dir):
        source_resolved = source.resolve()
        if output_resolved == source_resolved or source_resolved in output_resolved.parents:
            raise ValueError(f'OUTPUT_DIR may not be inside {source}: {output_dir}')

    center = _validate_sta_size(sta_size) / 2.0
    sta_bin_value, star_bin_value = _validate_bins(sta_bin, star_bin)
    scale = sta_bin_value / star_bin_value
    cleaned_optics = _validate_optics(optics)

    prefix = _normalize_prefix(path_prefix)
    if not micrograph_suffix or re.search(r'[/\\]', str(micrograph_suffix)):
        raise ValueError(f'MICROGRAPH_SUFFIX must be a file-name suffix, got {micrograph_suffix!r}')
    if default_subfolder:
        default_subfolder = _normalize_subfolder(default_subfolder, 'DEFAULT_SUBFOLDER')
    else:
        default_subfolder = ''

    if index_file is None or str(index_file).strip() == '':
        index_entries = []
    else:
        index_entries = read_index_file(index_file)

    star_files = files_by_id(input_dir, '.star')
    if not star_files:
        raise FileNotFoundError(f'No {FILE_PREFIX}<four digits>.star files in {input_dir}')
    all_stars = sorted(path for path in input_dir.iterdir()
                       if path.is_file() and path.suffix.casefold() == '.star')
    if set(star_files.values()) != set(all_stars):
        unexpected = sorted({path.name for path in all_stars} -
                            {path.name for path in star_files.values()})
        raise ValueError(
            f'{input_dir}: .star file(s) without a unique {FILE_PREFIX}<four digits> ID: '
            f'{", ".join(unexpected)}')
    ids = [image_id(path) for path in all_stars]
    if len(set(ids)) != len(ids):
        raise ValueError(f'{input_dir}: duplicate image IDs among .star files: {sorted(ids)}')
    for image_id_value in star_files:
        constructed = _micrograph_filename(image_id_value, micrograph_suffix)
        if image_id(constructed) != image_id_value:
            raise ValueError(
                f'FILE_PREFIX/MICROGRAPH_SUFFIX produce an ambiguous micrograph name: {constructed}')

    angles = tilt_angles(mdoc_dir, sorted(star_files))
    missing = sorted(set(star_files) - set(angles))
    if missing:
        raise FileNotFoundError(
            f'{mdoc_dir}: no tilt axis angle for image ID(s) {", ".join(missing)}')
    for image_id_value, angle in angles.items():
        if not math.isfinite(float(angle)):
            raise ValueError(f'{mdoc_dir}: non-finite tilt axis angle for {image_id_value}: {angle!r}')

    return _Plan(
        input_dir=input_dir,
        output_dir=output_dir,
        star_files=star_files,
        tilt_angles={key: float(value) for key, value in angles.items()},
        center=center,
        scale=scale,
        path_prefix=prefix,
        index_entries=index_entries,
        default_subfolder=default_subfolder,
        micrograph_suffix=str(micrograph_suffix),
        set_z_to_zero=bool(set_z_to_zero),
        optics=cleaned_optics,
    )


def _validate_micrograph_column(column, file_id, source):
    """Require every rlnMicrographName value to carry the file's image ID."""
    if column.isna().any():
        raise ValueError(f'{source}: empty {MICROGRAPH_COLUMN} value(s)')
    for value in sorted(set(column.astype(str))):
        text = str(value).strip()
        if not text:
            raise ValueError(f'{source}: empty {MICROGRAPH_COLUMN} value(s)')
        try:
            row_id = image_id(text)
        except ValueError as exc:
            raise ValueError(f'{source}: cannot read an image ID from {MICROGRAPH_COLUMN} '
                             f'{text!r}: {exc}') from exc
        if row_id != file_id:
            raise ValueError(
                f'{source}: {MICROGRAPH_COLUMN} references image ID {row_id}, but the STAR '
                f'file name gives ID {file_id}')


def _transform_particles(frame, *, tilt_angle, center, scale, set_z_to_zero, source):
    """Apply the parent geometry and orientation update to one particle table."""
    values = require_finite(frame, NUMERIC_COLUMNS, source)
    coordinates = values[:, :3]
    angles = values[:, 3:]

    rotation = rz(tilt_angle)
    rotated = (coordinates - center) @ rotation.T + center
    scaled = rotated * scale

    result = frame.copy()
    result['rlnCoordinateX'] = scaled[:, 0]
    result['rlnCoordinateY'] = scaled[:, 1]
    result['rlnCoordinateZ'] = 0.0 if set_z_to_zero else scaled[:, 2]

    rotation_transposed = rotation.T
    new_rot = np.empty(len(result), dtype=float)
    new_tilt = np.empty(len(result), dtype=float)
    new_psi = np.empty(len(result), dtype=float)
    for index in range(len(result)):
        # Outer/reference-frame rotation: R_new = R_part . R_local^T.
        new_matrix = zyz_to_matrix(*angles[index]) @ rotation_transposed
        new_rot[index], new_tilt[index], new_psi[index] = matrix_to_zyz(new_matrix)
    result['rlnAngleRot'] = new_rot
    result['rlnAngleTilt'] = new_tilt
    result['rlnAnglePsi'] = new_psi
    # rlnAngle*Prior are deliberately left as copied from the input (step 1).

    for column in NUMERIC_COLUMNS:
        if not np.isfinite(result[column].to_numpy(dtype=float)).all():
            raise RuntimeError(f'{source}: non-finite {column} after the transformation')
    return result


def _source_micrograph_paths(frame, file_id, source):
    """Validate and return the source micrograph paths, or None if absent."""
    if MICROGRAPH_COLUMN not in frame.columns:
        return None
    _validate_micrograph_column(frame[MICROGRAPH_COLUMN], file_id, source)
    return frame[MICROGRAPH_COLUMN].astype(str).str.strip()


def _process_file(source_path, plan):
    """Convert one STAR file into the new output directory."""
    source_path = Path(source_path)
    source = source_path.name
    original, frame = read_particles(source_path)
    if len(frame) == 0:
        raise ValueError(f'{source}: particle table is empty')
    file_id = image_id(source_path)
    source_paths = _source_micrograph_paths(frame, file_id, source)

    index_subfolder = _index_subfolder(file_id, plan.index_entries)
    if plan.path_prefix:
        new_micrograph = _join_star_path(
            plan.path_prefix,
            index_subfolder or plan.default_subfolder,
            _micrograph_filename(file_id, plan.micrograph_suffix),
        )
    elif index_subfolder:
        new_micrograph = _join_star_path(
            '', index_subfolder, _micrograph_filename(file_id, plan.micrograph_suffix))
    elif source_paths is not None:
        # Empty PATH_PREFIX: keep the source path instead of inventing one.
        new_micrograph = None
    else:
        raise ValueError(
            f'{source}: {MICROGRAPH_COLUMN} is required when PATH_PREFIX is empty '
            f'(nothing to preserve)')

    result = _transform_particles(
        frame,
        tilt_angle=plan.tilt_angles[file_id],
        center=plan.center,
        scale=plan.scale,
        set_z_to_zero=plan.set_z_to_zero,
        source=source,
    )
    if new_micrograph is not None:
        result[MICROGRAPH_COLUMN] = new_micrograph
    for column, value in plan.optics.items():
        result[column] = value

    destination = plan.output_dir / source
    write_star(destination, with_particles(original, result))
    return destination, len(result)


def convert(*, input_dir=_UNSET, output_dir=_UNSET, mdoc_dir=_UNSET, path_prefix=_UNSET,
            index_file=_UNSET, sta_size=_UNSET, set_z_to_zero=_UNSET,
            default_subfolder=_UNSET, micrograph_suffix=_UNSET, optics=_UNSET,
            sta_bin=_UNSET, star_bin=_UNSET):
    """Convert every input STAR file; parameters default to the module constants."""
    input_dir = INPUT_DIR if input_dir is _UNSET else input_dir
    output_dir = OUTPUT_DIR if output_dir is _UNSET else output_dir
    mdoc_dir = MDOC_DIRECTORY if mdoc_dir is _UNSET else mdoc_dir
    path_prefix = PATH_PREFIX if path_prefix is _UNSET else path_prefix
    index_file = INDEX_FILE if index_file is _UNSET else index_file
    sta_size = STA_SIZE if sta_size is _UNSET else sta_size
    set_z_to_zero = SET_Z_TO_ZERO if set_z_to_zero is _UNSET else set_z_to_zero
    default_subfolder = DEFAULT_SUBFOLDER if default_subfolder is _UNSET else default_subfolder
    micrograph_suffix = MICROGRAPH_SUFFIX if micrograph_suffix is _UNSET else micrograph_suffix
    optics = OPTICS_DEFAULTS if optics is _UNSET or optics is None else optics
    sta_bin = STA_BIN if sta_bin is _UNSET else sta_bin
    star_bin = STAR_BIN if star_bin is _UNSET else star_bin

    plan = _preflight(
        input_dir=input_dir,
        output_dir=output_dir,
        mdoc_dir=mdoc_dir,
        path_prefix=path_prefix,
        index_file=index_file,
        sta_size=sta_size,
        default_subfolder=default_subfolder,
        micrograph_suffix=micrograph_suffix,
        set_z_to_zero=set_z_to_zero,
        optics=optics,
        sta_bin=sta_bin,
        star_bin=star_bin,
    )

    print(f'[STA2SPA] preflight: {len(plan.star_files)} STAR file(s), '
          f'{len(plan.index_entries)} index range(s), '
          f'{len(plan.tilt_angles)} MDOC tilt axis angle(s)')
    print(f'[STA2SPA] scale STA_BIN/STAR_BIN = {plan.scale:g}, '
          f'rotation centre = {plan.center.tolist()}, '
          f'SET_Z_TO_ZERO = {plan.set_z_to_zero}')
    new_directory(plan.output_dir)

    written = []
    for file_id in sorted(plan.star_files):
        source_path = plan.star_files[file_id]
        destination, count = _process_file(source_path, plan)
        written.append(destination)
        print(f'[STA2SPA] {source_path.name}: {count} particle(s), '
              f'tilt axis {plan.tilt_angles[file_id]:.4f} deg -> {destination.name}')
    return written


def main():
    """Entry point: run with the configuration at the top of this module."""
    written = convert()
    print(f'[STA2SPA] done: {len(written)} STAR file(s) written to {OUTPUT_DIR}')
    return written


if __name__ == '__main__':
    main()
