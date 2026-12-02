"""STA-05: combine per-tomogram particle STAR tables.

Provenance
----------
Original source: ``BB_STA/5star_combine_dir_modi.py``
(STA-05, byte-identical source SHA-256
``43194c01ae9dd9a7818becbb552a6a19c63827e41c9c748e82ea89809da60cda``).
The original 27-line script read every entry of one directory, rewrote
``rlnMicrographName`` using a project-specific prefix plus the first four
filename characters, and concatenated the tables into one hard-coded output
file.

Command line
------------
::

    python 05_combine_tube_stars.py --input-dir <star-dir> --output combined.star
    python 05_combine_tube_stars.py --input-dir <star-dir> --output combined.star \
        --micrograph-template 'PREFIX_{stem4}.tomostar'
    python 05_combine_tube_stars.py --input-dir <star-dir> --validate-only

The default template is ``{stem4}.tomostar`` (the first four characters of the
input file stem).  No project prefix or batch range is baked in.  To reproduce
a legacy batch name, pass ``--micrograph-template 'PREFIX_{stem4}.tomostar'``
explicitly with that batch's prefix.

The module is import-safe and writes nothing at import time.  Only regular
``*.star`` files are read (the source did not filter extensions).  Existing
outputs are never replaced unless ``--overwrite`` is given.

STAR / optics contract
----------------------
* The ``rlnMicrographName`` column is required; a single name is assigned to
  every row of one input file, matching the source behaviour.
* Multi-block STAR files are accepted.  If any input has an ``optics`` table,
  all present optics tables must be identical; the shared table is written once
  in the combined file.  Mixed presence/absence of optics is rejected unless
  ``--drop-optics`` is given.
* The combined particle table is written under the ``particles`` block.
* Tables are concatenated in sorted filename order; row order inside each file
  is preserved.
"""
import argparse
import os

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

DEFAULT_PATTERN = '*.star'
DEFAULT_MICROGRAPH_COLUMN = 'rlnMicrographName'
DEFAULT_MICROGRAPH_TEMPLATE = '{stem4}.tomostar'
DEFAULT_OUTPUT_NAME = 'combined.star'


def format_micrograph_names(template, path, count):
    """Expand a template for one input file.

    Supported placeholders are ``{stem}`` (filename without extension),
    ``{stem4}`` (first four characters of the stem), ``{index}`` (1-based row
    number) and ``{name}`` (input filename with extension).
    """
    stem = path.stem
    values = {
        'stem': stem,
        'stem4': stem[:4],
        'name': path.name,
    }
    out = []
    for i in range(int(count)):
        values['index'] = i + 1
        try:
            out.append(str(template).format(**values))
        except KeyError as exc:
            raise StarContractError(
                f'unknown placeholder {exc} in --micrograph-template {template!r}; '
                'use {stem}, {stem4}, {index} or {name}'
            ) from exc
    return out


def _optics_of(raw_object):
    """Return the optics DataFrame of a multi-block STAR, or None."""
    if isinstance(raw_object, dict) and isinstance(raw_object.get('optics'), pd.DataFrame):
        return raw_object['optics']
    return None


def _optics_equal(a, b):
    """Exact DataFrame equality with a stable, readable failure mode."""
    if a is None or b is None:
        return a is None and b is None
    try:
        return a.equals(b)
    except Exception:
        return False


def combine_star_files(
    input_path,
    output_path,
    pattern=DEFAULT_PATTERN,
    micrograph_column=DEFAULT_MICROGRAPH_COLUMN,
    micrograph_template=DEFAULT_MICROGRAPH_TEMPLATE,
    drop_optics=False,
    overwrite=False,
    validate_only=False,
):
    """Concatenate per-file particle tables and write one combined STAR."""
    files = iter_star_files(input_path, pattern)
    if not files:
        raise StarContractError(f'no STAR files matched {pattern!r} in {input_path}')

    parts = []
    shared_optics = None
    optics_seen = 0
    optics_missing = 0
    total_rows = 0

    for path in files:
        raw, particles, _key = read_star(path)
        require_columns(particles, (micrograph_column,), f'{path} (STA-05)')

        optics = _optics_of(raw)
        if optics is not None:
            optics_seen += 1
            if shared_optics is None:
                shared_optics = optics.copy()
            elif not _optics_equal(shared_optics, optics):
                raise StarContractError(
                    f'{path}: optics table differs from the first input; '
                    'combine only tables with identical optics or use --drop-optics'
                )
        else:
            optics_missing += 1

        names = format_micrograph_names(micrograph_template, path, len(particles))
        out = particles.copy()
        out[micrograph_column] = names
        parts.append(out)
        total_rows += len(out)
        print(f'[read] {path.name}: {len(out)} row(s) -> {names[0] if names else "-"}')

    if optics_seen and optics_missing and not drop_optics:
        raise StarContractError(
            f'{optics_missing} input(s) have no optics table while {optics_seen} do; '
            'use --drop-optics to write particles only'
        )

    combined = pd.concat(parts, ignore_index=True, sort=False)
    if validate_only:
        print(
            f'[validate] {len(files)} file(s), {total_rows} particle row(s), '
            f'{len(combined.columns)} column(s); no output written'
        )
        return combined

    data = combined
    if shared_optics is not None and not drop_optics:
        data = {'optics': shared_optics, 'particles': combined}
    written = write_star(data, output_path, overwrite=overwrite)
    print(f'[combine] wrote {total_rows} particles to {written}')
    return combined


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='STA-05: combine per-tomogram particle STAR tables with explicit micrograph names.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--input-dir', '--input', dest='input_dir', required=True, help='directory of per-tomogram STAR files (or one STAR file)')
    parser.add_argument('--output', help='combined output STAR path (required unless --validate-only is used)')
    parser.add_argument('--pattern', default=DEFAULT_PATTERN, help='input glob (default: %(default)s)')
    parser.add_argument('--micrograph-column', default=DEFAULT_MICROGRAPH_COLUMN, help='column to fill with the tomostar name (default: %(default)s)')
    parser.add_argument('--micrograph-template', default=DEFAULT_MICROGRAPH_TEMPLATE, help='name template; placeholders {stem}, {stem4}, {index}, {name} (default: %(default)s)')
    parser.add_argument('--drop-optics', action='store_true', help='write only the particles table, discarding optics')
    add_overwrite_argument(parser)
    add_validate_argument(parser)
    args = parser.parse_args(argv)

    try:
        files = iter_star_files(args.input_dir, args.pattern)
    except (FileNotFoundError, StarContractError) as exc:
        parser.error(str(exc))

    if not args.validate_only and not args.output:
        parser.error('--output is required unless --validate-only is used')
    if not files:
        print(f'No STAR files matched {args.pattern!r} in {args.input_dir}')
        return 2

    output_path = args.output
    if output_path and not os.path.isabs(output_path) and os.path.dirname(output_path) == '':
        # Keep a bare output name in the current working directory, as the
        # original script did, but never infer a project directory.
        output_path = os.path.join(os.getcwd(), output_path)

    if not args.validate_only:
        try:
            validate_output_plan(
                inputs=files,
                per_file_outputs=[],
                combined_output=output_path,
                overwrite=args.overwrite,
                allow_existing=False,
                context='STA-05',
            )
        except (OutputCollisionError, OutputExistsError) as exc:
            print(f'[error] {exc}')
            return 2

    try:
        combine_star_files(
            args.input_dir,
            output_path,
            pattern=args.pattern,
            micrograph_column=args.micrograph_column,
            micrograph_template=args.micrograph_template,
            drop_optics=args.drop_optics,
            overwrite=args.overwrite,
            validate_only=args.validate_only,
        )
    except (StarContractError, OutputExistsError, ValueError) as exc:
        print(f'[error] {exc}')
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
