"""Shared import-safe helpers for the six STA entry-point scripts.

This module deliberately performs no file-system writes at import time.  Every
write goes through :func:`write_star`, which refuses to replace an existing
file unless ``overwrite=True`` and publishes the result atomically.

The six candidate scripts are standalone command-line tools, but they expect
this helper next to them in the same directory.  ``starfile`` 0.5.x accepts an
``overwrite`` keyword silently and still overwrites, so the guard has to live
outside the library.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Iterable, Tuple

import pandas as pd
import starfile


class StarContractError(ValueError):
    """Raised when a STAR file does not satisfy the documented contract."""


class OutputExistsError(FileExistsError):
    """Raised when a write would replace an existing path without permission."""


class OutputCollisionError(ValueError):
    """Raised when a write plan would target an input or collide with itself."""


def as_path(path) -> Path:
    """Return an expanded ``pathlib.Path`` for a CLI path argument."""
    return Path(os.path.expandvars(os.path.expanduser(str(path))))


def iter_star_files(input_path, pattern: str = "*.star") -> list:
    """Return a sorted list of STAR files from a file or directory.

    A file argument must itself be a ``.star`` file.  A directory is searched
    non-recursively with ``pattern``; only regular files are returned.
    """
    path = as_path(input_path)
    if path.is_file():
        if path.suffix.lower() != ".star":
            raise StarContractError(f"not a .star file: {path}")
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"input path does not exist or is not a directory: {path}")
    return sorted((p for p in path.glob(pattern) if p.is_file()), key=lambda p: p.name)


def particles_table(obj) -> Tuple[pd.DataFrame, object]:
    """Return ``(particles, table_key)`` from a starfile read result.

    ``table_key`` is ``None`` for a single-table STAR.  For a multi-block STAR,
    the explicit ``particles`` block is preferred.  Otherwise exactly one
    non-``optics`` table with coordinate columns is required; the old
    first-DataFrame fallback is deliberately gone.  An optics-only object or
    several ambiguous coordinate tables are rejected rather than guessed.
    """
    if isinstance(obj, pd.DataFrame):
        return obj, None
    if isinstance(obj, dict):
        explicit = obj.get("particles")
        if isinstance(explicit, pd.DataFrame):
            return explicit, "particles"
        if "particles" in obj:
            raise StarContractError(
                "STAR has a 'particles' key that is not a DataFrame; refusing to guess"
            )

        candidates = []
        for key, value in obj.items():
            if key == "optics":
                continue
            if isinstance(value, pd.DataFrame) and {
                "rlnCoordinateX",
                "rlnCoordinateY",
            }.issubset(value.columns):
                candidates.append((key, value))
        if len(candidates) == 1:
            return candidates[0][1], candidates[0][0]
        if len(candidates) > 1:
            keys = ", ".join(repr(k) for k, _ in candidates)
            raise StarContractError(
                f"STAR has several possible particle tables ({keys}); "
                "name the intended one 'particles' explicitly"
            )
        if "optics" in obj:
            raise StarContractError(
                "STAR has no particle table with rlnCoordinateX/Y; optics/metadata "
                "blocks are not particle rows and a first-table fallback is not allowed"
            )
        raise StarContractError(
            "STAR has no particle table with rlnCoordinateX/Y; "
            "a first-table fallback is not allowed"
        )
    raise StarContractError(f"unsupported starfile result type: {type(obj).__name__}")


def read_star(path) -> Tuple[object, pd.DataFrame, object]:
    """Read a STAR file and return ``(raw_object, particles, table_key)``.

    Empty particle tables are rejected: every candidate entry point needs at
    least one row to do meaningful work.  Callers that want to skip empty
    files should check ``len(particles)`` after reading.
    """
    path = as_path(path)
    obj = starfile.read(str(path))
    if obj is None:
        raise StarContractError(f"starfile returned no data for: {path}")
    particles, key = particles_table(obj)
    if particles is None or len(particles) == 0:
        raise StarContractError(f"STAR file has no particles: {path}")
    return obj, particles, key


def rebuild_star(raw_object, particles: pd.DataFrame, table_key):
    """Rebuild the original single- or multi-table STAR container."""
    if table_key is None or not isinstance(raw_object, dict):
        return particles
    out = dict(raw_object)
    out[table_key] = particles
    return out


def require_columns(df: pd.DataFrame, columns: Iterable[str], context: str) -> None:
    """Raise a contract error naming every missing required column."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise StarContractError(f"{context}: missing required column(s): {', '.join(missing)}")


def find_column(df: pd.DataFrame, base: str):
    """Return ``base`` or ``_base`` when present, otherwise ``None``."""
    if base in df.columns:
        return base
    alt = "_" + base
    if alt in df.columns:
        return alt
    return None


def canonical_path(path) -> str:
    """Return a case-normalized absolute path for collision checks.

    ``resolve(strict=False)`` resolves existing symlinks and parent links even
    when the final output does not exist yet.  Windows path comparison is
    case-insensitive through ``os.path.normcase``.
    """
    return os.path.normcase(str(as_path(path).resolve(strict=False)))


def validate_output_plan(
    inputs,
    per_file_outputs,
    combined_output=None,
    overwrite: bool = False,
    allow_existing: bool = True,
    context: str = "run",
) -> None:
    """Check the complete write plan before any output is created.

    Policies
    --------
    * No output may resolve to an input (same path, same directory plus name,
      symlink or relative-path alias).
    * No two planned outputs may resolve to the same path.  In particular a
      combined STAR may not be the same file as a per-file output.
    * When a combined output is requested, any pre-existing per-file output
      means the combined table would be incomplete.  This is an error unless
      ``overwrite=True``.  A pre-existing combined output is also an error
      before the per-file work starts.
    * Without a combined output, pre-existing per-file outputs are allowed to
      be skipped only when ``allow_existing=True`` (resume semantics).
    """
    per_file_outputs = list(per_file_outputs)
    input_canon = {canonical_path(p): str(as_path(p)) for p in inputs if p is not None}

    outputs = list(per_file_outputs)
    if combined_output is not None:
        outputs.append(combined_output)

    seen = {}
    for output in outputs:
        canon = canonical_path(output)
        if canon in seen:
            raise OutputCollisionError(
                f"{context}: two planned outputs resolve to the same path: "
                f"{seen[canon]} and {as_path(output)}"
            )
        if canon in input_canon:
            raise OutputCollisionError(
                f"{context}: refusing to write an output over an input: "
                f"{as_path(output)} (input: {input_canon[canon]})"
            )
        seen[canon] = str(as_path(output))

    existing_per_file = [as_path(p) for p in per_file_outputs if as_path(p).exists()]
    combined_exists = combined_output is not None and as_path(combined_output).exists()

    if combined_output is not None and not overwrite:
        if existing_per_file:
            preview = ", ".join(str(p) for p in existing_per_file[:3])
            suffix = " ..." if len(existing_per_file) > 3 else ""
            raise OutputCollisionError(
                f"{context}: combined output would be incomplete because per-file "
                f"output(s) already exist: {preview}{suffix}; use --overwrite, "
                "--no-combine, or a fresh output directory"
            )
        if combined_exists:
            raise OutputExistsError(
                f"{context}: refusing to overwrite existing combined output: "
                f"{as_path(combined_output)}"
            )
    elif not allow_existing and not overwrite and existing_per_file:
        raise OutputExistsError(
            f"{context}: refusing to overwrite existing output: {existing_per_file[0]}"
        )


def write_star(data, path, overwrite: bool = False) -> Path:
    """Write a STAR file without silently replacing an existing output.

    The write is performed to a temporary file in the destination directory and
    then moved into place, so an interrupted run cannot leave a half-written
    output at the final path.  ``starfile`` versions that silently ignore an
    ``overwrite`` argument are therefore not trusted for this policy.
    """
    path = as_path(path)
    if path.exists() and not overwrite:
        raise OutputExistsError(f"refusing to overwrite existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    os.close(fd)
    # starfile treats an existing path as an output to back up (it renames it
    # to "<name>~"), so remove the empty probe before handing over the path.
    os.unlink(tmp_name)
    tmp_path = Path(tmp_name)
    try:
        starfile.write(data, str(tmp_path))
        os.replace(str(tmp_path), str(path))
    finally:
        try:
            tmp_path.unlink()
        except FileNotFoundError:
            pass
    return path


def add_overwrite_argument(parser) -> None:
    """Add the standard ``--overwrite`` switch to an argparse parser."""
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace existing output files (default: stop instead of overwriting)",
    )


def add_validate_argument(parser) -> None:
    """Add the standard ``--validate-only`` switch to an argparse parser."""
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="read and check inputs, print a summary, and write nothing",
    )
