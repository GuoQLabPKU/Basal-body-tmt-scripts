"""Shared helpers for the merge port unit tests.

This module is intentionally not named ``test_*.py`` so unittest discovery
does not treat it as a test module.  It only uses the system temporary
directory; it never writes into the candidate tree.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import os
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Iterable

import pandas as pd
import starfile

# Keep imports of the candidate scripts from creating __pycache__ in the
# candidate directory when the test runner was started without -B.
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent

COLUMNS = [
    "rlnMicrographName",
    "rlnCoordinateX",
    "rlnCoordinateY",
    "rlnCoordinateZ",
    "rlnAngleRot",
    "rlnAngleTilt",
    "rlnAnglePsi",
    "rlnHelicalTubeID",
    "rlnAreaID",
    "rlnAngleTiltPrior",
    "rlnAnglePsiPrior",
    "rlnVoltage",
    "rlnSphericalAberration",
    "rlnAmplitudeContrast",
    "rlnDetectorPixelSize",
]


def load_script(filename: str, module_name: str):
    """Load a numerically named candidate script as an importable module."""
    spec = importlib.util.spec_from_file_location(module_name, HERE / filename)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {filename}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def particle_row(
    micrograph: str,
    x: float,
    y: float,
    tube_id: int,
    area: int = 1,
    z: float = 0.0,
    rot: float = 0.0,
    tilt: float = 90.0,
    psi: float = 0.0,
    source: str | None = None,
) -> dict:
    row = {
        "rlnMicrographName": micrograph,
        "rlnCoordinateX": float(x),
        "rlnCoordinateY": float(y),
        "rlnCoordinateZ": float(z),
        "rlnAngleRot": float(rot),
        "rlnAngleTilt": float(tilt),
        "rlnAnglePsi": float(psi),
        "rlnHelicalTubeID": int(tube_id),
        "rlnAreaID": int(area),
        "rlnAngleTiltPrior": float(tilt),
        "rlnAnglePsiPrior": float(psi),
        "rlnVoltage": 300.0,
        "rlnSphericalAberration": 2.7,
        "rlnAmplitudeContrast": 0.07,
        "rlnDetectorPixelSize": 1.54,
    }
    if source is not None:
        row["rlnSourceType"] = source
    return row


def write_star(path: Path | str, rows: Iterable[dict] | pd.DataFrame) -> pd.DataFrame:
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
    starfile.write(df, str(path), overwrite=True)
    return df


def write_multi_table_star(
    path: Path | str,
    particles: pd.DataFrame,
    optics: pd.DataFrame | None = None,
) -> None:
    if optics is None:
        optics = pd.DataFrame(
            {
                "rlnOpticsGroup": [1],
                "rlnImagePixelSize": [1.54],
                "rlnVoltage": [300.0],
            }
        )
    starfile.write({"particles": particles, "optics": optics}, str(path), overwrite=True)


def read_star(path: Path | str) -> pd.DataFrame:
    data = starfile.read(str(path))
    if isinstance(data, pd.DataFrame):
        return data
    if isinstance(data, dict):
        return data["particles"]
    raise AssertionError(f"unexpected STAR structure in {path}: {type(data)!r}")


def sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_cli(module, argv: list[str]) -> tuple[int, str, str]:
    """Run ``module.main(argv)`` with captured stdout/stderr."""
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            rc = module.main(argv)
        except SystemExit as exc:  # argparse --help / usage errors
            rc = int(exc.code) if exc.code is not None else 0
    return rc, out.getvalue(), err.getvalue()


def make_sta_pair_fixture(root: Path) -> dict:
    """Three synthetic tubes covering global-bad, end-bad and recoverable cases."""
    ori_dir = root / "ori"
    clean_dir = root / "clean"
    ori_dir.mkdir(parents=True)
    clean_dir.mkdir(parents=True)
    micro = "sample_group_a.mrc"

    ori_rows = []
    for tube_id, y in ((1, 0.0), (2, 10.0), (3, 20.0)):
        for x in range(10):
            ori_rows.append(particle_row(micro, x, y, tube_id))

    clean_rows = []
    # Tube 1: delete both ends (4/10) -> end-bad, no recovery.
    for x in range(2, 8):
        clean_rows.append(particle_row(micro, x, 0.0, 1))
    # Tube 2: delete the middle 4/10 -> not bad, 2 recoveries.
    for x in (0, 1, 2, 7, 8, 9):
        clean_rows.append(particle_row(micro, x, 10.0, 2))
    # Tube 3: delete 5/10 -> globally bad.
    for x in range(0, 5):
        clean_rows.append(particle_row(micro, x, 20.0, 3))

    write_star(ori_dir / "sample_group_a.star", ori_rows)
    write_star(clean_dir / "sample_group_a.star", clean_rows)
    return {
        "ori_dir": ori_dir,
        "clean_dir": clean_dir,
        "ori_rows": len(ori_rows),
        "clean_rows": len(clean_rows),
    }


def make_spa_fixture(root: Path, include_second_micrograph: bool = True) -> dict:
    """One or two synthetic SPA line clusters plus one DBSCAN noise point."""
    in_dir = root / "spa_in"
    in_dir.mkdir(parents=True)
    rows = []
    for i in range(6):
        rows.append(particle_row("sample_group_a.mrc", 2 * i, 100.0, 1, psi=0.0))
    if include_second_micrograph:
        for i in range(5):
            rows.append(particle_row("sample_group_b.mrc", 2 * i, 200.0, 1, psi=90.0))
    rows.append(particle_row("sample_group_a.mrc", 500.0, 500.0, 1, psi=0.0))

    for row in rows:
        row.pop("rlnHelicalTubeID", None)
        row.pop("rlnAreaID", None)
        row.pop("rlnCoordinateZ", None)

    write_star(in_dir / "sample_group_a.star", rows)
    return {"input_dir": in_dir, "rows": len(rows)}


def make_merge_fixture(root: Path) -> dict:
    """One STA+SPA group with boundary distances and one SPA-only group."""
    sta_dir = root / "sta"
    spa_dir = root / "spa"
    sta_dir.mkdir(parents=True)
    spa_dir.mkdir(parents=True)

    sta_rows = [
        particle_row("sample_group_a.mrc", 0, 0, 1, area=7),
        particle_row("sample_group_a.mrc", 10, 0, 1, area=7),
        particle_row("sample_group_a.mrc", 20, 0, 1, area=7),
    ]
    write_star(sta_dir / "sta.star", sta_rows)

    spa_rows = [
        particle_row("sample_group_a.mrc", 0, 0, 1, area=5, source="SPA_tubular"),
        particle_row("sample_group_a.mrc", 10, 10, 1, area=5, source="SPA_tubular"),
        particle_row("sample_group_a.mrc", 0, 15.0, 1, area=5, source="SPA_tubular"),
        particle_row("sample_group_a.mrc", 0, 15.0001, 1, area=5, source="SPA_tubular"),
        particle_row("sample_group_a.mrc", 100, 100, 1, area=5, source="SPA_tubular"),
        particle_row("sample_group_b.mrc", 0, 0, 1, area=5, source="SPA_tubular"),
        particle_row("sample_group_b.mrc", 10, 0, 1, area=5, source="SPA_tubular"),
    ]
    write_star(spa_dir / "spa.star", spa_rows)
    return {"sta_dir": sta_dir, "spa_dir": spa_dir}
