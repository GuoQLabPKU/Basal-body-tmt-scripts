#!/usr/bin/env python3
"""Port candidate: per-micrograph STA+SPA fusion for the helical merge (MIX-03).

This is a behavior-preserving port of ``combineSTASPA_v2.py`` from
``BB_EMDataProcess/BB_concat_STASPA`` (SHA-256
``8B8020CEDEC80AA969B5F1022FD4C824E17C9F95B34E3FDAA5CEE0FCB0886B98``).

What it does
------------
It reads all non-empty STA and SPA particle tables from two directories,
concatenates each route, groups rows by the exact ``rlnMicrographName`` string
(or by a fallback single group when the column is absent), optionally extends
helical tube IDs, and writes:

* ``<out>/<per-image-subdir>/Particles_<sanitized-key>.star`` per group;
* ``<out>/<combined-name>`` with all fused groups.

Fusion rules (source semantics)
-------------------------------
* All STA rows are kept; STA tube IDs are never changed by this script.
* SPA tube IDs may be relabeled:
  - SPA tubes that can be extended from an STA tube inherit that STA tube ID;
  - remaining SPA-only tubes are merged among themselves and renumbered above
    the maximum STA tube ID.
* For a group with both routes, an SPA particle is retained if and only if its
  nearest STA particle in the same group is **strictly farther than**
  ``--near-radius``.  A distance exactly equal to the radius is removed.  STA
  rows are never removed by this test.
* For an SPA-only group, all SPA rows are kept.  For an STA-only group, all STA
  rows are kept.
* ``rlnSourceType`` is preserved when present; null values are filled with the
  route label, and a completely absent column is created.  Consequently the
  production SPA output keeps ``SPA_tubular`` after the 15-unit dedup:
  ``SPA_tubular`` describes the SPA route, **not** "near STA" status.  Near-STA
  SPA rows are deleted, not relabeled ``SPA_near_STA``.
* ``rlnAreaID``: existing STA values are preserved; missing STA values become
  -1; all SPA values are set to -1.

Provenance and scale
--------------------
The saved production merge input was 2,860 STA files / 196,353 rows and
4,058 SPA files / 157,304 rows.  The saved combined output has 307,208 rows
over 3,901 groups: 196,353 ``STA`` + 110,855 ``SPA_tubular``.  Thus 46,449 SPA
rows were removed by the 15-unit rule.  The manuscript's STAR Methods reports
307,207 particles.  The one-row difference is unresolved; this port does not
"correct" either value and does not modify data or the manuscript.

``--near-radius 15`` is in the coordinate units of the input STARs (pixels at
their binning), not Angstrom and not automatically bin1 pixels.  The script
does not normalize micrograph names, coordinate origins, pixel sizes, or
binning; the two inputs must already share one coordinate frame.

Contract notes
--------------
* No overwrite: every per-group target and the combined target are preflighted;
  an existing target aborts before any write.
* Multi-table STAR files (RELION 3.1 ``particles`` + ``optics``) are rejected
  by default; ``--allow-optics-drop`` is an explicit opt-in.
* Required particle columns are ``rlnCoordinateX``, ``rlnCoordinateY`` and
  ``rlnHelicalTubeID``; integer-valued tube IDs are required.
* Sanitized per-image filenames are checked for collisions before writing.
* Importing this module has no side effects.
* Defaults are the frozen source-run values, not a claim of the paper-final
  selection.

Tested with Python 3.11 and starfile 0.5.x.
"""

from __future__ import annotations

import argparse
import fnmatch
import glob
import os
import sys
import uuid
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import starfile

__version__ = "1.0.0"
SOURCE_SHA256 = "8B8020CEDEC80AA969B5F1022FD4C824E17C9F95B34E3FDAA5CEE0FCB0886B98"

REQUIRED_COLUMNS = ("rlnCoordinateX", "rlnCoordinateY", "rlnHelicalTubeID")


class StarContractError(RuntimeError):
    """Raised when an input STAR violates the documented contract."""


@dataclass(frozen=True)
class MergeParams:
    """Frozen source-run thresholds; not a paper-final selection claim."""

    group_key: str = "rlnMicrographName"
    near_radius: float = 15.0
    extension_max_distance: float = 30.0
    extension_max_angle_deg: float = 15.0
    midpoint_distance_threshold: float = 800.0


# ---------------------------------------------------------------------------
# STAR / file helpers
# ---------------------------------------------------------------------------


def load_star(path: str, allow_optics_drop: bool = False) -> pd.DataFrame:
    """Load one particle table, rejecting multi-table optics by default."""
    data = starfile.read(path)
    if isinstance(data, pd.DataFrame):
        return data
    if isinstance(data, dict):
        optics = data.get("optics")
        if optics is not None and not allow_optics_drop:
            raise StarContractError(
                f"{path}: STAR contains an optics table. This port writes single-table "
                "particle STAR files and will not silently discard optics. Re-run with "
                "--allow-optics-drop if dropping the optics table is intended."
            )
        if "particles" in data:
            return data["particles"]
        candidates = [v for k, v in data.items() if k != "optics"]
        if len(candidates) == 1:
            return candidates[0]
        raise StarContractError(
            f"{path}: multi-table STAR has no unambiguous particle table; "
            f"keys={sorted(data)}"
        )
    raise StarContractError(f"{path}: unsupported STAR structure {type(data)!r}")


def _commit_new_file(tmp_path: str, final_path: str) -> None:
    if os.path.exists(final_path):
        raise FileExistsError(f"refusing to overwrite existing output: {final_path}")
    try:
        os.link(tmp_path, final_path)
    except FileExistsError:
        raise
    except OSError:
        if os.path.exists(final_path):
            raise FileExistsError(f"refusing to overwrite existing output: {final_path}")
        os.rename(tmp_path, final_path)
    else:
        os.unlink(tmp_path)


def write_star_new(df: pd.DataFrame, path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    try:
        starfile.write(df, tmp_path)
        _commit_new_file(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def validate_particle_table(df: pd.DataFrame, label: str) -> None:
    """Validate the minimum contract used by this script."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise StarContractError(f"{label}: missing required columns {missing}")

    try:
        coords = df[["rlnCoordinateX", "rlnCoordinateY"]].to_numpy(float)
    except (TypeError, ValueError) as exc:
        raise StarContractError(
            f"{label}: rlnCoordinateX/Y is not numeric or contains a missing token"
        ) from exc
    if not np.all(np.isfinite(coords)):
        raise StarContractError(f"{label}: rlnCoordinateX/Y contains NaN or infinite values")

    ids = df["rlnHelicalTubeID"]
    if _missing_mask(ids).any():
        raise StarContractError(f"{label}: rlnHelicalTubeID contains a missing value")
    try:
        ids_float = ids.astype(float)
    except (TypeError, ValueError) as exc:
        raise StarContractError(f"{label}: rlnHelicalTubeID must be numeric integers") from exc
    if not np.all(np.isfinite(ids_float)) or not np.all(ids_float == np.floor(ids_float)):
        raise StarContractError(f"{label}: rlnHelicalTubeID must contain integers")


def _missing_mask(series: pd.Series) -> pd.Series:
    """Treat true NaN and STAR-file missing tokens (``<NA>``, ``nan``) as missing."""
    text = series.astype(str).str.strip().str.lower()
    return series.isna() | text.isin({"<na>", "nan", "none", ""})


def collect_non_empty_stars(
    input_dir: str,
    pattern: str,
    exclude_pattern: str = "combined_*.star",
    allow_optics_drop: bool = False,
    verbose: bool = False,
) -> List[Tuple[str, pd.DataFrame]]:
    """Read non-empty particle tables from a directory.

    ``exclude_pattern`` defaults to ``combined_*.star`` so that a combined
    output from 01/02 is not also counted row-by-row when it lives beside the
    per-image outputs.  Pass an empty string to disable the exclusion.
    """
    if not os.path.isdir(input_dir):
        raise StarContractError(f"input directory does not exist: {input_dir}")

    star_paths = sorted(glob.glob(os.path.join(input_dir, pattern)))
    if exclude_pattern:
        star_paths = [
            p for p in star_paths
            if not fnmatch.fnmatch(os.path.basename(p), exclude_pattern)
        ]
    if not star_paths:
        raise StarContractError(f"no STAR files found in directory: {input_dir}")

    print(f"Found {len(star_paths)} star files in {input_dir}")
    tables: List[Tuple[str, pd.DataFrame]] = []

    for path in star_paths:
        df = load_star(path, allow_optics_drop=allow_optics_drop)
        if df is None or getattr(df, "empty", False):
            print(f"  Skip empty star file: {path}")
            continue
        validate_particle_table(df, path)
        tables.append((path, df))
        if verbose:
            print(f"  Loaded non-empty star file: {path}, N={len(df)}")

    if not tables:
        raise StarContractError(f"no non-empty tables collected from: {input_dir}")
    return tables


# ---------------------------------------------------------------------------
# Fusion logic (source algorithm)
# ---------------------------------------------------------------------------


def ensure_source_type_column(df: pd.DataFrame, source_type: str) -> pd.DataFrame:
    """Preserve non-null source labels; fill nulls/absent column with ``source_type``."""
    df = df.copy()
    if "rlnSourceType" not in df.columns:
        df["rlnSourceType"] = source_type
    else:
        mask = _missing_mask(df["rlnSourceType"])
        if mask.any():
            df.loc[mask, "rlnSourceType"] = source_type
    return df


def split_sta_spa_by_group(
    sta_df: pd.DataFrame,
    spa_df: pd.DataFrame,
    group_key: str,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
    """Split each route by exact group-key string."""
    sta_groups: Dict[str, pd.DataFrame] = {}
    spa_groups: Dict[str, pd.DataFrame] = {}

    if group_key in sta_df.columns:
        if _missing_mask(sta_df[group_key]).any():
            raise StarContractError(f"STA: {group_key} contains a missing value; grouping would drop rows")
        for key, sub in sta_df.groupby(group_key):
            sta_groups[str(key)] = sub.copy()
    else:
        if not sta_df.empty:
            sta_groups["__ALL__"] = sta_df.copy()

    if group_key in spa_df.columns:
        if _missing_mask(spa_df[group_key]).any():
            raise StarContractError(f"SPA: {group_key} contains a missing value; grouping would drop rows")
        for key, sub in spa_df.groupby(group_key):
            spa_groups[str(key)] = sub.copy()
    else:
        if not spa_df.empty:
            spa_groups["__ALL__"] = spa_df.copy()

    return sta_groups, spa_groups


def compute_nearest_distances(
    spa_xy: np.ndarray,
    sta_xy: np.ndarray,
) -> np.ndarray:
    """Distance from each SPA point to its nearest STA point in XY."""
    if spa_xy.size == 0 or sta_xy.size == 0:
        return np.full(spa_xy.shape[0], np.inf, dtype=float)

    diff = spa_xy[:, None, :] - sta_xy[None, :, :]
    dists = np.sqrt(np.sum(diff ** 2, axis=2))
    return dists.min(axis=1)


@dataclass
class Tube:
    """Container for one helical tube."""

    tube_id: int
    source: str
    df: pd.DataFrame
    n_particles: int
    p_start: np.ndarray
    p_end: np.ndarray
    direction: np.ndarray
    index_list: List[int]


def _fit_tube_geometry(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate endpoints by sorting on Y then X (source geometry)."""
    if not {"rlnCoordinateX", "rlnCoordinateY"}.issubset(df.columns):
        raise StarContractError("Missing coordinate columns for tube geometry.")

    sub = df.sort_values(["rlnCoordinateY", "rlnCoordinateX"])
    p_start = sub[["rlnCoordinateX", "rlnCoordinateY"]].iloc[0].to_numpy(float)
    p_end = sub[["rlnCoordinateX", "rlnCoordinateY"]].iloc[-1].to_numpy(float)

    vec = p_end - p_start
    norm = np.linalg.norm(vec)
    if norm == 0.0:
        direction = np.array([1.0, 0.0], dtype=float)
    else:
        direction = vec / norm

    return p_start, p_end, direction


def build_tubes_from_df(
    df: pd.DataFrame,
    source: str,
    id_col: str = "rlnHelicalTubeID",
) -> Dict[int, Tube]:
    """Build Tube objects grouped by integer tube ID."""
    tubes: Dict[int, Tube] = {}
    if id_col not in df.columns:
        return tubes

    for tid, sub in df.groupby(id_col):
        idx_list = sub.index.tolist()
        sub_copy = sub.copy()
        p_start, p_end, direction = _fit_tube_geometry(sub_copy)
        tubes[int(tid)] = Tube(
            tube_id=int(tid),
            source=source,
            df=sub_copy,
            n_particles=len(sub_copy),
            p_start=p_start,
            p_end=p_end,
            direction=direction,
            index_list=idx_list,
        )
    return tubes


def _distance_point_to_line_segment_extension(
    point: np.ndarray,
    line_start: np.ndarray,
    line_end: np.ndarray,
) -> float:
    """Perpendicular distance from a point to the infinite line through two points."""
    seg = line_end - line_start
    seg_norm = np.linalg.norm(seg)
    if seg_norm == 0.0:
        return float(np.linalg.norm(point - line_start))

    seg_unit = seg / seg_norm
    v = point - line_start
    proj_len = np.dot(v, seg_unit)
    proj_vec = proj_len * seg_unit
    perp_vec = v - proj_vec
    return float(np.linalg.norm(perp_vec))


def _tube_orientation_angle(t1: Tube, t2: Tube) -> float:
    """Angle in radians between two tube directions (0..pi)."""
    dot = float(np.clip(np.dot(t1.direction, t2.direction), -1.0, 1.0))
    return float(np.arccos(dot))


def can_extend_tube(
    base: Tube,
    candidate: Tube,
    max_dist: float,
    max_angle_rad: float,
    max_midpoint_dist: Optional[float] = None,
) -> bool:
    """Decide whether ``candidate`` can extend ``base`` (source rule)."""
    angle = _tube_orientation_angle(base, candidate)
    if angle > max_angle_rad:
        return False

    d1 = _distance_point_to_line_segment_extension(
        candidate.p_start, base.p_start, base.p_end
    )
    d2 = _distance_point_to_line_segment_extension(
        candidate.p_end, base.p_start, base.p_end
    )
    if (d1 > max_dist) and (d2 > max_dist):
        return False

    if max_midpoint_dist is not None and max_midpoint_dist > 0.0:
        base_mid = 0.5 * (base.p_start + base.p_end)
        cand_mid = 0.5 * (candidate.p_start + candidate.p_end)
        mid_dist = float(np.linalg.norm(cand_mid - base_mid))
        if mid_dist > max_midpoint_dist:
            return False
    return True


def extend_tubes_spa_only(
    spa_df: pd.DataFrame,
    params: MergeParams,
    id_col: str = "rlnHelicalTubeID",
) -> pd.DataFrame:
    """Merge SPA tubes that are geometric extensions of each other (source rule)."""
    if spa_df.empty or id_col not in spa_df.columns:
        return spa_df

    spa_df = spa_df.copy()
    tubes = build_tubes_from_df(spa_df, source="SPA", id_col=id_col)
    if not tubes:
        return spa_df

    angle_th = np.deg2rad(params.extension_max_angle_deg)
    sorted_ids = sorted(tubes.keys(), key=lambda k: tubes[k].n_particles, reverse=True)
    id_map: Dict[int, int] = {tid: tid for tid in sorted_ids}

    for i, base_id in enumerate(sorted_ids):
        base_tube = tubes[base_id]
        for cand_id in sorted_ids[i + 1:]:
            if id_map[cand_id] != cand_id:
                continue
            cand_tube = tubes[cand_id]
            if can_extend_tube(
                base_tube,
                cand_tube,
                max_dist=params.extension_max_distance,
                max_angle_rad=angle_th,
                max_midpoint_dist=params.midpoint_distance_threshold,
            ):
                id_map[cand_id] = base_id

    spa_df[id_col] = spa_df[id_col].astype(int).map(lambda x: id_map.get(int(x), int(x)))
    return spa_df


def extend_tubes_sta_spa(
    sta_df: pd.DataFrame,
    spa_df: pd.DataFrame,
    params: MergeParams,
    id_col: str = "rlnHelicalTubeID",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """STA-SPA extension plus SPA-only renumbering (source algorithm).

    Note: this intentionally preserves one source quirk.  A SPA tube whose
    matched STA tube has the same numeric ID is treated as SPA-only because the
    source tests ``mapped_id == original_id`` without also testing membership in
    the STA ID set.  Fixing that would change tube numbering; it is documented
    as an unresolved edge instead of being silently "corrected".
    """
    if sta_df.empty and spa_df.empty:
        return sta_df, spa_df

    sta_df = sta_df.copy()
    spa_df = spa_df.copy()

    if spa_df.empty or id_col not in spa_df.columns:
        return sta_df, spa_df

    angle_th = np.deg2rad(params.extension_max_angle_deg)

    orig_id_col = f"_orig_{id_col}"
    spa_df[orig_id_col] = spa_df[id_col].astype(int)

    sta_tubes = build_tubes_from_df(sta_df, source="STA", id_col=id_col)
    spa_tubes = build_tubes_from_df(spa_df, source="SPA", id_col=orig_id_col)

    spa_id_map: Dict[int, int] = {tid: tid for tid in spa_tubes.keys()}

    for spa_id, spa_tube in spa_tubes.items():
        best_sta_id: Optional[int] = None
        best_sta_len = -1

        for sta_id, sta_tube in sta_tubes.items():
            if can_extend_tube(
                sta_tube,
                spa_tube,
                max_dist=params.extension_max_distance,
                max_angle_rad=angle_th,
                max_midpoint_dist=params.midpoint_distance_threshold,
            ):
                if sta_tube.n_particles > best_sta_len:
                    best_sta_len = sta_tube.n_particles
                    best_sta_id = sta_id

        if best_sta_id is not None:
            spa_id_map[spa_id] = best_sta_id

    spa_df[id_col] = spa_df[orig_id_col].astype(int).map(
        lambda x: spa_id_map.get(int(x), int(x))
    )

    sta_ids = set(sta_df[id_col].astype(int).tolist()) if id_col in sta_df.columns else set()
    max_sta_id = max(sta_ids) if sta_ids else 0

    spa_original_ids = set(spa_tubes.keys())
    spa_only_original_ids = [
        tid for tid in spa_original_ids if spa_id_map.get(tid, tid) == tid
    ]

    if spa_only_original_ids:
        spa_only_index: List[int] = []
        for tid in spa_only_original_ids:
            spa_only_index.extend(spa_tubes[tid].index_list)

        spa_rest = spa_df.loc[spa_only_index].copy()
        spa_rest = extend_tubes_spa_only(spa_rest, params=params, id_col=id_col)
        merged_tubes = build_tubes_from_df(spa_rest, source="SPA", id_col=id_col)

        new_id_map: Dict[int, int] = {}
        next_id = max_sta_id + 1
        for old_tid in sorted(merged_tubes.keys()):
            new_id_map[old_tid] = next_id
            next_id += 1

        spa_rest[id_col] = spa_rest[id_col].astype(int).map(
            lambda x: new_id_map.get(int(x), int(x))
        )
        spa_df.loc[spa_rest.index, id_col] = spa_rest[id_col]

    spa_df.drop(columns=[orig_id_col], inplace=True)
    return sta_df, spa_df


def extend_helical_tubes_for_group(
    sta_sub: Optional[pd.DataFrame],
    spa_sub: Optional[pd.DataFrame],
    params: MergeParams,
    id_col: str = "rlnHelicalTubeID",
) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """Dispatch SPA-only vs STA+SPA extension for one group."""
    has_sta = sta_sub is not None and not sta_sub.empty
    has_spa = spa_sub is not None and not spa_sub.empty

    if not has_sta and not has_spa:
        return sta_sub, spa_sub

    if has_sta and not has_spa:
        return sta_sub.copy(), spa_sub

    if has_spa and not has_sta:
        spa_extended = extend_tubes_spa_only(
            spa_df=spa_sub.copy(), params=params, id_col=id_col
        )
        return sta_sub, spa_extended

    sta_ext, spa_ext = extend_tubes_sta_spa(
        sta_df=sta_sub.copy(), spa_df=spa_sub.copy(), params=params, id_col=id_col
    )
    return sta_ext, spa_ext


def fuse_sta_spa_per_group(
    sta_sub: Optional[pd.DataFrame],
    spa_sub: Optional[pd.DataFrame],
    params: MergeParams,
) -> List[pd.DataFrame]:
    """Fuse one group: keep all STA; keep SPA strictly farther than near_radius."""
    result: List[pd.DataFrame] = []

    has_sta = sta_sub is not None and not sta_sub.empty
    has_spa = spa_sub is not None and not spa_sub.empty

    if not has_sta and not has_spa:
        return result

    sta_sub, spa_sub = extend_helical_tubes_for_group(
        sta_sub=sta_sub, spa_sub=spa_sub, params=params, id_col="rlnHelicalTubeID"
    )

    has_sta = sta_sub is not None and not sta_sub.empty
    has_spa = spa_sub is not None and not spa_sub.empty

    if has_sta:
        sta_sub = sta_sub.copy()
        sta_sub["rlnAreaID"] = sta_sub.get("rlnAreaID", -1)
    if has_spa:
        spa_sub = spa_sub.copy()
        spa_sub["rlnAreaID"] = -1

    if has_sta and not has_spa:
        result.append(ensure_source_type_column(sta_sub, "STA"))
        return result

    if has_spa and not has_sta:
        result.append(ensure_source_type_column(spa_sub, "SPA_only"))
        return result

    sta_keep = ensure_source_type_column(sta_sub, "STA")
    result.append(sta_keep)

    if not {"rlnCoordinateX", "rlnCoordinateY"}.issubset(spa_sub.columns):
        raise StarContractError("SPA subset missing coordinate columns")
    if not {"rlnCoordinateX", "rlnCoordinateY"}.issubset(sta_sub.columns):
        raise StarContractError("STA subset missing coordinate columns")

    spa_xy = spa_sub[["rlnCoordinateX", "rlnCoordinateY"]].to_numpy(float)
    sta_xy = sta_sub[["rlnCoordinateX", "rlnCoordinateY"]].to_numpy(float)
    if not np.all(np.isfinite(spa_xy)) or not np.all(np.isfinite(sta_xy)):
        raise StarContractError("non-finite coordinates in STA/SPA subset")

    min_dists = compute_nearest_distances(spa_xy, sta_xy)
    mask_far = min_dists > params.near_radius
    if mask_far.any():
        spa_extra = spa_sub.loc[mask_far].copy()
        result.append(ensure_source_type_column(spa_extra, "SPA_extra"))

    return result


def sanitize_group_key_for_filename(key: str) -> str:
    """Sanitize a group key for a portable per-image filename."""
    out = (
        key.replace("/", "_")
        .replace("\\", "_")
        .replace(" ", "_")
        .replace(":", "_")
    )
    # Extra portability: characters invalid on Windows would otherwise make the
    # per-image write fail after earlier groups were already written.
    for ch in '*?<>|"':
        out = out.replace(ch, "_")
    return out


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def combine_spa_sta(
    sta_dir: Optional[str],
    spa_dir: Optional[str],
    out_dir: str,
    params: MergeParams,
    per_image: bool = True,
    per_image_subdir: str = "per_image",
    per_image_prefix: str = "Particles_",
    per_image_suffix: str = ".star",
    combined_name: str = "combined_sta_spa.star",
    allow_optics_drop: bool = False,
    verbose: bool = False,
    exclude_pattern: str = "combined_*.star",
) -> dict:
    """Load, group, fuse, preflight, and write the merged outputs."""
    sta_tables = (
        collect_non_empty_stars(
            sta_dir, "*.star", exclude_pattern=exclude_pattern,
            allow_optics_drop=allow_optics_drop, verbose=verbose,
        )
        if sta_dir is not None else []
    )
    spa_tables = (
        collect_non_empty_stars(
            spa_dir, "*.star", exclude_pattern=exclude_pattern,
            allow_optics_drop=allow_optics_drop, verbose=verbose,
        )
        if spa_dir is not None else []
    )

    sta_df = (
        pd.concat([df for _, df in sta_tables], ignore_index=True)
        if sta_tables else pd.DataFrame()
    )
    spa_df = (
        pd.concat([df for _, df in spa_tables], ignore_index=True)
        if spa_tables else pd.DataFrame()
    )
    print(f"Total STA particles loaded: {len(sta_df)}")
    print(f"Total SPA particles loaded: {len(spa_df)}")

    if sta_df.empty and spa_df.empty:
        raise StarContractError("no STA or SPA particles available, nothing to combine")

    sta_groups, spa_groups = split_sta_spa_by_group(sta_df, spa_df, params.group_key)
    all_keys = sorted(set(sta_groups.keys()) | set(spa_groups.keys()))
    print(f"Number of groups to fuse: {len(all_keys)} (by {params.group_key} or fallback key)")

    per_image_dir = os.path.join(out_dir, per_image_subdir)
    combined_path = os.path.join(out_dir, combined_name)

    # Preflight every target (including sanitized-name collisions).
    targets: Dict[str, str] = {}
    if per_image:
        for gkey in all_keys:
            safe_key = sanitize_group_key_for_filename(gkey)
            target = os.path.join(per_image_dir, f"{per_image_prefix}{safe_key}{per_image_suffix}")
            if target in targets:
                raise StarContractError(
                    "per-image filename collision after sanitization: "
                    f"{targets[target]!r} and {gkey!r} both map to {target!r}"
                )
            targets[target] = gkey
        if combined_path in targets:
            raise StarContractError(
                f"combined output collides with per-image output: {combined_path}"
            )

    existing = [p for p in list(targets) + [combined_path] if os.path.exists(p)]
    if existing:
        raise FileExistsError(
            "refusing to overwrite existing output(s):\n  " + "\n  ".join(existing)
        )

    if per_image:
        os.makedirs(per_image_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    fused_list: List[pd.DataFrame] = []
    written_per_image = 0

    for gkey in all_keys:
        sta_sub = sta_groups.get(gkey)
        spa_sub = spa_groups.get(gkey)

        if verbose:
            print(
                f"  Fusing group: {gkey} "
                f"(STA_N={0 if sta_sub is None else len(sta_sub)}, "
                f"SPA_N={0 if spa_sub is None else len(spa_sub)})"
            )

        fused_sub_list = fuse_sta_spa_per_group(sta_sub=sta_sub, spa_sub=spa_sub, params=params)
        if not fused_sub_list:
            continue

        group_df = pd.concat(fused_sub_list, ignore_index=True)
        fused_list.append(group_df)

        if per_image:
            target = os.path.join(
                per_image_dir,
                f"{per_image_prefix}{sanitize_group_key_for_filename(gkey)}{per_image_suffix}",
            )
            write_star_new(group_df, target)
            written_per_image += 1
            if verbose:
                print(f"    Wrote per-image star: {target}, N={len(group_df)}")

    if not fused_list:
        raise StarContractError("no fused groups generated, nothing will be written")

    df_all = pd.concat(fused_list, ignore_index=True)
    write_star_new(df_all, combined_path)

    source_counts = (
        {str(k): int(v) for k, v in df_all["rlnSourceType"].value_counts().items()}
        if "rlnSourceType" in df_all.columns else {}
    )
    summary = {
        "sta_input_rows": int(len(sta_df)),
        "spa_input_rows": int(len(spa_df)),
        "groups": len(all_keys),
        "per_image_files": written_per_image,
        "combined_rows": int(len(df_all)),
        "source_counts": source_counts,
        "combined_path": combined_path,
    }
    print(f"Total particles after SPA+STA fusion: {len(df_all)}")
    print(f"Source type counts: {source_counts}")
    print(f"Combined SPA+STA star written to: {combined_path}")
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="03_combine_sta_spa.py",
        description=(
            "MIX-03 port: fuse STA and SPA particle tables per exact "
            "rlnMicrographName group, extend helical tubes, remove SPA particles "
            "within --near-radius of any STA particle, and write per-image plus "
            "combined STAR files."
        ),
        epilog=(
            "Defaults are the frozen source-run thresholds; they are not a claim "
            "of the paper-final particle selection. --near-radius is in the input "
            "STAR coordinate units, not Angstrom. The script never overwrites an "
            "existing output."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--sta-dir", help="directory of STA particle STAR files")
    parser.add_argument("--spa-dir", help="directory of SPA particle STAR files")
    parser.add_argument("--out-dir", required=True, help="output directory for merged STAR files")
    parser.add_argument("--group-key", default=MergeParams.group_key,
                        help="exact column used to group particles per micrograph")
    parser.add_argument("--near-radius", type=float, default=MergeParams.near_radius,
                        help="SPA is removed when its nearest STA distance is <= this value")
    parser.add_argument("--extension-max-distance", type=float,
                        default=MergeParams.extension_max_distance,
                        help="maximum endpoint-to-line distance for tube extension")
    parser.add_argument("--extension-max-angle", type=float,
                        default=MergeParams.extension_max_angle_deg,
                        help="maximum tube-direction difference for extension (degrees)")
    parser.add_argument("--midpoint-distance", type=float,
                        default=MergeParams.midpoint_distance_threshold,
                        help="maximum tube-midpoint distance for extension")
    parser.add_argument("--no-per-image", dest="per_image", action="store_false",
                        default=argparse.SUPPRESS, help="write only the combined STAR file")
    parser.add_argument("--per-image-subdir", default="per_image",
                        help="subdirectory for per-image STAR files")
    parser.add_argument("--per-image-prefix", default="Particles_",
                        help="prefix for per-image STAR filenames")
    parser.add_argument("--per-image-suffix", default=".star",
                        help="suffix for per-image STAR filenames")
    parser.add_argument("--combined-name", default="combined_sta_spa.star",
                        help="filename for the combined STAR output")
    parser.add_argument("--allow-optics-drop", action="store_true",
                        help="permit reading a multi-table STAR and discarding its optics table")
    parser.add_argument("--exclude-pattern", default="combined_*.star",
                        help="skip files whose basename matches this glob (prevents "
                             "double-counting a combined 01/02 output); empty disables")
    parser.add_argument("--verbose", action="store_true", help="print per-group progress")
    return parser


def _validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.sta_dir is None and args.spa_dir is None:
        parser.error("at least one of --sta-dir or --spa-dir is required")
    for name, d in (("--sta-dir", args.sta_dir), ("--spa-dir", args.spa_dir)):
        if d is not None and not os.path.isdir(d):
            parser.error(f"{name} does not exist: {d}")
    if os.path.exists(args.out_dir) and not os.path.isdir(args.out_dir):
        parser.error(f"--out-dir is not a directory: {args.out_dir}")
    if args.near_radius < 0:
        parser.error("--near-radius must be >= 0")
    if args.extension_max_distance < 0 or args.midpoint_distance < 0:
        parser.error("--extension-max-distance and --midpoint-distance must be >= 0")
    if not (0 <= args.extension_max_angle <= 180):
        parser.error("--extension-max-angle must be in [0, 180]")
    for name in ("--per-image-subdir", "--combined-name"):
        value = getattr(args, name.lstrip("-").replace("-", "_"))
        if os.path.isabs(value) or ".." in value.split(os.sep):
            parser.error(f"{name} must be a relative path without '..'")
    if os.path.isabs(args.per_image_prefix) or os.sep in args.per_image_prefix:
        parser.error("--per-image-prefix must be a plain filename prefix")
    if os.path.isabs(args.per_image_suffix) or os.sep in args.per_image_suffix:
        parser.error("--per-image-suffix must be a plain filename suffix")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(args, parser)

    params = MergeParams(
        group_key=args.group_key,
        near_radius=args.near_radius,
        extension_max_distance=args.extension_max_distance,
        extension_max_angle_deg=args.extension_max_angle,
        midpoint_distance_threshold=args.midpoint_distance,
    )

    try:
        combine_spa_sta(
            sta_dir=args.sta_dir,
            spa_dir=args.spa_dir,
            out_dir=args.out_dir,
            params=params,
            per_image=getattr(args, "per_image", True),
            per_image_subdir=args.per_image_subdir,
            per_image_prefix=args.per_image_prefix,
            per_image_suffix=args.per_image_suffix,
            combined_name=args.combined_name,
            allow_optics_drop=args.allow_optics_drop,
            verbose=args.verbose,
            exclude_pattern=args.exclude_pattern,
        )
    except FileExistsError as exc:
        print(f"Refusing to overwrite: {exc}", file=sys.stderr)
        return 2
    except StarContractError as exc:
        print(f"Input contract error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
