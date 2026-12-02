#!/usr/bin/env python3
"""Port candidate: SPA-source tubular preprocessing for the STA+SPA merge (MIX-02).

This is a behavior-preserving port of ``PreprocessSPAdata_v3.py`` from
``BB_EMDataProcess/BB_concat_STASPA`` (SHA-256
``D349CF6AD3A5EC56AC94B028CC738F00ED390C06C99A5793936CB2B1A8EEC48F``).

What it does
------------
For every SPA STAR file in ``--input-dir`` it optionally groups particles by
``rlnMicrographName`` and then, per group:

1. clusters particles in XY with DBSCAN;
2. estimates a principal axis per cluster with PCA;
3. builds a loose tubular core using radial distance, an optional relative
   radius tightening, an optional axis z-score cut, minimum length/density,
   an optional global angle-spread test, and local direction consistency;
4. assigns a pseudo ``rlnHelicalTubeID`` (starting at 1 per group);
5. refines each tube (angle z-score outliers and a strict two-particle test);
6. writes rows that survive as ``rlnSourceType = SPA_tubular`` and sets
   ``rlnCoordinateZ`` to the configured dummy value (source default 0.0).

Outputs are ``<out>/<input-basename>_filtered.star`` plus an optional
``--combine`` file.

Provenance and scale
--------------------
The production run used 4,058 input files / 247,992 particle rows and wrote
4,058 ``*_filtered.star`` files / 157,304 rows.  The downstream merge then
retained 110,855 SPA rows after removing SPA particles within 15 coordinate
units of an STA particle.  Thus:

* 247,992 = full SPA input to this script;
* 157,304 = full output of this script (the tubular-filtered set);
* 110,855 = SPA subset surviving the later merge, **not** this script's output.

The frozen path/default configuration in the source points at one saved
SPA batch only and does not by itself establish the paper-final selection.
Pass real directories explicitly.

Contract notes
--------------
* No overwrite: targets are preflighted; existing outputs abort before any
  write.  Writes are committed without replacement.
* Multi-table STAR files (RELION 3.1 ``particles`` + ``optics``) are rejected
  by default; ``--allow-optics-drop`` is an explicit opt-in.
* All thresholds are expressed in the input STAR's coordinate units (pixels
  at that STAR's binning).  The script does not rescale between binnings.
* Importing this module has no side effects; scikit-learn is imported lazily
  only when a table is actually processed.
* Defaults are the frozen source-run values, not a claim of the paper-final
  particle selection.

Tested with Python 3.11 and starfile 0.5.x.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import uuid
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import starfile

__version__ = "1.0.0"
SOURCE_SHA256 = "D349CF6AD3A5EC56AC94B028CC738F00ED390C06C99A5793936CB2B1A8EEC48F"


class StarContractError(RuntimeError):
    """Raised when an input STAR violates the documented contract."""


@dataclass(frozen=True)
class SpaParams:
    """Frozen source-run thresholds; not a paper-final selection claim."""

    dbscan_eps: float = 80.0
    dbscan_min_samples: int = 2
    apply_tube_geometric_filter: bool = True
    tube_max_rmsd_to_axis: float = 80.0
    tube_min_length_along_axis: float = 5.0
    apply_tube_angle_filter: bool = False
    tube_max_angle_std_deg: float = 100.0
    min_points_per_cluster: int = 2
    min_points_per_pixel: float = 0.01
    core_rmsd_factor: float = 5.0
    axis_zscore_threshold: float = 10.0
    max_local_direction_angle_deg: float = 25.0
    angle_z_threshold_refine: float = 3.0
    strict_two_point_min_len: float = 10.0
    strict_two_point_max_angle_diff: float = 20.0
    spa_z: float = 0.0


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


# ---------------------------------------------------------------------------
# Geometry / filtering (unchanged from the source)
# ---------------------------------------------------------------------------


def euler_to_2d_direction(
    angle_rot: Optional[np.ndarray],
    angle_tilt: Optional[np.ndarray],
    angle_psi: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    """Project the RELION-style particle z axis to the XY plane (source formula)."""
    if angle_tilt is None or angle_psi is None or angle_rot is None:
        return None

    rot = np.deg2rad(np.asarray(angle_rot, dtype=float))
    tilt = np.deg2rad(np.asarray(angle_tilt, dtype=float))
    psi = np.deg2rad(np.asarray(angle_psi, dtype=float))
    if not (rot.shape == tilt.shape == psi.shape):
        raise ValueError("angle_rot, angle_tilt and angle_psi must have the same shape")
    if rot.ndim != 1:
        raise ValueError("Euler angle arrays must be one-dimensional")

    v = np.array([0.0, 0.0, 1.0])
    dirs = np.zeros((len(rot), 2), dtype=float)

    for i in range(len(rot)):
        cr, sr = np.cos(rot[i]), np.sin(rot[i])
        ct, st = np.cos(tilt[i]), np.sin(tilt[i])
        cp, sp = np.cos(psi[i]), np.sin(psi[i])

        # Z(psi) * Y(tilt) * Z(rot) convention, as in the source.
        Rz_rot = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]])
        Ry_tilt = np.array([[ct, 0.0, st], [0.0, 1.0, 0.0], [-st, 0.0, ct]])
        Rz_psi = np.array([[cp, -sp, 0.0], [sp, cp, 0.0], [0.0, 0.0, 1.0]])

        R = Rz_psi @ Ry_tilt @ Rz_rot
        v_lab = R @ v

        vx, vy = v_lab[0], v_lab[1]
        norm = np.hypot(vx, vy)
        if norm == 0.0:
            dirs[i] = [0.0, 0.0]
        else:
            dirs[i] = [vx / norm, vy / norm]

    norms = np.linalg.norm(dirs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    dirs /= norms
    return dirs


def filter_by_local_direction_consistency(
    xy: np.ndarray,
    main_axis_coord: np.ndarray,
    axis_core_mask: np.ndarray,
    dir_vecs: Optional[np.ndarray],
    max_angle_deg: float = 25.0,
) -> np.ndarray:
    """Keep points whose neighbor-segment direction is close to their Euler direction."""
    if dir_vecs is None:
        return axis_core_mask

    idx = np.where(axis_core_mask)[0]
    if idx.size < 2:
        return axis_core_mask

    order = np.argsort(main_axis_coord[idx])
    idx_sorted = idx[order]

    xy_core = xy[idx_sorted]
    dir_core = dir_vecs[idx_sorted]

    seg_vecs = xy_core[1:] - xy_core[:-1]
    seg_norms = np.linalg.norm(seg_vecs, axis=1, keepdims=True)
    seg_norms[seg_norms == 0] = 1.0
    seg_unit = seg_vecs / seg_norms

    dir_for_seg = dir_core[1:]

    dot = np.sum(seg_unit * dir_for_seg, axis=1)
    dot = np.clip(dot, -1.0, 1.0)
    angles = np.rad2deg(np.arccos(dot))

    good_seg = angles <= max_angle_deg

    local_mask = np.zeros_like(axis_core_mask, dtype=bool)
    good_indices = set()
    for k, is_good in enumerate(good_seg):
        if not is_good:
            continue
        good_indices.add(idx_sorted[k])
        good_indices.add(idx_sorted[k + 1])

    if not good_indices:
        return axis_core_mask

    good_indices = np.array(sorted(good_indices), dtype=int)
    local_mask[good_indices] = True
    return axis_core_mask & local_mask


def _pca_axis(xy_centered: np.ndarray):
    from sklearn.decomposition import PCA

    pca = PCA(n_components=2)
    pca.fit(xy_centered)
    return pca


def extract_tubular_core_loose(
    xy: np.ndarray,
    angle_rot: Optional[np.ndarray],
    angle_tilt: Optional[np.ndarray],
    angle_psi: Optional[np.ndarray],
    params: SpaParams,
) -> np.ndarray:
    """Loose tubular-core extraction inside one DBSCAN cluster (source logic)."""
    n = xy.shape[0]
    if n < params.min_points_per_cluster:
        return np.zeros(n, dtype=bool)

    xy_centered = xy - xy.mean(axis=0, keepdims=True)
    pca = _pca_axis(xy_centered)
    proj = pca.transform(xy_centered)
    main_axis_coord = proj[:, 0]

    recon = np.outer(main_axis_coord, pca.components_[0])
    dists = np.sqrt(np.sum((xy_centered - recon) ** 2, axis=1))

    if params.apply_tube_geometric_filter:
        core_mask = dists <= params.tube_max_rmsd_to_axis
        if core_mask.sum() < params.min_points_per_cluster:
            return np.zeros(n, dtype=bool)

        core_dists = dists[core_mask]
        median_dist = float(np.median(core_dists))
        tight_radius = params.core_rmsd_factor * median_dist
        tight_core_mask = core_mask.copy()
        tight_core_mask[core_mask] = core_dists <= tight_radius

        if tight_core_mask.sum() < params.min_points_per_cluster:
            return np.zeros(n, dtype=bool)

        axis_vals_core = main_axis_coord[tight_core_mask]
        axis_mean = float(axis_vals_core.mean())
        axis_std = float(axis_vals_core.std()) if axis_vals_core.size > 1 else 0.0

        axis_core_mask = tight_core_mask.copy()
        if axis_std > 0.0:
            zscores = (main_axis_coord - axis_mean) / axis_std
            axis_core_mask &= np.abs(zscores) <= params.axis_zscore_threshold

        if axis_core_mask.sum() < params.min_points_per_cluster:
            return np.zeros(n, dtype=bool)

        axis_vals_final = main_axis_coord[axis_core_mask]
        length = float(axis_vals_final.max() - axis_vals_final.min())
        if length < params.tube_min_length_along_axis:
            return np.zeros(n, dtype=bool)

        n_core_points = int(axis_core_mask.sum())
        if length > 0:
            density = n_core_points / length
            if density < params.min_points_per_pixel:
                return np.zeros(n, dtype=bool)
    else:
        axis_core_mask = np.ones(n, dtype=bool)

    if params.apply_tube_angle_filter:
        angle_masks = []
        if angle_tilt is not None:
            angle_masks.append(("tilt", angle_tilt))
        if angle_psi is not None:
            angle_masks.append(("psi", angle_psi))
        if angle_rot is not None:
            angle_masks.append(("rot", angle_rot))

        if angle_masks:
            for _, arr in angle_masks:
                a_core = arr[axis_core_mask]
                a_valid = a_core[~np.isnan(a_core)]
                if a_valid.size >= 3 and float(np.nanstd(a_valid)) > params.tube_max_angle_std_deg:
                    return np.zeros(n, dtype=bool)

    dir_vecs = euler_to_2d_direction(angle_rot, angle_tilt, angle_psi)
    final_mask = filter_by_local_direction_consistency(
        xy=xy,
        main_axis_coord=main_axis_coord,
        axis_core_mask=axis_core_mask,
        dir_vecs=dir_vecs,
        max_angle_deg=params.max_local_direction_angle_deg,
    )

    if final_mask.sum() < params.min_points_per_cluster:
        return np.zeros(n, dtype=bool)
    return final_mask


def refine_tube_core(sub_tube: pd.DataFrame, params: SpaParams) -> pd.DataFrame:
    """Remove angle outliers and apply the strict two-particle test (source logic)."""
    if len(sub_tube) < params.min_points_per_cluster:
        return sub_tube.iloc[0:0]

    df = sub_tube.copy()

    angle_cols = []
    if "rlnAngleTilt" in df.columns:
        angle_cols.append("rlnAngleTilt")
    if "rlnAnglePsi" in df.columns:
        angle_cols.append("rlnAnglePsi")
    if "rlnAngleRot" in df.columns:
        angle_cols.append("rlnAngleRot")

    if angle_cols:
        mask_keep = np.ones(len(df), dtype=bool)
        for col in angle_cols:
            arr = df[col].to_numpy(float)
            valid = ~np.isnan(arr)
            if valid.sum() < 3:
                continue
            mean = float(np.nanmean(arr[valid]))
            std = float(np.nanstd(arr[valid]))
            if std == 0.0:
                continue
            z = (arr - mean) / std
            mask_keep &= ~(np.abs(z) > params.angle_z_threshold_refine)

        df = df.loc[mask_keep]

    if len(df) < params.min_points_per_cluster:
        return df.iloc[0:0]

    if len(df) == 2:
        xy = df[["rlnCoordinateX", "rlnCoordinateY"]].to_numpy(float)
        dist = float(np.linalg.norm(xy[1] - xy[0]))
        if dist < params.strict_two_point_min_len:
            return df.iloc[0:0]

        if "rlnAnglePsi" in df.columns:
            ang = df["rlnAnglePsi"].to_numpy(float)
        elif "rlnAngleTilt" in df.columns:
            ang = df["rlnAngleTilt"].to_numpy(float)
        else:
            return df.iloc[0:0]

        diff = float(np.abs(ang[1] - ang[0]))
        diff = min(diff, 360.0 - diff)
        if diff > params.strict_two_point_max_angle_diff:
            return df.iloc[0:0]

    return df


def _require_finite_xy(df: pd.DataFrame, label: str) -> np.ndarray:
    missing = [c for c in ("rlnCoordinateX", "rlnCoordinateY") if c not in df.columns]
    if missing:
        raise StarContractError(f"{label}: missing coordinate columns {missing}")
    try:
        xy = df[["rlnCoordinateX", "rlnCoordinateY"]].to_numpy(float)
    except (TypeError, ValueError) as exc:
        raise StarContractError(
            f"{label}: rlnCoordinateX/Y is not numeric or contains a missing token"
        ) from exc
    if not np.all(np.isfinite(xy)):
        raise StarContractError(f"{label}: rlnCoordinateX/Y contains NaN or infinite values")
    return xy


def _missing_mask(series: pd.Series) -> pd.Series:
    """Treat true NaN and STAR-file missing tokens (``<NA>``, ``nan``) as missing."""
    text = series.astype(str).str.strip().str.lower()
    return series.isna() | text.isin({"<na>", "nan", "none", ""})


def preprocess_spa_per_dataframe(
    df_spa: pd.DataFrame,
    params: SpaParams,
) -> pd.DataFrame:
    """Cluster/filter one SPA particle table (typically one micrograph)."""
    df_spa = df_spa.copy()
    if len(df_spa) == 0:
        return df_spa
    coords = _require_finite_xy(df_spa, "SPA table")

    from sklearn.cluster import DBSCAN

    clustering = DBSCAN(eps=params.dbscan_eps, min_samples=params.dbscan_min_samples).fit(coords)
    labels = clustering.labels_
    df_spa["__cluster_id__"] = labels

    df_spa["rlnHelicalTubeID"] = np.nan
    df_spa["rlnBadSPAFlag"] = True

    next_tube_id = 1

    for cid in sorted(set(labels)):
        if cid == -1:
            continue

        mask_cluster = df_spa["__cluster_id__"] == cid
        sub = df_spa.loc[mask_cluster]
        if len(sub) < params.min_points_per_cluster:
            continue

        xy = sub[["rlnCoordinateX", "rlnCoordinateY"]].to_numpy(float)

        angle_rot = sub["rlnAngleRot"].to_numpy(float) if "rlnAngleRot" in sub.columns else None
        angle_tilt = sub["rlnAngleTilt"].to_numpy(float) if "rlnAngleTilt" in sub.columns else None
        angle_psi = sub["rlnAnglePsi"].to_numpy(float) if "rlnAnglePsi" in sub.columns else None

        core_mask_local = extract_tubular_core_loose(
            xy=xy,
            angle_rot=angle_rot,
            angle_tilt=angle_tilt,
            angle_psi=angle_psi,
            params=params,
        )

        if core_mask_local.sum() < params.min_points_per_cluster:
            continue

        core_index = sub.index[core_mask_local]
        df_spa.loc[core_index, "rlnHelicalTubeID"] = float(next_tube_id)
        df_spa.loc[core_index, "rlnBadSPAFlag"] = False

        next_tube_id += 1

    df_good = df_spa[~df_spa["rlnBadSPAFlag"]].copy()
    df_good["rlnSourceType"] = "SPA_tubular"
    df_good = df_good.drop(columns=["__cluster_id__", "rlnBadSPAFlag"])

    if "rlnHelicalTubeID" not in df_good.columns:
        return df_good

    refined_list: list[pd.DataFrame] = []
    for tube_id, sub_tube in df_good.groupby("rlnHelicalTubeID"):
        if pd.isna(tube_id):
            continue
        sub_refined = refine_tube_core(sub_tube, params)
        if len(sub_refined) >= params.min_points_per_cluster:
            refined_list.append(sub_refined)

    if not refined_list:
        return df_good.iloc[0:0]

    df_refined_all = pd.concat(refined_list, ignore_index=True)
    df_refined_all["rlnCoordinateZ"] = params.spa_z
    return df_refined_all


def preprocess_spa_for_one_star(
    input_star_path: str,
    output_star_path: str,
    params: SpaParams,
    allow_optics_drop: bool = False,
) -> None:
    """Load one SPA STAR, filter it, and write one ``*_filtered.star``."""
    print(f"Processing SPA star: {input_star_path}")
    df = load_star(input_star_path, allow_optics_drop=allow_optics_drop)
    if len(df) == 0:
        print("  input table is empty; skip writing")
        return

    out_list: list[pd.DataFrame] = []

    if "rlnMicrographName" in df.columns:
        if _missing_mask(df["rlnMicrographName"]).any():
            raise StarContractError(
                f"{input_star_path}: rlnMicrographName contains a missing value; "
                "grouping would drop rows"
            )
        for micro_name, sub in df.groupby("rlnMicrographName"):
            print(f"  micrograph: {micro_name}, N={len(sub)}")
            df_filtered = preprocess_spa_per_dataframe(sub, params)
            print(f"    kept {len(df_filtered)} particles after tubular filtering")
            out_list.append(df_filtered)
    else:
        print(f"  no rlnMicrographName column found, process whole table as single batch, N={len(df)}")
        df_filtered = preprocess_spa_per_dataframe(df, params)
        print(f"  kept {len(df_filtered)} particles after tubular filtering")
        out_list.append(df_filtered)

    if not out_list:
        print("  no SPA particles passed filtering; skip writing")
        return

    df_all = pd.concat(out_list, ignore_index=True)
    write_star_new(df_all, output_star_path)
    print(f"  filtered SPA written to: {output_star_path}")


def preprocess_spa_batch(
    input_dir: str,
    output_dir: str,
    pattern: str,
    params: SpaParams,
    allow_optics_drop: bool = False,
) -> list[str]:
    """Batch-process SPA STAR files; preflight all targets before writing."""
    in_files = sorted(glob.glob(os.path.join(input_dir, pattern)))
    if not in_files:
        raise FileNotFoundError(f"No SPA star files found in: {input_dir}")

    print(f"Found {len(in_files)} SPA star files in {input_dir}")

    targets: list[tuple[str, str]] = []
    for in_path in in_files:
        base = os.path.splitext(os.path.basename(in_path))[0]
        out_path = os.path.join(output_dir, base + "_filtered.star")
        targets.append((in_path, out_path))

    out_paths = [out for _, out in targets]
    duplicates = sorted({p for p in out_paths if out_paths.count(p) > 1})
    if duplicates:
        raise StarContractError(
            "duplicate output target(s):\n  " + "\n  ".join(duplicates)
        )

    existing = [out for out in out_paths if os.path.exists(out)]
    if existing:
        raise FileExistsError(
            "refusing to overwrite existing output(s):\n  " + "\n  ".join(existing)
        )

    os.makedirs(output_dir, exist_ok=True)

    written_paths: list[str] = []
    for in_path, out_path in targets:
        preprocess_spa_for_one_star(
            input_star_path=in_path,
            output_star_path=out_path,
            params=params,
            allow_optics_drop=allow_optics_drop,
        )
        if os.path.isfile(out_path):
            written_paths.append(out_path)

    print(f"Finished SPA batch preprocessing, {len(written_paths)} filtered files written.")
    return written_paths


def combine_filtered_spa(
    filtered_files: list[str],
    combined_output: str,
    allow_optics_drop: bool = False,
) -> Optional[str]:
    """Concatenate non-empty filtered SPA tables into one STAR."""
    if not filtered_files:
        print("No filtered SPA files to combine; skip combining.")
        return None

    print(f"Combining {len(filtered_files)} filtered SPA files...")

    df_list: list[pd.DataFrame] = []
    for path in filtered_files:
        df = load_star(path, allow_optics_drop=allow_optics_drop)
        if len(df) == 0 or getattr(df, "empty", False):
            print(f"  skip empty filtered SPA file: {path}")
            continue
        df_list.append(df)

    if not df_list:
        print("No non-empty filtered SPA DataFrames collected; skip writing combined file.")
        return None

    df_all = pd.concat(df_list, ignore_index=True)
    write_star_new(df_all, combined_output)
    print(f"Combined filtered SPA written to: {combined_output}")
    return combined_output


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="02_preprocess_spa.py",
        description=(
            "MIX-02 port: cluster SPA particles in XY, extract tubular cores, "
            "assign pseudo rlnHelicalTubeID values, and write SPA_tubular STAR files."
        ),
        epilog=(
            "Defaults are the frozen source-run thresholds; they are not a claim "
            "of the paper-final particle selection. All distances are in the "
            "coordinate units of the input STAR (pixels at that binning). The "
            "script never overwrites an existing output."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input-dir", required=True, help="directory of input SPA STAR files")
    parser.add_argument("--out-dir", required=True, help="output directory for *_filtered.star")
    parser.add_argument("--pattern", default="*.star", help="glob pattern for input STAR files")
    parser.add_argument("--combine", action="store_true", help="also concatenate non-empty filtered outputs")
    parser.add_argument("--combined-name", default="combined_filtered_spa.star",
                        help="filename for --combine output")
    parser.add_argument("--allow-optics-drop", action="store_true",
                        help="permit reading a multi-table STAR and discarding its optics table")
    parser.add_argument("--spa-z", type=float, default=SpaParams.spa_z,
                        help="dummy rlnCoordinateZ written to SPA rows")

    parser.add_argument("--dbscan-eps", type=float, default=SpaParams.dbscan_eps,
                        help="DBSCAN neighborhood radius in input coordinate units")
    parser.add_argument("--dbscan-min-samples", type=int, default=SpaParams.dbscan_min_samples,
                        help="DBSCAN minimum samples per cluster")
    parser.add_argument("--apply-tube-geometric-filter", dest="apply_tube_geometric_filter",
                        action="store_true", default=SpaParams.apply_tube_geometric_filter,
                        help="apply geometric tube-core filtering")
    parser.add_argument("--no-tube-geometric-filter", dest="apply_tube_geometric_filter",
                        action="store_false", default=argparse.SUPPRESS,
                        help="skip geometric tube-core filtering")
    parser.add_argument("--tube-max-rmsd", type=float, default=SpaParams.tube_max_rmsd_to_axis,
                        help="maximum radial distance to the PCA axis")
    parser.add_argument("--tube-min-length", type=float, default=SpaParams.tube_min_length_along_axis,
                        help="minimum length along the PCA axis")
    parser.add_argument("--apply-tube-angle-filter", dest="apply_tube_angle_filter",
                        action="store_true", default=SpaParams.apply_tube_angle_filter,
                        help="apply the global angle-spread filter")
    parser.add_argument("--no-tube-angle-filter", dest="apply_tube_angle_filter",
                        action="store_false", default=argparse.SUPPRESS,
                        help="skip the global angle-spread filter")
    parser.add_argument("--tube-max-angle-std", type=float, default=SpaParams.tube_max_angle_std_deg,
                        help="maximum global angle standard deviation in degrees")
    parser.add_argument("--min-points-per-cluster", type=int, default=SpaParams.min_points_per_cluster,
                        help="minimum points per accepted cluster/core/tube")
    parser.add_argument("--min-points-per-pixel", type=float, default=SpaParams.min_points_per_pixel,
                        help="minimum core density along the main axis")
    parser.add_argument("--core-rmsd-factor", type=float, default=SpaParams.core_rmsd_factor,
                        help="tight-core radius factor times the median core distance")
    parser.add_argument("--axis-zscore", type=float, default=SpaParams.axis_zscore_threshold,
                        help="maximum absolute z-score along the main axis")
    parser.add_argument("--max-local-direction-angle", type=float,
                        default=SpaParams.max_local_direction_angle_deg,
                        help="maximum local segment/direction angle in degrees")
    parser.add_argument("--angle-z-refine", type=float, default=SpaParams.angle_z_threshold_refine,
                        help="per-angle z-score threshold during tube refinement")
    parser.add_argument("--two-point-min-len", type=float, default=SpaParams.strict_two_point_min_len,
                        help="minimum XY distance for a two-particle tube")
    parser.add_argument("--two-point-max-angle-diff", type=float,
                        default=SpaParams.strict_two_point_max_angle_diff,
                        help="maximum circular angle difference for a two-particle tube")
    return parser


def _validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.dbscan_eps <= 0:
        parser.error("--dbscan-eps must be > 0")
    if args.dbscan_min_samples < 1:
        parser.error("--dbscan-min-samples must be >= 1")
    if args.min_points_per_cluster < 1:
        parser.error("--min-points-per-cluster must be >= 1")
    if args.tube_max_rmsd < 0 or args.tube_min_length < 0:
        parser.error("--tube-max-rmsd and --tube-min-length must be >= 0")
    if args.min_points_per_pixel < 0:
        parser.error("--min-points-per-pixel must be >= 0")
    if args.core_rmsd_factor < 0 or args.axis_zscore < 0:
        parser.error("--core-rmsd-factor and --axis-zscore must be >= 0")
    if args.max_local_direction_angle < 0 or args.max_local_direction_angle > 180:
        parser.error("--max-local-direction-angle must be in [0, 180]")
    if args.two_point_min_len < 0:
        parser.error("--two-point-min-len must be >= 0")
    if os.path.isabs(args.combined_name) or ".." in args.combined_name.split(os.sep):
        parser.error("--combined-name must be a relative filename without '..'")


def _params_from_args(args: argparse.Namespace) -> SpaParams:
    return SpaParams(
        dbscan_eps=args.dbscan_eps,
        dbscan_min_samples=args.dbscan_min_samples,
        apply_tube_geometric_filter=args.apply_tube_geometric_filter,
        tube_max_rmsd_to_axis=args.tube_max_rmsd,
        tube_min_length_along_axis=args.tube_min_length,
        apply_tube_angle_filter=args.apply_tube_angle_filter,
        tube_max_angle_std_deg=args.tube_max_angle_std,
        min_points_per_cluster=args.min_points_per_cluster,
        min_points_per_pixel=args.min_points_per_pixel,
        core_rmsd_factor=args.core_rmsd_factor,
        axis_zscore_threshold=args.axis_zscore,
        max_local_direction_angle_deg=args.max_local_direction_angle,
        angle_z_threshold_refine=args.angle_z_refine,
        strict_two_point_min_len=args.two_point_min_len,
        strict_two_point_max_angle_diff=args.two_point_max_angle_diff,
        spa_z=args.spa_z,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(args, parser)

    if not os.path.isdir(args.input_dir):
        parser.error(f"--input-dir does not exist: {args.input_dir}")
    if os.path.exists(args.out_dir) and not os.path.isdir(args.out_dir):
        parser.error(f"--out-dir is not a directory: {args.out_dir}")

    params = _params_from_args(args)

    try:
        filtered = preprocess_spa_batch(
            input_dir=args.input_dir,
            output_dir=args.out_dir,
            pattern=args.pattern,
            params=params,
            allow_optics_drop=args.allow_optics_drop,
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

    if args.combine:
        combined_path = os.path.join(args.out_dir, args.combined_name)
        if os.path.exists(combined_path):
            print(f"Refusing to overwrite existing output: {combined_path}", file=sys.stderr)
            return 2
        try:
            combine_filtered_spa(
                filtered_files=filtered,
                combined_output=combined_path,
                allow_optics_drop=args.allow_optics_drop,
            )
        except FileExistsError as exc:
            print(f"Refusing to overwrite: {exc}", file=sys.stderr)
            return 2
        except StarContractError as exc:
            print(f"Input contract error: {exc}", file=sys.stderr)
            return 2
        except Exception as exc:
            print(f"FAILED combine: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
