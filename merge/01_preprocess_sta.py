#!/usr/bin/env python3
"""Port candidate: STA-source preprocessing for the STA+SPA merge (MIX-01).

This is a behavior-preserving port of ``PreprocessSTAdata.py`` from
``BB_EMDataProcess/BB_concat_STASPA`` (SHA-256
``8CF6169CE38D9AF43742EB042D6E6B48E37B3A0B9A92A9FE2F01398F000C6231``).

What it does
------------
For every ``*.star`` in ``--ori-dir`` it finds the same-basename ``*.star`` in
``--clean-dir`` and compares the two particle tables.  Particles are matched by
``rlnMicrographName | rlnHelicalTubeID | rounded rlnCoordinateX |
rounded rlnCoordinateY``.  Per tube it computes the deletion fraction and
whether deletions concentrate at tube ends.  It then writes the same four STAR
variants and one CSV as the source script:

* ``<out>/<prefix>_clean_plus_recovered.star``
      kept-in-clean particles plus recovered candidates; original columns only.
      **This is the only variant consumed by the downstream merge.**
* ``<out>/progressfiles/<prefix>_all_with_flags.star``
      all original particles plus diagnostic flags/helper columns.
* ``<out>/progressfiles/<prefix>_recovered_only.star``
      recovered candidates only, original columns.
* ``<out>/progressfiles/<prefix>_bad_particles.star``
      bad particles only, original columns.
* ``<out>/progressfiles/<prefix>_tube_stats.csv``
      per-tube statistics (tube ID is the CSV index).

An optional ``--combine`` concatenates every ``*_clean_plus_recovered.star``
into one STAR file.

Contract notes
--------------
* No overwrite: every target is preflighted and an existing target aborts the
  run before any file is written.  Writes go to a temporary file and are
  committed with a no-replace operation.
* A multi-table STAR (for example RELION 3.1 ``particles`` + ``optics``) is
  rejected by default so optics are not silently dropped.  Use
  ``--allow-optics-drop`` to opt in explicitly.
* Importing this module has no side effects; all work happens in ``main``.
* The default thresholds are the frozen source-run values, not a claim about
  the paper's final particle selection.

Tested with Python 3.11 and starfile 0.5.x.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import uuid
from dataclasses import dataclass

import numpy as np
import pandas as pd
import starfile

__version__ = "1.0.0"
SOURCE_SHA256 = "8CF6169CE38D9AF43742EB042D6E6B48E37B3A0B9A92A9FE2F01398F000C6231"

KEY_COLUMNS = (
    "rlnMicrographName",
    "rlnHelicalTubeID",
    "rlnCoordinateX",
    "rlnCoordinateY",
)


class StarContractError(RuntimeError):
    """Raised when an input STAR violates the documented contract."""


@dataclass(frozen=True)
class PreprocessParams:
    """Frozen source-run thresholds; not a paper-final selection claim."""

    coord_decimals: int = 2
    tube_delete_ratio_thresh: float = 0.5
    end_frac: float = 0.15
    end_dominate_thresh: float = 0.8
    max_recover_ratio_per_tube: float = 0.2


# ---------------------------------------------------------------------------
# STAR / file helpers
# ---------------------------------------------------------------------------


def load_star_as_df(path: str, allow_optics_drop: bool = False) -> pd.DataFrame:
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
    """Commit ``tmp_path`` to ``final_path`` without replacing an existing file."""
    if os.path.exists(final_path):
        raise FileExistsError(f"refusing to overwrite existing output: {final_path}")
    try:
        os.link(tmp_path, final_path)
    except FileExistsError:
        raise
    except OSError:
        # Filesystems without hard links: os.rename refuses an existing target on
        # Windows; the existence check above covers the ordinary single-writer case.
        if os.path.exists(final_path):
            raise FileExistsError(f"refusing to overwrite existing output: {final_path}")
        os.rename(tmp_path, final_path)
    else:
        os.unlink(tmp_path)


def write_star_new(df: pd.DataFrame, path: str) -> None:
    """Write a STAR file, but never overwrite an existing path."""
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    try:
        starfile.write(df, tmp_path)
        _commit_new_file(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def write_csv_new(df: pd.DataFrame, path: str) -> None:
    """Write a CSV file (index preserved), but never overwrite an existing path."""
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    try:
        df.to_csv(tmp_path)
        _commit_new_file(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# Core algorithm (unchanged from the source)
# ---------------------------------------------------------------------------


def build_particle_key(df: pd.DataFrame, coord_decimals: int = 2) -> pd.DataFrame:
    """Build ``__key__`` = micrograph | tube ID | rounded X | rounded Y."""
    df = df.copy()
    missing = [c for c in KEY_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing key columns in dataframe: {missing}")

    for col in ("rlnCoordinateX", "rlnCoordinateY"):
        df[col] = df[col].astype(float).round(coord_decimals)

    df["__key__"] = (
        df["rlnMicrographName"].astype(str)
        + "|" + df["rlnHelicalTubeID"].astype(str)
        + "|" + df["rlnCoordinateX"].astype(str)
        + "|" + df["rlnCoordinateY"].astype(str)
    )
    return df


def analyze_tubes(
    df_ori: pd.DataFrame,
    df_clean: pd.DataFrame,
    params: PreprocessParams,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Label particles/tubes and select recovery candidates (source algorithm)."""
    df_ori = df_ori.copy()
    df_clean = df_clean.copy()

    cnt_ori = df_ori.groupby("rlnHelicalTubeID").size().rename("N_ori")
    cnt_clean = df_clean.groupby("rlnHelicalTubeID").size().rename("N_clean")

    stats = pd.concat([cnt_ori, cnt_clean], axis=1).fillna(0)
    stats["N_ori"] = stats["N_ori"].astype(int)
    stats["N_clean"] = stats["N_clean"].astype(int)
    stats["N_deleted"] = stats["N_ori"] - stats["N_clean"]
    stats["delete_ratio"] = stats["N_deleted"] / stats["N_ori"].replace(0, np.nan)

    stats["bad_tube_global"] = stats["delete_ratio"] >= params.tube_delete_ratio_thresh

    key_clean = set(df_clean["__key__"].tolist())
    df_ori["rlnWasKeptInClean"] = df_ori["__key__"].isin(key_clean)

    # Position along tube is a rank fraction by X, not a physical arc length.
    df_ori = df_ori.sort_values(["rlnHelicalTubeID", "rlnCoordinateX"])
    df_ori["__rank__"] = df_ori.groupby("rlnHelicalTubeID").cumcount()
    max_rank = (
        df_ori.groupby("rlnHelicalTubeID")["__rank__"]
        .transform("max")
        .replace(0, np.nan)
    )
    df_ori["pos_norm"] = df_ori["__rank__"] / max_rank
    df_ori["pos_norm"] = df_ori["pos_norm"].fillna(0.5)

    def tube_end_stats(group: pd.DataFrame) -> pd.Series:
        deleted = group[~group["rlnWasKeptInClean"]]
        n_deleted = len(deleted)
        if n_deleted == 0:
            return pd.Series({"end_delete_ratio": 0.0, "N_deleted_local": 0})
        in_ends = (deleted["pos_norm"] < params.end_frac) | (
            deleted["pos_norm"] > 1 - params.end_frac
        )
        return pd.Series(
            {
                "end_delete_ratio": float(in_ends.mean()),
                "N_deleted_local": int(n_deleted),
            }
        )

    end_stats = df_ori.groupby("rlnHelicalTubeID").apply(tube_end_stats)
    stats = stats.join(end_stats, how="left").fillna(
        {"end_delete_ratio": 0.0, "N_deleted_local": 0}
    )

    stats["bad_tube_ends"] = (~stats["bad_tube_global"]) & (
        stats["end_delete_ratio"] >= params.end_dominate_thresh
    )

    tube_flags = stats[["bad_tube_global", "bad_tube_ends"]]
    df_ori = df_ori.join(tube_flags, on="rlnHelicalTubeID")

    in_ends = (df_ori["pos_norm"] < params.end_frac) | (
        df_ori["pos_norm"] > 1 - params.end_frac
    )
    df_ori["rlnBadParticleFlag"] = False
    df_ori.loc[df_ori["bad_tube_global"], "rlnBadParticleFlag"] = True
    df_ori.loc[df_ori["bad_tube_ends"] & in_ends, "rlnBadParticleFlag"] = True

    df_ori["rlnCandidateRecovered"] = False

    def mark_recovered(group: pd.DataFrame) -> pd.DataFrame:
        tube_id = group.name
        n_ori = (
            stats.loc[tube_id, "N_ori"] if tube_id in stats.index else len(group)
        )
        max_recover = int(
            np.floor(n_ori * params.max_recover_ratio_per_tube)
        )

        cand = (~group["rlnWasKeptInClean"]) & (~group["rlnBadParticleFlag"])
        idx_cand = group.index[cand]

        if max_recover <= 0 or len(idx_cand) == 0:
            group["rlnCandidateRecovered"] = False
            return group

        if len(idx_cand) > max_recover:
            sub = group.loc[idx_cand]
            sub = sub.reindex(
                sub.assign(dist_center=np.abs(sub["pos_norm"] - 0.5))
                .sort_values("dist_center")
                .index
            )
            chosen_idx = sub.index[:max_recover]
        else:
            chosen_idx = idx_cand

        group["rlnCandidateRecovered"] = False
        group.loc[chosen_idx, "rlnCandidateRecovered"] = True
        return group

    df_ori = df_ori.groupby("rlnHelicalTubeID", group_keys=False).apply(
        mark_recovered
    )

    for col in ["__rank__"]:
        if col in df_ori.columns:
            df_ori = df_ori.drop(columns=[col])

    return df_ori, stats


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------


def output_paths(out_dir: str, prefix: str) -> dict[str, str]:
    progress = os.path.join(out_dir, "progressfiles")
    return {
        "all_with_flags": os.path.join(progress, f"{prefix}_all_with_flags.star"),
        "clean_plus_recovered": os.path.join(
            out_dir, f"{prefix}_clean_plus_recovered.star"
        ),
        "recovered_only": os.path.join(progress, f"{prefix}_recovered_only.star"),
        "bad_particles": os.path.join(progress, f"{prefix}_bad_particles.star"),
        "tube_stats": os.path.join(progress, f"{prefix}_tube_stats.csv"),
    }


def export_star_variants(
    df_ori_labeled: pd.DataFrame,
    out_dir: str,
    out_prefix: str,
    original_cols: list[str],
) -> dict[str, str]:
    """Write the four STAR variants; all writes refuse to overwrite."""
    paths = output_paths(out_dir, out_prefix)
    os.makedirs(os.path.join(out_dir, "progressfiles"), exist_ok=True)

    cols_existing = [c for c in original_cols if c in df_ori_labeled.columns]

    write_star_new(df_ori_labeled, paths["all_with_flags"])

    mask_clean_or_rec = (
        df_ori_labeled["rlnWasKeptInClean"]
        | df_ori_labeled["rlnCandidateRecovered"]
    )
    df_clean_plus = df_ori_labeled.loc[mask_clean_or_rec, cols_existing].copy()
    write_star_new(df_clean_plus, paths["clean_plus_recovered"])

    df_recovered_only = df_ori_labeled.loc[
        df_ori_labeled["rlnCandidateRecovered"], cols_existing
    ].copy()
    write_star_new(df_recovered_only, paths["recovered_only"])

    df_bad = df_ori_labeled.loc[
        df_ori_labeled["rlnBadParticleFlag"], cols_existing
    ].copy()
    write_star_new(df_bad, paths["bad_particles"])

    print("  Written:")
    for key in ("all_with_flags", "clean_plus_recovered", "recovered_only", "bad_particles"):
        print(f"    {paths[key]}")
    return paths


def process_pair(
    ori_path: str,
    clean_path: str,
    out_dir: str,
    params: PreprocessParams,
    allow_optics_drop: bool = False,
) -> dict[str, str]:
    """Process one ORI/CLEAN star pair and write its variants."""
    print(f"Processing ORI: {ori_path}")
    print(f"         CLEAN: {clean_path}")

    df_ori = load_star_as_df(ori_path, allow_optics_drop=allow_optics_drop)
    df_clean = load_star_as_df(clean_path, allow_optics_drop=allow_optics_drop)
    original_cols = list(df_ori.columns)

    df_ori = build_particle_key(df_ori, coord_decimals=params.coord_decimals)
    df_clean = build_particle_key(df_clean, coord_decimals=params.coord_decimals)

    df_labeled, stats = analyze_tubes(df_ori=df_ori, df_clean=df_clean, params=params)

    base_name = os.path.splitext(os.path.basename(ori_path))[0]
    paths = export_star_variants(
        df_labeled, out_dir=out_dir, out_prefix=base_name, original_cols=original_cols
    )
    write_csv_new(stats, paths["tube_stats"])
    print(f"  Tube statistics written: {paths['tube_stats']}")
    return paths


def combine_recovered(
    out_dir: str,
    combined_name: str,
    allow_optics_drop: bool = False,
) -> str | None:
    """Concatenate all ``*_clean_plus_recovered.star`` files in ``out_dir``."""
    pattern = os.path.join(out_dir, "*_clean_plus_recovered.star")
    files = sorted(glob.glob(pattern))
    if not files:
        print("No *_clean_plus_recovered.star files found to combine.")
        return None

    print(f"Combining {len(files)} clean+recovered star files...")
    frames: list[pd.DataFrame] = []
    for path in files:
        frames.append(load_star_as_df(path, allow_optics_drop=allow_optics_drop))

    df_all = pd.concat(frames, ignore_index=True)
    combined_path = os.path.join(out_dir, combined_name)
    write_star_new(df_all, combined_path)
    print(f"Combined clean+recovered star written to: {combined_path}")
    return combined_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="01_preprocess_sta.py",
        description=(
            "MIX-01 port: compare original and classification-cleaned STA STAR "
            "pairs, label tubes/particles, and export the clean+recovered set "
            "used by the STA+SPA merge."
        ),
        epilog=(
            "Defaults are the frozen source-run thresholds; they are not a claim "
            "of the paper-final particle selection. The script never overwrites "
            "an existing output."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--ori-dir", required=True, help="directory of original STA STAR files")
    parser.add_argument("--clean-dir", required=True, help="directory of cleaned STA STAR files")
    parser.add_argument("--out-dir", required=True, help="output directory (must not contain the target files)")
    parser.add_argument("--pattern", default="*.star", help="glob pattern for input STAR files")
    parser.add_argument("--coord-decimals", type=int, default=PreprocessParams.coord_decimals,
                        help="decimals used when rounding X/Y for particle matching")
    parser.add_argument("--tube-delete-ratio", type=float,
                        default=PreprocessParams.tube_delete_ratio_thresh,
                        help="overall deleted fraction at/above which a tube is globally bad")
    parser.add_argument("--end-fraction", type=float, default=PreprocessParams.end_frac,
                        help="normalized tube-end fraction used for end-deletion classification")
    parser.add_argument("--end-dominance", type=float,
                        default=PreprocessParams.end_dominate_thresh,
                        help="fraction of deletions at tube ends needed to call an end-bad tube")
    parser.add_argument("--max-recover-ratio", type=float,
                        default=PreprocessParams.max_recover_ratio_per_tube,
                        help="per-tube recovered-particle cap as a fraction of original particles")
    parser.add_argument("--combine", action="store_true",
                        help="also concatenate all clean+recovered outputs")
    parser.add_argument("--combined-name", default="combined_recover_sta.star",
                        help="filename for --combine output")
    parser.add_argument("--allow-optics-drop", action="store_true",
                        help="permit reading a multi-table STAR and discarding its optics table")
    return parser


def _validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.coord_decimals < 0:
        parser.error("--coord-decimals must be >= 0")
    for name, value in (
        ("--tube-delete-ratio", args.tube_delete_ratio),
        ("--end-dominance", args.end_dominance),
        ("--max-recover-ratio", args.max_recover_ratio),
    ):
        if not (0.0 <= value <= 1.0):
            parser.error(f"{name} must be in [0, 1]")
    if not (0.0 <= args.end_fraction <= 0.5):
        parser.error("--end-fraction must be in [0, 0.5]")
    if os.path.isabs(args.combined_name) or ".." in args.combined_name.split(os.sep):
        parser.error("--combined-name must be a relative filename without '..'")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(args, parser)

    if not os.path.isdir(args.ori_dir):
        parser.error(f"--ori-dir does not exist: {args.ori_dir}")
    if not os.path.isdir(args.clean_dir):
        parser.error(f"--clean-dir does not exist: {args.clean_dir}")
    if os.path.exists(args.out_dir) and not os.path.isdir(args.out_dir):
        parser.error(f"--out-dir is not a directory: {args.out_dir}")

    params = PreprocessParams(
        coord_decimals=args.coord_decimals,
        tube_delete_ratio_thresh=args.tube_delete_ratio,
        end_frac=args.end_fraction,
        end_dominate_thresh=args.end_dominance,
        max_recover_ratio_per_tube=args.max_recover_ratio,
    )

    ori_files = sorted(glob.glob(os.path.join(args.ori_dir, args.pattern)))
    if not ori_files:
        print(f"No ORI star files found in: {args.ori_dir}", file=sys.stderr)
        return 2

    pairs: list[tuple[str, str]] = []
    skipped: list[str] = []
    for ori_path in ori_files:
        base = os.path.splitext(os.path.basename(ori_path))[0]
        clean_path = os.path.join(args.clean_dir, base + ".star")
        if not os.path.isfile(clean_path):
            skipped.append(ori_path)
            continue
        pairs.append((ori_path, clean_path))

    if not pairs:
        print("No ORI/CLEAN pairs found (all ORI files lack a matching CLEAN file).", file=sys.stderr)
        return 2

    print(f"Found {len(ori_files)} ORI star files; {len(pairs)} matched pairs; {len(skipped)} skipped.")
    if skipped:
        for path in skipped:
            print(f"  Skip ORI (no matching CLEAN): {path}")

    # Preflight every target before writing anything.
    targets: list[str] = []
    for ori_path, _ in pairs:
        prefix = os.path.splitext(os.path.basename(ori_path))[0]
        targets.extend(output_paths(args.out_dir, prefix).values())
    if args.combine:
        targets.append(os.path.join(args.out_dir, args.combined_name))

    duplicates = sorted({p for p in targets if targets.count(p) > 1})
    if duplicates:
        print("Refusing to run: duplicate output target(s):", file=sys.stderr)
        for path in duplicates:
            print(f"  {path}", file=sys.stderr)
        return 2

    existing = [p for p in targets if os.path.exists(p)]
    if existing:
        print("Refusing to run: the following output(s) already exist:", file=sys.stderr)
        for path in existing:
            print(f"  {path}", file=sys.stderr)
        return 2

    failures = 0
    for ori_path, clean_path in pairs:
        try:
            process_pair(
                ori_path=ori_path,
                clean_path=clean_path,
                out_dir=args.out_dir,
                params=params,
                allow_optics_drop=args.allow_optics_drop,
            )
        except StarContractError as exc:
            print(f"Input contract error for {ori_path}: {exc}", file=sys.stderr)
            return 2
        except FileExistsError as exc:
            print(f"Refusing to overwrite: {exc}", file=sys.stderr)
            return 2
        except Exception as exc:
            failures += 1
            print(f"FAILED pair {ori_path} / {clean_path}: {type(exc).__name__}: {exc}", file=sys.stderr)
            break

    if failures:
        return 1

    print("Per-pair processing done.")

    if args.combine:
        combine_recovered(
            out_dir=args.out_dir,
            combined_name=args.combined_name,
            allow_optics_drop=args.allow_optics_drop,
        )

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
