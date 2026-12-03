"""Estimate proximal, middle and distal segment proportions.

Inputs: --base-dir with five matching STAR sets per micrograph (see analysis/README.md).
Writes: segment_distribution_summary.csv, plus per-tube and QC tables.

Run from analysis/:
    python -B segment-distribution/estimate_segment_proportions.py --base-dir input/segments --output-dir outputs/segments --pixel-size 1.5
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import starfile
from scipy.optimize import linear_sum_assignment


REQUIRED_COLUMNS = {
	"rlnMicrographName",
	"rlnCoordinateX",
	"rlnCoordinateY",
	"rlnHelicalTubeID",
}

SEGMENT_NAMES = ("proximal_pin", "middle_wdr90", "distal_incomC")
SEGMENT_COLORS = ["#357266", "#d98e32", "#b5483b"]
MIN_TUBES_FOR_SENSITIVITY = 5
SMALL_N_NOTE_LIMIT = 20


@dataclass(frozen=True)
class Config:
	base_dir: Path
	output_dir: Path
	pixel_size_angstrom: float = 1.5
	minimum_length_nm: float = 400.0
	match_radius_px: float = 5.0
	minimum_labels_per_segment: int = 2
	maximum_order_error: float = 0.25
	bootstrap_repeats: int = 5000
	random_seed: int = 20260726
	sensitivity_lengths_nm: tuple[float, ...] = field(default=(420.0, 450.0))

	@property
	def minimum_length_px(self) -> float:
		return self.minimum_length_nm * 10.0 / self.pixel_size_angstrom

	def class_dir(self, class_name: str) -> Path:
		names = {
			"all": "Split_star_all",
			"comC": "Split_star_comC",
			"incomC": "Split_star_incomC",
			"pin": "Split_star_comC-pin",
			"wdr90": "Split_star_comC-wdr90",
		}
		return self.base_dir / names[class_name]


def particles_table(star_path: Path) -> pd.DataFrame:
	"""Read a RELION STAR file and return its particle table."""
	value = starfile.read(star_path)
	if isinstance(value, dict):
		if "particles" not in value:
			raise ValueError(f"No particles block in {star_path}")
		table = value["particles"]
	else:
		table = value
	missing = REQUIRED_COLUMNS.difference(table.columns)
	if missing:
		raise ValueError(f"Missing columns {sorted(missing)} in {star_path}")
	result = table.copy()
	result["micrograph_id"] = result["rlnMicrographName"].map(
		lambda name: Path(str(name)).stem
	)
	result["rlnHelicalTubeID"] = result["rlnHelicalTubeID"].astype(int)
	return result


def load_split_directory(directory: Path, class_name: str) -> pd.DataFrame:
	"""Load all split STAR files for one class."""
	if not directory.is_dir():
		raise FileNotFoundError(f"Input directory does not exist: {directory}")
	files = sorted(directory.glob("*.star"))
	if not files:
		raise ValueError(f"No STAR files found in {directory}")
	tables = []
	for path in files:
		table = particles_table(path)
		table["source_class"] = class_name
		table["source_file"] = path.name
		table["source_row"] = np.arange(len(table), dtype=int)
		tables.append(table)
	return pd.concat(tables, ignore_index=True)


def tube_key(table: pd.DataFrame) -> pd.Series:
	return pd.Series(
		list(zip(table["micrograph_id"], table["rlnHelicalTubeID"])),
		index=table.index,
		dtype=object,
	)


def assign_coordinates(
	query: pd.DataFrame,
	reference: pd.DataFrame,
	radius_px: float,
) -> pd.DataFrame:
	"""Match query rows to reference rows one-to-one within each tube."""
	records: list[dict[str, object]] = []
	reference_groups = {
		key: group for key, group in reference.groupby(["micrograph_id", "rlnHelicalTubeID"])
	}
	for key, query_group in query.groupby(["micrograph_id", "rlnHelicalTubeID"]):
		reference_group = reference_groups.get(key)
		if reference_group is None:
			for query_index in query_group.index:
				records.append(
					{"query_index": query_index, "reference_index": pd.NA,
					 "match_distance_px": np.nan, "match_status": "missing_tube"}
				)
			continue
		query_xy = query_group[["rlnCoordinateX", "rlnCoordinateY"]].to_numpy(float)
		reference_xy = reference_group[["rlnCoordinateX", "rlnCoordinateY"]].to_numpy(float)
		distances = np.linalg.norm(query_xy[:, None, :] - reference_xy[None, :, :], axis=2)
		query_count, reference_count = distances.shape
		invalid_cost = radius_px * 1000.0
		costs = np.full((query_count, reference_count + query_count), invalid_cost)
		costs[:, :reference_count] = np.where(
			distances <= radius_px, distances, invalid_cost
		)
		costs[:, reference_count:] = radius_px + 1.0
		row_indices, column_indices = linear_sum_assignment(costs)
		assigned = dict(zip(row_indices.tolist(), column_indices.tolist()))
		for local_query_index, query_index in enumerate(query_group.index):
			local_reference_index = assigned.get(local_query_index)
			nearest_distance = float(distances[local_query_index].min())
			if local_reference_index is None or local_reference_index >= reference_count:
				records.append(
					{"query_index": query_index, "reference_index": pd.NA,
					 "match_distance_px": nearest_distance,
					 "match_status": "outside_radius"}
				)
				continue
			distance = float(distances[local_query_index, local_reference_index])
			records.append(
				{"query_index": query_index,
				 "reference_index": int(reference_group.index[local_reference_index]),
				 "match_distance_px": distance, "match_status": "matched"}
			)
	return pd.DataFrame.from_records(records).set_index("query_index").sort_index()


def match_to_all(
	classes: dict[str, pd.DataFrame], radius_px: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
	"""Build the two-level classification lineage on the all-particle index."""
	all_particles = classes["all"].copy().reset_index(drop=True)
	all_particles.index.name = "all_particle_id"
	lineage = all_particles.copy()
	qc_tables = []
	direct_matches: dict[str, pd.DataFrame] = {}
	for class_name in ("comC", "incomC"):
		matches = assign_coordinates(classes[class_name], all_particles, radius_px)
		direct_matches[class_name] = matches
		qc = matches.reset_index()
		qc.insert(0, "match_level", f"{class_name}_to_all")
		qc_tables.append(qc)
		lineage[class_name] = False
		matched = matches[matches["match_status"] == "matched"]
		lineage.loc[matched["reference_index"].astype(int), class_name] = True

	child_all_ids: dict[str, set[int]] = {}
	comc_to_all = direct_matches["comC"]["reference_index"]
	for class_name in ("pin", "wdr90"):
		matches = assign_coordinates(classes[class_name], classes["comC"], radius_px)
		qc = matches.reset_index()
		qc.insert(0, "match_level", f"{class_name}_to_comC")
		qc["all_particle_id"] = qc["reference_index"].map(comc_to_all)
		qc_tables.append(qc)
		matched = qc[
			(qc["match_status"] == "matched") & qc["all_particle_id"].notna()
		]
		child_all_ids[class_name] = set(matched["all_particle_id"].astype(int))
		lineage[class_name] = lineage.index.isin(child_all_ids[class_name])

	lineage["conflict_comC_incomC"] = lineage["comC"] & lineage["incomC"]
	lineage["conflict_pin_wdr90"] = lineage["pin"] & lineage["wdr90"]
	lineage["segment_label"] = pd.Series(pd.NA, index=lineage.index, dtype="string")
	valid = ~lineage["conflict_comC_incomC"] & ~lineage["conflict_pin_wdr90"]
	lineage.loc[valid & lineage["pin"], "segment_label"] = "pin"
	lineage.loc[valid & lineage["wdr90"], "segment_label"] = "wdr90"
	lineage.loc[valid & lineage["incomC"], "segment_label"] = "incomC"
	lineage["classification_conflict"] = ~valid
	matching_qc = pd.concat(qc_tables, ignore_index=True)
	return lineage, matching_qc


def project_tube_axis(tube: pd.DataFrame) -> tuple[np.ndarray, dict[str, float]]:
	"""Project one tube onto its first two-dimensional principal component."""
	xy = tube[["rlnCoordinateX", "rlnCoordinateY"]].to_numpy(float)
	centered = xy - xy.mean(axis=0)
	_, singular_values, right_vectors = np.linalg.svd(centered, full_matrices=False)
	axis = right_vectors[0]
	projection = centered @ axis
	fitted = np.outer(projection, axis)
	residual = np.linalg.norm(centered - fitted, axis=1)
	variance = singular_values ** 2
	explained = float(variance[0] / variance.sum()) if variance.sum() else 0.0
	endpoint_distance = float(np.linalg.norm(xy[projection.argmax()] - xy[projection.argmin()]))
	metrics = {
		"projected_length_px": float(np.ptp(projection)),
		"endpoint_distance_px": endpoint_distance,
		"pca_explained_variance": explained,
		"transverse_rms_px": float(np.sqrt(np.mean(residual ** 2))),
	}
	return projection, metrics


def ordered_boundaries(labels: np.ndarray) -> dict[str, object] | None:
	"""Find two boundaries minimizing violations of PIN, WDR90, incomC order.

	The returned ``tie_boundaries`` list holds every equally optimal boundary
	pair so downstream steps can propagate placement ambiguity.
	"""
	particle_count = len(labels)
	if particle_count < 3:
		return None
	class_names = ("pin", "wdr90", "incomC")
	counts = {name: int(np.count_nonzero(labels == name)) for name in class_names}
	prefix = {
		name: np.concatenate(([0], np.cumsum(labels == name))) for name in class_names
	}
	best_error: int | None = None
	optimal_boundaries: list[tuple[int, int]] = []
	for first in range(1, particle_count - 1):
		pin_errors = counts["pin"] - int(prefix["pin"][first])
		for second in range(first + 1, particle_count):
			errors = (
				pin_errors
				+ int(prefix["wdr90"][first])
				+ counts["wdr90"] - int(prefix["wdr90"][second])
				+ int(prefix["incomC"][second])
			)
			if best_error is None or errors < best_error:
				best_error = errors
				optimal_boundaries = [(first, second)]
			elif errors == best_error:
				optimal_boundaries.append((first, second))
	if best_error is None:
		return None
	median_first = float(np.median([item[0] for item in optimal_boundaries]))
	median_second = float(np.median([item[1] for item in optimal_boundaries]))
	first_index, second_index = min(
		optimal_boundaries,
		key=lambda item: (item[0] - median_first) ** 2 + (item[1] - median_second) ** 2,
	)
	return {
		"errors": best_error,
		"first_index": first_index,
		"second_index": second_index,
		"tied_solutions": len(optimal_boundaries),
		"tie_boundaries": list(optimal_boundaries),
		"label_count": sum(counts.values()),
		**{f"{name}_labels": value for name, value in counts.items()},
	}


def boundary_midpoint(sorted_positions: np.ndarray, index: int) -> float:
	"""Midpoint between the two particles flanking split ``index``."""
	return float((sorted_positions[index - 1] + sorted_positions[index]) / 2)


def tie_proportions(
	sorted_positions: np.ndarray, ties: list[tuple[int, int]]
) -> np.ndarray:
	"""Segment proportions for every tied boundary pair, shape (n_ties, 3)."""
	start, end = float(sorted_positions[0]), float(sorted_positions[-1])
	rows = []
	for first, second in ties:
		first_boundary = boundary_midpoint(sorted_positions, first)
		second_boundary = boundary_midpoint(sorted_positions, second)
		lengths = np.array(
			[first_boundary - start, second_boundary - first_boundary, end - second_boundary]
		)
		rows.append(lengths / lengths.sum())
	return np.asarray(rows)


def fit_tube_segments(
	tube: pd.DataFrame, config: Config
) -> tuple[dict[str, object], pd.Series, dict[str, object] | None]:
	"""Orient a tube, fit ordered segment boundaries, and assign all particles.

	Also returns jitter information (sorted axis positions and every tied
	boundary solution) for included tubes, otherwise ``None``.
	"""
	projection, metrics = project_tube_axis(tube)
	base = {
		"micrograph_id": tube["micrograph_id"].iloc[0],
		"rlnHelicalTubeID": int(tube["rlnHelicalTubeID"].iloc[0]),
		"particle_count": len(tube),
		**metrics,
	}
	empty_assignment = pd.Series(pd.NA, index=tube.index, dtype="string")
	if metrics["projected_length_px"] < config.minimum_length_px:
		return {**base, "included": False, "exclusion_reason": "short_tube"}, empty_assignment, None

	candidates = []
	for direction in (1, -1):
		oriented = projection * direction
		order = np.argsort(oriented)
		labels = tube["segment_label"].fillna("").to_numpy()[order]
		result = ordered_boundaries(labels)
		if result is not None:
			candidates.append((int(result["errors"]), direction, oriented, order, result))
	candidates.sort(key=lambda item: item[0])
	if not candidates:
		return {**base, "included": False, "exclusion_reason": "no_boundary_solution"}, empty_assignment, None
	best = candidates[0]
	raw_result = best[4]
	ties: list[tuple[int, int]] = list(raw_result["tie_boundaries"])
	result = {key: value for key, value in raw_result.items() if key != "tie_boundaries"}
	counts = [int(result[f"{name}_labels"]) for name in ("pin", "wdr90", "incomC")]
	if min(counts) < config.minimum_labels_per_segment:
		return {
			**base, **result, "included": False,
			"exclusion_reason": "insufficient_segment_labels",
		}, empty_assignment, None
	if len(candidates) > 1 and candidates[0][0] == candidates[1][0]:
		return {
			**base, **result, "included": False,
			"exclusion_reason": "ambiguous_axis_direction",
		}, empty_assignment, None
	order_error = float(result["errors"] / result["label_count"])
	if order_error > config.maximum_order_error:
		return {
			**base, **result, "order_error_fraction": order_error,
			"included": False, "exclusion_reason": "excessive_order_error",
		}, empty_assignment, None

	_, direction, oriented, order, _ = best
	sorted_positions = oriented[order]
	first_index = int(result["first_index"])
	second_index = int(result["second_index"])
	first_boundary = boundary_midpoint(sorted_positions, first_index)
	second_boundary = boundary_midpoint(sorted_positions, second_index)
	start, end = float(sorted_positions[0]), float(sorted_positions[-1])
	lengths = np.array(
		[first_boundary - start, second_boundary - first_boundary, end - second_boundary]
	)
	proportions = lengths / lengths.sum()
	sorted_segments = np.empty(len(tube), dtype=object)
	sorted_segments[:first_index] = "proximal_pin"
	sorted_segments[first_index:second_index] = "middle_wdr90"
	sorted_segments[second_index:] = "distal_incomC"
	assignments = empty_assignment.copy()
	assignments.iloc[order] = sorted_segments
	first_tie_positions = [boundary_midpoint(sorted_positions, pair[0]) for pair in ties]
	second_tie_positions = [boundary_midpoint(sorted_positions, pair[1]) for pair in ties]
	record = {
		**base, **result, "axis_direction": direction,
		"order_error_fraction": order_error,
		"first_boundary_px": first_boundary - start,
		"second_boundary_px": second_boundary - start,
		"first_boundary_tie_span_px": float(
			max(first_tie_positions) - min(first_tie_positions)
		),
		"second_boundary_tie_span_px": float(
			max(second_tie_positions) - min(second_tie_positions)
		),
		"proximal_length_px": lengths[0], "middle_length_px": lengths[1],
		"distal_length_px": lengths[2], "proximal_proportion": proportions[0],
		"middle_proportion": proportions[1], "distal_proportion": proportions[2],
		"unlabeled_fraction": float(tube["segment_label"].isna().mean()),
		"included": True, "exclusion_reason": "",
	}
	jitter_info = {"sorted_positions": sorted_positions, "ties": ties}
	return record, assignments, jitter_info


def analyze_tubes(
	lineage: pd.DataFrame, config: Config
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, int], dict[str, object]]]:
	"""Analyze every all-particle tube and attach inferred segments to lineage."""
	result_records = []
	jitter_data: dict[tuple[str, int], dict[str, object]] = {}
	lineage = lineage.copy()
	lineage["inferred_segment"] = pd.Series(pd.NA, index=lineage.index, dtype="string")
	lineage["axis_position_px"] = np.nan
	for _, tube in lineage.groupby(["micrograph_id", "rlnHelicalTubeID"], sort=True):
		projection, _ = project_tube_axis(tube)
		lineage.loc[tube.index, "axis_position_px"] = projection
		record, assignments, jitter_info = fit_tube_segments(tube, config)
		result_records.append(record)
		lineage.loc[tube.index, "inferred_segment"] = assignments
		if jitter_info is not None:
			key = (record["micrograph_id"], int(record["rlnHelicalTubeID"]))
			jitter_data[key] = jitter_info
	return pd.DataFrame.from_records(result_records), lineage, jitter_data


def tube_proportion_sets(
	tubes: pd.DataFrame,
	jitter_data: dict[tuple[str, int], dict[str, object]],
) -> tuple[list[np.ndarray], pd.DataFrame]:
	"""Collect per-tube tied-solution proportion arrays for the given tubes."""
	usable = tubes[tubes["included"]].copy()
	prop_sets: list[np.ndarray] = []
	keep_rows = []
	for _, row in usable.iterrows():
		key = (row["micrograph_id"], int(row["rlnHelicalTubeID"]))
		info = jitter_data.get(key)
		if info is None:
			continue
		prop_sets.append(tie_proportions(info["sorted_positions"], info["ties"]))
		keep_rows.append(row)
	return prop_sets, pd.DataFrame(keep_rows)


def two_level_bootstrap(
	prop_sets: list[np.ndarray], repeats: int, rng: np.random.Generator
) -> np.ndarray:
	"""Resample tubes, then resample one tied boundary solution per tube.

	Returns bootstrap replicate means with shape (repeats, 3). Tied solutions
	are sampled uniformly, treating all equally optimal placements as equally
	plausible.
	"""
	count = len(prop_sets)
	tie_counts = np.array([len(item) for item in prop_sets], dtype=int)
	max_ties = int(tie_counts.max())
	padded = np.full((count, max_ties, 3), np.nan)
	for index, item in enumerate(prop_sets):
		padded[index, : len(item)] = item
	tube_draws = rng.integers(0, count, size=(repeats, count))
	tie_draws = (rng.random((repeats, count)) * tie_counts[tube_draws]).astype(int)
	chosen = padded[tube_draws, tie_draws]
	return chosen.mean(axis=1)


def bootstrap_summary(
	tubes: pd.DataFrame,
	config: Config,
	jitter_data: dict[tuple[str, int], dict[str, object]],
) -> pd.DataFrame:
	"""Summarize included tubes equally; bootstrap whole tubes, then boundary ties."""
	included = tubes[tubes["included"]].copy()
	if included.empty:
		return pd.DataFrame()
	columns = ["proximal_proportion", "middle_proportion", "distal_proportion"]
	values = included[columns].to_numpy(float)
	rng = np.random.default_rng(config.random_seed)
	# Keep this draw first and unchanged from v1 so the classic columns reproduce.
	bootstrap_indices = rng.integers(0, len(values), size=(config.bootstrap_repeats, len(values)))
	bootstrap_means = values[bootstrap_indices].mean(axis=1)
	prop_sets, jitter_tubes = tube_proportion_sets(included, jitter_data)
	if len(prop_sets) == len(included):
		jitter_means = two_level_bootstrap(prop_sets, config.bootstrap_repeats, rng)
	else:
		jitter_means = np.full((config.bootstrap_repeats, 3), np.nan)
	weighted = np.average(
		values, axis=0, weights=included["projected_length_px"].to_numpy(float)
	)
	records = []
	for index, segment in enumerate(SEGMENT_NAMES):
		records.append(
			{
				"segment": segment, "equal_tube_mean": values[:, index].mean(),
				"bootstrap_std": bootstrap_means[:, index].std(ddof=1),
				"ci95_low": np.quantile(bootstrap_means[:, index], 0.025),
				"ci95_high": np.quantile(bootstrap_means[:, index], 0.975),
				"jitter_std": jitter_means[:, index].std(ddof=1),
				"jitter_ci95_low": np.quantile(jitter_means[:, index], 0.025),
				"jitter_ci95_high": np.quantile(jitter_means[:, index], 0.975),
				"length_weighted_sensitivity": weighted[index],
				"included_tubes": len(included),
			}
		)
	return pd.DataFrame.from_records(records)


def length_threshold_sensitivity(
	tubes: pd.DataFrame,
	config: Config,
	jitter_data: dict[tuple[str, int], dict[str, object]],
) -> pd.DataFrame:
	"""Re-estimate proportions on tube subsets above longer length thresholds."""
	included = tubes[tubes["included"]].copy()
	if included.empty:
		return pd.DataFrame()
	length_nm = included["projected_length_px"] * config.pixel_size_angstrom / 10.0
	rng = np.random.default_rng(config.random_seed + 7)
	records = []
	for threshold in config.sensitivity_lengths_nm:
		subset = included[length_nm >= threshold]
		note = ""
		if len(subset) < MIN_TUBES_FOR_SENSITIVITY:
			note = "too_few_tubes"
		elif len(subset) < SMALL_N_NOTE_LIMIT:
			note = "small_n"
		if note == "too_few_tubes":
			for segment in SEGMENT_NAMES:
				records.append(
					{
						"threshold_nm": threshold, "included_tubes": len(subset),
						"segment": segment, "equal_tube_mean": np.nan,
						"jitter_std": np.nan, "jitter_ci95_low": np.nan,
						"jitter_ci95_high": np.nan, "note": note,
					}
				)
			continue
		prop_sets, _ = tube_proportion_sets(subset, jitter_data)
		jitter_means = two_level_bootstrap(prop_sets, config.bootstrap_repeats, rng)
		columns = ["proximal_proportion", "middle_proportion", "distal_proportion"]
		values = subset[columns].to_numpy(float)
		for index, segment in enumerate(SEGMENT_NAMES):
			records.append(
				{
					"threshold_nm": threshold, "included_tubes": len(subset),
					"segment": segment, "equal_tube_mean": values[:, index].mean(),
					"jitter_std": jitter_means[:, index].std(ddof=1),
					"jitter_ci95_low": np.quantile(jitter_means[:, index], 0.025),
					"jitter_ci95_high": np.quantile(jitter_means[:, index], 0.975),
					"note": note,
				}
			)
	return pd.DataFrame.from_records(records)


def per_tube_segment_stats(tubes: pd.DataFrame) -> pd.DataFrame:
	"""Median/IQR/SD of per-tube segment proportions."""
	included = tubes[tubes["included"]].copy()
	if included.empty:
		return pd.DataFrame()
	records = []
	for proportion_column, segment in zip(
		("proximal_proportion", "middle_proportion", "distal_proportion"),
		SEGMENT_NAMES,
	):
		values = included[proportion_column].to_numpy(float)
		q25, median, q75 = np.quantile(values, (0.25, 0.5, 0.75))
		records.append(
			{
				"segment": segment, "tubes": len(included),
				"mean": values.mean(), "sd": values.std(ddof=1),
				"median": median, "q25": q25, "q75": q75,
				"iqr": q75 - q25,
				"min": values.min(), "max": values.max(),
			}
		)
	return pd.DataFrame.from_records(records)


def raw_label_summary(lineage: pd.DataFrame) -> pd.DataFrame:
	counts = lineage["segment_label"].value_counts()
	total = int(counts.sum())
	return pd.DataFrame(
		{
			"segment_label": ["pin", "wdr90", "incomC"],
			"unique_particle_count": [int(counts.get(name, 0)) for name in ("pin", "wdr90", "incomC")],
			"classified_particle_proportion": [
				float(counts.get(name, 0) / total) if total else np.nan
				for name in ("pin", "wdr90", "incomC")
			],
		}
	)


def export_used_particle_stars(
	lineage: pd.DataFrame, tubes: pd.DataFrame, config: Config
) -> pd.DataFrame:
	"""Write all particles from included tubes as one annotated STAR per image."""
	output_directory = config.output_dir / "used_particles_by_micrograph"
	output_directory.mkdir(parents=True, exist_ok=False)

	included = tubes[tubes["included"]]
	included_keys = set(
		zip(included["micrograph_id"], included["rlnHelicalTubeID"].astype(int))
	)
	particle_keys = list(zip(lineage["micrograph_id"], lineage["rlnHelicalTubeID"].astype(int)))
	used = lineage.loc[[key in included_keys for key in particle_keys]].copy()
	if used.empty:
		return pd.DataFrame(
			columns=["micrograph_id", "output_file", "tube_count", "particle_count"]
		)

	segment_numbers = {
		"proximal_pin": 1,
		"middle_wdr90": 2,
		"distal_incomC": 3,
	}
	observed_numbers = {"pin": 1, "wdr90": 2, "incomC": 3}
	used["rlnEstimatedSegmentClass"] = used["inferred_segment"].map(segment_numbers).astype(int)
	used["rlnEstimatedSegmentName"] = used["inferred_segment"].astype(str)
	used["rlnObservedSegmentClass"] = (
		used["segment_label"].map(observed_numbers).fillna(0).astype(int)
	)
	used.loc[used["classification_conflict"], "rlnObservedSegmentClass"] = -1
	used["rlnClassificationConflict"] = used["classification_conflict"].astype(int)
	used["rlnSegmentAxisPositionPixel"] = np.nan

	axis_directions = included.set_index(["micrograph_id", "rlnHelicalTubeID"])[
		"axis_direction"
	]
	for key, particle_group in used.groupby(["micrograph_id", "rlnHelicalTubeID"]):
		projection, _ = project_tube_axis(particle_group)
		oriented = projection * int(axis_directions.loc[key])
		used.loc[particle_group.index, "rlnSegmentAxisPositionPixel"] = oriented - oriented.min()
	used["rlnSegmentAxisPositionAngst"] = (
		used["rlnSegmentAxisPositionPixel"] * config.pixel_size_angstrom
	)

	original_columns = [column for column in lineage.columns if column.startswith("rln")]
	annotation_columns = [
		"rlnEstimatedSegmentClass",
		"rlnEstimatedSegmentName",
		"rlnObservedSegmentClass",
		"rlnClassificationConflict",
		"rlnSegmentAxisPositionPixel",
		"rlnSegmentAxisPositionAngst",
	]
	star_columns = original_columns + [
		column for column in annotation_columns if column not in original_columns
	]
	manifest = []
	for micrograph_id, micrograph_particles in used.groupby("micrograph_id", sort=True):
		output_name = f"{micrograph_id}.star"
		output_path = output_directory / output_name
		starfile.write(micrograph_particles[star_columns], output_path, overwrite=False)
		manifest.append(
			{
				"micrograph_id": micrograph_id,
				"output_file": output_name,
				"tube_count": micrograph_particles["rlnHelicalTubeID"].nunique(),
				"particle_count": len(micrograph_particles),
			}
		)
	return pd.DataFrame.from_records(manifest)


def run_qc_summary(
	lineage: pd.DataFrame, matching_qc: pd.DataFrame, tubes: pd.DataFrame, config: Config
) -> pd.DataFrame:
	"""Create one compact table of inputs, matching, conflicts, and tube filters."""
	records: list[dict[str, object]] = [
		{"metric": "pixel_size_angstrom", "value": config.pixel_size_angstrom},
		{"metric": "minimum_length_nm", "value": config.minimum_length_nm},
		{"metric": "minimum_length_px", "value": config.minimum_length_px},
		{"metric": "match_radius_px", "value": config.match_radius_px},
		{"metric": "sensitivity_lengths_nm", "value": ",".join(str(v) for v in config.sensitivity_lengths_nm)},
		{"metric": "all_particles", "value": len(lineage)},
		{"metric": "conflict_comC_incomC", "value": int(lineage["conflict_comC_incomC"].sum())},
		{"metric": "conflict_pin_wdr90", "value": int(lineage["conflict_pin_wdr90"].sum())},
		{"metric": "tubes_total", "value": len(tubes)},
		{"metric": "tubes_included", "value": int(tubes["included"].sum())},
	]
	for (level, status), count in matching_qc.groupby(["match_level", "match_status"]).size().items():
		records.append({"metric": f"match_{level}_{status}", "value": int(count)})
	for reason, count in tubes.loc[~tubes["included"], "exclusion_reason"].value_counts().items():
		records.append({"metric": f"excluded_{reason}", "value": int(count)})
	return pd.DataFrame.from_records(records)


def save_plots(
	summary: pd.DataFrame,
	tubes: pd.DataFrame,
	matching_qc: pd.DataFrame,
	output_dir: Path,
	config: Config,
) -> None:
	"""Save overview QC plots and the per-tube proportion distribution plot."""
	if summary.empty:
		return
	plt.style.use("seaborn-v0_8-whitegrid")
	figure, axes = plt.subplots(1, 3, figsize=(13, 4))
	labels = ["Proximal PIN", "Middle WDR90", "Distal incomC"]
	means = summary["equal_tube_mean"].to_numpy()
	errors = np.vstack((means - summary["jitter_ci95_low"], summary["jitter_ci95_high"] - means))
	axes[0].bar(labels, means, yerr=errors, capsize=4, color=SEGMENT_COLORS)
	axes[0].set_ylabel("Proportion")
	axes[0].set_title("Mean proportion (95% CI, tube + boundary-tie bootstrap)")
	axes[0].tick_params(axis="x", rotation=20)
	included = tubes[tubes["included"]]
	axes[1].hist(included["projected_length_px"], bins=20, color="#4d6a8a")
	axes[1].set_xlabel("Projected tube length (px)")
	axes[1].set_ylabel("Tube count")
	matched = matching_qc[matching_qc["match_status"] == "matched"]
	axes[2].hist(matched["match_distance_px"].dropna(), bins=30, color="#66615b")
	axes[2].set_xlabel("Coordinate match distance (px)")
	axes[2].set_ylabel("Particle count")
	figure.tight_layout()
	figure.savefig(output_dir / "segment_distribution_qc.png", dpi=200)
	plt.close(figure)

	# Per-tube distribution: box plot plus jittered strip of every tube.
	proportion_columns = ["proximal_proportion", "middle_proportion", "distal_proportion"]
	values = [included[column].to_numpy(float) for column in proportion_columns]
	rng = np.random.default_rng(config.random_seed)
	strip_figure, strip_axis = plt.subplots(figsize=(7, 4.5))
	positions = np.arange(1, len(values) + 1)
	box = strip_axis.boxplot(
		values, positions=positions, widths=0.45, patch_artist=True,
		showfliers=False, medianprops={"color": "#222222", "linewidth": 1.5},
		whiskerprops={"color": "#888888"}, capprops={"color": "#888888"},
	)
	for patch, color in zip(box["boxes"], SEGMENT_COLORS):
		patch.set_facecolor(color)
		patch.set_alpha(0.25)
		patch.set_edgecolor(color)
	for position, (segment_values, color) in enumerate(zip(values, SEGMENT_COLORS), start=1):
		jitter = rng.uniform(-0.13, 0.13, size=len(segment_values))
		strip_axis.scatter(
			np.full(len(segment_values), position) + jitter, segment_values,
			s=16, color=color, alpha=0.75, edgecolors="white", linewidths=0.4,
			zorder=3,
		)
		strip_axis.annotate(
			f"median {np.median(segment_values):.3f}",
			(position, np.median(segment_values)),
			textcoords="offset points", xytext=(26, -3), fontsize=8, color="#333333",
		)
	strip_axis.set_xticks(positions)
	strip_axis.set_xticklabels(labels)
	strip_axis.set_ylabel("Per-tube proportion")
	strip_axis.set_title(f"Per-tube segment proportions (n = {len(included)} tubes)")
	strip_figure.tight_layout()
	strip_figure.savefig(output_dir / "segment_distribution_per_tube.png", dpi=200)
	plt.close(strip_figure)


def synthetic_self_test() -> None:
	"""Run focused tests for matching, conflicts, direction, gaps, and length."""
	positions = np.linspace(0.0, 3000.0, 101)
	base = pd.DataFrame(
		{
			"micrograph_id": "synthetic", "rlnHelicalTubeID": 1,
			"rlnCoordinateX": positions, "rlnCoordinateY": np.sin(positions / 500),
		}
	)
	labels = pd.Series(pd.NA, index=base.index, dtype="string")
	labels.iloc[[2, 8, 15]] = "pin"
	labels.iloc[[28, 39, 50]] = "wdr90"
	labels.iloc[[65, 80, 95]] = "incomC"
	base["segment_label"] = labels
	config = Config(Path.cwd(), Path.cwd(), bootstrap_repeats=100)
	record, assignments, jitter_info = fit_tube_segments(base, config)
	assert record["included"]
	assert record["tied_solutions"] > 1
	assert 0.20 < record["proximal_proportion"] < 0.23
	assert np.isclose(
		record["proximal_proportion"] + record["middle_proportion"]
		+ record["distal_proportion"], 1.0
	)
	assert assignments.notna().all()
	assert jitter_info is not None
	props = tie_proportions(jitter_info["sorted_positions"], jitter_info["ties"])
	assert props.shape == (record["tied_solutions"], 3)
	assert np.allclose(props.sum(axis=1), 1.0)
	assert (props >= 0).all()
	assert record["first_boundary_tie_span_px"] >= 0.0
	query = base.iloc[[5, 25, 75]].copy()
	query[["rlnCoordinateX", "rlnCoordinateY"]] += 0.8
	matches = assign_coordinates(query, base, 5.0)
	assert (matches["match_status"] == "matched").all()
	short = base.copy()
	short["rlnCoordinateX"] *= 0.5
	short_record, _, short_jitter = fit_tube_segments(short, config)
	assert short_record["exclusion_reason"] == "short_tube"
	assert short_jitter is None

	# Two-level bootstrap reproduces constants when every tube is constant.
	constant_sets = [np.tile(np.array([0.2, 0.3, 0.5]), (4, 1)) for _ in range(6)]
	rng = np.random.default_rng(1)
	means = two_level_bootstrap(constant_sets, 50, rng)
	assert np.allclose(means, np.array([0.2, 0.3, 0.5]))

	# Length-threshold sensitivity flags small subsets and keeps large ones.
	fake_tubes = pd.DataFrame(
		{
			"micrograph_id": [f"m{i}" for i in range(12)],
			"rlnHelicalTubeID": list(range(1, 13)),
			"projected_length_px": np.linspace(2800.0, 3400.0, 12),
			"proximal_proportion": np.full(12, 0.19),
			"middle_proportion": np.full(12, 0.25),
			"distal_proportion": np.full(12, 0.56),
			"included": [True] * 12,
		}
	)
	fake_jitter = {
		(f"m{i}", i + 1): {
			"sorted_positions": np.linspace(0.0, 100.0, 30),
			"ties": [(6, 14), (6, 15), (7, 15)],
		}
		for i in range(12)
	}
	sensitivity_config = Config(
		Path.cwd(), Path.cwd(), bootstrap_repeats=50,
		sensitivity_lengths_nm=(420.0, 500.0),
	)
	sensitivity = length_threshold_sensitivity(fake_tubes, sensitivity_config, fake_jitter)
	high = sensitivity[sensitivity["threshold_nm"] == 500.0]
	assert (high["note"] == "too_few_tubes").all()
	assert high["equal_tube_mean"].isna().all()
	low = sensitivity[sensitivity["threshold_nm"] == 420.0]
	assert low["equal_tube_mean"].notna().all()
	assert np.allclose(low["equal_tube_mean"], (0.19, 0.25, 0.56))

	stats = per_tube_segment_stats(fake_tubes)
	assert np.allclose(stats["median"], (0.19, 0.25, 0.56))
	print("Synthetic self-test passed.")


def run(config: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
	"""Execute the complete analysis and write tabular and graphical outputs."""
	if config.pixel_size_angstrom <= 0 or config.match_radius_px <= 0:
		raise ValueError("Pixel size and match radius must be positive")
	# Refuse to mix or overwrite results from an earlier run.
	config.output_dir.mkdir(parents=True, exist_ok=False)
	print("Loading split STAR directories...", flush=True)
	with warnings.catch_warnings():
		warnings.filterwarnings("ignore", category=FutureWarning, module="starfile")
		classes = {}
		for name in ("all", "comC", "incomC", "pin", "wdr90"):
			classes[name] = load_split_directory(config.class_dir(name), name)
			print(f"  {name}: {len(classes[name])} particles", flush=True)
	print("Matching classification lineage...", flush=True)
	lineage, matching_qc = match_to_all(classes, config.match_radius_px)
	print("Fitting ordered tube boundaries...", flush=True)
	tubes, lineage, jitter_data = analyze_tubes(lineage, config)
	summary = bootstrap_summary(tubes, config, jitter_data)
	sensitivity = length_threshold_sensitivity(tubes, config, jitter_data)
	per_tube_stats = per_tube_segment_stats(tubes)
	print("Writing analysis outputs...", flush=True)
	summary.to_csv(config.output_dir / "segment_distribution_summary.csv", index=False)
	sensitivity.to_csv(
		config.output_dir / "segment_distribution_length_sensitivity.csv", index=False
	)
	per_tube_stats.to_csv(
		config.output_dir / "segment_distribution_per_tube_stats.csv", index=False
	)
	tubes[tubes["included"]].to_csv(
		config.output_dir / "tube_segment_distribution.csv", index=False
	)
	tubes[~tubes["included"]].to_csv(config.output_dir / "excluded_tubes.csv", index=False)
	lineage.reset_index().to_csv(config.output_dir / "particle_lineage.csv", index=False)
	matching_qc.to_csv(config.output_dir / "matching_qc.csv", index=False)
	particle_manifest = export_used_particle_stars(lineage, tubes, config)
	particle_manifest.to_csv(config.output_dir / "used_particle_star_manifest.csv", index=False)
	run_qc_summary(lineage, matching_qc, tubes, config).to_csv(
		config.output_dir / "run_qc_summary.csv", index=False
	)
	raw_label_summary(lineage).to_csv(
		config.output_dir / "raw_classified_particle_proportions.csv", index=False
	)
	save_plots(summary, tubes, matching_qc, config.output_dir, config)
	return summary, tubes


def default_config() -> Config:
	base_dir = Path(__file__).resolve().parent
	return Config(base_dir=base_dir, output_dir=base_dir / "segment_distribution_output_v2")


def parse_args(arguments: Iterable[str] | None = None) -> argparse.Namespace:
	defaults = default_config()
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--base-dir", type=Path, default=defaults.base_dir)
	parser.add_argument("--output-dir", type=Path, default=defaults.output_dir)
	parser.add_argument("--pixel-size", type=float, default=defaults.pixel_size_angstrom)
	parser.add_argument("--minimum-length-nm", type=float, default=defaults.minimum_length_nm)
	parser.add_argument("--match-radius-px", type=float, default=defaults.match_radius_px)
	parser.add_argument(
		"--minimum-labels-per-segment", type=int,
		default=defaults.minimum_labels_per_segment,
	)
	parser.add_argument("--maximum-order-error", type=float, default=defaults.maximum_order_error)
	parser.add_argument("--bootstrap-repeats", type=int, default=defaults.bootstrap_repeats)
	parser.add_argument("--random-seed", type=int, default=defaults.random_seed)
	parser.add_argument(
		"--sensitivity-lengths-nm", type=str,
		default=",".join(str(v) for v in defaults.sensitivity_lengths_nm),
		help="Comma-separated extra minimum projected lengths for sensitivity.",
	)
	parser.add_argument("--self-test", action="store_true")
	return parser.parse_args(arguments)


def config_from_args(arguments: argparse.Namespace) -> Config:
	thresholds = tuple(
		float(item)
		for item in arguments.sensitivity_lengths_nm.split(",")
		if item.strip()
	)
	return Config(
		base_dir=arguments.base_dir.resolve(), output_dir=arguments.output_dir.resolve(),
		pixel_size_angstrom=arguments.pixel_size,
		minimum_length_nm=arguments.minimum_length_nm,
		match_radius_px=arguments.match_radius_px,
		minimum_labels_per_segment=arguments.minimum_labels_per_segment,
		maximum_order_error=arguments.maximum_order_error,
		bootstrap_repeats=arguments.bootstrap_repeats,
		random_seed=arguments.random_seed,
		sensitivity_lengths_nm=thresholds,
	)


if __name__ == "__main__":
	arguments = parse_args()
	if arguments.self_test:
		synthetic_self_test()
	else:
		selected_config = config_from_args(arguments)
		result_summary, result_tubes = run(selected_config)
		print(f"Minimum projected length: {selected_config.minimum_length_px:.2f} px")
		print(f"Included tubes: {int(result_tubes['included'].sum())}/{len(result_tubes)}")
		if result_summary.empty:
			print("No tubes passed all quality filters; inspect excluded_tubes.csv.")
		else:
			print(result_summary.to_string(index=False))
