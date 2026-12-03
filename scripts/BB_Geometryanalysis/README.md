# Quantitative analysis

Estimate axial segment proportions or fit a ninefold (C9) basal-body reference. The two analyses use separate inputs.

## Environment

Use Python 3.12. From this folder, create an environment with `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` (PowerShell) or `source .venv/bin/activate` (Bash). Install with `python -m pip install -r requirements-lock.txt` on Windows x86-64, or use `requirements.txt` on other platforms.

Run the commands below from `analysis/`.

## Segment proportions

[estimate_segment_proportions.py](segment-distribution/estimate_segment_proportions.py) estimates the proximal, middle and distal fractions of each tube from classified particles.

Under `input/segments/`, put one STAR per micrograph per set in `Split_star_all/`, `Split_star_comC/`, `Split_star_incomC/`, `Split_star_comC-pin/` and `Split_star_comC-wdr90/`. Use matching micrograph names, tube IDs and XY coordinates in the same pixel frame. Set `--pixel-size` in Å/px.

```sh
python -B segment-distribution/estimate_segment_proportions.py --base-dir input/segments --output-dir outputs/segments --pixel-size 1.5
```

Read `segment_distribution_summary.csv` for the proportions and confidence intervals.

## C9 reference geometry

[fit_c9_reference.py](c9-geometry/fit_c9_reference.py) fits a ninefold basal-body model and writes a STAR with reference coordinates and orientations, not a density map.

Put RELION STARs with unique filenames in `input/c9/`. Each needs XYZ coordinates, Rot/Tilt/Psi (degrees), `rlnAreaID` and `rlnHelicalTubeID`. For the geometric fit, supply at least three tracks of four or more points per basal body. Set `--pixel-size` in Å/px.

```sh
python -B c9-geometry/fit_c9_reference.py --input-dir input/c9 --output-dir outputs/c9 --pixel-size 3
```

The main outputs are `standard_centriole_C9.star` and `reference_contract.json`. To recreate the reference from that saved model without refitting:

```sh
python -B c9-geometry/fit_c9_reference.py --model-json outputs/c9/reference_contract.json --output-dir outputs/c9_replay --no-plots
```

Use a new output directory for each run. Both scripts accept `--help`.
