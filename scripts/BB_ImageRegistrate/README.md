# STA-to-SPA registration

Transfer STA particle coordinates and orientations to paired SPA micrographs.

## Environment

Use Python 3.12. From this folder, create an environment with `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` (PowerShell) or `source .venv/bin/activate` (Bash). Install with `python -m pip install -r requirements-lock.txt` on Windows x86-64, or use `requirements.txt` on other platforms.

## Inputs

Create a fresh `work/` folder inside `registration/`. Use the same `pair_` ID with four digits (such as `pair_0001`) in all files for a pair, including the micrograph name stored in the STAR.

| Folder inside `work/` | What to put there |
| --- | --- |
| `Split_star/` | One RELION STAR per pair with XYZ, Rot/Tilt/Psi (degrees) and `rlnMicrographName`. Local registration uses `rlnAreaID` and `rlnHelicalTubeID`. |
| `mdocs/` | One MDOC per pair with a named `Tilt axis angle` in degrees. |
| `Tomograms/` | One 3D tomogram MRC per pair. |
| `SPAimage/` | One 2D micrograph MRC per pair. Match the tomogram's XY shape and pixel spacing before running. |

Check `STA_BIN`, `STAR_BIN` and `IMAGE_BIN` in [the settings](registration_common.py) (defaults: 2, 1 and 4). In [the conversion script](01_convert_sta_to_spa.py), set `STA_SIZE` in STA coordinate pixels and check `OPTICS_DEFAULTS` against your acquisition settings. If needed, adjust `CROP_SIZE` in [the projection script](02_project_and_crop.py). The scripts do not rebin images.

## Run

From `registration/`, run these commands in order. Stop if a command fails; use a fresh working folder for a new run.

```sh
cd work
python -B ../01_convert_sta_to_spa.py
python -B ../02_project_and_crop.py
python -B ../03_measure_transforms.py
python -B ../04_apply_transforms.py
```

1. `01_convert_sta_to_spa.py` converts STA coordinates and poses; writes `ConvertStar/`.
2. `02_project_and_crop.py` projects tomograms and crops both images; writes paired MRCs and `Registration_geometry.json`.
3. `03_measure_transforms.py` measures global and local transforms; writes CSVs in `Registration_results/`. Set `QC_ENABLED = True` to save overlays.
4. `04_apply_transforms.py` applies the transforms to the STARs; writes `PolishStar/` and `polish_summary.csv` inside it.
