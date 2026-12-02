# STA: tomogram particle processing

Use the [Python 3.12 environment](../README.md#environment). Script 02 needs the PyVista/VTK desktop environment. Run the commands from the package root.

## 01 · [Find candidate tubes](01_cluster_tubes.py)

Optional: clusters XYZ particles in 3D STAR files and writes one `*_filtered_3D.star` per input.

```sh
python -B sta/01_cluster_tubes.py --input data/sta_picks --output-dir out/sta_filtered
```

## 02 · [Label tubes and basal bodies](02_label_tubes_gui.py)

Opens 3D particles for manual labeling and writes `*_labeled.star`. Use `out/sta_filtered` as input if you ran step 01.

```sh
python -B sta/02_label_tubes_gui.py --input data/sta_picks --output-dir out/sta_labeled
```

Use `p` for picking or `l` for lasso selection. Press `n` to assign a tube ID, `m` to assign a basal-body ID, and `s` to save.

## 03 · [Sort particles along tubes](03_sort_gapstop_tubes.py)

Sorts labeled STARs by tube and corrects inconsistent orientations within each basal body. For sorting only, add `--skip-area-orientation-fix`.

```sh
python -B sta/03_sort_gapstop_tubes.py --input-dir out/sta_labeled --output-dir out/sta_sorted
```

## 04 · [Resample sorted tubes](04_resample_tubes.py)

Fits a spline to each tube and writes resampled coordinates and angles. Set the period in Å, the input binning and the unbinned pixel size in Å/px.

```sh
python -B sta/04_resample_tubes.py --input-dir out/sta_sorted --output-dir out/sta_resampled --period 80 --bin 6 --bin1-pixel-size 1.54
```

## 05 · [Combine per-tomogram STARs](05_combine_tube_stars.py)

Writes one STAR and maps each input filename to its `.tomostar` name. The example uses the first four characters of each input filename; change the template to match your tomogram names.

```sh
python -B sta/05_combine_tube_stars.py --input-dir out/sta_resampled --output out/sta_combined.star --micrograph-template '{stem4}.tomostar'
```

## 06 · [Polish tubes after refinement](06_polish_sta_tubes.py)

Resamples tubes from refined per-tomogram STARs. Writes per-tomogram files and `polished_combined.star`. Set the period, binning and unbinned pixel size for these inputs.

```sh
python -B sta/06_polish_sta_tubes.py --input-dir data/sta_refined --output-dir out/sta_polished --period 82 --bin 4 --bin1-pixel-size 1.54
```
