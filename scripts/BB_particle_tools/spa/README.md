# SPA: micrograph particle processing

Use the [Python 3.12 environment](../README.md#environment). Script 01 needs Tk (`tkinter`) and a desktop display. Run the commands from the package root.

## 01 · [Curate particles in a GUI](01_curate_spa_gui.py)

Shows particles from a STAR over matching MRC micrographs. Select a micrograph, draw a lasso and press `Delete` to remove picks or `u` to undo. After editing, close the GUI to write the merged STAR.

```sh
python -B spa/01_curate_spa_gui.py --input data/spa.star --motion-dir data/micrographs --modified-dir out/spa_edits --merged out/spa_curated.star
```

## 02 · [Split a STAR by micrograph](02_split_spa_star.py)

Writes an updated STAR and one STAR per micrograph. Set `--pixel-size` to the input coordinate frame in Å/px. Add `--no-shift` if the origin shifts have already been applied.

```sh
python -B spa/02_split_spa_star.py --input data/spa.star --output out/spa_updated.star --pixel-size 1.54 --split-dir out/spa_split
```

## 03 · [Sort particles along tubes](03_sort_spa_tubes.py)

Reorders particles in each tube without changing their coordinates or angles.

```sh
python -B spa/03_sort_spa_tubes.py --input-dir out/spa_split --output-dir out/spa_sorted
```

## 04 · [Polish and resample tubes](04_polish_spa_tubes.py)

Fits splines to sorted tubes and writes polished STARs. The example also writes one combined STAR. Set the unbinned pixel size in Å/px, binning and period in Å. Choose `--preset round3` or `--preset concat3`.

```sh
python -B spa/04_polish_spa_tubes.py --input-dir out/spa_sorted --output-dir out/spa_polished --pixel-size 1.54 --bin 1 --period-a 83 --preset round3 --combine --combined out/spa_polished/combined.star
```
