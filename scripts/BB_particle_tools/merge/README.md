# STA–SPA merge

Use the [Python 3.12 environment](../README.md#environment). Run the commands from the package root.

## 01 · [Prepare STA particles](01_preprocess_sta.py)

Compares matching original and cleaned STA STARs. Use the resulting `*_clean_plus_recovered.star` files for the merge.

```sh
python -B merge/01_preprocess_sta.py --ori-dir data/sta_original --clean-dir data/sta_clean --out-dir out/sta_prepared
```

## 02 · [Prepare SPA particles](02_preprocess_spa.py)

Filters SPA picks by tube geometry, assigns tube IDs and writes `*_filtered.star` files.

```sh
python -B merge/02_preprocess_spa.py --input-dir data/spa_picks --out-dir out/spa_prepared
```

## 03 · [Merge the two particle sets](03_combine_sta_spa.py)

Merges tables by exact `rlnMicrographName`. Both inputs must already use the same micrograph names and XY pixel frame. Keeps all STA particles and removes SPA particles within 15 pixels of STA picks. Writes `combined_sta_spa.star` and `per_image/*.star`.

```sh
python -B merge/03_combine_sta_spa.py --sta-dir out/sta_prepared --spa-dir out/spa_prepared --out-dir out/merged
```

Use particle-only STARs. If your inputs contain optics blocks, add `--allow-optics-drop` only if you intend to discard them.
