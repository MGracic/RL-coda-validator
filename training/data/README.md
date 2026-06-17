# Training data (not distributed)

The labeled feature CSVs are **not included** in this package (see the Data availability section of
the top-level README). To retrain, place three CSV files here:

```
training/data/
    train_split.csv
    val_split.csv
    test_split.csv
```

## Required schema

Each file must contain at least these columns. Any extra columns are ignored.

```
Cs,Ae,Rt,FS,Dp,label
4.722559,0.966679,0.713047,0.958137,0.004108,1
1.519858,0.979298,0.982781,0.876893,0.019577,0
```

- `Cs, Ae, Rt, FS, Dp` are the 5 features (see the top-level README for definitions).
- `label` is `1` for a true whale coda and `0` for a false positive (noise).

The original split used 13,622 / 708 / 1,444 rows (train / val / test), each balanced 1:1. Features
must be produced by the same detector and extractor as inference (see `detector_setup/SETUP.md`), or
the distributions will not match the model.

Then run, from `training/`:

```bash
python3 train_cpo_balanced.py   # writes a new model to ../model/ and overwrites the pretrained one
```
