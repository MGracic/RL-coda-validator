# Detector setup (front-end: WAV to click waveforms)

The full audio to decision pipeline needs the sperm whale coda **click detector**. That detector is
a third-party MATLAB program and is **not redistributed here**, because it has no license that
permits redistribution. You install it yourself, once.

This folder contains only **our own** integration code (MIT licensed):

| File | What it is |
| - | - |
| `github_detector_with_features.m` | Our wrapper around the detector. It runs the detector on a WAV and returns the per-click waveforms and click times that feature extraction needs. |
| `Cluster_codas.m.patch` | A small patch to the detector's `Functions/Cluster_codas.m`, needed so the wrapper returns click waveforms reliably. |

## Steps

```bash
# 1. From the repo root, clone the detector into ./detector  (this dir is .gitignored)
git clone https://github.com/Project-CETI/Coda-detector.git detector
cd detector
git checkout 9974e04          # the exact commit used to produce the training features

# 2. Apply our patch to the detector's clustering function
git apply ../detector_setup/Cluster_codas.m.patch

# 3. Drop our feature-extracting wrapper into the detector folder
cp ../detector_setup/github_detector_with_features.m .
cd ..
```

You now have a working `detector/` directory. Point the pipeline at it:

```matlab
cd matlab/
results = run_full_pipeline('../examples/tp_example.wav', '../detector');
```

## Requirements
- MATLAB R2020b or newer (tested on R2024b) with the **Signal Processing Toolbox**.
- The detector itself needs only base MATLAB and the Signal Processing Toolbox (no Deep Learning Toolbox).

## Note on licensing
The detector source is owned by its authors (Project-CETI). We link to it rather than redistribute
it. Only the two files in this folder are covered by this package's MIT license.
