# MATLAB CPO Coda Validator

A pure MATLAB implementation of the CPO coda validator and the full detection pipeline.

## Requirements

- MATLAB (tested on R2024b)
- Signal Processing Toolbox (for `xcorr` and `envelope` in feature extraction, and `decimate` and `bandpass` in the detector)
- The click detector, [Project-CETI/Coda-detector](https://github.com/Project-CETI/Coda-detector) at commit `9974e04`, cloned separately and **not** included in this repo (see [`../detector_setup/SETUP.md`](../detector_setup/SETUP.md))

## Quick start: validator only

If you already have the 5 features (for example from Python extraction), you can classify directly:

```matlab
cd matlab/
model = cpo_load_model();

features = [2.5, 0.90, 0.85, 0.80, 0.020;   % likely whale coda
            1.0, 0.95, 0.95, 0.70, 0.010];   % likely noise
[predictions, probabilities] = cpo_predict(features, model);
```

## Quick start: full pipeline (WAV to classification)

```matlab
cd matlab/
results = run_full_pipeline('path/to/recording.wav', 'path/to/Coda-detector');

% results.detected       did the detector find a coda?
% results.is_true_coda   CPO verdict, 1 = real whale, 0 = false alarm
% results.cpo_confidence probability in [0, 1]
% results.features       [Cs, Ae, Rt, FS, Dp]
```

This runs (all in MATLAB!) the detector, then feature extraction, then CPO validation.

## Running the tests

1. Set up the detector (see [`../detector_setup/SETUP.md`](../detector_setup/SETUP.md))
2. Edit `DETECTOR_PATH` at the top of `test_full_pipeline.m`
3. Run it:

```matlab
test_full_pipeline
```

Expected output:

```
Far-field whale                 YES       5       TP      100.0%
General noise                   NO        3       -       -
Echolocation noise              YES       5       FP      0.0%
```


## Verify MATLAB and Python agreement

```matlab
cpo_validate
```


## Files

| File | Description |
| - | - |
| `cpo_model_weights.mat` | Network weights, scaler, threshold (69 KB) |
| `cpo_load_model.m` | Load model into a struct |
| `cpo_predict.m` | Classify features as TP or FP |
| `extract_features.m` | Compute [Cs, Ae, Rt, FS, Dp] from detector output |
| `run_full_pipeline.m` | WAV to detector to features to CPO (end-to-end) |
| `test_full_pipeline.m` | Test on the detector's bundled audio files |
| `cpo_demo.m` | Quick demo with hardcoded example features |
| `cpo_validate.m` | Cross-check against Python reference outputs |

## How it works

The CPO model is a feedforward neural network:

```
Input [5 features] > StandardScaler > Linear(128) > ReLU > Linear(128) > ReLU > Linear(2) > Softmax > threshold
```

No Deep Learning Toolbox needed. 
The `.mat` file contains the weight matrices, bias vectors, scaler mean and scale, and the F1-optimal decision
threshold (0.2282).

Feature extraction (`extract_features.m`) takes the detector's `CurrentCodaDataMat` and `CurrentClickPos` as input.
