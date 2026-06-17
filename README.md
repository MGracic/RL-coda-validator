# Sperm Whale Coda Validator (CPO Reinforcement Learning)

A Constrained Policy Optimization (CPO) model that decides whether a sperm whale coda detection is a
real coda (True Positive) or a False Positive. It works from 5 acoustic features. A pretrained model is included, and the classifier runs in both Python and MATLAB.

The full pipeline has two stages. A MATLAB click detector turns a raw `.wav` into click waveforms.
This CPO classifier then takes 5 features from those clicks and accepts or rejects the detection.

```
WAV > [MATLAB detector] > click waveforms > [5 features: Cs Ae Rt FS Dp] > [CPO classifier] > coda or missclassification
```

The detector is set up separately. The classifier is what lives in this repo.


## Quick start: try the pretrained model

No MATLAB needed. This classifies 4 bundled example detections, one per confusion-matrix outcome.

```bash
pip install -r requirements.txt
python3 examples/run_examples.py
```

You should see one TP, one FN, one TN, and one FP. The FN and FP are real mistakes, kept on purpose.
See [`examples/README.md`](examples/README.md).

## Requirements

Python (classifier, training, examples):
- Python 3.8 or newer (tested on 3.12.6), CPU only. Run `pip install -r requirements.txt`.

MATLAB (only for the full WAV to decision pipeline):
- MATLAB R2020b or newer (tested on R2024b) with the Signal Processing Toolbox.
- The click detector is not included. See [The detector](#the-detector-front-end) below.

## Run the validator (Python)

```python
import sys
sys.path.insert(0, "model")
from load_model import load_model, predict_features
import numpy as np

model, scaler, threshold = load_model()      # threshold = 0.2282

# Input: [Cs, Ae, Rt, FS, Dp] per detection
features = np.array([
    [2.5, 0.90, 0.85, 0.80, 0.020],   # whale-coda-like
    [1.0, 0.95, 0.95, 0.70, 0.010],   # noise-like
])
preds, probs = predict_features(features, model, scaler, threshold)
for i, (pred, prob) in enumerate(zip(preds, probs)):
    print(f"Detection {i+1}: {'coda' if pred else 'noise'}  P(coda)={prob:.4f}")
```

## Run the validator (MATLAB)

```matlab
cd matlab/
model = cpo_load_model();
[prediction, probability] = cpo_predict([2.5, 0.90, 0.85, 0.80, 0.020], model);
```

Python and MATLAB use the same F1-optimal decision threshold, 0.2282. A `threshold_balanced` value
of 0.1490 appears in `model/results_summary.json` as metadata only. It is not used.

## Validate detector output (Python)

Given click waveforms and times from the detector:

```python
from validate_detection import validate_coda
result = validate_coda(click_waveforms, click_times, fs=48000)
print("coda" if result['is_true_coda'] else "noise", result['confidence'])
```

## Run the full pipeline: WAV to decision (MATLAB)

First set up the detector once (see [below](#the-detector-front-end)), then:

```matlab
cd matlab/
results = run_full_pipeline('../examples/tp_example.wav', '../detector');
% results.is_true_coda    1 = real coda, 0 = false alarm
% results.cpo_confidence  probability in [0, 1]
```

## The detector (front-end)

The click detector is the Project-CETI Coda-detector
(<https://github.com/Project-CETI/Coda-detector>). It is not redistributed here, because it carries
no license that permits redistribution. You install it once. It is git-ignored and never part of
this package. Our own integration code lives in [`detector_setup/`](detector_setup/SETUP.md):

```bash
git clone https://github.com/Project-CETI/Coda-detector.git detector
cd detector && git checkout 9974e04          # exact commit used for the training features
git apply ../detector_setup/Cluster_codas.m.patch
cp ../detector_setup/github_detector_with_features.m .
```

Use the same detector at this commit. A different click detector could produce different output
the trained model has never seen.

## Retrain from scratch

The training data is not distributed, so you supply
your own labeled CSVs first. With them in place, training takes about 22 minutes on CPU.

```bash
# place train_split.csv, val_split.csv, test_split.csv in training/data/  (schema: training/data/README.md)
cd training/
python3 train_cpo_balanced.py      # writes a new model to ../model/ and overwrites the pretrained one
```

Required columns: `Cs,Ae,Rt,FS,Dp,label` (label = 1 coda, 0 noise). Extra columns are ignored. An
alternative reward variant is `python3 train_cpo_sum_version.py`.

## Input features

| # | Feature | Code | What it measures |
| - | - | - | - |
| 1 | Click Shape Coherence | `Cs` | Waveform similarity across clicks (higher means whale) |
| 2 | Amplitude Evenness | `Ae` | Uniformity of click amplitudes |
| 3 | Rhythm Timing | `Rt` | Regularity of inter-click intervals |
| 4 | Frequency Signature | `FS` | Energy ratio in the 2 to 12 kHz band |
| 5 | Decay Pattern | `Dp` | Click envelope shape (1 to 3 ms window) |

Extract features from click waveforms with `extract_coda_features.py` (Python) or
`matlab/extract_features.m` (MATLAB).

## How CPO training works

A 6-stage curriculum with progressively tighter false-positive-rate constraints:
1. S1 (80k steps): unconstrained, learn to rank coda against noise.
2. S2 to S5 (60k to 80k each): FPR budget tightens from 0.70 down to 0.35.
3. S6 (60k): dynamic constraint for the final polish.

The F1-optimal threshold (0.2282) is selected after training.

## Limitations

- The model was trained and tested on synthetic data (real codas mixed into real backgrounds). The
  headline 0.9476 ROC-AUC is synthetic held-out performance only.
- An earlier evaluation on real field recordings scored ROC-AUC around 0.52, which is near chance.
  Real-world generalization is not established. Validate on your own data before operational use.
- Feature values depend on the exact detector front-end. Substituting a different click detector
  invalidates the model.


## Folder structure

```
README.md
LICENSE                            MIT (does not cover the external detector)
CITATION.cff
requirements.txt
.gitignore                         ignores detector/, venvs, caches
extract_coda_features.py           feature extraction (Python)
validate_detection.py              clicks to features to coda or noise

model/                             pretrained model (ready to use)
    final_model.pt
    scaler.joblib
    load_model.py                  Python inference API
    results_summary.json

training/                          scripts and config to retrain (data not included)
    train_cpo_balanced.py
    train_cpo_sum_version.py
    configs/v4_balanced.yaml
    data/README.md                 required CSV schema, put your splits here

matlab/                            MATLAB implementation (mirror of the Python classifier)
    cpo_model_weights.mat
    cpo_load_model.m   cpo_predict.m   cpo_validate.m   cpo_demo.m
    extract_features.m
    run_full_pipeline.m            WAV to detector to features to CPO
    test_full_pipeline.m

detector_setup/                    our integration code for the external detector
    SETUP.md
    github_detector_with_features.m
    Cluster_codas.m.patch

examples/                          try the pretrained model (4 outcomes)
    README.md   run_examples.py   expected_results.csv
    tp_example.wav  fn_example.wav  tn_example.wav  fp_example.wav
```
