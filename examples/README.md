# Example clips: try the pretrained model

Four real example detections, one for each confusion-matrix outcome, so you can see how the
pretrained CPO classifier accepts and rejects, including its mistakes.

```bash
python3 run_examples.py
```

This loads the pretrained model and classifies each example from its stored features. No MATLAB
needed. Expected output:

| Clip | Ground truth | P(coda) | Model decision | Outcome |
| - | - | - | - | - |
| `tp_example.wav` | real coda | ~1.000 | coda | **TP**, correctly accepted |
| `fn_example.wav` | real coda | ~0.000 | noise | **FN**, a real coda the model misses |
| `tn_example.wav` | noise | ~0.000 | noise | **TN**, correctly rejected |
| `fp_example.wav` | noise | ~0.989 | coda | **FP**, noise the model wrongly accepts |

The model is confident even when wrong. The FN and FP clips are genuine failure cases, kept here on
purpose so the demo shows the error modes, not only the successes.

## What is in this folder
- `*_example.wav`, the four short audio clips (each is one detection from the synthetic dataset).
- `expected_results.csv`, the ground-truth label, the 5 features (Cs, Ae, Rt, FS, Dp), the model
  probability, decision, and quadrant for each clip.
- `run_examples.py`, loads the model and reproduces the table above.

## From raw WAV instead of stored features
`run_examples.py` uses the features that the MATLAB detector extracted at training time (stored in
`expected_results.csv`), so it runs without MATLAB. To go end-to-end from the raw `.wav` (detector
to features to decision), set up the detector (see `../detector_setup/SETUP.md`) and run:

```matlab
cd matlab/
results = run_full_pipeline('../examples/tp_example.wav', '../detector');
```
