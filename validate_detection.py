#!/usr/bin/env python3
"""
Detector output -> coda/noise call.
Extracts 5 features from clicks + times, then classifies with CPO model.
This is the Python side of matlab/run_full_pipeline.m (everything after the detector).

    from validate_detection import validate_coda
    r = validate_coda(click_waveforms, click_times, fs=48000)

    # or, against a .mat the detector dumped:
    python3 validate_detection.py detector_output.mat
"""

import sys
import logging
import numpy as np
import scipy.io as sio
from pathlib import Path
from load_model import load_model, predict_features
from extract_coda_features import make_cs_exact, make_ae_exact, make_rt_exact, make_fs_exact, make_dp_exact

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "model"))




logger = logging.getLogger(__name__)


def extract_features(click_waveforms, click_times, fs=48000):
    # click_waveforms: list of 1-D arrays OR an [N x S] matrix;  click_times: seconds;  fs: rate
    # returns: dict with Cs, Ae, Rt, FS, Dp
    if isinstance(click_waveforms, np.ndarray) and click_waveforms.ndim == 2:
        # a matrix came in (e.g. from MATLAB) - split it into a list of rows
        click_waveforms = [click_waveforms[i, :] for i in range(click_waveforms.shape[0])]
    click_times = np.asarray(click_times).flatten()

    return {
        'Cs': make_cs_exact(click_waveforms),
        'Ae': make_ae_exact(click_waveforms),
        'Rt': make_rt_exact(click_times),
        'FS': make_fs_exact(click_waveforms, fs, f1=2000, f2=12000),
        'Dp': make_dp_exact(click_waveforms, fs, t1=0.001, t2=0.003),
    }


def validate_coda(click_waveforms, click_times, fs=48000, model=None, scaler=None, threshold=None):
    # click_waveforms, click_times, fs: one detection;  model/scaler/threshold: optional (auto-loaded)
    # returns: dict(is_true_coda: bool, confidence: float, features: dict)
    if model is None or scaler is None:
        model, scaler, threshold = load_model()

    f = extract_features(click_waveforms, click_times, fs)
    x = np.array([[f['Cs'], f['Ae'], f['Rt'], f['FS'], f['Dp']]])   # column order matters here
    preds, probs = predict_features(x, model, scaler, threshold)

    return {
        'is_true_coda': bool(preds[0]),
        'confidence': float(probs[0]),
        'features': f,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    if len(sys.argv) > 1:
        # detector dumped a .mat - pull the click matrix + positions out of it
        
        mat = sys.argv[1]
        logger.info(f"Loading detector output from {mat}")
        # print(f"Loading detector output from {mat}")
        
        d = sio.loadmat(mat)

        wf = d['CurrentCodaDataMat']
        ct = d['CurrentClickPos'].flatten()
        fs = int(d.get('Fs', 48000))

        r = validate_coda(wf, ct, fs)
        tag = "TRUE WHALE CODA" if r['is_true_coda'] else "FALSE POSITIVE"
        logger.info(f"\nResult: {tag} (confidence: {r['confidence']:.1%})")
        # print(f"\nResult: {tag} (confidence: {r['confidence']:.1%})")
        ff = r['features']
        logger.info(f"Features: Cs={ff['Cs']:.3f}  Ae={ff['Ae']:.3f}  Rt={ff['Rt']:.3f}  "
              f"FS={ff['FS']:.3f}  Dp={ff['Dp']:.4f}")
        # print(f"Features: Cs={ff['Cs']:.3f}  Ae={ff['Ae']:.3f}  Rt={ff['Rt']:.3f}  "
        #       f"FS={ff['FS']:.3f}  Dp={ff['Dp']:.4f}")
    else:
        # no file given -> just show the model on a couple of canned feature vectors
        logger.info("CPO Coda Validator — Demo with Pre-computed Features")
        # print("CPO Coda Validator — Demo with Pre-computed Features")
        logger.info("=" * 55)
        # print("=" * 55)

        model, scaler, threshold = load_model()

        tp = np.array([[2.5, 0.90, 0.85, 0.80, 0.020]])   # looks like a real coda
        preds, probs = predict_features(tp, model, scaler, threshold)
        logger.info(f"\nWhale coda features:   {'TP' if preds[0] else 'FP'}  (confidence: {probs[0]:.4f})")
        # print(f"\nWhale coda features:   {'TP' if preds[0] else 'FP'}  (confidence: {probs[0]:.4f})")
        logger.info(f"  Cs=2.500  Ae=0.900  Rt=0.850  FS=0.800  Dp=0.0200")
        # print(f"  Cs=2.500  Ae=0.900  Rt=0.850  FS=0.800  Dp=0.0200")

        fp = np.array([[1.0, 0.95, 0.95, 0.70, 0.010]])   # looks like noise
        preds, probs = predict_features(fp, model, scaler, threshold)
        logger.info(f"\nFalse alarm features:  {'TP' if preds[0] else 'FP'}  (confidence: {probs[0]:.4f})")
        # print(f"\nFalse alarm features:  {'TP' if preds[0] else 'FP'}  (confidence: {probs[0]:.4f})")
        logger.info(f"  Cs=1.000  Ae=0.950  Rt=0.950  FS=0.700  Dp=0.0100")
        # print(f"  Cs=1.000  Ae=0.950  Rt=0.950  FS=0.700  Dp=0.0100")

        logger.info(f"\nTo validate actual detector output, run:")
        # print(f"\nTo validate actual detector output, run:")
        logger.info(f"  python3 validate_detection.py detector_output.mat")
        # print(f"  python3 validate_detection.py detector_output.mat")
