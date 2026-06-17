#!/usr/bin/env python3
"""
Run the pretrained classifier on the 4 bundled examples (one each for TP/FN/TN/FP).
Uses the stored detector-derived features, so no MATLAB is needed; prints decision vs expected.

    python3 run_examples.py
"""
import sys
import csv
import logging
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "model"))

import numpy as np
from load_model import load_model, predict_features

COLS = ["Cs", "Ae", "Rt", "FS", "Dp"]

logger = logging.getLogger(__name__)


def main():
    model, scaler, threshold = load_model()

    # the per-clip features + the outcome we expect live in this csv
    with open(HERE / "expected_results.csv", newline="") as fh:
        recs = list(csv.DictReader(fh))

    # pull the 5 features for every example into one array and classify in a single shot
    X = np.array([[float(r[c]) for c in COLS] for r in recs])
    preds, probs = predict_features(X, model, scaler, threshold)

    logger.info(f"CPO coda validator  |  decision threshold = {threshold:.4f}\n")
    # print(f"CPO coda validator  |  decision threshold = {threshold:.4f}\n")
    head = f"{'clip':<16}{'true':<7}{'P(coda)':<10}{'decision':<10}{'quadrant':<9}{'result'}"
    logger.info(head)
    # print(head)
    logger.info("-" * len(head))
    # print("-" * len(head))

    ok_all = True
    for r, pr, pb in zip(recs, preds, probs):
        truth = "coda" if int(r["true_label"]) == 1 else "noise"
        call = "coda" if int(pr) == 1 else "noise"      # what the model decided
        hit = call == r["decision"]                     # does it match the expected quadrant?
        ok_all &= hit
        logger.info(f"{r['example_file']:<16}{truth:<7}{pb:<10.4f}{call:<10}"
              f"{r['quadrant']:<9}{'PASS' if hit else 'FAIL'}")
        # print(f"{r['example_file']:<16}{truth:<7}{pb:<10.4f}{call:<10}"
        #       f"{r['quadrant']:<9}{'PASS' if hit else 'FAIL'}")

    logger.info("\n" + ("All 4 examples reproduced their expected outcome."
                  if ok_all else "MISMATCH — see FAIL rows above."))
    # print("\n" + ("All 4 examples reproduced their expected outcome."
    #               if ok_all else "MISMATCH — see FAIL rows above."))
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    main()
