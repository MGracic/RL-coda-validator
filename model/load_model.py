#!/usr/bin/env python3
"""
Load and run the pretrained balanced CPO model.
Hands back the model, its feature scaler, and the F1-optimal threshold (0.2282).
"""

import sys
import torch
import joblib
import logging
import numpy as np
import torch.nn as nn
from pathlib import Path
import torch.nn.functional as F


MODEL_DIR = Path(__file__).parent

logger = logging.getLogger(__name__)


class DualHeadActorCriticSimple(nn.Module):
    # dual-head actor-critic from CPO training; at inference we only read the policy head
    def __init__(self, obs_dim: int = 5, hidden=(128, 128), dropout_p=0.1):
        super().__init__()
        layers = []
        d = obs_dim
        for h in hidden:
            layers.extend([nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout_p)])
            d = h
        self.backbone = nn.Sequential(*layers)
        # the heads. NOTE: these attribute names map straight onto the saved weight keys,
        # so don't rename them or load_state_dict will choke.
        self.policy_head = nn.Linear(hidden[-1], 2)
        self.reward_value_head = nn.Linear(hidden[-1], 1)
        self.cost_value_head = nn.Linear(hidden[-1], 1)
        self.uncertainty_head = nn.Linear(hidden[-1], 1)

    def forward(self, x):
        z = self.backbone(x)
        return {
            'logits': self.policy_head(z),
            'reward_value': self.reward_value_head(z).squeeze(-1),
            'cost_value': self.cost_value_head(z).squeeze(-1),
            'uncertainty': torch.sigmoid(self.uncertainty_head(z)).squeeze(-1),
        }

    def get_probs(self, x):
        # P(coda) = softmax over the 2 logits
        with torch.no_grad():
            out = self.forward(x)
            p = F.softmax(out['logits'], dim=-1)
        return p[:, 1]

    def predict(self, x, threshold=0.5):
        return (self.get_probs(x) >= threshold).int()


def load_model():
    # returns: (model in eval mode, fitted StandardScaler, decision threshold)
    ckpt = torch.load(MODEL_DIR / "final_model.pt", map_location='cpu')

    model = DualHeadActorCriticSimple(obs_dim=5, hidden=(128, 128), dropout_p=0.1)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    scaler = joblib.load(MODEL_DIR / "scaler.joblib")

    thr = ckpt.get('threshold', ckpt.get('threshold_f1_optimal', 0.2282))
    return model, scaler, thr


def predict_features(features, model=None, scaler=None, threshold=None):
    # features: (n,5) or (5,) array of [Cs,Ae,Rt,FS,Dp]
    # returns: (preds 0/1, probs) - coda(1) vs noise(0) per detection
    if model is None or scaler is None:
        model, scaler, threshold = load_model()

    X = np.atleast_2d(features).astype(np.float32)
    Xs = scaler.transform(X)             # standardise with the SAME scaler used in training
    with torch.no_grad():
        p = model.get_probs(torch.tensor(Xs, dtype=torch.float32)).numpy()
        y = (p >= threshold).astype(int)
    return y, p


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logger.info("Loading CPO Balanced Model...")
    # print("Loading CPO Balanced Model...")
    model, scaler, threshold = load_model()
    logger.info("Model loaded successfully!")
    # print("Model loaded successfully!")
    logger.info(f"F1-Optimal threshold: {threshold:.4f}")
    # print(f"F1-Optimal threshold: {threshold:.4f}")

    tmp = np.array([
        [2.5, 0.9, 0.85, 0.8, 0.02],
        [1.0, 0.95, 0.95, 0.7, 0.01],
    ])
    preds, probs = predict_features(tmp, model, scaler, threshold)
    logger.info("\nExample predictions:")
    # print("\nExample predictions:")
    for i, (pr, pb) in enumerate(zip(preds, probs)):
        logger.info(f"  Sample {i+1}: {'TP' if pr == 1 else 'FP'} (prob={pb:.4f})")
        # print(f"  Sample {i+1}: {'TP' if pr == 1 else 'FP'} (prob={pb:.4f})")
