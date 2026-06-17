#!/usr/bin/env python3
"""
CPO Training - SUM VERSION

This tests whether using the aggregate feature sum as reward signal  performs differently from the binary reward approach.

Everything else (architecture, constraint, stages, data) is IDENTICAL.
"""

import os
import sys
import yaml
import time
import torch
import logging
import warnings
import numpy as np
import pandas as pd
import torch.nn as nn
from pathlib import Path
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                            precision_score, recall_score, classification_report,
                            roc_curve, confusion_matrix, precision_recall_curve)
import joblib


warnings.filterwarnings('ignore')
from collections import defaultdict
from typing import Dict, Tuple, Optional, List, Any


BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

CONFIG_FILE = BASE_DIR / "configs/v4_balanced.yaml"
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR.parent / "model_sum_version"
RANDOM_SEED = 48

FEATURE_COLS = ['Cs', 'Ae', 'Rt', 'FS', 'Dp']

logger = logging.getLogger(__name__)


class DualHeadActorCriticSimple(nn.Module):
    """Dual-head actor-critic for CPO"""

    def __init__(self, obs_dim: int, hidden=(128, 128), dropout_p=0.1):
        super().__init__()

        layers = []
        in_dim = obs_dim
        for h_dim in hidden:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.ReLU(),
                nn.Dropout(dropout_p),
            ])
            in_dim = h_dim
        self.backbone = nn.Sequential(*layers)

        self.policy_head = nn.Linear(hidden[-1], 2)
        self.reward_value_head = nn.Linear(hidden[-1], 1)
        self.cost_value_head = nn.Linear(hidden[-1], 1)
        self.uncertainty_head = nn.Linear(hidden[-1], 1)

    def forward(self, x):
        features = self.backbone(x)
        logits = self.policy_head(features)
        reward_value = self.reward_value_head(features).squeeze(-1)
        cost_value = self.cost_value_head(features).squeeze(-1)
        uncertainty = torch.sigmoid(self.uncertainty_head(features)).squeeze(-1)
        return {
            'logits': logits,
            'reward_value': reward_value,
            'cost_value': cost_value,
            'uncertainty': uncertainty,
        }

    def get_action_probs(self, x):
        with torch.no_grad():
            outputs = self.forward(x)
            probs = F.softmax(outputs['logits'], dim=-1)
        return probs[:, 1]

    def predict(self, x, deterministic=True):
        with torch.no_grad():
            outputs = self.forward(x)
            if deterministic:
                actions = torch.argmax(outputs['logits'], dim=-1)
            else:
                probs = F.softmax(outputs['logits'], dim=-1)
                actions = torch.multinomial(probs, 1).squeeze(-1)
        return actions


class BalancedCPOTrainer:
    """CPO Trainer - SUM VERSION: reward = sigmoid(sum of normalized features)"""

    def __init__(self, model, config: dict):
        self.model = model
        self.config = config

        train_cfg = config.get('train', {})
        self.lr = train_cfg.get('lr_init', 3e-4)
        self.clip_range = train_cfg.get('clip', 0.15)
        self.entropy_coef = train_cfg.get('entcoef_init', 0.08)

        cpo_cfg = train_cfg.get('cpo', {})
        self.alpha = cpo_cfg.get('alpha', 0.30)
        self.beta = cpo_cfg.get('beta', 0.90)

        self.stage_alphas = config.get('stage_alphas', {
            'S1': None, 'S2': 0.70, 'S3': 0.55,
            'S4': 0.45, 'S5': 0.35, 'S6': None
        })

        self.p_neg = 0.5
        self.budget = self.alpha * self.p_neg
        self.budget_safety = self.beta * self.budget

        self.constraint_penalty = 0.5  # initial penalty
        self.penalty_max = 5.0         # max penalty
        self.penalty_min = 0.1         # min penalty

        self.current_stage = 'S1'
        self.constraint_enabled = False

        self.optimizer = torch.optim.Adam(model.parameters(), lr=self.lr, eps=1e-5)
        self.stats = defaultdict(list)

    def set_stage(self, stage: str):
        self.current_stage = stage
        stage_alpha = self.stage_alphas.get(stage)

        if stage_alpha is not None:
            self.alpha = stage_alpha
            self.budget = self.alpha * self.p_neg
            self.budget_safety = self.beta * self.budget
            self.constraint_enabled = True
            logger.info(f"  Stage {stage}: alpha={self.alpha:.2f}, budget={self.budget_safety:.4f}, constraint=ON")
            # print(f"  Stage {stage}: alpha={self.alpha:.2f}, budget={self.budget_safety:.4f}, constraint=ON")
        else:
            self.constraint_enabled = (stage != 'S1')
            logger.info(f"  Stage {stage}: constraint={'ON (dynamic)' if self.constraint_enabled else 'OFF'}")
            # print(f"  Stage {stage}: constraint={'ON (dynamic)' if self.constraint_enabled else 'OFF'}")

    def train_step(self, X_batch, y_batch):
        self.model.train()

        X_tensor = torch.tensor(X_batch, dtype=torch.float32)
        y_tensor = torch.tensor(y_batch, dtype=torch.long)

        outputs = self.model(X_tensor)
        logits = outputs['logits']
        reward_value = outputs['reward_value']
        cost_value = outputs['cost_value']

        # ============================================================
        # SUM VERSION CHANGE (Eq 11):
        # POLICY LOSS uses feature-sum soft targets instead of true labels.
        # ============================================================
        feature_sum = X_tensor.sum(dim=1)  # Sum of 5 standardized features
        soft_target = torch.sigmoid(feature_sum)  # Map to [0, 1]

        soft_labels = torch.stack([1 - soft_target, soft_target], dim=1)
        log_probs = F.log_softmax(logits, dim=-1)
        policy_loss = -(soft_labels * log_probs).sum(dim=-1).mean()

        with torch.no_grad():
            preds = torch.argmax(logits, dim=-1)

        is_negative = (y_tensor == 0)
        is_positive = (y_tensor == 1)
        is_fp = (preds == 1) & is_negative
        is_fn = (preds == 0) & is_positive

        batch_fpr = is_fp.float().sum() / (is_negative.sum() + 1e-8)
        batch_fnr = is_fn.float().sum() / (is_positive.sum() + 1e-8)
        batch_fpr = batch_fpr.item()
        batch_fnr = batch_fnr.item()

        constraint_loss = torch.tensor(0.0)
        constraint_violated = False

        if self.constraint_enabled and self.budget_safety is not None:
            # Check FPR constraint
            if batch_fpr > self.budget_safety:
                constraint_violated = True
                violation = batch_fpr - self.budget_safety

                fp_mask = is_fp.float()
                fp_logits = logits[:, 1] * fp_mask
                constraint_loss = self.constraint_penalty * violation * fp_logits.mean()

                self.constraint_penalty = min(self.constraint_penalty * 1.02, self.penalty_max)
            else:
                self.constraint_penalty = max(self.constraint_penalty * 0.98, self.penalty_min)

        reward_target = soft_target.detach()
        reward_vf_loss = F.mse_loss(reward_value, reward_target)

        cost_target = is_fp.float()
        cost_vf_loss = F.mse_loss(cost_value, cost_target)

        # Entropy bonus (higher for balanced training)
        probs = F.softmax(logits, dim=-1)
        entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=-1).mean()

        # Total loss
        total_loss = (
            policy_loss +
            0.5 * constraint_loss +
            0.3 * reward_vf_loss +
            0.3 * cost_vf_loss -
            self.entropy_coef * entropy
        )

        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
        self.optimizer.step()

        return {
            'total_loss': total_loss.item(),
            'policy_loss': policy_loss.item(),
            'constraint_loss': constraint_loss.item() if isinstance(constraint_loss, torch.Tensor) else constraint_loss,
            'batch_fpr': batch_fpr,
            'batch_fnr': batch_fnr,
            'constraint_violated': constraint_violated,
            'penalty': self.constraint_penalty,
        }


def evaluate_model(model, X, y, threshold=0.5):
    """Evaluate model performance"""
    model.eval()
    X_tensor = torch.tensor(X, dtype=torch.float32)

    with torch.no_grad():
        probs = model.get_action_probs(X_tensor).numpy()
        preds = (probs >= threshold).astype(int)

    acc = accuracy_score(y, preds)
    f1 = f1_score(y, preds)
    precision = precision_score(y, preds, zero_division=0)
    recall = recall_score(y, preds, zero_division=0)

    try:
        auc = roc_auc_score(y, probs)
    except:
        auc = 0.5

    tn, fp, fn, tp = confusion_matrix(y, preds).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall,
        'roc_auc': auc,
        'fpr': fpr,
        'probs': probs,
    }


def find_f1_optimal_threshold(y_true, probs):
    """Find threshold that maximizes F1 score"""
    precision_arr, recall_arr, thresholds = precision_recall_curve(y_true, probs)

    # Compute F1
    f1_scores = 2 * (precision_arr * recall_arr) / (precision_arr + recall_arr + 1e-8)

    # Find best
    best_idx = np.argmax(f1_scores[:-1])
    best_threshold = thresholds[best_idx]
    best_f1 = f1_scores[best_idx]
    
    best_precision = precision_arr[best_idx]
    best_recall = recall_arr[best_idx]

    return best_threshold, best_f1, best_precision, best_recall


def find_balanced_threshold(y_true, probs, target_f1=0.90):
    """Find threshold that achieves target F1 with best AUC"""
    thresholds = np.linspace(0.1, 0.9, 50)
    best_thresh = 0.5
    best_score = 0

    for thresh in thresholds:
        preds = (probs >= thresh).astype(int)
        f1 = f1_score(y_true, preds)
        recall = recall_score(y_true, preds)
        precision = precision_score(y_true, preds, zero_division=0)

        balance_score = 1 - abs(precision - recall)
        score = f1 * 0.7 + balance_score * 0.3

        if score > best_score:
            best_score = score
            best_thresh = thresh

    return best_thresh


def run_training():
    """Run full 6-stage CPO training - SUM VERSION (Eq 11)"""

    logger.info("="*70)
    # print("="*70)
    logger.info("CPO TRAINING - SUM VERSION (Eq 11)")
    # print("CPO TRAINING - SUM VERSION (Eq 11)")
    logger.info("Reward = sigmoid(sum of 5 normalized features)")
    # print("Reward = sigmoid(sum of 5 normalized features)")
    logger.info("="*70)
    # print("="*70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(CONFIG_FILE, 'r') as f:
        config = yaml.safe_load(f)

    logger.info(f"\nConfig: {CONFIG_FILE.name}")
    # print(f"\nConfig: {CONFIG_FILE.name}")
    logger.info(f"  Alpha (FPR target): {config['train']['cpo']['alpha']} (RELAXED)")
    # print(f"  Alpha (FPR target): {config['train']['cpo']['alpha']} (RELAXED)")
    logger.info(f"  Threshold method: F1-optimal (BALANCED)")
    # print(f"  Threshold method: F1-optimal (BALANCED)")
    logger.info(f"  Reward: SUM of normalized features (NOT binary)")
    # print(f"  Reward: SUM of normalized features (NOT binary)")

    # Load data
    logger.info("\n1. Loading data...")
    # print("\n1. Loading data...")
    train_df = pd.read_csv(DATA_DIR / "train_split.csv")
    val_df = pd.read_csv(DATA_DIR / "val_split.csv")
    test_df = pd.read_csv(DATA_DIR / "test_split.csv")

    X_train = train_df[FEATURE_COLS].values.astype(np.float32)
    y_train = train_df['label'].values
    X_val = val_df[FEATURE_COLS].values.astype(np.float32)
    y_val = val_df['label'].values
    X_test = test_df[FEATURE_COLS].values.astype(np.float32)
    y_test = test_df['label'].values

    logger.info(f"  Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    # print(f"  Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # Standardize
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    joblib.dump(scaler, OUTPUT_DIR / "scaler.joblib")

    # Create model
    logger.info("\n2. Creating model...")
    # print("\n2. Creating model...")
    model = DualHeadActorCriticSimple(obs_dim=5, hidden=(128, 128), dropout_p=0.1)
    logger.info(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    # print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    trainer = BalancedCPOTrainer(model, config)

    stages = config['stages']
    logger.info("\n3. Training stages (RELAXED constraints):")
    # print("\n3. Training stages (RELAXED constraints):")
    for stage, steps in stages.items():
        alpha = config.get('stage_alphas', {}).get(stage, 'dynamic')
        logger.info(f"  {stage}: {steps:,} steps, alpha={alpha}")
        # print(f"  {stage}: {steps:,} steps, alpha={alpha}")

    # Training
    logger.info("\n" + "="*70)
    # print("\n" + "="*70)
    logger.info("STARTING SUM VERSION TRAINING")
    # print("STARTING SUM VERSION TRAINING")
    logger.info("="*70)
    # print("="*70)

    global_step = 0
    batch_size = 64
    best_val_auc = 0
    best_val_f1 = 0
    best_model_state = None
    training_history = []

    start_time = time.time()

    for stage, total_steps in stages.items():
        logger.info(f"\n{'='*50}")
        # print(f"\n{'='*50}")
        logger.info(f"STAGE {stage}: {total_steps:,} steps")
        # print(f"STAGE {stage}: {total_steps:,} steps")
        logger.info(f"{'='*50}")
        # print(f"{'='*50}")

        trainer.set_stage(stage)

        for step in range(total_steps):
            idx = np.random.choice(len(X_train), batch_size, replace=False)
            X_batch = X_train[idx]
            y_batch = y_train[idx]

            metrics = trainer.train_step(X_batch, y_batch)
            global_step += 1

            if step % 2000 == 0 or step == total_steps - 1:
                val_metrics = evaluate_model(model, X_val, y_val)

                elapsed = time.time() - start_time
                logger.info(f"  Step {step:,}/{total_steps:,} | "
                      f"Loss: {metrics['total_loss']:.4f} | "
                      f"FPR: {metrics['batch_fpr']:.3f} | "
                      f"Val AUC: {val_metrics['roc_auc']:.4f} | "
                      f"Val F1: {val_metrics['f1']:.4f} | "
                      f"Time: {elapsed/60:.1f}m")
                # print(f"  Step {step:,}/{total_steps:,} | "
                #       f"Loss: {metrics['total_loss']:.4f} | "
                #       f"FPR: {metrics['batch_fpr']:.3f} | "
                #       f"Val AUC: {val_metrics['roc_auc']:.4f} | "
                #       f"Val F1: {val_metrics['f1']:.4f} | "
                #       f"Time: {elapsed/60:.1f}m")

                # Track best by AUC (primary) and F1 (secondary)
                if val_metrics['roc_auc'] > best_val_auc or \
                   (val_metrics['roc_auc'] == best_val_auc and val_metrics['f1'] > best_val_f1):
                    best_val_auc = val_metrics['roc_auc']
                    best_val_f1 = val_metrics['f1']
                    best_model_state = model.state_dict().copy()
                    logger.info(f"    ★ New best: AUC={best_val_auc:.4f}, F1={best_val_f1:.4f}")
                    # print(f"    ★ New best: AUC={best_val_auc:.4f}, F1={best_val_f1:.4f}")

                training_history.append({
                    'stage': stage,
                    'step': global_step,
                    'val_auc': val_metrics['roc_auc'],
                    'val_f1': val_metrics['f1'],
                    'val_fpr': val_metrics['fpr'],
                })

        # End of stage
        val_metrics = evaluate_model(model, X_val, y_val)
        logger.info(f"\n  Stage {stage} complete: Val AUC={val_metrics['roc_auc']:.4f}, F1={val_metrics['f1']:.4f}")
        # print(f"\n  Stage {stage} complete: Val AUC={val_metrics['roc_auc']:.4f}, F1={val_metrics['f1']:.4f}")

        torch.save({
            'model_state': model.state_dict(),
            'stage': stage,
            'global_step': global_step,
        }, OUTPUT_DIR / f"checkpoint_{stage}.pt")

    # Final evaluation
    logger.info("\n" + "="*70)
    # print("\n" + "="*70)
    logger.info("FINAL EVALUATION (SUM VERSION)")
    # print("FINAL EVALUATION (SUM VERSION)")
    logger.info("="*70)
    # print("="*70)

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        logger.info(f"Loaded best model (Val AUC: {best_val_auc:.4f}, F1: {best_val_f1:.4f})")
        # print(f"Loaded best model (Val AUC: {best_val_auc:.4f}, F1: {best_val_f1:.4f})")

    # Find F1-optimal threshold
    val_metrics = evaluate_model(model, X_val, y_val)
    opt_thresh, opt_f1, opt_prec, opt_recall = find_f1_optimal_threshold(y_val, val_metrics['probs'])
    logger.info(f"\nF1-Optimal threshold: {opt_thresh:.4f}")
    # print(f"\nF1-Optimal threshold: {opt_thresh:.4f}")
    logger.info(f"  -> F1={opt_f1:.4f}, Precision={opt_prec:.4f}, Recall={opt_recall:.4f}")
    # print(f"  -> F1={opt_f1:.4f}, Precision={opt_prec:.4f}, Recall={opt_recall:.4f}")

    # Also try balanced threshold
    bal_thresh = find_balanced_threshold(y_val, val_metrics['probs'])
    logger.info(f"Balanced threshold: {bal_thresh:.4f}")
    # print(f"Balanced threshold: {bal_thresh:.4f}")

    # Test with F1-optimal threshold
    logger.info("\n--- TEST SET RESULTS (SUM VERSION, F1-Optimal Threshold) ---")
    # print("\n--- TEST SET RESULTS (SUM VERSION, F1-Optimal Threshold) ---")
    test_metrics = evaluate_model(model, X_test, y_test, threshold=opt_thresh)

    logger.info(f"\n  Accuracy:  {test_metrics['accuracy']:.4f}")
    # print(f"\n  Accuracy:  {test_metrics['accuracy']:.4f}")
    logger.info(f"  F1 Score:  {test_metrics['f1']:.4f}")
    # print(f"  F1 Score:  {test_metrics['f1']:.4f}")
    logger.info(f"  Precision: {test_metrics['precision']:.4f}")
    # print(f"  Precision: {test_metrics['precision']:.4f}")
    logger.info(f"  Recall:    {test_metrics['recall']:.4f}")
    # print(f"  Recall:    {test_metrics['recall']:.4f}")
    logger.info(f"  ROC-AUC:   {test_metrics['roc_auc']:.4f}")
    # print(f"  ROC-AUC:   {test_metrics['roc_auc']:.4f}")
    logger.info(f"  FPR:       {test_metrics['fpr']:.4f}")
    # print(f"  FPR:       {test_metrics['fpr']:.4f}")

    # Compare with original CPO Balanced AND RandomForest
    logger.info("\n--- COMPARISON ---")
    # print("\n--- COMPARISON ---")
    rf_auc = 0.9625
    original_auc = 0.9476  # CPO Balanced result from CLAUDE.md
    logger.info(f"  RandomForest ROC-AUC:       {rf_auc:.4f}")
    # print(f"  RandomForest ROC-AUC:       {rf_auc:.4f}")
    logger.info(f"  CPO Balanced ROC-AUC:       {original_auc:.4f} (binary reward)")
    # print(f"  CPO Balanced ROC-AUC:       {original_auc:.4f} (binary reward)")
    logger.info(f"  CPO Sum Version ROC-AUC:    {test_metrics['roc_auc']:.4f} (feature sum reward)")
    # print(f"  CPO Sum Version ROC-AUC:    {test_metrics['roc_auc']:.4f} (feature sum reward)")

    if test_metrics['roc_auc'] > original_auc:
        logger.info(f"  -> Sum version BETTER than balanced by {(test_metrics['roc_auc'] - original_auc)*100:.2f}%")
        # print(f"  -> Sum version BETTER than balanced by {(test_metrics['roc_auc'] - original_auc)*100:.2f}%")
    else:
        logger.info(f"  -> Balanced version better by {(original_auc - test_metrics['roc_auc'])*100:.2f}%")
        # print(f"  -> Balanced version better by {(original_auc - test_metrics['roc_auc'])*100:.2f}%")

    if test_metrics['roc_auc'] > rf_auc:
        logger.info(f"  -> Sum version BEATS RandomForest by {(test_metrics['roc_auc'] - rf_auc)*100:.2f}%!")
        # print(f"  -> Sum version BEATS RandomForest by {(test_metrics['roc_auc'] - rf_auc)*100:.2f}%!")

    # Save
    torch.save({
        'model_state': model.state_dict(),
        'scaler_path': 'scaler.joblib',
        'threshold_f1_optimal': opt_thresh,
        'threshold_balanced': bal_thresh,
        'test_metrics': test_metrics,
        'config': config,
        'reward_type': 'sum_of_normalized_features',
    }, OUTPUT_DIR / "final_model.pt")

    results = {
        'test_accuracy': test_metrics['accuracy'],
        'test_f1': test_metrics['f1'],
        'test_precision': test_metrics['precision'],
        'test_recall': test_metrics['recall'],
        'test_roc_auc': test_metrics['roc_auc'],
        'test_fpr': test_metrics['fpr'],
        'threshold_f1_optimal': opt_thresh,
        'threshold_balanced': bal_thresh,
        'best_val_auc': best_val_auc,
        'best_val_f1': best_val_f1,
        'total_steps': global_step,
        'training_time_minutes': (time.time() - start_time) / 60,
        'reward_type': 'sum_of_normalized_features',
    }

    pd.DataFrame([results]).to_json(OUTPUT_DIR / "results_summary.json", indent=2)
    pd.DataFrame(training_history).to_csv(OUTPUT_DIR / "training_history.csv", index=False)

    logger.info(f"\n{'='*70}")
    # print(f"\n{'='*70}")
    logger.info("SUM VERSION TRAINING COMPLETE")
    # print("SUM VERSION TRAINING COMPLETE")
    logger.info(f"{'='*70}")
    # print(f"{'='*70}")
    logger.info(f"Results saved to: {OUTPUT_DIR}")
    # print(f"Results saved to: {OUTPUT_DIR}")
    logger.info(f"Training time: {results['training_time_minutes']:.1f} minutes")
    # print(f"Training time: {results['training_time_minutes']:.1f} minutes")

    return test_metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    run_training()
