"""
Model training, evaluation, persistence, and single-match inference.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from data_pipeline import FEATURE_COLS, MODELS_DIR, TARGET_COL

log = logging.getLogger(__name__)

MODEL_PATH = MODELS_DIR / "xgb_model.pkl"
METRICS_PATH = MODELS_DIR / "metrics.json"

LABEL_NAMES = ["Away Win", "Draw", "Home Win"]


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_model(
    features_df: pd.DataFrame,
    n_iter: int = 25,
) -> Tuple[Pipeline, Dict]:
    """
    Train an XGBoost classifier with RandomizedSearchCV.

    Uses a time-based 80/20 split so the test set is always chronologically
    later than the training set.

    Returns (fitted_pipeline, metrics_dict).
    """
    X = features_df[FEATURE_COLS].values.astype(np.float32)
    y = features_df[TARGET_COL].values

    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    log.info("Training on %d samples, testing on %d.", len(X_train), len(X_test))

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )),
    ])

    param_dist = {
        "clf__n_estimators": [100, 200, 300, 400],
        "clf__max_depth": [3, 4, 5, 6, 7],
        "clf__learning_rate": [0.03, 0.05, 0.1, 0.15, 0.2],
        "clf__subsample": [0.6, 0.75, 0.85, 1.0],
        "clf__colsample_bytree": [0.6, 0.75, 0.85, 1.0],
        "clf__min_child_weight": [1, 3, 5, 7],
        "clf__gamma": [0, 0.1, 0.3, 0.5],
        "clf__reg_alpha": [0, 0.1, 0.5, 1.0],
    }

    search = RandomizedSearchCV(
        pipeline,
        param_dist,
        n_iter=n_iter,
        cv=3,
        scoring="f1_macro",
        random_state=42,
        n_jobs=-1,
        verbose=1,
        refit=True,
    )
    search.fit(X_train, y_train)

    best = search.best_estimator_
    y_pred = best.predict(X_test)
    y_proba = best.predict_proba(X_test)

    importances = best.named_steps["clf"].feature_importances_

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y_test, y_pred, average="weighted")),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(
            y_test,
            y_pred,
            target_names=LABEL_NAMES,
            output_dict=True,
        ),
        "feature_importances": dict(zip(FEATURE_COLS, importances.tolist())),
        "best_params": search.best_params_,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "label_distribution": {
            LABEL_NAMES[i]: int(np.sum(y_test == i)) for i in range(3)
        },
    }

    log.info(
        "Model trained — accuracy=%.3f  F1-macro=%.3f",
        metrics["accuracy"],
        metrics["f1_macro"],
    )
    return best, metrics


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def save_model(model: Pipeline, metrics: Dict) -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    log.info("Model saved to %s.", MODEL_PATH)


def load_model() -> Tuple[Optional[Pipeline], Optional[Dict]]:
    if not MODEL_PATH.exists():
        return None, None
    model = joblib.load(MODEL_PATH)
    metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
    return model, metrics


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


def predict_match(
    model: Pipeline,
    home_elo: float,
    away_elo: float,
    neutral: bool,
    home_win_rate: float,
    away_win_rate: float,
    home_goal_diff: float,
    away_goal_diff: float,
    h2h_win_rate: float = 0.5,
) -> Dict[str, float]:
    """
    Return outcome probabilities for a single match.

    Keys: 'away_win', 'draw', 'home_win'  (sum to 1.0).
    """
    X = np.array([[
        home_elo, away_elo, home_elo - away_elo,
        0.0 if neutral else 1.0,
        home_win_rate, away_win_rate, home_win_rate - away_win_rate,
        home_goal_diff, away_goal_diff, h2h_win_rate,
    ]], dtype=np.float32)

    probs = model.predict_proba(X)[0]  # [away_win, draw, home_win]
    return {
        "away_win": float(probs[0]),
        "draw": float(probs[1]),
        "home_win": float(probs[2]),
    }
