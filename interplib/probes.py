"""Generic linear-probe utilities shared across projects."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


def make_probe(C: float = 1.0) -> Pipeline:
    """Standardise -> logistic regression."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def cv_accuracy(X, y, C: float = 1.0, n_splits: int = 5, seed: int = 0) -> float:
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return float(cross_val_score(make_probe(C), X, y, cv=cv, scoring="accuracy").mean())


def group_cv_accuracy(X, y, groups, C: float = 1.0, n_splits: int = 5,
                      seed: int = 0) -> float:
    """CV accuracy where all samples of a group (e.g. an item) stay in the
    same fold -- test groups are never seen in training."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return float(
        cross_val_score(make_probe(C), X, y, groups=groups, cv=cv,
                        scoring="accuracy").mean()
    )


def transfer_accuracy(X_train, y_train, X_test, y_test, C: float = 1.0) -> float:
    """Train on one distribution, test on another."""
    return float(make_probe(C).fit(X_train, y_train).score(X_test, y_test))


def fit_weights(X, y, C: float = 1.0) -> np.ndarray:
    """Decoder weight vector on already-standardised features."""
    return LogisticRegression(C=C, max_iter=5000).fit(X, y).coef_.ravel()


def angle_deg(w1: np.ndarray, w2: np.ndarray) -> float:
    cos = float(np.dot(w1, w2) / (np.linalg.norm(w1) * np.linalg.norm(w2)))
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
