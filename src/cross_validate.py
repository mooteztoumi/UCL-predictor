"""5-fold cross-validation for an honest accuracy estimate.

A single train/test split (as in train_model.py) can land on a lucky or
unlucky split by chance, especially with ~700 rows. This script trains and
evaluates the exact same pipeline across 5 different splits and reports the
mean +/- std, which is a more trustworthy number to quote.

Usage:
    python -m src.cross_validate
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import StratifiedKFold

from src.features import FEATURE_COLS, build_features

DATA_PATH = Path("data/matches.csv")


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run `python build_real_data.py` first."
        )
    matches = pd.read_csv(DATA_PATH, parse_dates=["date"])
    features = build_features(matches)
    X, y = features[FEATURE_COLS], features["result"]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    accs, losses = [], []

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        base_model = HistGradientBoostingClassifier(
            max_depth=4, learning_rate=0.08, max_iter=300, random_state=42
        )
        model = CalibratedClassifierCV(base_model, method="isotonic", cv=4)
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)

        acc = accuracy_score(y_test, preds)
        loss = log_loss(y_test, probs, labels=model.classes_)
        accs.append(acc)
        losses.append(loss)
        print(f"Fold {fold}: accuracy={acc:.3f}, log_loss={loss:.3f}")

    print(f"\nMean accuracy: {np.mean(accs):.3f} (std {np.std(accs):.3f})")
    print(f"Mean log loss: {np.mean(losses):.3f} (std {np.std(losses):.3f})")
    print(f"Range: {np.min(accs):.3f} - {np.max(accs):.3f}")


if __name__ == "__main__":
    main()
