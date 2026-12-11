"""Train the Win/Draw/Loss classifier on the merged (Kaggle + current-season)
dataset and save the model + full LeagueState (Elo/form/h2h/stat averages).

Usage:
    python -m src.train_model
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, log_loss
from sklearn.model_selection import train_test_split

from src.features import FEATURE_COLS, build_features
from src.state import STAT_METRICS, LeagueState

DATA_PATH = Path("data/matches.csv")
MODEL_PATH = Path("models/model.joblib")
STATE_PATH = Path("models/league_state.joblib")


def load_matches() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run `python build_real_data.py` first "
            "(needs data/kaggle_raw.csv)."
        )
    return pd.read_csv(DATA_PATH, parse_dates=["date"])


def main():
    matches = load_matches()
    features = build_features(matches)

    X, y = features[FEATURE_COLS], features["result"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # HistGradientBoostingClassifier handles NaN natively - important here
    # since stat-average features are missing until a team has enough
    # match history, and ~3% of Kaggle rows lack detailed stats entirely.
    # Wrapped in CalibratedClassifierCV: raw boosted-tree probabilities on a
    # dataset this size tend toward overconfident 0.0/1.0 outputs, so we
    # calibrate against held-out folds to get probabilities that actually
    # mean what they say.
    base_model = HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.08, max_iter=300, random_state=42
    )
    model = CalibratedClassifierCV(base_model, method="isotonic", cv=4)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)

    print("\n--- Evaluation ---")
    print(f"Training rows: {len(X_train)}  |  Test rows: {len(X_test)}")
    print(f"Feature columns: {len(FEATURE_COLS)}")
    print("Accuracy:", round(accuracy_score(y_test, preds), 3))
    print("Log loss:", round(log_loss(y_test, probs, labels=model.classes_), 3))
    print(classification_report(y_test, preds))

    # Replay the FULL dataset to build the current LeagueState (Elo, form,
    # h2h, stat averages as of right now) for live/future predictions.
    state = LeagueState()
    for _, m in matches.sort_values("date").iterrows():
        home_stats = away_stats = None
        if m.get("has_stats"):
            home_stats = {mt: m.get(f"home_{mt}") for mt in STAT_METRICS}
            away_stats = {mt: m.get(f"away_{mt}") for mt in STAT_METRICS}
        state.update(m["home_team"], m["away_team"], m["home_goals"], m["away_goals"],
                     home_stats, away_stats)

    Path("models").mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(state, STATE_PATH)
    print(f"\nSaved model -> {MODEL_PATH}")
    print(f"Saved league state -> {STATE_PATH}  ({len(state.elo.ratings)} teams)")


if __name__ == "__main__":
    main()
