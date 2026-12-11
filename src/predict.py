"""Predict Win/Draw/Loss probabilities for a single fixture, using the live
LeagueState (current Elo, form, h2h, and rolling stat averages)."""
from pathlib import Path

import joblib
import pandas as pd

from src.features import FEATURE_COLS
from src.state import LeagueState

MODEL_PATH = Path("models/model.joblib")
STATE_PATH = Path("models/league_state.joblib")


def load_artifacts() -> tuple:
    model = joblib.load(MODEL_PATH)
    state: LeagueState = joblib.load(STATE_PATH)
    return model, state


def predict_fixture(home_team: str, away_team: str, model, state: LeagueState) -> dict:
    feats = state.get_pre_match_features(home_team, away_team)
    row = pd.DataFrame([{col: feats[col] for col in FEATURE_COLS}])
    probs = model.predict_proba(row)[0]
    return dict(zip(model.classes_, probs))
