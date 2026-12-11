"""Turns data/matches.csv into a model-ready feature table.

Every row uses only information available BEFORE that match kicked off:
LeagueState is queried for pre-match features, THEN updated with the
match's actual result and stats. So even though matches.csv contains each
match's own final stats (shots, possession, etc.), those numbers are never
used to predict that same match - they only ever inform FUTURE matches via
each team's rolling averages. This avoids leakage while still using the
richer Kaggle dataset.
"""
import pandas as pd

from src.state import STAT_METRICS, FEATURE_COLS, LeagueState

__all__ = ["FEATURE_COLS", "STAT_METRICS", "build_features"]

# DOMESTIC_STANDINGS/SQUAD_VALUES in src/domestic.py are a single current
# snapshot (~2026-09-20), not dated history - only rows from the current
# season can honestly use them as pre-match info. See state.py's
# get_pre_match_features for the leakage this avoids.
DOMESTIC_FEATURES_FROM_DATE = pd.Timestamp("2026-09-01")


def build_features(matches: pd.DataFrame) -> pd.DataFrame:
    """
    matches: columns as written by build_real_data.py - date, home_team,
    away_team, home_goals, away_goals, result, has_stats, plus
    home_<metric>/away_<metric> for each metric in STAT_METRICS.
    Returns one row per match: pre-match features + the actual result (target).
    """
    matches = matches.sort_values("date").reset_index(drop=True)
    state = LeagueState()

    rows = []
    for _, m in matches.iterrows():
        home, away = m["home_team"], m["away_team"]

        use_domestic = pd.Timestamp(m["date"]) >= DOMESTIC_FEATURES_FROM_DATE
        feats = state.get_pre_match_features(home, away, use_domestic=use_domestic)
        feats["date"] = m["date"]
        feats["home_team"] = home
        feats["away_team"] = away
        feats["result"] = m["result"]
        rows.append(feats)

        home_stats = away_stats = None
        if m.get("has_stats"):
            home_stats = {mt: m.get(f"home_{mt}") for mt in STAT_METRICS}
            away_stats = {mt: m.get(f"away_{mt}") for mt in STAT_METRICS}

        state.update(home, away, m["home_goals"], m["away_goals"], home_stats, away_stats)

    return pd.DataFrame(rows)
