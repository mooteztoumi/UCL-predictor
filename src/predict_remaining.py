"""
Predicts Win/Draw/Loss probabilities for every remaining fixture in the
2026-27 Champions League league phase (matchdays 2-8), using the model +
live LeagueState (current Elo, form, head-to-head, and stat averages -
built from real results, no placeholder/default values).

Usage:
    python -m src.predict_remaining
"""
from pathlib import Path

import pandas as pd

from src.predict import load_artifacts, predict_fixture
from src.team_names import normalize

FIXTURES_PATH = Path("data/fixtures_2026_27_remaining.csv")
OUTPUT_PATH = Path("data/predictions_2026_27.csv")


def main():
    fixtures = pd.read_csv(FIXTURES_PATH)
    model, state = load_artifacts()
    known_teams = set(state.elo.ratings.keys())

    rows = []
    for _, fx in fixtures.iterrows():
        home = normalize(fx["home_team"])
        away = normalize(fx["away_team"])

        probs = predict_fixture(home, away, model, state)
        best = max(probs, key=probs.get)
        new_teams = [t for t in (home, away) if t not in known_teams]

        rows.append({
            "matchday": fx["matchday"],
            "date": fx["date"],
            "home_team": fx["home_team"],
            "away_team": fx["away_team"],
            "p_home_win": round(probs.get("H", 0), 3),
            "p_draw": round(probs.get("D", 0), 3),
            "p_away_win": round(probs.get("A", 0), 3),
            "predicted": {"H": "Home win", "D": "Draw", "A": "Away win"}[best],
            "note": "new team, no Elo history" if new_teams else "",
        })

    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_PATH, index=False)
    missing = (out["note"] != "").sum()
    print(f"Wrote {len(out)} predictions -> {OUTPUT_PATH}")
    print(f"Fixtures with a team missing Elo history: {missing}/{len(out)}")
    print(out.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
