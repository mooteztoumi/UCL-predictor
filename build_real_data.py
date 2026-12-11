"""
Builds the unified data/matches.csv used for training, from two sources:

1. data/kaggle_raw.csv - the user's Kaggle dataset (event-level UEFA Champions
   League stats, 2020/21-2025/26, Portuguese column names). We keep only
   matches in the Sept-Jan window each season, which isolates the group
   stage / league phase (excludes June-Aug qualifying and Feb-May knockouts
   - verified against each round's actual date range). This gives 14
   per-team match-stat metrics (28 columns) per match in addition to the
   scoreline.

2. Hand-verified 2026/27 matchday-1 results (Kaggle doesn't cover the
   current season yet). No detailed stats are available for these yet, so
   the stat columns are left blank (has_stats = False) - they still count
   fully for Elo/form/head-to-head.

Team names are normalized via src/team_names.py so a club's rating isn't
fragmented by alias (e.g. "Inter" vs "Inter de Milán" vs "Inter Milan").

Usage:
    python build_real_data.py
"""
import csv
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from src.team_names import normalize  # noqa: E402

KAGGLE_RAW = Path("data/kaggle_raw.csv")
OUTPUT = Path("data/matches.csv")

# Portuguese stat-column prefix -> clean English metric name
METRIC_MAP = {
    "cartoes": "cards",
    "faltas": "fouls",
    "tiros_de_meta": "goal_kicks",
    "finalizacoes": "shots",
    "passes": "passes",
    "bolas_longas": "long_balls",
    "posse_de_bola": "possession",
    "defesas_goleiro": "gk_saves",
    "chutes_a_gol": "shots_on_target",
    "cruzamentos": "crosses",
    "laterais": "throw_ins",
    "escanteios": "corners",
    "chutes_fora_area": "shots_off_target",
    "impedimentos": "offsides",
}
STAT_METRICS = list(METRIC_MAP.values())  # 14 metrics -> 28 home_/away_ columns

# 2026/27 league phase, matchday 1 (2026-09-08/09/10) - the current season,
# not yet in the Kaggle dataset. (home, away, home_goals, away_goals)
SEASON_2026_27_MD1 = [
    ("2026-09-08", "AEK Atenas", "LASK", 1, 0),
    ("2026-09-08", "Brujas", "Aston Villa", 2, 3),
    ("2026-09-08", "Real Madrid", "Inter", 2, 1),
    ("2026-09-08", "Lille", "Real Betis", 2, 3),
    ("2026-09-08", "Borussia Dortmund", "Villarreal", 3, 2),
    ("2026-09-08", "Oporto", "Manchester City", 0, 2),
    ("2026-09-09", "Barcelona", "Feyenoord", 5, 1),
    ("2026-09-09", "Stuttgart", "Viking", 3, 1),
    ("2026-09-09", "Liverpool", "Atlético de Madrid", 2, 1),
    ("2026-09-09", "PSG", "Slovan Bratislava", 6, 1),
    ("2026-09-09", "Sporting CP", "Galatasaray", 3, 1),
    ("2026-09-09", "Napoli", "Arsenal", 0, 1),
    ("2026-09-10", "Fenerbahçe", "Roma", 1, 1),
    ("2026-09-10", "PSV", "Shakhtar Donetsk", 1, 1),
    ("2026-09-10", "Como", "RB Leipzig", 4, 1),
    ("2026-09-10", "Bayern", "Bodo/Glimt", 5, 0),
    ("2026-09-10", "Manchester United", "Sabah", 4, 0),
    ("2026-09-10", "Slavia Praha", "Lens", 2, 3),
]


def result_of(hg: int, ag: int) -> str:
    if hg > ag:
        return "H"
    if hg < ag:
        return "A"
    return "D"


def load_kaggle_rows() -> list[dict]:
    df = pd.read_csv(KAGGLE_RAW, parse_dates=["data"])
    # Isolate group stage / league phase: excludes qualifying (Jun-Aug) and
    # knockout rounds (Feb-May), which the source's own "rodada" column
    # doesn't cleanly separate (it's reused/mixed across stages).
    df = df[df["data"].dt.month.isin([9, 10, 11, 12, 1])].copy()

    rows = []
    for _, r in df.iterrows():
        try:
            hg_str, ag_str = str(r["placar"]).split(" x ")
            hg, ag = int(hg_str), int(ag_str)
        except (ValueError, AttributeError):
            continue  # unparseable/missing score, skip

        row = {
            "date": r["data"].strftime("%Y-%m-%d"),
            "home_team": normalize(r["mandante"]),
            "away_team": normalize(r["visitante"]),
            "home_goals": hg,
            "away_goals": ag,
            "result": result_of(hg, ag),
            "has_stats": r["status_estatisticas"] == "ok",
        }
        for pt_prefix, metric in METRIC_MAP.items():
            home_val = r.get(f"{pt_prefix}_mandante")
            away_val = r.get(f"{pt_prefix}_visitante")
            row[f"home_{metric}"] = home_val if pd.notna(home_val) else ""
            row[f"away_{metric}"] = away_val if pd.notna(away_val) else ""
        rows.append(row)
    return rows


def load_current_season_rows() -> list[dict]:
    rows = []
    for date, home, away, hg, ag in SEASON_2026_27_MD1:
        row = {
            "date": date,
            "home_team": normalize(home),
            "away_team": normalize(away),
            "home_goals": hg,
            "away_goals": ag,
            "result": result_of(hg, ag),
            "has_stats": False,
        }
        for metric in STAT_METRICS:
            row[f"home_{metric}"] = ""
            row[f"away_{metric}"] = ""
        rows.append(row)
    return rows


def main():
    rows = load_kaggle_rows() + load_current_season_rows()
    rows.sort(key=lambda r: r["date"])

    fieldnames = ["date", "home_team", "away_team", "home_goals", "away_goals",
                  "result", "has_stats"]
    for metric in STAT_METRICS:
        fieldnames += [f"home_{metric}", f"away_{metric}"]

    with open(OUTPUT, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    teams = sorted({r["home_team"] for r in rows} | {r["away_team"] for r in rows})
    with_stats = sum(1 for r in rows if r["has_stats"])
    print(f"Wrote {len(rows)} matches ({with_stats} with full match stats) to {OUTPUT}")
    print(f"{len(teams)} unique teams, {len(STAT_METRICS)} stat metrics per side")


if __name__ == "__main__":
    main()
