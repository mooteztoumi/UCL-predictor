"""
LeagueState tracks everything we know about every team *as of right now*:
Elo rating, recent form, head-to-head record, and rolling averages of 14
match-stat metrics (shots, possession, corners, cards, ...).

Used two ways:
  - During training, we replay history chronologically, pulling
    get_pre_match_features() BEFORE each match and calling update() AFTER
    it, so every training row only ever sees the past (no leakage).
  - At prediction time, we load the state as it stands after all known
    results and query get_pre_match_features() for any future fixture.
"""
from collections import defaultdict, deque

from src.elo import EloRatingSystem
from src.domestic import domestic_form_percentile, domestic_goal_diff_percentile
from src.domestic import squad_value  # noqa: F401 (kept available; not a model feature, see FEATURE_COLS note)
from src.team_names import NAME_MAP  # noqa: F401 (re-exported for convenience)

STAT_METRICS = [
    "cards", "fouls", "goal_kicks", "shots", "passes", "long_balls",
    "possession", "gk_saves", "shots_on_target", "crosses", "throw_ins",
    "corners", "shots_off_target", "offsides",
]

FEATURE_COLS = (
    ["elo_diff", "home_form_pts", "away_form_pts", "form_diff",
     "h2h_home_wins", "h2h_away_wins", "h2h_draws"]
    + [f"home_avg_{m}" for m in STAT_METRICS]
    + [f"away_avg_{m}" for m in STAT_METRICS]
    + [f"diff_avg_{m}" for m in STAT_METRICS]
)
# squad_value_diff / domestic_form_diff / domestic_goal_diff_diff are
# intentionally NOT model features right now, even though get_pre_match_
# features() still computes them below (so the app can display them, and so
# re-enabling them later is a one-line change). Why they're held back:
#   - squad_value_diff: Transfermarkt coverage is only 8/36 clubs, and in
#     this dataset no two of those 8 ever actually play each other, so the
#     column is 100% NaN across all 710 rows - pure noise.
#   - domestic_form_diff / domestic_goal_diff_diff: only populated for
#     matches on/after DOMESTIC_FEATURES_FROM_DATE (see features.py) where
#     BOTH teams are in DOMESTIC_STANDINGS (28/36 coverage) - in practice
#     that's 11 of 710 rows. Barely enough to learn from, and in a fold that
#     small the column can drop to 0-1 distinct non-missing values.
# A column with 0 or 1 distinct non-missing values isn't just low-signal -
# it crashes HistGradientBoostingClassifier's binning step on current
# scikit-learn/numpy (sliding_window_view on an array shorter than its
# window). That crash is what broke training after the project was
# reconstructed from a backup with newer library versions installed. Keep
# these out of FEATURE_COLS until coverage is wide enough that every
# training fold is guaranteed at least a couple of distinct real values.


def _match_points(gf: float, ga: float) -> int:
    if gf > ga:
        return 3
    if gf == ga:
        return 1
    return 0


def _new_h2h_record():
    return {"home_wins": 0, "away_wins": 0, "draws": 0}


class _StatDequeFactory:
    """Picklable replacement for `lambda: {m: deque(maxlen=n) for m in STAT_METRICS}`."""
    def __init__(self, maxlen: int):
        self.maxlen = maxlen

    def __call__(self):
        return {m: deque(maxlen=self.maxlen) for m in STAT_METRICS}


class _FormDequeFactory:
    def __init__(self, maxlen: int):
        self.maxlen = maxlen

    def __call__(self):
        return deque(maxlen=self.maxlen)


class LeagueState:
    def __init__(self, form_window: int = 5, stat_window: int = 10):
        self.elo = EloRatingSystem()
        self.form = defaultdict(_FormDequeFactory(form_window))
        self.stats = defaultdict(_StatDequeFactory(stat_window))
        self.h2h = defaultdict(_new_h2h_record)

    def _avg_stat(self, team: str, metric: str) -> float:
        d = self.stats[team][metric]
        return sum(d) / len(d) if d else float("nan")

    def get_pre_match_features(self, home: str, away: str, use_domestic: bool = True) -> dict:
        key = tuple(sorted([home, away]))
        record = self.h2h[key]

        if use_domestic:
            dom_form_diff = domestic_form_percentile(home) - domestic_form_percentile(away)
            dom_gd_diff = domestic_goal_diff_percentile(home) - domestic_goal_diff_percentile(away)
        else:
            # DOMESTIC_STANDINGS is a single current snapshot, not a
            # per-date history - applying them to a match that happened in
            # an earlier season would leak today's info into the past.
            # Historical training rows get NaN here instead; only
            # current-season rows (use_domestic=True) get real values.
            dom_form_diff = dom_gd_diff = float("nan")

        # squad_value(home)/squad_value(away) are still available (see
        # src/domestic.py) but deliberately not added here - see the note
        # above FEATURE_COLS for why.
        feats = {
            "elo_diff": self.elo.get_rating(home) - self.elo.get_rating(away),
            "home_form_pts": sum(self.form[home]),
            "away_form_pts": sum(self.form[away]),
            "form_diff": sum(self.form[home]) - sum(self.form[away]),
            "h2h_home_wins": record["home_wins"] if home == key[0] else record["away_wins"],
            "h2h_away_wins": record["away_wins"] if home == key[0] else record["home_wins"],
            "h2h_draws": record["draws"],
            "domestic_form_diff": dom_form_diff,
            "domestic_goal_diff_diff": dom_gd_diff,
        }
        for m in STAT_METRICS:
            h_avg = self._avg_stat(home, m)
            a_avg = self._avg_stat(away, m)
            feats[f"home_avg_{m}"] = h_avg
            feats[f"away_avg_{m}"] = a_avg
            feats[f"diff_avg_{m}"] = h_avg - a_avg
        return feats

    def update(self, home: str, away: str, home_goals: float, away_goals: float,
               home_stats: dict | None = None, away_stats: dict | None = None):
        self.elo.update(home, away, home_goals, away_goals)
        self.form[home].append(_match_points(home_goals, away_goals))
        self.form[away].append(_match_points(away_goals, home_goals))

        key = tuple(sorted([home, away]))
        record = self.h2h[key]
        if home_goals > away_goals:
            record["home_wins" if home == key[0] else "away_wins"] += 1
        elif home_goals < away_goals:
            record["away_wins" if home == key[0] else "home_wins"] += 1
        else:
            record["draws"] += 1

        if home_stats:
            for m in STAT_METRICS:
                v = home_stats.get(m)
                if v is not None:
                    self.stats[home][m].append(v)
        if away_stats:
            for m in STAT_METRICS:
                v = away_stats.get(m)
                if v is not None:
                    self.stats[away][m].append(v)
