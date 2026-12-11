"""Elo rating system for football match outcomes.

Ratings update after every match based on the actual result vs. the
expected result, with a small home-advantage bonus and a margin-of-victory
multiplier (bigger wins move the rating more).
"""


class EloRatingSystem:
    def __init__(self, k_factor: float = 20, home_advantage: float = 60,
                 initial_rating: float = 1500):
        self.k = k_factor
        self.home_adv = home_advantage
        self.initial_rating = initial_rating
        self.ratings: dict[str, float] = {}

    def get_rating(self, team: str) -> float:
        return self.ratings.setdefault(team, self.initial_rating)

    @staticmethod
    def expected_score(rating_a: float, rating_b: float) -> float:
        return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))

    def update(self, home_team: str, away_team: str,
               home_goals: int, away_goals: int) -> tuple[float, float]:
        home_rating = self.get_rating(home_team)
        away_rating = self.get_rating(away_team)

        exp_home = self.expected_score(home_rating + self.home_adv, away_rating)
        exp_away = 1 - exp_home

        if home_goals > away_goals:
            score_home, score_away = 1.0, 0.0
        elif home_goals < away_goals:
            score_home, score_away = 0.0, 1.0
        else:
            score_home, score_away = 0.5, 0.5

        goal_diff = abs(home_goals - away_goals)
        mov_multiplier = 1.0 if goal_diff <= 1 else (1.5 if goal_diff == 2 else 1.75)

        self.ratings[home_team] = home_rating + self.k * mov_multiplier * (score_home - exp_home)
        self.ratings[away_team] = away_rating + self.k * mov_multiplier * (score_away - exp_away)

        return self.ratings[home_team], self.ratings[away_team]
