# Data

## `kaggle_raw.csv`

The raw Kaggle dataset
(`uefa_champions_league_historical_match_statistics_2020_2026`), event-level
UEFA Champions League match stats 2020/21–2025/26, Portuguese column names.
This is the *input* to `build_real_data.py`, not used directly by the model.

## `matches.csv` — the merged, cleaned training data (710 matches)

Built by `../build_real_data.py`, which:
1. Loads `kaggle_raw.csv`, keeps only matches in the Sept–Jan window each
   season (isolates group stage / league phase from qualifying and
   knockout rounds — see the main README for why date-filtering was
   necessary instead of trusting the source's own round numbers).
2. Parses the `"H x A"` score format into `home_goals`/`away_goals`.
3. Normalizes every club name to one canonical spelling via
   `../src/team_names.py`.
4. Appends hand-verified 2026/27 matchday-1 results (not yet in Kaggle's
   data), with the 14 stat columns left blank for those rows
   (`has_stats = False`).

Columns: `date, home_team, away_team, home_goals, away_goals, result,
has_stats`, then `home_<metric>, away_<metric>` for each of 14 metrics
(cards, fouls, goal_kicks, shots, passes, long_balls, possession,
gk_saves, shots_on_target, crosses, throw_ins, corners,
shots_off_target, offsides).

## `fixtures_2026_27_remaining.csv` — real fixtures, no results yet

The complete, real matchday 2–8 schedule for 2026/27 (126 games), from
UEFA's published calendar. `python -m src.predict_remaining` or the
Streamlit app's "Remaining season" tab runs the trained model against every
row here.

## `predictions_2026_27.csv` (generated)

Output of `python -m src.predict_remaining` — one row per remaining
fixture with Home/Draw/Away probabilities. Not committed; regenerate
anytime after retraining.

## Extending the dataset further

- **More seasons:** if you find pre-2020 Champions League data in a similar
  shape, add a loader function to `build_real_data.py` alongside
  `load_kaggle_rows()` and merge its output in.
- **More current-season matchdays:** as 2026/27 progresses, add the newly
  played matchday's results to the `SEASON_2026_27_MD1` list in
  `build_real_data.py` (rename it as you add matchdays 2, 3, ...), then
  re-run `build_real_data.py` and retrain.
- **New clubs:** if a club's name doesn't normalize, `src/team_names.py`
  will raise a clear `KeyError` telling you exactly what to add.
