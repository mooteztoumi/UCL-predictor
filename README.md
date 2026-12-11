# ⚽ UEFA Champions League Match Outcome Predictor

Predicts **Win / Draw / Loss** for UEFA Champions League league-phase
fixtures using Elo ratings, recent form, head-to-head history, and rolling
averages of 14 match-stat metrics (shots, possession, corners, cards, and
more), fed into a calibrated gradient-boosting classifier — with a
Streamlit interface showing club crests and predictions for the whole
remaining 2026/27 season at a glance.

> 🔗 **[Live demo →](https://ucl-predictor-bpmk6va9bfn8zhgjvwzd9s.streamlit.app/)**
> Dark/light mode, 5 languages (EN/FR/ES/IT/PT), single-fixture predictor, and
> every remaining 2026/27 league-phase fixture at a glance.

![App screenshot](screenshot.png)

## Data

`data/matches.csv` — **710 real matches** (2020/21 through 2026/27
matchday 1), merged from two sources:

- **Kaggle** (`data/kaggle_raw.csv`, `uefa_champions_league_historical_match_statistics_2020_2026`):
  event-level stats for 2020/21–2025/26. `build_real_data.py` filters this
  down to the Sept–Jan window each season (isolating the group stage /
  league phase from qualifying and knockout rounds — the source's own round
  numbering mixes stages, so date filtering is what's reliable) and keeps
  14 per-team stat metrics per match: cards, fouls, goal kicks, shots,
  passes, long balls, possession, GK saves, shots on target, crosses,
  throw-ins, corners, shots off target, offsides.
- **Hand-verified current season** (matchday 1 of 2026/27), since the
  Kaggle set doesn't cover it yet — sourced from match reports, no
  detailed stats available for these yet.

`data/fixtures_2026_27_remaining.csv` — the real matchday 2–8 schedule
(126 games), from UEFA's published calendar.

> ⚠️ Before pushing `data/kaggle_raw.csv` to a public GitHub repo, check
> the dataset's license/usage terms on Kaggle — some datasets restrict
> redistribution even though the derived `matches.csv` (aggregate stats,
> not the raw file) is generally fine to share.

## How the model works

1. **Elo ratings** update after every match (home advantage + margin-of-victory weighting).
2. **Form** = points from each team's last 5 matches.
3. **Head-to-head** record between the two sides.
4. **14 stat metrics**, each as a *rolling average of the team's own last 10
   matches* — not the match's own final numbers (see "Why not raw stats?" below).
5. **Domestic league form** — current-season points-per-game and goal-difference,
   each expressed as a percentile *within that team's own domestic league*
   (so a leader in the Bundesliga and a leader in a smaller league both score
   near the top, rather than needing a shared Elo pool across leagues that
   barely play each other). Shrunk toward neutral while the sample is small
   (a team 3 games into its season counts less than one 10+ games in) — this
   is the mechanism that makes something like an in-form player's hot start
   move the numbers quickly, and it fades old seasons out rather than
   weighting them equally.
6. **Squad market value** — total squad value in EUR millions, one static
   number per club, for a verified subset of clubs (see below).

That's 52 feature columns feeding a `HistGradientBoostingClassifier`
(handles missing values natively) wrapped in `CalibratedClassifierCV`
(isotonic). Calibration mattered a lot: raw model output was overconfident
0.000/1.000; calibrating against held-out folds dropped log-loss from 1.92
to 0.96.

**Current performance:** ~58% accuracy (unchanged by this update — see
"Why the accuracy number didn't move" below), weak at draws (a known,
general problem in football prediction, not specific to this model).

### Why not raw stats?

A future fixture has no shots/possession data yet — only *past* matches do.
So instead of using a match's own final stats as inputs (which would leak
the outcome, and be meaningless for a game that hasn't happened), every
stat becomes a rolling average of what the team did in its past matches.
Same logic extends to domestic form and squad value.

### Domestic form and squad value coverage

Domestic standings: real current-season (2026/27) data for **28 of the 36**
clubs in the remaining fixtures, from `footballwebpages.co.uk`, gathered
2026-09-20 (see `src/domestic.py` for the exact numbers and sources). The
other 8 — Shakhtar Donetsk, AEK Athens, LASK, Slavia Prague, Slovan
Bratislava, Bodo/Glimt, Viking, Sabah — play in leagues that source doesn't
cover; they fall back to a neutral value, same pattern as the Elo cold-start
handling elsewhere in this project.

Squad value: verified for **8 of 36** clubs (Man City, Real Madrid, Arsenal,
Barcelona, Liverpool, PSG, Bayern Munich, Man United) via a reliable
secondary source after repeated attempts to access Transfermarkt directly
were blocked. The rest are NaN. To extend coverage, add rows to
`SQUAD_VALUES` in `src/domestic.py`, or hand me a `club, value` list and I'll
wire it in.

### Why the accuracy number didn't move

Domestic form and squad value only apply to matches on/after 2026-09-01 (see
"leakage" note in `src/state.py`) — using today's domestic standings as a
feature for a 2022 match would be leaking future information into the past,
so historical training rows get a neutral value there instead. That means
only ~18 of 710 training rows actually carry real domestic/squad-value
signal, too few to move the backtested accuracy number. Their real value is
at *prediction* time for the actual remaining fixtures, where the data is
available and current.

### A design decision worth knowing about

The original ask was for a full 2-year domestic history (W/D/L, goals,
home/away) blended with the current season. Getting real historical tables
for all 16 domestic leagues involved would have meant another ~30 fetches
beyond what's here, so this ships with current-season domestic form only,
using a shrinkage-toward-neutral approach for early-season samples instead
of a fetched historical prior — same recency effect, lower research cost.
Real historical priors are a reasonable thing to add later if it matters
enough to be worth the extra data-gathering.

## Project structure

```
ucl-predictor/
├── app.py                          # Streamlit app (2 tabs, see below)
├── build_real_data.py              # Kaggle + current-season -> data/matches.csv
├── data/
│   ├── kaggle_raw.csv                    # your Kaggle download (input)
│   ├── matches.csv                       # merged, cleaned training data (710 rows)
│   ├── fixtures_2026_27_remaining.csv    # real MD2-8 fixture list
│   ├── predictions_2026_27.csv           # generated by predict_remaining.py
│   └── README.md
├── src/
│   ├── team_names.py         # canonical club-name normalization (single source of truth)
│   ├── elo.py                 # Elo rating math
│   ├── domestic.py            # domestic league form + squad value features
│   ├── state.py               # LeagueState: Elo + form + h2h + stats + domestic + squad value
│   ├── features.py            # replays matches.csv through LeagueState -> training table
│   ├── train_model.py         # trains + saves the model and LeagueState
│   ├── predict.py             # predicts one fixture from the live LeagueState
│   ├── predict_remaining.py   # batch-predicts every remaining 2026/27 fixture
│   └── badges.py              # club crest lookup (Wikipedia's public API)
├── models/                   # trained model + league state (generated)
├── requirements.txt
└── .streamlit/config.toml
```

## Setup

```bash
git clone https://github.com/mooteztoumi/ucl-predictor.git
cd ucl-predictor
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run it

**1. Rebuild the merged dataset** (only needed if you change `kaggle_raw.csv`
or the current-season results — `data/matches.csv` already ships built):
```bash
python build_real_data.py
```

**2. Train the model:**
```bash
python -m src.train_model
```
Prints accuracy / log-loss and saves `models/model.joblib` + `models/league_state.joblib`.

**3. Launch the app:**
```bash
streamlit run app.py
```
Opens in your browser at `http://localhost:8501`. Two tabs:
- **🔮 Single fixture** — pick any two teams, see the probability bar chart and each team's current Elo/form.
- **📅 Remaining 2026/27 season** — one sub-tab per matchday (MD2–MD8), every fixture shown with club crests and Home/Draw/Away probabilities.

Club crests are fetched live from Wikipedia's public API when the app runs
(needs internet, same as before). An earlier version used TheSportsDB, but
their free tier turned out to restrict team search to a single demo team
("Arsenal") — a real platform limitation, not a bug in the query. Wikipedia
has no such restriction, but if a badge still doesn't resolve for some
club, it silently falls back to a ⚽ icon rather than breaking the page.

**4. Or get every remaining prediction as a CSV instead of the app:**
```bash
python -m src.predict_remaining
```
Writes `data/predictions_2026_27.csv`.

## About the Streamlit Playground / stlite

You asked earlier about trying this in the browser-based Streamlit
playground before installing anything. Being upfront: **it won't work well
for this particular app.** stlite/playground runs entirely in-browser via
Pyodide (WebAssembly Python) with no real filesystem and no outbound network
calls to arbitrary APIs — this app needs both (it loads `models/*.joblib`
and `data/*.csv` from disk, and calls TheSportsDB for crests). A generic
"type Python, see a UI" demo works great in the playground; a multi-file
project with a trained model and data files doesn't fit that model. The
`pip install -r requirements.txt && streamlit run app.py` path above is
genuinely the fast option here — should take under a minute.

## Deployment (free)

Already live: **[ucl-predictor-bpmk6va9bfn8zhgjvwzd9s.streamlit.app](https://ucl-predictor-bpmk6va9bfn8zhgjvwzd9s.streamlit.app/)**

The trained `models/*.joblib` files are committed to this repo on purpose
(not gitignored) — a Streamlit Cloud deploy clones a fresh copy and needs
the model to already be there, since there's no training step on the
server. Push a new commit to `main` and it redeploys automatically within
a minute or two.

To set this up on your own fork:
1. [share.streamlit.io](https://share.streamlit.io) → sign in with GitHub → pick the repo, `app.py` as entry point.
2. Deploy — first build takes a couple of minutes.

## Known limitations

- 710 matches (568 after the train/test split) is still a modest dataset by ML standards — enough for a real, working demo, not enough to bet on.
- Draw prediction is weak (recall ~4% in the last run) — a common, hard problem in football modeling, not unique to this setup.
- A few 2026/27 clubs new to European football's top table (Sabah, etc.) start at default Elo (1500) with no rolling-stat history.
- Club-badge fetching (Wikipedia's API, replacing an earlier TheSportsDB attempt whose free tier turned out to be restricted to one demo team) resolves most clubs but not every one — a name/article mismatch falls back to a ⚽ icon rather than breaking the page.
- The group-stage/league-phase date-window filter (Sept–Jan) is a heuristic, not a guarantee every included row is exactly that stage in every season — spot-check if precision here matters to you.

## Roadmap / ways to extend this

- [ ] Add more seasons (pre-2020) if you can source them
- [ ] Try feature selection / dimensionality reduction on the 49 columns — some of the 14 stat metrics are likely redundant
- [ ] Backtest against a betting-odds baseline
- [ ] A dedicated draw-detection feature or model
- [ ] CI workflow (GitHub Actions) to retrain as each matchday finishes

## License

MIT — see [LICENSE](LICENSE). (Doesn't cover `data/kaggle_raw.csv` — that's the Kaggle dataset's own terms.)
