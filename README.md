# NFL Fantasy Points Prediction and Trade Analyzer

Data mining project: Predict a player's fantasy points for upcoming NFL games week by week. Predictions
are made based on historical data, matchups, injuries...etc.

### Data
nflverse - https://github.com/nflverse (using 'nflreadypy')


### Scoring
There are traditionally 3 different ways to score players in Fantasy Football.
- Full PPR (Point-Per-Reception)
- Half PPR (Half Point-Per-Reception)
- Standard (No points for receptions)


### Models
- What is predicted: A players fantasy points in one game, using only information known before that weeks game. (Recent performances, workload, snap share, history, injuries, matchup, game context)

## Data preparation and feature engineering (implemented)

Two modules in `src/` now turn cached nflverse data into a leakage-safe
player-week modeling table:

- `src/preprocessing.py` cleans regular-season QB/RB/WR/TE box scores, scores
  PPR/half-PPR/standard points using `src/scoring.py`, normalizes franchise
  names, maps PFR snap-count IDs to GSIS IDs through the players reference,
  joins game schedules, and filters official injury reports to updates dated
  **strictly before game day**. It writes raw current-game statistics with a
  `stat_` prefix solely as inputs to lagged feature engineering.
- `src/feature_engineering.py` builds features from preceding games and
  provides `FEATURE_GROUPS`, a dictionary with six explicit groups for
  controlled feature-group addition/removal experiments. It **does not**
  expose any same-game `stat_` columns in the final dataset.

### Local setup

```powershell
python -m pip install -r libraries.txt
python -m pytest -q
```

The project requires a compatible version of Python (3.11+ recommended);
install `pytest` separately if it is not installed:

```powershell
python -m pip install pytest
```

### Create the historical model table

Download source files once (the existing loader caches them):

```powershell
python -m src.data_loader --seasons 2018 2019 2020 2021 2022 2023 2024 2025
```

Preprocess and create the model's feature table:

```powershell
python -m src.preprocessing --seasons 2018 2019 2020 2021 2022 2023 2024 2025
python -m src.feature_engineering --seasons 2018 2019 2020 2021 2022 2023 2024 2025
```

Outputs:

- `data/processed/player_weeks_ppr.parquet`: labeled observations and
  unshifted raw source statistics (NOT a model feature matrix).
- `data/processed/model_features_ppr.parquet`: labeled observations and
  **pregame-only** feature columns organized by group.

Load the features into pandas and inspect them:

```python
import pandas as pd
from src.feature_engineering import FEATURE_GROUPS

df = pd.read_parquet("data/processed/model_features_ppr.parquet")
columns = [f for group in FEATURE_GROUPS.values() for f in group]
print(df.groupby("season").size())
print(df[columns].isna().mean().sort_values(ascending=False).head(20))
print(df[["player_name", "season", "week", "fantasy_points", "form_ppg_last_5"]].head())
```

For model training, use **only** columns from `FEATURE_GROUPS`, plus safe
position indicators you explicitly create. Never train on `player_id`,
`fantasy_points` (your target), or the `stat_` fields from preprocessing. Keep
2018+ data for creating history, then use the proposal's chronological split
(2019–2023 train, 2024 validate, 2025 final test; 2026 optional live check).

### The six feature groups

| Group | Examples | Source |
| --- | --- | --- |
| `recent_form` | Rolling 3/4/5/8-game points, yards, TDs, variability | Previous player games |
| `workload` | Rolling carries, touches, targets, target share, offensive snaps | Previous player games + snap counts |
| `history` | Prior career PPG, previous-season PPG, games and seasons observed | Prior player games |
| `injury` | Pregame injury designation, limited practice, prior OUT reports | Date-filtered injury reports |
| `matchup` | Opponent's prior six-game points/yards allowed to position | Previous completed opponent games |
| `game_context` | Home/away, rest days, optional spread/total/implied team points | Game schedule |

`stat_` fields on the intermediate panel are *same-game measurements* and must
not be used directly as predictors. Missing early-history features are `NaN`,
not fabricated zeroes: for example, a rookie's first-game five-game average
is unknown. Models should handle missing values with an imputer fitted only
on the training period.

### Future/unplayed games

If you have downloaded current season schedules and weekly rosters, you can
build candidate rows with no target value:

```powershell
python -m src.data_loader --seasons 2026
python -m src.feature_engineering --seasons 2018 2019 2020 2021 2022 2023 2024 2025 2026 --future-season 2026 --future-week 13
```

`make_future_rows` uses the latest available **earlier-week** roster to avoid
reading a postgame/current-week roster snapshot. It supplements missing
roster entries with historical players' last known teams and does *not* claim
those players will definitely play. A separate availability model is needed
for actual fantasy-point projections and trade decision probabilities.

### Important limitations and safeguards

1. **Betting lines default to missing.** nflverse schedule lines are commonly
   closing lines. They were available at kickoff, but a previous-week
   prediction may not have been able to see them. For a precisely defined
   kickoff-time study, opt in with `python -m src.preprocessing
   --include-market-lines --seasons ...`; this enables total, absolute
   spread, and implied team total. Do not mix forecast cutoffs.
2. **Injury reports require dates.** Reports lacking reliable timestamps or
   entered on game day are ignored conservatively. A missing report does not
   prove a player is healthy. Prior OUT reports are **not** treated as actual
   missed games.
3. **Missing game ≠ zero fantasy points.** The training table includes only
   completed player box-score observations; bye weeks, games missed through
   injury, and rostered players with no box-score row are not mislabeled as
   zero. The availability model and complete roster/game panel are separate
   follow-up tasks.
4. **NFL history is truncated in 2018.** Early career means and season counts
   do not represent earlier professional history, and previous-season PPG is
   absent where no prior season is available.
5. **Opponent statistics use only prior completed games.** A team's total
   points allowed to a given position is computed after a game and shifted
   before being joined to that week's players.
6. **Data is not automatically downloaded by these modules.** They operate on
   the original loader's cached Parquet files. Run the loader first and review
   missing-source warnings and percentage coverage.

### Offline tests

`tests/test_preprocessing_features.py` uses a tiny fabricated schedule and
player stats. Tests verify ID crosswalks, scoring, historical windows,
current-game leakage, date-restricted injury information, opponent features,
market line opt-in, and future rows with missing targets.


## Model training and evaluation (implemented)

`src/modeling.py` adds the next stage of the CSCI 490 team proposal. It uses
**only** the 32 allowed feature columns from `FEATURE_GROUPS` plus `position`;
raw `stat_*` values, player IDs, target columns, and game outcomes are never
fed into regression. The complete modeling table must already be produced by
the two commands above.

### Quick start: baseline, Ridge, Lasso, Random Forest

Start with a short run to confirm the feature data loads correctly:

```powershell
python -m src.modeling --n-estimators 40 --skip-ablation
```

Run the full experiment (models + six standalone groups + six leave-one-out
experiments + position comparison charts):

```powershell
python -m src.modeling --n-estimators 120
```

The random forest may take longer on several complete NFL seasons. For a
faster full experiment, use `--n-estimators 40`. `--input PATH` accepts a
custom **Parquet** feature table; `--scoring ppr|half_ppr|standard` selects
matching preprocessed features. Always process the same scoring scheme first.

### What the script actually does

1. **2018 warm-up:** 2018 history informs rolling averages in later seasons.
   The repository's `config.train_seasons` currently specifies **2019–2023**
   as fit seasons, preserving the earlier data-preparation setup. The proposal
   originally stated **2018–2023**; to include 2018 as fit rows, change
   `train_seasons` in `config.py` to `list(range(2018, 2024))`. Early 2018
   players will have more missing prior-game features.
2. **2024 validation:** train a simple three-game-average baseline and Ridge,
   Lasso and Random Forest regressors. Select the **regression algorithm** with
   the lowest 2024 MAE (report if the baseline still wins). All missing-value
   imputation, scaling and position encoding are fit only on training rows.
3. **Feature group study on 2024:** for the selected regression algorithm,
   compare position-only, all six groups, each group alone, and all-but-one
   group. Each ablation retrains on the *same training seasons* and evaluates
   on the *same validation season*. Positive `mae_minus_full` means removing
   that group increased error; negative means excluding it helped.
4. **2025 untouched test:** refit the selected regression on 2019–2024 and
   evaluate exactly once on 2025. Test rows are NEVER used to choose a model
   or group combination. Compare overall and QB/RB/WR/TE MAE, RMSE, R².
5. **Save a model for later predictions** plus readable CSV and PNG outputs.
   Saving with joblib is intended for this locally trusted project only.

| Generated file | Interpretation |
| --- | --- |
| `reports/validation_model_comparison_ppr.csv` | 2024 baseline versus three regressors |
| `reports/validation_group_ablation_ppr.csv` | 2024 single-group and removal experiments |
| `reports/feature_coverage_ppr.csv` | Data completeness for every feature and split |
| `reports/test_metrics_ppr.csv` | 2025 final errors overall and per position |
| `reports/test_predictions_ppr.csv` | 2025 player-week predictions and errors |
| `reports/run_summary_ppr.json` | Reproducible split and selection metadata |
| `reports/figures/*.png` | Three report-ready charts |
| `models/weekly_points_model_ppr.joblib` | Serialized fitted full-feature regressor |

File suffixes change with `--scoring`. The absence of injury or betting-line
records is reflected as **missing**, not fabricated confirmation that a player
is healthy or has zero market odds. Model preprocessing includes missingness
indicators. Consult `feature_coverage_ppr.csv` before interpreting an ablation:
all-empty groups cannot contribute useful signal.

### Predicting an upcoming week (experimental)

After caching 2026 data, create future rows with the existing feature builder:

```powershell
python -m src.data_loader --seasons 2026
python -m src.feature_engineering --seasons 2018 2019 2020 2021 2022 2023 2024 2025 2026 --future-season 2026 --future-week 13
python -m src.predict --season 2026 --week 13
```

You can use `--week` for another unplayed week with a published schedule. The
output is `reports/future_2026_week_13_ppr.csv`. Note that the saved model is
only fitted through **2024** in this evaluation protocol; retrain a separate
production model with 2025 labels after the historical test is frozen. The
projection is **conditional on the player appearing in a game**; it does not
account for missing games or calculate a calibrated trade probability. The
future roster candidates and any historical betting lines should be reviewed
for availability at the desired forecast cutoff.

### Check correctness

```powershell
python -m pytest -q
```

The offline suite covers the original data-preparation tests, model split
integrity, leakage checks, feature-group ablations, missing-value handling,
model persistence, reports, and the future prediction guard. These tests
use **fabricated player-week values**; they do not measure real NFL forecast
accuracy. Real-source data profiling and sanity checks are still required.

### Known scope limits before the trade analyzer

- One model predicting the fantasy points of **observed player-games** is not
  the same as a fantasy team's expected multi-week points. Missing appearances
  and bye weeks are deliberately not labeled zero here; availability is a
  separate task.
- This version does not yet create calibrated 80/90% prediction intervals,
  multi-week correlated-error simulations, or trade-win probabilities.
- The ablation is exploratory: correlated groups can substitute for each other,
  and selecting the regressor on validation introduces selection effects.
  Only 2025 is used as the final held-out evaluation, not to revise the model.
- Random Forest estimates can vary with sample size and tuning. All experiments
  fix the chosen algorithm and use a reproducible random seed.

## NEW: Appearance model, trade uncertainty, and Streamlit dashboard

This is a **research prototype**, not a verified live fantasy trade recommendation
service. It adds three components to the existing point forecasting pipeline:

- `src/availability.py`: Logistic regression estimating the probability of a
  **recorded player-stat appearance** in a completed game. Inputs are derived
  from the **previous week's roster snapshot** and previous observations; current
  game box-score labels are used only as outcomes. The target is a proxy for
  actually playing: official game-day active/inactive data would improve this.
  A player could play without generating a weekly stats row.
- `src/trades.py`: 1-for-1 trade uncertainty simulation using the 2024
  out-of-sample error distribution, plus 2025 historical time-origin
  trade backtesting. `--mode independent` resamples errors independently each
  week (a naive comparison); `--mode block` uses consecutive player-week
  residual blocks to preserve some correlation when enough data exists.
  Because the week-to-week attendance model assumes independence and the two
  players are simulated independently, neither method has guaranteed nominal
  coverage. The actual 2025 coverage must be measured.
- `app.py`: A minimal Streamlit interface to inspect 2025 predictions, model
  comparisons and feature ablation, probability reliability, and manually
  uploaded weekly forecasts for illustrating a trade.

### Commands (run from repository root)

Install the Python dependencies, then run the offline tests:

```powershell
python -m pip install -r libraries.txt
python -m pytest -q
```

After you've cached 2018–2025 nflverse data and run the earlier data preparation
commands, run **in this order**:

```powershell
# 2024 validation residuals + held-out 2025 point-model report
python -m src.modeling --n-estimators 120

# Roster-based appearance proxy; 2024 calibration + held-out 2025 test
python -m src.availability

# Compare naive independent errors against block-resampled errors
python -m src.trades --backtest --mode independent --horizon 3
python -m src.trades --backtest --mode block --horizon 3

# Interactive data product
streamlit run app.py
```

**Input requirements:** `data/processed/player_weeks_ppr.parquet` from
preprocessing; `data/processed/model_features_ppr.parquet` from feature
engineering; cached nflverse `rosters_weekly`, `schedules`, and (if present)
`injuries` tables from 2018–2025. When actual snap-count, injury or roster
coverage is missing, review `data/raw/manifest.json` and dataset reports.

For a quick, less expensive historical check, add
`--simulations 250 --pairs-per-week 2` to each `src.trades` command.

### New outputs

| File | Interpretation |
|---|---|
| `reports/validation_predictions_ppr.csv` | Conditional points predictions made for 2024 by a model fit only on 2019–2023; basis of the residual library. Because model type was selected with 2024, these residuals may be somewhat optimistic. |
| `data/processed/appearance_features_ppr.parquet` | Prior-week-roster candidate player-weeks and label proxy (0/1). |
| `reports/appearance_predictions_2025_ppr.csv` | Appearance probabilities evaluated on held-out 2025 games. |
| `reports/appearance_summary_ppr.json` | Brier score, log loss, AUC, and limitations for 2025. |
| `models/appearance_model_ppr.joblib` | Appearance classifier fit on 2019–2023 and isotonic-calibrated on 2024. |
| `reports/trade_origin_forecasts_<mode>_3w_ppr.csv` | Forecasts computed as of each 2025 trade origin. |
| `reports/trade_backtest_<mode>_3w_ppr.csv` | Predicted trade-win probability, actual outcomes, and interval coverage for sampled historical 1:1 comparisons. |
| `reports/trade_reliability_<mode>_3w_ppr.csv` | Predicted probability vs. actual win frequency by bin. |
| `reports/trade_summary_<mode>_3w_ppr.json` | Brier score and realized 80%/90% coverage on the selected paired comparisons. |

### How to read the trade study

For a fantasy manager who would **give A and receive B**, a reported 0.7
probability means the simulated future **total points of B exceed A** in 70% of
simulated paths—not a 70% promise that B will help the manager's complete
lineup. It does not adjust for trade position scarcity, waiver-wire replacement,
other league rosters, league playoffs, or team scoring. Ties count as non-wins.

The backtest uses only information available at each historical starting week
for the forecast. It holds the **origin-week conditional points prediction and
appearance probability fixed** during the following 3-week horizon. Bye weeks
get zero expected and observed points. This assumption is intentionally simple
and will likely become less accurate at longer horizons. Backtests are limited
to completed 2025 games, previous-week roster coverage, and eligible players
in the roster-derived appearance panel. Each statistical box-score missing row
is treated as 0 for *that completed scheduled week*; source outages or players
who were active but produced no recorded stats cannot be distinguished.

The initial hypothesis is **not yet confirmed**. Compare the actual
`coverage_80` / `coverage_90` in the two summary files against 0.80 and 0.90,
respectively. Positive serial covariance can make naive intervals too narrow;
negative covariance can make them too wide. The independent model could perform
better or worse depending on the actual residual structure. Reusing the same
player across many paired trades means the backtest's observations are
statistically dependent; report that limitation in the paper.

### Manually evaluate an illustrative trade

Supply a `forecasts.csv` of **real pregame** weekly forecasts with columns:
`player_id,week,position,projection_if_playing,probability_appear`. Include
only each player's scheduled games; omit bye weeks. Then:

```powershell
python -m src.trades --forecast-csv forecasts.csv --player-a PLAYER_A_ID --player-b PLAYER_B_ID --origin-week 13 --horizon 3 --mode block
```

The file's probabilities should come from a calibrated/validated forecasting
method; supplying guesses does not turn the outputs into calibrated odds.
CSV rows must be time-consistent (not constructed using future box-score data).

**Running Streamlit** requires the same reports. The historical report tabs
are labeled as retrospective, never as live results.

### Next research improvements

- Use official weekly game-day participation statuses where available to
  replace the imperfect appearance proxy.
- Quantify uncertainty in attendance across consecutive weeks (injuries can
  cause several missed weeks in a row, unlike independent Bernoulli draws).
- Add future-week schedules, role evolution, and lineup/replacement value to
  avoid using the same start-week projection for an entire trade horizon.
- Use multiple rolling training/calibration/test seasons and cluster-aware
  uncertainty for overlapping player-week comparisons.
