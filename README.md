# Fourth & Regression — Fantasy Football Predictor
CSCI 490 research project that predicts weekly NFL fantasy points, evaluates six feature families, and backtests simplified one-for-one trades.

## Quick start (Windows / VS Code)

Open a terminal **in this folder**, where `app.py` and `config.py` live.

```powershell
python -m pip install -r libraries.txt
python -m pytest -q
```

## First run from raw NFL data

If you do not have cached data, first download the historical tables:

```powershell
python -m src.data_loader --seasons 2018 2019 2020 2021 2022 2023 2024 2025
python -m src.pipeline --prepare
```

`--prepare` rebuilds preprocessing and feature engineering before training. Its default `asof` injury mode and disabled betting lines favor cautious pregame forecasting. If your goal is specifically a *retrospective kickoff-time analysis* with official weekly injury reports and historical closing lines, you can opt in:

```powershell
python -m src.pipeline --prepare --injury-mode official_week --market-lines
```

**Research limitations:** The official-week injury records may contain hindsight information, and closing betting lines were not necessarily available at earlier trade dates. Do **not** interpret this retrospective mode as a leakage-safe multi-week trade model. For consistent final evaluation, compare models using features genuinely available at the forecast cutoff.

If you changed features or want to refresh training and backtests from your **existing processed data**:

```powershell
python -m src.pipeline
python -m streamlit run app.py
```

`src.pipeline` runs model training, appearance modeling, both three-week trade backtests, **and position uncertainty / trade calibration reports**. For a fast test, run `python -m src.pipeline --quick`. The quick run skips feature-group ablation.

This generates the following new report files:

- `reports/position_uncertainty_ppr.csv`: by-position 2025 MAE, RMSE,
  error standard deviation, 90th-percentile absolute error, actual 80% / 90%
  interval coverage, interval widths, and both calibration/evaluation counts.
  Interval cutoffs use **2024 validation residual quantiles**, never 2025 results.
- `reports/trade_calibration_bins_3w_ppr.csv`: observed vs predicted trade-win
  rates in 10 probability bands, **including the count in every band**.
- `reports/trade_calibration_summary_3w_ppr.csv`: Brier scores, expected
  calibration error (ECE), tie counts, interval coverage, and sample sizes
  for independent and block sampling.

Run `python -m src.pipeline` to regenerate everything after modifying models.
The new analysis runs automatically at the end of this full pipeline.

## What is in the app?

- **Compare players** (first tab): Pick historical starting week, select two players by searchable name, optionally restrict to same position, then simulate 1–6 weeks with independent or block-resampled prediction errors. The app accounts for scheduled bye weeks. The simulation is a simplified comparison of fantasy totals, not a roster-aware trade recommendation.
- **Model results:** 2024 validation results, 2025 test MAE by position, ablation study, and expandable historical player predictions.
- **Position uncertainty:** 2025 positional error spread and empirical 80% / 90% interval coverage, calibrated using past validation residuals, with reference coverage lines and sample counts.
- **Trade calibration:** A per-mode reliability curve (predicted vs observed win rates), count labels on each point, a separate frequency chart and detailed probability-band table, Brier/ECE summary, ties, and 80% / 90% interval coverage.

If you have a separate future forecast table created at a known cutoff date, choose **Upload my own forecasts** in the app. Required columns:

`player_id, season, week, position, projection_if_playing, probability_appear`

Optional columns: `player_name, team`. Rows represent *scheduled games*, so omit bye weeks. For future forecasts, the uploaded values must reflect only information known at the forecast date.

## Main files

| File | Purpose |
|---|---|
| `app.py` | Simplified research dashboard, searchable player comparison |
| `src/pipeline.py` | One command for training, evaluation and backtests |
| `src/data_loader.py` | NFL data collection and caching |
| `src/preprocessing.py` | Team normalization, injuries, schedules, and scoring |
| `src/feature_engineering.py` | Six pregame feature groups, injury history, matchup history |
| `src/modeling.py` | Baseline, Ridge, Lasso, Random Forest, ablation and evaluation |
| `src/availability.py` | Probability of recorded statistical appearance |
| `src/trades.py` | Residual simulation and historical trade calibration |
| `src/research_analysis.py` | Held-out positional uncertainty and trade probability reliability reports |
| `src/ui_data.py` | Name lookup, selection, and safe forecast validation |
| `src/feature_audit.py` | Optional feature completeness check |

## Output files

- `data/raw/` — Downloaded nflverse cache
- `data/processed/` — Player-week tables and features 
- `models/` — Trained local model artifacts
- `reports/` — Validation/test metrics, saved trade forecasts and calibration tables

Run the feature audit if needed:

```powershell
python -m src.feature_audit --expect-market
```

Use `--expect-market` only when you intentionally constructed retrospective kickoff-time market features. For routine runs, omit that flag.

## Evaluation Protocol
  * 2018 observations contribute historical rolling features;
  * 2019-2023: training only;
  * 2024: validation, model selection, and exploratory feature-group ablation;
  * 2025: single held-out evaluation after fitting the chosen regression on

## Feature Groups:

**recent_form**
  - form_ppg_last_3
  - form_ppg_last_4
  - form_ppg_last_5
  - form_ppg_last_8
  - form_total_yards_last_5
  - form_tds_last_5
  - form_fp_std_last_5
  - form_ppg_trend_3_vs_5

**workload**
  - work_snaps_share_last_5
  - work_offense_snaps_last_5
  - work_touches_last_5
  - work_targets_last_5
  - work_carries_last_5
  - work_target_share_last_5
  - work_touches_trend_3_vs_5

**history**
  - hist_career_ppg 
  - hist_games_prior
  - hist_prev_season_ppg 
  - hist_seasons_prior
    
**injury**
  - injury_reported
  - injury_out
  - injury_questionable
  - injury_limited
  - injury_prev_week_reported
  - injury_prev_week_out
  - injury_prev_week_questionable
  - injury_prev_week_limited
  - prior_out_reports_5w
  - injury_history_weeks_observed_5w

**matchup"**
  - match_allowed_ppg_pos_last_6
  - match_allowed_yards_pos_last_6
  - match_defense_games_prior
  
**game_context**
  - is_home
  - rest_days
  - game_total_line
  - game_spread_abs
  - team_spread_line
  - team_implied_total
