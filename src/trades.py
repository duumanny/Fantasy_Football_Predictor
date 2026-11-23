"""Multi-week fantasy trade probability prototype with held-out backtesting.

Trade definition: simplified one-for-one, same-position player exchange.
P(B outscores A) and central intervals are estimated by Monte Carlo using
2024 **out-of-sample** conditional-points residuals and appearance probabilities.

Two uncertainty modes:
* independent: residuals resampled independently by week (naive);
* block: same-player consecutive-week residual blocks preserve some dependence.
When adequate historical consecutive blocks are absent, block mode falls back
per position to independent errors and this is reported explicitly.

Future projections in the backtest are frozen as of the trade's start week:
weekly conditional-point predictions and appearance probability are held
constant throughout the horizon. This is a deliberate *simplifying assumption*,
not a realistic week-ahead injury, usage, or opponent forecast. Bye-week scores
are zero, and actual totals use only that season's historical box scores.

Independent draws for the two sides ignore possible team/game correlations;
quantile intervals do not have conformal finite-sample coverage guarantees.
"""
from __future__ import annotations

import argparse
import itertools
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import config
from src.availability import predict_appearance, probability_metrics, reliability_table
from src.data_loader import load_raw
from src.feature_engineering import build_features, make_future_rows
from src.modeling import selected_features
from src.predict import predict_future


def load_residual_library(validation_predictions: pd.DataFrame) -> pd.DataFrame:
    required = {"position", "player_id", "season", "week", "actual_points", "model_predicted_points"}
    if not required.issubset(validation_predictions):
        raise ValueError(f"Validation forecast table lacks {sorted(required - set(validation_predictions))}")
    out = validation_predictions[["position", "player_id", "season", "week", "actual_points",
                                  "model_predicted_points"]].copy()
    out["residual"] = pd.to_numeric(out.actual_points, errors="coerce") - pd.to_numeric(
        out.model_predicted_points, errors="coerce"
    )
    out = out.dropna(subset=["residual", "position", "player_id", "season", "week"])
    if out.empty or not np.isfinite(out.residual).all():
        raise ValueError("No valid finite calibration residuals available")
    if out.duplicated(["player_id", "season", "week"]).any():
        raise ValueError("Repeated player-week in calibration residuals")
    return out


def residual_draws(library: pd.DataFrame, position: str, horizon: int,
                   simulations: int, rng: np.random.Generator,
                   mode: str = "block") -> tuple[np.ndarray, bool]:
    """Return (simulations x horizon) error matrix and block-used flag."""
    if mode not in ("block", "independent") or horizon < 1 or simulations < 1:
        raise ValueError("mode must be block/independent; horizon and simulations positive")
    sub = library[library.position.eq(position)]
    samples = sub.residual.to_numpy(dtype=float)
    if samples.size == 0:
        raise ValueError(f"No residual calibration data for position {position}")
    if mode == "block":
        blocks = []
        for (_, _), g in sub.groupby(["player_id", "season"]):
            g = g.sort_values("week")
            weeks = g.week.to_numpy(dtype=int)
            errors = g.residual.to_numpy(dtype=float)
            for i in range(len(g) - horizon + 1):
                if np.all(np.diff(weeks[i:i+horizon]) == 1):
                    blocks.append(errors[i:i+horizon])
        if blocks:
            pool = np.vstack(blocks)
            return pool[rng.integers(len(pool), size=simulations)], True
    return rng.choice(samples, size=(simulations, horizon), replace=True), False


def _simulate_player(weekly: pd.DataFrame, *, player_id: str, origin_week: int,
                     horizon: int, residuals: pd.DataFrame, rng: np.random.Generator,
                     simulations: int, mode: str) -> tuple[np.ndarray, bool]:
    subset = weekly[weekly.player_id.astype(str).eq(str(player_id))].copy()
    if subset.empty:
        raise ValueError(f"No forecast rows for player {player_id}")
    if subset.position.nunique() != 1:
        raise ValueError("One player's position must not vary inside trade horizon")
    expected_weeks = list(range(origin_week, origin_week+horizon))
    subset = subset[subset.week.isin(expected_weeks)]
    if subset.duplicated("week").any():
        raise ValueError(f"Duplicate forecast week for {player_id}")
    if subset.empty:
        raise ValueError(f"No forecasted games in horizon for {player_id}")
    position = str(subset.position.iloc[0]); means = np.zeros(horizon); prob = np.zeros(horizon)
    for _, r in subset.iterrows():
        i = int(r.week) - origin_week
        means[i] = float(r.projection_if_playing)
        prob[i] = float(r.probability_appear)
    if not (np.isfinite(means).all() and np.isfinite(prob).all() and
            ((prob >= 0) & (prob <= 1)).all()):
        raise ValueError("Weekly fantasy-point or appearance forecasts invalid")
    errors, used_block = residual_draws(residuals, position, horizon, simulations, rng, mode)
    # Bernoulli attendance independent by week; make limitation explicit.
    appears = rng.random((simulations, horizon)) < prob[None, :]
    scores = (means[None, :] + errors) * appears
    return scores.sum(axis=1), used_block


def simulate_trade(weekly: pd.DataFrame, residuals: pd.DataFrame, *,
                   give_player_id: str, receive_player_id: str, origin_week: int,
                   horizon: int = 3, simulations: int = 3000,
                   mode: str = "block", seed: int = config.random_state) -> dict:
    """Compute trade odds that receiving player beats giving player in horizon."""
    if give_player_id == receive_player_id or origin_week < 1 or origin_week+horizon-1 > 18:
        raise ValueError("Distinct players and a regular-season horizon are required")
    if not {"player_id", "week", "position", "projection_if_playing", "probability_appear"}.issubset(weekly):
        raise ValueError("Weekly table requires player_id, week, position, projection_if_playing, probability_appear")
    sample = weekly[weekly.player_id.astype(str).isin([str(give_player_id), str(receive_player_id)])]
    if sample.empty or sample.player_id.astype(str).nunique() != 2:
        raise ValueError("Both players must have forecast rows")
    rng = np.random.default_rng(seed)
    giving, block_a = _simulate_player(sample, player_id=give_player_id, origin_week=origin_week,
                                       horizon=horizon, residuals=residuals, rng=rng,
                                       simulations=simulations, mode=mode)
    receiving, block_b = _simulate_player(sample, player_id=receive_player_id, origin_week=origin_week,
                                          horizon=horizon, residuals=residuals, rng=rng,
                                          simulations=simulations, mode=mode)
    diff = receiving - giving
    return {
        "giving_player_id": str(give_player_id), "receiving_player_id": str(receive_player_id),
        "origin_week": origin_week, "horizon_weeks": horizon,
        "simulations": simulations, "error_mode": mode,
        "both_used_consecutive_error_blocks": bool(block_a and block_b),
        "probability_receiving_outscores_giving": float(np.mean(diff > 0)),
        "expected_points_given": float(giving.mean()),
        "expected_points_received": float(receiving.mean()),
        "expected_advantage": float(diff.mean()),
        "advantage_80_lower": float(np.quantile(diff, 0.1)),
        "advantage_80_upper": float(np.quantile(diff, 0.9)),
        "advantage_90_lower": float(np.quantile(diff, 0.05)),
        "advantage_90_upper": float(np.quantile(diff, 0.95)),
    }


def make_origin_forecasts(*, season: int, origin_week: int, panel: pd.DataFrame,
                          schedules: pd.DataFrame, rosters: pd.DataFrame,
                          availability_table: pd.DataFrame,
                          points_model: dict, availability_model: dict) -> pd.DataFrame:
    """Make origin-time forecasts WITHOUT observing any origin-or-later games.

    Match the exact cohort derived from week-before rosters to avoid selecting
    only players whose same-week outcome turned out to be a recorded appearance.
    """
    eligible = availability_table[
        availability_table.season.eq(season) & availability_table.week.eq(origin_week)
    ].copy()
    if eligible.empty:
        return pd.DataFrame()
    synthetic = make_future_rows(panel, schedules, season=season, week=origin_week,
                                 rosters_weekly=rosters)
    inputs = build_features(synthetic, schedules=schedules)
    pts = predict_future(inputs, points_model, season=season, week=origin_week)
    # No target or outcomes from eligibility table pass to the predictor.
    eligible = eligible.copy()
    eligible["probability_appear"] = predict_appearance(eligible, availability_model)
    forecasts = pts.merge(
        eligible[["player_id", "season", "week", "team", "probability_appear"]],
        on=["player_id", "season", "week", "team"], how="inner", validate="one_to_one",
    ).rename(columns={"predicted_points_if_playing": "projection_if_playing"})
    return forecasts[["player_id", "position", "team", "season", "week",
                      "projection_if_playing", "probability_appear"]].copy()


def expand_origin_forecasts(origin: pd.DataFrame, schedules: pd.DataFrame,
                            *, horizon: int) -> pd.DataFrame:
    """Use origin-time forecasts across future scheduled games; remove bye weeks.

    Not a reforecast of future matchups/injuries. Expected quality is likely
    lower for longer horizons; this is the simplest testable baseline.
    """
    from src.preprocessing import clean_schedules
    if origin.empty:
        return origin.copy()
    if origin[["season", "week"]].drop_duplicates().shape[0] != 1:
        raise ValueError("Origin forecasts must represent one season/week")
    year = int(origin.season.iloc[0]); start = int(origin.week.iloc[0])
    if start+horizon-1 > 18:
        raise ValueError("Horizon extends beyond regular-season week 18")
    days = clean_schedules(schedules)[["season", "week", "team"]]
    days = days[days.season.eq(year) & days.week.between(start, start+horizon-1)]
    anchor = origin.drop(columns="week")
    expanded = anchor.merge(days, on=["season", "team"], how="inner", validate="many_to_many")
    return expanded.sort_values(["player_id", "week"]).reset_index(drop=True)


def backtest_trades(anchors: pd.DataFrame, actual_panel: pd.DataFrame,
                    schedules: pd.DataFrame, residuals: pd.DataFrame, *,
                    horizon: int = 3, simulations: int = 1500, mode: str = "block",
                    per_week_position: int = 5, seed: int = config.random_state) -> tuple[pd.DataFrame, dict]:
    """Time-origin 2025 paired historical simulations, without outcome-based selection.

    `anchors` only from origin-time features; actual outcomes read afterward.
    Same-position candidate pairs chosen by seed, not outcomes. The observed
    benchmark is total recorded points with zero for missing stats / bye weeks;
    model is a PROXY, not an official fantasy lineup/replacement-level model.
    """
    if anchors.empty:
        raise ValueError("No origin forecasts to backtest")
    rng = np.random.default_rng(seed)
    actual_lookup = actual_panel.set_index(["player_id", "season", "week"])["fantasy_points"]
    if not actual_lookup.index.is_unique:
        raise ValueError("Duplicate actual player-week labels")
    records = []
    for (season, origin_week), group in anchors.groupby(["season", "week"], sort=True):
        if origin_week+horizon-1 > 18:
            continue
        expanded = expand_origin_forecasts(group, schedules, horizon=horizon)
        for position, pos_frame in expanded.groupby("position"):
            eligible_ids = sorted(pos_frame.player_id.astype(str).unique())
            if len(eligible_ids) < 2:
                continue
            pairs = list(itertools.combinations(eligible_ids, 2))
            idx = rng.choice(len(pairs), size=min(per_week_position, len(pairs)), replace=False)
            for chosen in idx:
                giving, receiving = pairs[int(chosen)]
                result = simulate_trade(pos_frame, residuals, give_player_id=giving,
                                        receive_player_id=receiving, origin_week=int(origin_week),
                                        horizon=horizon, simulations=simulations, mode=mode,
                                        seed=int(rng.integers(2**31)))
                real_a, real_b = 0.0, 0.0
                for wk in range(int(origin_week), int(origin_week)+horizon):
                    real_a += float(actual_lookup.get((giving, season, wk), 0.0))
                    real_b += float(actual_lookup.get((receiving, season, wk), 0.0))
                result.update({"season": int(season), "position": position,
                               "actual_advantage": real_b - real_a,
                               "receiving_won": int(real_b > real_a),
                               "inside_80_interval": int(result["advantage_80_lower"] <= (real_b-real_a) <= result["advantage_80_upper"]),
                               "inside_90_interval": int(result["advantage_90_lower"] <= (real_b-real_a) <= result["advantage_90_upper"]),
                               })
                records.append(result)
    if not records:
        raise ValueError("No same-position candidate pairs for the requested horizon")
    out = pd.DataFrame(records)
    prob = out.probability_receiving_outscores_giving.to_numpy(dtype=float)
    actual = out.receiving_won.to_numpy(dtype=int)
    summary = {
        "pairs": int(len(out)), "season": sorted(set(out.season)),
        "horizon": horizon, "mode": mode,
        "brier": probability_metrics(actual, prob)["brier"],
        "coverage_80": float(out.inside_80_interval.mean()),
        "coverage_90": float(out.inside_90_interval.mean()),
        "fraction_block_resampled": float(out.both_used_consecutive_error_blocks.mean()),
        "caveats": [
            "One-for-one same-position comparisons; no lineup constraints or replacement value.",
            "An origin-week prediction is held fixed for the full horizon; injuries and role may change.",
            "Missing box-score rows treated as zero actual points only for completed games.",
            "Pair outcomes share players/weeks and therefore are not independent events.",
            "Independent attendance draws and opposing-player score paths are simplifying assumptions.",
            "2024 error calibration, 2025 held-out evaluation; no finite-sample coverage guarantee.",
        ]
    }
    return out, summary


def _run_historical(args) -> int:
    scoring = args.scoring
    feature_panel_path = config.PROCESSED_DIR / f"player_weeks_{scoring}.parquet"
    appearance_path = config.PROCESSED_DIR / f"appearance_features_{scoring}.parquet"
    model_path = config.MODELS_DIR / f"weekly_points_model_{scoring}.joblib"
    appearance_model_path = config.MODELS_DIR / f"appearance_model_{scoring}.joblib"
    calibration_path = config.REPORTS_DIR / f"validation_predictions_{scoring}.csv"
    needed = (feature_panel_path, appearance_path, model_path, appearance_model_path, calibration_path)
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Run preprocessing, feature engineering, modeling, availability first: {missing}")
    panel = pd.read_parquet(feature_panel_path)
    appearances = pd.read_parquet(appearance_path)
    points = joblib.load(model_path); avail = joblib.load(appearance_model_path)
    if points["scoring"] != scoring or avail["scoring"] != scoring:
        raise ValueError("Scoring formats of prediction models do not match")
    residuals = load_residual_library(pd.read_csv(calibration_path))
    seasons = list(range(config.first_season, config.test_season+1))
    schedules = load_raw("schedules", seasons)
    rosters = load_raw("rosters_weekly", seasons)
    anchors = []
    if not 1 <= args.horizon <= 17:
        raise ValueError("Historical horizon must be between 1 and 17 weeks")
    for week in range(2, 20-args.horizon):
        result = make_origin_forecasts(season=config.test_season, origin_week=week,
                                       panel=panel, schedules=schedules, rosters=rosters,
                                       availability_table=appearances, points_model=points,
                                       availability_model=avail)
        if not result.empty:
            anchors.append(result)
    if not anchors:
        raise ValueError("No historical origin forecasts; check previous-week roster coverage")
    origin_forecasts = pd.concat(anchors, ignore_index=True)
    out, summary = backtest_trades(origin_forecasts, panel, schedules, residuals,
                                   horizon=args.horizon, simulations=args.simulations,
                                   mode=args.mode, per_week_position=args.pairs_per_week,
                                   seed=args.seed)
    suffix = f"{args.mode}_{args.horizon}w_{scoring}"
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    origin_forecasts.to_csv(config.REPORTS_DIR / f"trade_origin_forecasts_{suffix}.csv", index=False)
    out.to_csv(config.REPORTS_DIR / f"trade_backtest_{suffix}.csv", index=False)
    reliability_table(out.receiving_won.to_numpy(), out.probability_receiving_outscores_giving.to_numpy()).to_csv(
        config.REPORTS_DIR / f"trade_reliability_{suffix}.csv", index=False
    )
    (config.REPORTS_DIR / f"trade_summary_{suffix}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("CAUTION: this is simplified trade calibration, not guaranteed real-world trade advice")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backtest", action="store_true", help="2025 origin-time trade backtest")
    parser.add_argument("--forecast-csv", type=Path, help="Multiweek forecast CSV for direct comparison")
    parser.add_argument("--player-a", help="Player id being given away")
    parser.add_argument("--player-b", help="Player id being received")
    parser.add_argument("--origin-week", type=int, help="Trade week")
    parser.add_argument("--horizon", type=int, default=config.default_horizon)
    parser.add_argument("--simulations", type=int, default=1500)
    parser.add_argument("--pairs-per-week", type=int, default=5)
    parser.add_argument("--seed", type=int, default=config.random_state)
    parser.add_argument("--mode", choices=("block", "independent"), default="block")
    parser.add_argument("--scoring", choices=config.scoring_systems, default=config.default_scoring)
    args = parser.parse_args(argv)
    if args.backtest:
        return _run_historical(args)
    if not (args.forecast_csv and args.player_a and args.player_b and args.origin_week):
        parser.error("Provide --backtest OR --forecast-csv with --player-a, --player-b, --origin-week")
    library = config.REPORTS_DIR / f"validation_predictions_{args.scoring}.csv"
    if not library.exists():
        parser.error(f"Missing {library}; run python -m src.modeling first")
    residuals = load_residual_library(pd.read_csv(library))
    result = simulate_trade(pd.read_csv(args.forecast_csv), residuals,
                            give_player_id=args.player_a, receive_player_id=args.player_b,
                            origin_week=args.origin_week, horizon=args.horizon,
                            simulations=args.simulations, mode=args.mode, seed=args.seed)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
