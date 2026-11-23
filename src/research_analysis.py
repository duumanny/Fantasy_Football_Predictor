"""Held-out uncertainty and probability-calibration reports

1. Position-wise intervals: fit empirical *signed residual* quantiles using
   2024 out-of-sample weekly point forecasts; evaluate coverage in 2025.
   This is conditional on observed player-stat rows, not on player availability.
2. Trade reliability: bin 2025 hypothetical same-position trade outcomes,
   compare observed win rates to simulated stated probabilities, and report
   bin sample sizes, Brier score, and expected calibration error (ECE).

Notes: 2025 targets never determine 2024 residual cutoffs. The selected point
model is retrained after validation, so its 2025 residual distribution may
change. These are empirical diagnostics, NOT guaranteed conformal intervals.
Trade pairs share players/weeks and are not independent; ECE is descriptive.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import config
from src.availability import reliability_table

REQUIRED_POINTS = {"season", "position", "actual_points", "model_predicted_points"}
REQUIRED_TRADES = {
    "error_mode", "probability_receiving_outscores_giving", "receiving_won",
    "inside_80_interval", "inside_90_interval", "actual_advantage",
}


def _points_table(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    missing = REQUIRED_POINTS - set(frame.columns)
    if missing:
        raise ValueError(f"{label} missing columns: {sorted(missing)}")
    out = frame.copy()
    for name in ("season", "actual_points", "model_predicted_points"):
        out[name] = pd.to_numeric(out[name], errors="coerce")
    out["position"] = out.position.astype(str).str.upper().str.strip()
    out = out[out.position.isin(config.positions)].dropna(
        subset=["season", "actual_points", "model_predicted_points"]
    ).copy()
    if out.empty or not np.isfinite(out[["actual_points", "model_predicted_points"]].to_numpy()).all():
        raise ValueError(f"{label} contains no valid finite player predictions")
    return out


def position_uncertainty(validation: pd.DataFrame, test: pd.DataFrame,
                         *, minimum_calibration: int = 30) -> pd.DataFrame:
    """Calibrate residual quantiles on past games; evaluate on a later season.

    The 2025 outcomes are used ONLY for evaluation, never for calibration.
    """
    if minimum_calibration < 2:
        raise ValueError("minimum_calibration must be >= 2")
    cal = _points_table(validation, "Validation")
    holdout = _points_table(test, "Test")
    if cal.season.max() >= holdout.season.min():
        raise ValueError("Validation data must strictly precede held-out test seasons")
    cal["residual"] = cal.actual_points - cal.model_predicted_points
    holdout["residual"] = holdout.actual_points - holdout.model_predicted_points
    rows: list[dict] = []
    for pos in config.positions:
        train = cal[cal.position.eq(pos)]
        evaluated = holdout[holdout.position.eq(pos)]
        if evaluated.empty:
            continue
        if len(train) < minimum_calibration:
            raise ValueError(f"Only {len(train)} calibration rows for {pos}; need {minimum_calibration}")
        residuals = train.residual.to_numpy(dtype=float)
        actuals = evaluated.actual_points.to_numpy(dtype=float)
        preds = evaluated.model_predicted_points.to_numpy(dtype=float)
        errors = actuals - preds
        record: dict = {
            "position": pos,
            "calibration_season": int(cal.season.max()),
            "test_season": int(holdout.season.min()),
            "calibration_n": int(len(train)),
            "test_n": int(len(evaluated)),
            "mae": float(np.mean(np.abs(errors))),
            "rmse": float(np.sqrt(np.mean(errors ** 2))),
            "mean_signed_error": float(np.mean(errors)),
            "error_sd": float(np.std(errors, ddof=1)) if len(errors) > 1 else np.nan,
            "abs_error_p90": float(np.quantile(np.abs(errors), 0.90)),
        }
        for coverage in (80, 90):
            alpha = 1 - coverage / 100
            lower, upper = np.quantile(residuals, [alpha / 2, 1 - alpha / 2])
            inside = (actuals >= preds + lower) & (actuals <= preds + upper)
            record.update({
                f"residual_low_{coverage}": float(lower),
                f"residual_high_{coverage}": float(upper),
                f"coverage_{coverage}": float(inside.mean()),
                f"mean_width_{coverage}": float(upper - lower),
            })
        rows.append(record)
    if not rows:
        raise ValueError("No evaluated QB/RB/WR/TE rows")
    return pd.DataFrame(rows)


def trade_calibration(backtests: pd.DataFrame, *, bins: int = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reliability bands and per-method metrics from held-out trade backtests.

    n is the count of hypothetical trade comparisons in each band, not an
    independent event count. A tie is counted as 'receiving did not win',
    matching receiving_won and probability(P(receiving > giving)).
    """
    missing = REQUIRED_TRADES - set(backtests.columns)
    if missing:
        raise ValueError(f"Trade results missing columns: {sorted(missing)}")
    if not 2 <= bins <= 20:
        raise ValueError("Number of bins must be between 2 and 20")
    df = backtests.copy()
    for name in REQUIRED_TRADES - {"error_mode"}:
        df[name] = pd.to_numeric(df[name], errors="coerce")
    if df.empty or df[list(REQUIRED_TRADES - {"error_mode"})].isna().any().any() or df.error_mode.isna().any():
        raise ValueError("Trade results contain missing probability or outcome values")
    p = df.probability_receiving_outscores_giving.to_numpy(float)
    if not np.isfinite(p).all() or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Trade probabilities must be finite values in [0, 1]")
    if not set(df.receiving_won.unique()).issubset({0, 1}):
        raise ValueError("Trade outcomes must be binary")
    for name in ("inside_80_interval", "inside_90_interval"):
        if not set(df[name].unique()).issubset({0, 1}):
            raise ValueError(f"{name} must be binary")
    if not set(df.error_mode.unique()).issubset({"block", "independent"}):
        raise ValueError("Unknown trade simulation mode")
    all_bands = []
    summaries = []
    for mode, group in df.groupby("error_mode", sort=True):
        predicted = group.probability_receiving_outscores_giving.to_numpy(float)
        observed = group.receiving_won.to_numpy(float)
        bands = reliability_table(observed, predicted, bins=bins)
        bands["error_mode"] = mode
        bands["probability_band"] = bands["bin"].map(
            lambda b: f"{100*b/bins:.0f}–{100*(b+1)/bins:.0f}%"
        )
        bands["calibration_gap"] = bands.observed_rate - bands.predicted_probability
        bands["absolute_gap"] = bands.calibration_gap.abs()
        all_bands.append(bands)
        summaries.append({
            "error_mode": mode,
            "comparisons": int(len(group)),
            "occupied_bins": int(len(bands)),
            "brier_score": float(np.mean((predicted - observed) ** 2)),
            "expected_calibration_error": float(np.average(bands.absolute_gap, weights=bands.n)),
            "mean_predicted_win_probability": float(np.mean(predicted)),
            "observed_win_rate": float(np.mean(observed)),
            "ties": int(group.actual_advantage.eq(0).sum()),
            "tie_fraction": float(group.actual_advantage.eq(0).mean()),
            "coverage_80": float(group.inside_80_interval.mean()),
            "coverage_90": float(group.inside_90_interval.mean()),
        })
    return pd.concat(all_bands, ignore_index=True), pd.DataFrame(summaries)


def build_reports(*, reports_dir: str | Path = config.REPORTS_DIR,
                  scoring: str = config.default_scoring,
                  horizon: int = 3, skip_trades: bool = False) -> dict[str, Path]:
    """Save research reports; no model retraining or NFL downloads required."""
    root = Path(reports_dir)
    validation_path = root / f"validation_predictions_{scoring}.csv"
    test_path = root / f"test_predictions_{scoring}.csv"
    for path in (validation_path, test_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}; train models with python -m src.pipeline first")
    position = position_uncertainty(pd.read_csv(validation_path), pd.read_csv(test_path))
    root.mkdir(parents=True, exist_ok=True)
    position_path = root / f"position_uncertainty_{scoring}.csv"
    position.to_csv(position_path, index=False)
    outputs = {"position_uncertainty": position_path}
    if not skip_trades:
        available = []
        for mode in ("independent", "block"):
            path = root / f"trade_backtest_{mode}_{horizon}w_{scoring}.csv"
            if not path.exists():
                raise FileNotFoundError(f"Missing {path}; run both historical trade backtests first")
            available.append(pd.read_csv(path))
        bands, metrics = trade_calibration(pd.concat(available, ignore_index=True))
        bins_path = root / f"trade_calibration_bins_{horizon}w_{scoring}.csv"
        summary_path = root / f"trade_calibration_summary_{horizon}w_{scoring}.csv"
        bands.to_csv(bins_path, index=False)
        metrics.to_csv(summary_path, index=False)
        outputs.update({"trade_calibration_bins": bins_path, "trade_calibration_summary": summary_path})
    return outputs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scoring", choices=config.scoring_systems, default=config.default_scoring)
    parser.add_argument("--horizon", type=int, default=config.default_horizon)
    parser.add_argument("--skip-trades", action="store_true", help="Only the 2025 positional uncertainty report")
    args = parser.parse_args(argv)
    for label, path in build_reports(scoring=args.scoring, horizon=args.horizon, skip_trades=args.skip_trades).items():
        print(f"{label}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
