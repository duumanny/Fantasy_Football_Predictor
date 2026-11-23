"""Roster-based probability of a *recorded player-stat appearance*.

A roster entry from NFL week W-1 is used to construct eligibility for week W.
Completed games with no player box-score row are labeled 0.  This is only a
proxy for actual game participation: a player could dress/play without an
individual stats row, and roster releases could be incomplete.  Never describe
this as a verified active/inactive label or injury medical diagnosis.

Training: 2019-23; probability calibration: 2024; held-out evaluation: 2025.
The calibration map is fit on validation data; the 2025 season is never used
for fitting. There is NO same-week roster, result, or target in the features.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config
from src.data_loader import load_raw
from src.preprocessing import (
    _col, _regular_only, _seasons_and_weeks, _str, _teams,
<<<<<<< HEAD
    clean_injuries, clean_schedules,
=======
    add_lagged_injury_features, clean_injuries, clean_schedules,
>>>>>>> origin/brett
)

NUMERIC = (
    "prior_recorded_games", "prev_4_recorded_rate", "previous_week_recorded",
    "weeks_since_recorded", "prior_3_scheduled_ppg", "week", "is_home",
    "rest_days", "injury_reported", "injury_out", "injury_questionable",
<<<<<<< HEAD
    "injury_limited",
=======
    "injury_limited", "injury_prev_week_reported", "injury_prev_week_out",
    "injury_prev_week_questionable", "injury_prev_week_limited",
>>>>>>> origin/brett
)
KEY = ["player_id", "season", "week"]


def completed_team_games(raw_schedules: pd.DataFrame, observed_panel: pd.DataFrame) -> pd.DataFrame:
    """Two team rows per completed regular-season game.

    If final scores exist, both must be nonmissing. Otherwise require player
    stats from BOTH teams, to avoid labeling unavailable game data as absences.
    """
    games = _regular_only(_seasons_and_weeks(raw_schedules, "schedules"))
    games["home_team"] = _teams(games["home_team"])
    games["away_team"] = _teams(games["away_team"])
    if {"home_score", "away_score"}.issubset(games):
        completed = (pd.to_numeric(games.home_score, errors="coerce").notna() &
                     pd.to_numeric(games.away_score, errors="coerce").notna())
    else:
        seen = observed_panel[["season", "week", "team"]].drop_duplicates().assign(_seen=True)
        a = games.merge(seen.rename(columns={"team": "home_team", "_seen": "_home_seen"}),
                        on=["season", "week", "home_team"], how="left")
        a = a.merge(seen.rename(columns={"team": "away_team", "_seen": "_away_seen"}),
                    on=["season", "week", "away_team"], how="left")
        completed = a._home_seen.eq(True) & a._away_seen.eq(True)
    done = games.loc[completed.to_numpy(), ["season", "week", "home_team", "away_team"]]
    home = done[["season", "week", "home_team"]].rename(columns={"home_team": "team"})
    away = done[["season", "week", "away_team"]].rename(columns={"away_team": "team"})
    return pd.concat([home, away], ignore_index=True).drop_duplicates()


def build_appearance_table(
    weekly_rosters: pd.DataFrame, schedules: pd.DataFrame,
    observed_panel: pd.DataFrame, *, injuries: pd.DataFrame | None = None,
    through_season: int = 2025,
) -> pd.DataFrame:
    """Build strict prior-week-roster samples for completed games only.

    Week 1 is excluded: week-zero roster snapshots do not exist. A player who
    changed teams may be missing from previous week's roster, another known
    limitation. Rows with a same-week box score for a DIFFERENT team are
    excluded rather than mislabeled absent.
    """
    if weekly_rosters is None or weekly_rosters.empty:
        raise ValueError("weekly_rosters data required to estimate appearance probability")
    if schedules is None or schedules.empty or observed_panel is None or observed_panel.empty:
        raise ValueError("Schedules and observed player-week panel are required")
    roster = _regular_only(_seasons_and_weeks(weekly_rosters, "rosters_weekly"))
    id_col = next((c for c in ("gsis_id", "player_id") if c in roster), None)
    if id_col is None or "team" not in roster or "position" not in roster:
        raise ValueError("Roster must have a GSIS player id, team, position, season, week")
    roster["player_id"] = _str(roster[id_col]); roster["team"] = _teams(roster["team"])
    roster["position"] = _str(roster["position"]).str.upper()
    roster = roster[roster.player_id.notna() & roster.position.isin(config.positions)].copy()
    if roster.empty:
        raise ValueError("No valid roster entries for QB/RB/WR/TE")
    # Snapshot from preceding week, never the current week's retrospective roster.
    roster["week"] += 1
    roster = roster[roster.week.between(2, 18) & roster.season.le(through_season)]
    roster = roster.sort_values(KEY).drop_duplicates(KEY, keep="last")

    schedule_by_team = clean_schedules(schedules)
    completed = completed_team_games(schedules, observed_panel)
    schedule_by_team = schedule_by_team.merge(completed, on=["season", "week", "team"], how="inner")
    candidates = roster.merge(schedule_by_team, on=["season", "week", "team"], how="inner", validate="many_to_one")
    if candidates.empty:
        raise ValueError("No completed scheduled games matched previous-week rosters; verify coverage")
    observed = observed_panel[["player_id", "season", "week", "team", "fantasy_points"]].copy()
    observed["player_id"] = _str(observed["player_id"])
    observed["team"] = _teams(observed["team"])
    if observed.duplicated(KEY).any():
        raise ValueError("Repeated observed player-week; cannot derive appearance labels")
    candidates = candidates.merge(
        observed.rename(columns={"team": "observed_team", "fantasy_points": "actual_points"}),
        on=KEY, how="left", validate="one_to_one",
    )
    # Avoid wrong-team negative examples when players transfer midseason.
    candidates = candidates[candidates.observed_team.isna() | candidates.observed_team.eq(candidates.team)].copy()
    candidates["observed_stat_record"] = candidates.actual_points.notna().astype(int)
    candidates = candidates.sort_values(["player_id", "season", "week"]).reset_index(drop=True)

    grouped = candidates.groupby("player_id", sort=False)
    candidates["prior_recorded_games"] = grouped["observed_stat_record"].transform(
        lambda s: s.cumsum().shift(1, fill_value=0)
    ).astype(float)
    candidates["prev_4_recorded_rate"] = grouped["observed_stat_record"].transform(
        lambda s: s.shift(1).rolling(4, min_periods=1).mean()
    )
    candidates["previous_week_recorded"] = grouped["observed_stat_record"].shift(1)
    # Past box scores for weeks in which the prior-week roster included player;
    # missing appearance is zero rather than a fabricated prior performance.
    candidates["prior_3_scheduled_ppg"] = grouped["actual_points"].transform(
        lambda s: s.fillna(0).shift(1).rolling(3, min_periods=1).mean()
    )
    candidates["_order"] = candidates.season.astype(int) * 19 + candidates.week.astype(int)
    candidates["_last_seen_order"] = (
        candidates["_order"].where(candidates.observed_stat_record.eq(1))
        .groupby(candidates.player_id).transform(lambda s: s.ffill().shift(1))
    )
    candidates["weeks_since_recorded"] = candidates._order - candidates._last_seen_order
    candidates.drop(columns=["_order", "_last_seen_order"], inplace=True)

    if injuries is not None and not injuries.empty:
        reported = clean_injuries(injuries, clean_schedules(schedules))
    else:
        reported = pd.DataFrame()
    fields = ["injury_reported", "injury_out", "injury_questionable", "injury_limited"]
    if not reported.empty:
        candidates = candidates.merge(reported[KEY + fields], on=KEY, how="left", validate="one_to_one")
    else:
        for field in fields:
            candidates[field] = np.nan
<<<<<<< HEAD
=======
    # For every candidate (including those without a box-score appearance),
    # previous-week injury records provide a useful, genuinely lagged signal.
    candidates = add_lagged_injury_features(candidates, injuries)
>>>>>>> origin/brett
    # No report != definitively healthy: missing indicators are preserved.
    keep = [*KEY, "position", "team", "opponent_team", "game_date", "actual_points",
            "observed_stat_record", *(f for f in NUMERIC if f not in KEY)]
    out = candidates[keep].copy()
    for field in NUMERIC:
        out[field] = pd.to_numeric(out[field], errors="coerce")
    return out.sort_values(["season", "week", "player_id"]).reset_index(drop=True)


def make_classifier() -> Pipeline:
    prep = ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True, add_indicator=True)),
            ("scale", StandardScaler()),
        ]), list(NUMERIC)),
        ("position", OneHotEncoder(handle_unknown="ignore"), ["position"]),
    ])
    return Pipeline([("preprocess", prep), ("classifier", LogisticRegression(max_iter=1000))])


def reliability_table(actual: np.ndarray, probability: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Observed rate vs stated probability, with empty bins omitted."""
    y = np.asarray(actual, dtype=float); p = np.asarray(probability, dtype=float)
    if len(y) != len(p) or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Invalid actual/probability arrays")
    if ((p < 0) | (p > 1)).any():
        raise ValueError("Probabilities must lie in [0, 1]")
    if not set(np.unique(y)).issubset({0.0, 1.0}):
        raise ValueError("Expected binary outcomes for calibration")
    cut = np.minimum(np.floor(p * bins).astype(int), bins - 1)
    frame = pd.DataFrame({"bin": cut, "actual": y, "probability": p})
    return frame.groupby("bin", as_index=False).agg(
        n=("actual", "size"), observed_rate=("actual", "mean"),
        predicted_probability=("probability", "mean"),
    )


def probability_metrics(actual: np.ndarray, p: np.ndarray) -> dict[str, float | int]:
    y = np.asarray(actual, dtype=int); p = np.asarray(p, dtype=float)
    if len(y) == 0 or len(y) != len(p) or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Invalid probability evaluation")
    return {
        "n": int(len(y)), "observed_rate": float(y.mean()),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-9, 1 - 1e-9), labels=[0, 1])),
        "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
    }


def run_availability(
    frame: pd.DataFrame, *, model_dir: str | Path = config.MODELS_DIR,
    reports_dir: str | Path = config.REPORTS_DIR, scoring: str = config.default_scoring,
    train_seasons: tuple[int, ...] = tuple(config.train_seasons),
    calibration_season: int = config.validation_season,
    test_season: int = config.test_season,
) -> dict:
    """Train logistic appearance proxy, isotonic-calibrate on 2024, test on 2025."""
    if not (max(train_seasons) < calibration_season < test_season):
        raise ValueError("Seasons must be chronological and disjoint")
    train = frame[frame.season.isin(train_seasons)].copy()
    calibrate = frame[frame.season.eq(calibration_season)].copy()
    test = frame[frame.season.eq(test_season)].copy()
    if min(map(len, (train, calibrate, test))) == 0:
        raise ValueError("Empty train/calibration/test split; verify roster-week coverage")
    if train.observed_stat_record.nunique() < 2:
        raise ValueError("Training data must contain recorded and nonrecorded outcomes")
    model = make_classifier()
    model.fit(train, train.observed_stat_record)
    cal_raw = model.predict_proba(calibrate)[:, 1]
    calibration = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
    calibration.fit(cal_raw, calibrate.observed_stat_record.to_numpy())
    test_raw = model.predict_proba(test)[:, 1]
    test_cal = np.clip(calibration.predict(test_raw), 0, 1)
    report = {"training_rows": len(train), "calibration_rows": len(calibrate),
              "held_out_rows": len(test),
              "2025_uncalibrated": probability_metrics(test.observed_stat_record, test_raw),
              "2025_isotonic_calibrated": probability_metrics(test.observed_stat_record, test_cal),
              "target": "Has weekly player-stat record (proxy for playing; not official inactive/active status)",
              "caveats": [
                  "Same-week box-score absence is not proof that player was inactive.",
                  "Eligible players derived only from prior-week roster snapshots; week 1 not modeled.",
                  "2024 used to calibrate probabilities, 2025 not used to train or calibrate.",
                  "Raw prior-week roster entries may include inactive reserve/practice players.",
              ]}
    output = Path(reports_dir); output.mkdir(parents=True, exist_ok=True)
    for year, sample, raw, adjusted in [
        (calibration_season, calibrate, cal_raw, np.clip(calibration.predict(cal_raw), 0, 1)),
        (test_season, test, test_raw, test_cal),
    ]:
        pred = sample[[*KEY, "position", "team", "observed_stat_record"]].copy()
        pred["probability_raw"] = raw; pred["probability_appear"] = adjusted
        pred.to_csv(output / f"appearance_predictions_{year}_{scoring}.csv", index=False)
        reliability_table(sample.observed_stat_record.to_numpy(), adjusted).to_csv(
            output / f"appearance_reliability_{year}_{scoring}.csv", index=False
        )
    (output / f"appearance_summary_{scoring}.json").write_text(json.dumps(report, indent=2))
    trained = {"pipeline": model, "calibrator": calibration, "features": list(NUMERIC),
               "scoring": scoring, "trained_seasons": sorted(map(int, train_seasons)),
               "calibration_season": calibration_season, "test_season": test_season,
               "target": report["target"]}
    directory = Path(model_dir); directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(trained, directory / f"appearance_model_{scoring}.joblib")
    return report


def predict_appearance(frame: pd.DataFrame, artifact: dict) -> np.ndarray:
    missing = [x for x in (*NUMERIC, "position") if x not in frame]
    if missing:
        raise ValueError(f"Missing appearance features: {missing}")
    raw = artifact["pipeline"].predict_proba(frame)[:, 1]
    return np.clip(artifact["calibrator"].predict(raw), 0, 1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scoring", choices=config.scoring_systems, default=config.default_scoring)
    parser.add_argument("--seasons", type=int, nargs="+", default=list(range(2018, 2026)))
    args = parser.parse_args(argv)
    panel = config.PROCESSED_DIR / f"player_weeks_{args.scoring}.parquet"
    if not panel.exists():
        parser.error(f"Missing {panel}; run python -m src.preprocessing first")
    try:
        rosters = load_raw("rosters_weekly", args.seasons)
        schedules = load_raw("schedules", args.seasons)
        try:
            injuries = load_raw("injuries", args.seasons)
        except FileNotFoundError:
            injuries = None
    except FileNotFoundError as exc:
        parser.error(f"Download roster/schedule cache first: {exc}")
    frame = build_appearance_table(rosters, schedules, pd.read_parquet(panel),
                                   injuries=injuries, through_season=config.test_season)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    output = config.PROCESSED_DIR / f"appearance_features_{args.scoring}.parquet"
    frame.to_parquet(output, index=False)
    print(f"Saved {len(frame):,} eligible player-weeks: {output}")
    summary = run_availability(frame, scoring=args.scoring)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
