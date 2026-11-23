"""Chronological training, comparison, feature-group ablation, and evaluation.

<<<<<<< HEAD
The evaluation protocol follows the team's proposal:
  * 2018 observations contribute historical rolling features but are not fit rows;
=======
The evaluation protocol:
  * 2018 observations contribute historical rolling features;
>>>>>>> origin/brett
  * 2019--2023: training only;
  * 2024: validation, model selection, and exploratory feature-group ablation;
  * 2025: single held-out evaluation after fitting the chosen regression on
    2019--2024. The 2025 results must NOT be used for retuning or selection.

All model inputs are explicitly listed in FEATURE_GROUPS plus ``position``.
Never use other table columns, especially player identifiers, target, or
current-week outcomes. Input files are created by src.feature_engineering.

Limitations: the observed player-game table excludes inactive/missing players.
Forecasts and their errors are conditional on an observed box-score appearance,
not calibrated predictions of the chance to play or of trade success.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config
from src.feature_engineering import FEATURE_GROUPS

ALL_GROUPS = tuple(FEATURE_GROUPS)
REGRESSORS = ("ridge", "lasso", "random_forest")
MIN_ROWS_PER_POSITION = 2
BASELINE_COLUMN = "form_ppg_last_3"


def selected_features(groups: Iterable[str] = ALL_GROUPS) -> list[str]:
    """Return only the explicitly authorized historical features."""
    names = tuple(groups)
    unknown = sorted(set(names) - set(FEATURE_GROUPS))
    if unknown:
        raise ValueError(f"Unknown feature groups: {unknown}")
    # Preserve defined group order to prevent changing saved model's schema.
    return [name for group in ALL_GROUPS if group in names for name in FEATURE_GROUPS[group]]


def validate_features(df: pd.DataFrame) -> pd.DataFrame:
    """Validate input schema without changing numeric missingness."""
    required = {"player_id", "season", "week", "position", "fantasy_points", *selected_features()}
    missing = sorted(required - set(df))
    if missing:
        raise ValueError(
            f"Feature table missing {len(missing)} columns: {missing}. "
            "Rebuild with python -m src.feature_engineering."
        )
    result = df.copy()
    result["season"] = pd.to_numeric(result["season"], errors="coerce")
    result["week"] = pd.to_numeric(result["week"], errors="coerce")
    result["fantasy_points"] = pd.to_numeric(result["fantasy_points"], errors="coerce")
    if result["season"].isna().any() or not result["week"].between(1, 18).all():
        raise ValueError("Invalid or missing season/week in feature table")
    if result.duplicated(["player_id", "season", "week"]).any():
        raise ValueError("Duplicate player_id, season, week keys; fix feature table before training")
    if not result["position"].isin(config.positions).all():
        raise ValueError("Unexpected or missing player position in feature table")
    for field in selected_features():
        result[field] = pd.to_numeric(result[field], errors="coerce").replace([np.inf, -np.inf], np.nan)
    result["season"] = result["season"].astype(int)
    result["week"] = result["week"].astype(int)
    return result.sort_values(["season", "week", "player_id"]).reset_index(drop=True)


def chronological_split(
    df: pd.DataFrame,
    *,
    train_seasons: Iterable[int] = config.train_seasons,
    validation_season: int = config.validation_season,
    test_season: int = config.test_season,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return only labeled player-game observations for mutually disjoint seasons."""
    years = tuple(sorted(set(map(int, train_seasons))))
    if not years or not (max(years) < validation_season < test_season):
        raise ValueError("Required chronological order: training < validation < test")
    panel = validate_features(df)
    labeled = panel[panel["fantasy_points"].notna()].copy()
    if not np.isfinite(labeled["fantasy_points"].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite actual fantasy points in the feature table")
    train = labeled[labeled["season"].isin(years)].copy()
    valid = labeled[labeled["season"].eq(validation_season)].copy()
    test = labeled[labeled["season"].eq(test_season)].copy()
    sizes = {"training": len(train), "validation": len(valid), "test": len(test)}
    if min(sizes.values()) == 0:
        raise ValueError(f"Empty chronological split {sizes}; ensure cached data includes all seasons")
    return train, valid, test


def baseline_prediction(train: pd.DataFrame, evaluation: pd.DataFrame) -> np.ndarray:
    """Previous-three-games prediction; fallback uses TRAIN-only position means.

    A rookie may have no prior games. The position's mean is calculated only
    from the reference training data, never from validation/test outcomes.
    """
    if train.empty or train["fantasy_points"].notna().sum() == 0:
        raise ValueError("Nonempty historical training labels required for baseline fallback")
    position_means = train.groupby("position")["fantasy_points"].mean()
    global_mean = float(train["fantasy_points"].mean())
    previous = pd.to_numeric(evaluation[BASELINE_COLUMN], errors="coerce")
    fallback = evaluation["position"].map(position_means).fillna(global_mean)
    return previous.fillna(fallback).to_numpy(dtype=float)


def _estimator(model_name: str, *, n_estimators: int, random_state: int):
    if model_name == "ridge":
        return Ridge(alpha=10.0)
    if model_name == "lasso":
        return Lasso(alpha=0.1, max_iter=20000, random_state=random_state)
    if model_name == "random_forest":
        return RandomForestRegressor(
            n_estimators=n_estimators, min_samples_leaf=4,
            max_features=0.8, random_state=random_state, n_jobs=-1,
        )
    raise ValueError(f"Unknown regressor {model_name!r}; choices: {REGRESSORS}")


def build_model(
    model_name: str,
    *,
    groups: Iterable[str] = ALL_GROUPS,
    n_estimators: int = 120,
    random_state: int = config.random_state,
) -> Pipeline:
    """Build sklearn pipeline; imputers/encoders fit only on training data.

    ``keep_empty_features=True`` retains entire missing source groups for
    reproducible schema. The imputer also adds missingness indicators when
    needed, so an unavailable injury report is not a healthy=0 assertion.
    """
    cols = selected_features(groups)
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    transformers = []
    if cols:
        transformers.append(("numeric", numeric, cols))
    transformers.append(("position", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["position"]))
    prep = ColumnTransformer(transformers=transformers, sparse_threshold=0.0, remainder="drop")
    return Pipeline([
        ("preprocess", prep),
        ("regression", _estimator(model_name, n_estimators=n_estimators, random_state=random_state)),
    ])


def calculate_metrics(actual, predicted) -> dict[str, float | int]:
    """Point-error metrics with RMSE (scikit-learn version compatible)."""
    truth = np.asarray(actual, dtype=float)
    pred = np.asarray(predicted, dtype=float)
    if len(truth) == 0 or len(truth) != len(pred):
        raise ValueError("Cannot score empty arrays or mismatched lengths")
    if not np.isfinite(truth).all() or not np.isfinite(pred).all():
        raise ValueError("Non-finite targets/predictions cannot be scored")
    return {
        "n": int(len(truth)),
        "mae": float(mean_absolute_error(truth, pred)),
        "rmse": float(np.sqrt(mean_squared_error(truth, pred))),
        "r2": float(r2_score(truth, pred)) if len(truth) >= MIN_ROWS_PER_POSITION else float("nan"),
    }


def score_by_position(eval_df: pd.DataFrame, predictions: dict[str, np.ndarray]) -> pd.DataFrame:
    """One row per model and player position, plus an overall result."""
    rows = []
    for name, prediction in predictions.items():
        pred = np.asarray(prediction, dtype=float)
        for pos in ("ALL", *config.positions):
            idx = np.ones(len(eval_df), dtype=bool) if pos == "ALL" else eval_df["position"].eq(pos).to_numpy()
            if not idx.any():
                continue
            rows.append({"model": name, "position": pos,
                         **calculate_metrics(eval_df.loc[idx, "fantasy_points"], pred[idx])})
    return pd.DataFrame(rows)


def _feature_coverage(train: pd.DataFrame, valid: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group, fields in FEATURE_GROUPS.items():
        for column in fields:
            rows.append({
                "group": group, "feature": column,
                "train_nonmissing_rate": float(train[column].notna().mean()),
                "validation_nonmissing_rate": float(valid[column].notna().mean()),
                "test_nonmissing_rate": float(test[column].notna().mean()),
            })
    return pd.DataFrame(rows)


def compare_models(train: pd.DataFrame, valid: pd.DataFrame, *, n_estimators: int, random_state: int):
    """Compare a genuine historical baseline with three full-group regressions."""
    records = []
    baseline_pred = baseline_prediction(train, valid)
    records.append({"model": "historical_3_game_baseline", **calculate_metrics(valid["fantasy_points"], baseline_pred)})
    fitted = {}
    for name in REGRESSORS:
        model = build_model(name, n_estimators=n_estimators, random_state=random_state)
        model.fit(train, train["fantasy_points"].to_numpy())
        pred = model.predict(valid)
        records.append({"model": name, **calculate_metrics(valid["fantasy_points"], pred)})
        fitted[name] = model
    comparison = pd.DataFrame(records).sort_values(["mae", "model"], ascending=[True, True]).reset_index(drop=True)
    selected = (comparison[comparison["model"].isin(REGRESSORS)]
                .sort_values(["mae", "model"]).iloc[0]["model"])
    return comparison, str(selected), fitted


def feature_ablation(
    train: pd.DataFrame, valid: pd.DataFrame, *, model_name: str,
    n_estimators: int, random_state: int,
) -> pd.DataFrame:
    """Hold the learning algorithm and evaluation data fixed on 2024.

    * Standalone: each group alone (+ position), to assess standalone value.
    * Leave-one-out: all BUT the group, to measure marginal added value.
    Both are compared with a full six-group model; these are VALIDATION-only
    experiments and are NOT statistical/causal feature-importance guarantees.
    """
    experiments = [("position_only", "none", ())]
    experiments += [("full", "all", ALL_GROUPS)]
    experiments += [("single_group", group, (group,)) for group in ALL_GROUPS]
    experiments += [("leave_one_out", group, tuple(g for g in ALL_GROUPS if g != group))
                    for group in ALL_GROUPS]
    rows = []
    y_train, y_valid = train["fantasy_points"], valid["fantasy_points"]
    for experiment_type, held_group, selected in experiments:
        pipeline = build_model(model_name, groups=selected,
                               n_estimators=n_estimators, random_state=random_state)
        pipeline.fit(train, y_train)
        metrics = calculate_metrics(y_valid, pipeline.predict(valid))
        rows.append({
            "experiment": experiment_type,
            "feature_group": held_group,
            "included_groups": ",".join(selected) or "position_only",
            "feature_count": len(selected_features(selected)),
            **metrics,
        })
    result = pd.DataFrame(rows)
    full_mae = float(result.loc[result["experiment"] == "full", "mae"].iloc[0])
    # >0 means removing feature group hurt the model: group is useful given others.
    result["mae_minus_full"] = result["mae"] - full_mae
    return result


def test_predictions(test: pd.DataFrame, baseline: np.ndarray, model: np.ndarray) -> pd.DataFrame:
    identifiers = [x for x in ("player_id", "player_name", "position", "team", "opponent_team",
                               "season", "week", "game_date") if x in test.columns]
    df = test[identifiers].copy()
    df["actual_points"] = test["fantasy_points"].to_numpy(dtype=float)
    df["baseline_predicted_points"] = baseline
    df["model_predicted_points"] = model
    df["baseline_error"] = df["baseline_predicted_points"] - df["actual_points"]
    df["model_error"] = df["model_predicted_points"] - df["actual_points"]
    return df


def _save_figures(comparison: pd.DataFrame, ablation: pd.DataFrame,
                  positions: pd.DataFrame, folder: Path, scoring: str):
    """Save straightforward charts for report and class presentation."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder.mkdir(parents=True, exist_ok=True)
    ordered = comparison.sort_values("mae", ascending=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.barh(ordered["model"], ordered["mae"])
    ax.invert_yaxis()
    ax.set_xlabel("Validation MAE (fantasy points; lower is better)")
    ax.set_title("2024: Model comparison")
    fig.tight_layout()
    fig.savefig(folder / f"validation_models_{scoring}.png", dpi=160)
    plt.close(fig)

    removed = ablation[ablation["experiment"] == "leave_one_out"].copy().sort_values("mae_minus_full")
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.barh(removed["feature_group"], removed["mae_minus_full"])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("MAE without group − full-model MAE (positive = group helped)")
    ax.set_title("2024: Feature-group ablation (validation only)")
    fig.tight_layout()
    fig.savefig(folder / f"ablation_{scoring}.png", dpi=160)
    plt.close(fig)

    per_pos = positions[positions["position"] != "ALL"].pivot(index="position", columns="model", values="mae")
    per_pos = per_pos.reindex([p for p in config.positions if p in per_pos.index])
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    per_pos.plot(kind="bar", ax=ax)
    ax.set_title("2025: Held-out MAE by position")
    ax.set_ylabel("MAE (fantasy points; lower is better)")
    ax.set_xlabel("Position")
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(folder / f"test_position_mae_{scoring}.png", dpi=160)
    plt.close(fig)


@dataclass(frozen=True)
class ExperimentResult:
    selected_model: str
    model_is_better_than_baseline_on_validation: bool
    validation_best_mae: float
    test_model_mae: float
    test_baseline_mae: float
    model_path: str
    reports_folder: str


def run_experiment(
    feature_table: pd.DataFrame, *, scoring: str = config.default_scoring,
    out_dir: str | Path = config.REPORTS_DIR,
    model_dir: str | Path = config.MODELS_DIR,
    n_estimators: int = 120, random_state: int = config.random_state,
    skip_ablation: bool = False, generate_charts: bool = True,
    train_seasons: Iterable[int] = config.train_seasons,
    validation_season: int = config.validation_season,
    test_season: int = config.test_season,
) -> ExperimentResult:
    """Train/validate, holdout evaluate, save reusable fitted model + artifacts."""
    if n_estimators < 1:
        raise ValueError("n_estimators must be positive")
    train, valid, test = chronological_split(feature_table, train_seasons=train_seasons,
                                            validation_season=validation_season, test_season=test_season)
    reports = Path(out_dir)
    models = Path(model_dir)
    reports.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    comparison, selected_name, _ = compare_models(
        train, valid, n_estimators=n_estimators, random_state=random_state
    )
    comparison.to_csv(reports / f"validation_model_comparison_{scoring}.csv", index=False)

    # 2024 out-of-sample conditional-on-appearance errors are calibration
    # material for multi-week trade simulation. No 2025 targets are used.
    # The selected algorithm was compared on 2024, so these residuals may be
    # mildly optimistic; test all calibration claims separately on 2025.
    calibration_model = build_model(selected_name, n_estimators=n_estimators,
                                    random_state=random_state)
    calibration_model.fit(train, train["fantasy_points"])
    val_model_predictions = calibration_model.predict(valid)
    val_baseline_predictions = baseline_prediction(train, valid)
    test_predictions(valid, val_baseline_predictions, val_model_predictions).to_csv(
        reports / f"validation_predictions_{scoring}.csv", index=False
    )

    if skip_ablation:
        ablation = pd.DataFrame()
    else:
        ablation = feature_ablation(train, valid, model_name=selected_name,
                                   n_estimators=n_estimators, random_state=random_state)
        ablation.to_csv(reports / f"validation_group_ablation_{scoring}.csv", index=False)

    coverage = _feature_coverage(train, valid, test)
    coverage.to_csv(reports / f"feature_coverage_{scoring}.csv", index=False)
    totally_absent = coverage[coverage["train_nonmissing_rate"] == 0]["feature"].tolist()
    if totally_absent:
        warnings.warn(
            f"{len(totally_absent)} features have no training observations and cannot add "
            f"signal: {totally_absent}", stacklevel=2,
        )

    # Once the algorithm is chosen on 2024, include validation in final fit.
    # Never read 2025 targets to fit the model, imputer, or scaling.
    refit = pd.concat([train, valid], ignore_index=True)
    final_model = build_model(selected_name, n_estimators=n_estimators, random_state=random_state)
    final_model.fit(refit, refit["fantasy_points"])
    predicted = final_model.predict(test)
    historical = baseline_prediction(refit, test)
    metrics = score_by_position(test, {
        "historical_3_game_baseline": historical,
        selected_name: predicted,
    })
    metrics.to_csv(reports / f"test_metrics_{scoring}.csv", index=False)
    test_predictions(test, historical, predicted).to_csv(
        reports / f"test_predictions_{scoring}.csv", index=False
    )

    save_path = models / f"weekly_points_model_{scoring}.joblib"
    joblib.dump({
        "pipeline": final_model,
        "model_name": selected_name,
        "feature_groups": {group: list(names) for group, names in FEATURE_GROUPS.items()},
        "features": selected_features(),
        "scoring": scoring,
        "trained_on_seasons": sorted(set(refit["season"].astype(int))),
        "held_out_test_season": test_season,
        "seed": random_state,
        "prediction_scope": "Observed player-games only; no availability model",
    }, save_path)

    val_baseline = float(comparison.loc[comparison.model == "historical_3_game_baseline", "mae"].iloc[0])
    val_model = float(comparison.loc[comparison.model == selected_name, "mae"].iloc[0])
    test_model = float(metrics.loc[(metrics.position == "ALL") & (metrics.model == selected_name), "mae"].iloc[0])
    test_base = float(metrics.loc[(metrics.position == "ALL") &
                                  (metrics.model == "historical_3_game_baseline"), "mae"].iloc[0])
    summary = {
        "splits": {
            "train_seasons": sorted(set(train["season"].astype(int))),
            "validation_season": validation_season, "test_season": test_season,
            "train_rows": len(train), "validation_rows": len(valid), "test_rows": len(test),
        },
        "selection_metric": "MAE", "selected_regression": selected_name,
        "validation_selected_mae": val_model, "validation_baseline_mae": val_baseline,
        "test_selected_mae": test_model, "test_baseline_mae": test_base,
        "train_feature_groups": list(ALL_GROUPS),
        "feature_count": len(selected_features()),
        "never_model_columns": ["fantasy_points", "player_id", "stat_*", "same-game outcomes"],
        "limitations": [
            "Only box-score player-games are labeled; no missed-game zeroes or calibrated availability.",
            "Weekly regression alone is conditional on appearance; see separate appearance and trade modules.",
            "Feature ablations use 2024 validation data; 2025 must remain untouched for tuning.",
            "Betting lines missing unless historical preprocessing explicitly opted into kickoff-time lines.",
        ],
        "files": {
            "model": str(save_path), "validation": f"validation_model_comparison_{scoring}.csv",
            "test": f"test_metrics_{scoring}.csv", "test_predictions": f"test_predictions_{scoring}.csv",
            "validation_predictions": f"validation_predictions_{scoring}.csv",
        },
    }
    (reports / f"run_summary_{scoring}.json").write_text(json.dumps(summary, indent=2))
    if generate_charts and not ablation.empty:
        _save_figures(comparison, ablation, metrics, reports / "figures", scoring)
    return ExperimentResult(
        selected_model=selected_name,
        model_is_better_than_baseline_on_validation=val_model < val_baseline,
        validation_best_mae=val_model,
        test_model_mae=test_model,
        test_baseline_mae=test_base,
        model_path=str(save_path), reports_folder=str(reports),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scoring", choices=config.scoring_systems, default=config.default_scoring)
    parser.add_argument("--input", type=Path, help="Input feature parquet; defaults to data/processed/model_features_<scoring>.parquet")
    parser.add_argument("--n-estimators", type=int, default=120, help="Random Forest tree count (default 120)")
    parser.add_argument("--skip-ablation", action="store_true", help="Fast smoke run; omit 14 feature experiments")
    parser.add_argument("--no-charts", action="store_true")
    args = parser.parse_args(argv)
    path = args.input or config.PROCESSED_DIR / f"model_features_{args.scoring}.parquet"
    if not path.exists():
        parser.error(f"Feature table not found: {path}. Run python -m src.feature_engineering first.")
    results = run_experiment(
        pd.read_parquet(path), scoring=args.scoring, n_estimators=args.n_estimators,
        skip_ablation=args.skip_ablation, generate_charts=not args.no_charts,
    )
    print("\nChronological model evaluation")
    print(f"Selected regression on 2024: {results.selected_model} (MAE {results.validation_best_mae:.3f})")
    print(f"2025 held-out MAE: model {results.test_model_mae:.3f} | baseline {results.test_baseline_mae:.3f}")
    if not results.model_is_better_than_baseline_on_validation:
        print("NOTICE: no regression beat the historical 3-game-average baseline on validation")
    print(f"Reports: {results.reports_folder}")
    print(f"Saved model: {results.model_path}")
    print("CAUTION: scores are conditional on recorded appearances, not calibrated trade probabilities")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
