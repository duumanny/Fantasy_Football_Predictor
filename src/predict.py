"""Apply an already-trained weekly fantasy points regressor to UNPLAYED weeks.

Run ``python -m src.feature_engineering --future-season 2026 --future-week 13
--seasons ...`` first, then ``python -m src.predict --season 2026 --week 13``.

These are conditional-on-playing fantasy point estimates, NOT expected points
that incorporate the chance a player sits. Do not use as calibrated trade odds.
Never load untrusted .joblib files (joblib deserialization can execute code).
"""
from __future__ import annotations
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import config


def predict_future(table: pd.DataFrame, model_artifact: dict, *, season: int, week: int) -> pd.DataFrame:
    required = {"season", "week", "position", "fantasy_points", *model_artifact["features"]}
    missing = sorted(required - set(table))
    if missing:
        raise ValueError(f"Future feature table is missing: {missing}")
    rows = table[(table["season"] == season) & (table["week"] == week)].copy()
    if rows.empty:
        raise ValueError(f"No rows exist for {season} week {week}")
    if rows["fantasy_points"].notna().any():
        raise ValueError("Future prediction rows contain actual fantasy points; refusing to treat played games as future")
    if "is_future" not in rows or not rows["is_future"].fillna(False).astype(bool).all():
        raise ValueError("Only rows flagged is_future=True can be projected")
    for col in model_artifact["features"]:
        rows[col] = pd.to_numeric(rows[col], errors="coerce")
    preds = np.asarray(model_artifact["pipeline"].predict(rows), dtype=float)
    identifiers = [c for c in ("player_id", "player_name", "position", "team", "opponent_team", "season", "week") if c in rows]
    result = rows[identifiers].copy()
    result["predicted_points_if_playing"] = preds
    return result.sort_values("predicted_points_if_playing", ascending=False).reset_index(drop=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", required=True, type=int)
    parser.add_argument("--week", required=True, type=int)
    parser.add_argument("--scoring", choices=config.scoring_systems, default=config.default_scoring)
    parser.add_argument("--features", type=Path, help="Future-week parquet created by src.feature_engineering")
    parser.add_argument("--model", type=Path, help="Trusted local .joblib model created by src.modeling")
    args = parser.parse_args(argv)
    feature_path = args.features or config.PROCESSED_DIR / f"model_features_{args.scoring}_future_{args.season}_{args.week}.parquet"
    model_path = args.model or config.MODELS_DIR / f"weekly_points_model_{args.scoring}.joblib"
    if not feature_path.exists() or not model_path.exists():
        parser.error(f"Missing future features ({feature_path}) or trained model ({model_path})")
    artifact = joblib.load(model_path)
    if artifact["scoring"] != args.scoring:
        parser.error("Scoring format of model does not match --scoring")
    projected = predict_future(pd.read_parquet(feature_path), artifact, season=args.season, week=args.week)
    path = config.REPORTS_DIR / f"future_{args.season}_week_{args.week}_{args.scoring}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    projected.to_csv(path, index=False)
    print(projected.head(15).to_string(index=False))
    print(f"Saved {len(projected):,} conditional-on-playing projections: {path}")
    print("WARNING: no injury availability probabilities or calibrated prediction intervals yet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
