"""Audit historical nflverse feature availability after preprocessing.

Run after building model_features_ppr.parquet:
    python -m src.feature_audit
    python -m src.feature_audit --expect-market

Outputs reports/feature_coverage_by_season_ppr.csv. This checks source
availability, NOT model accuracy or validity of retrospective timestamps.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import config
from src.feature_engineering import FEATURE_GROUPS


def coverage_by_season(features: pd.DataFrame) -> pd.DataFrame:
    """Compute per-year observed fraction for each declared model feature."""
    required = {"season", *[name for fields in FEATURE_GROUPS.values() for name in fields]}
    missing = sorted(required - set(features))
    if missing:
        raise ValueError(f"Feature table missing {missing}; rebuild feature_engineering first")
    rows = []
    for year, year_data in features.groupby("season", sort=True):
        for group, names in FEATURE_GROUPS.items():
            for name in names:
                rows.append({
                    "season": int(year), "group": group, "feature": name,
                    "rows": len(year_data),
                    "observed_rows": int(year_data[name].notna().sum()),
                    "observed_fraction": float(year_data[name].notna().mean()),
                })
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scoring", choices=config.scoring_systems, default=config.default_scoring)
    p.add_argument("--expect-market", action="store_true",
                   help="Fail if no betting lines are present after kickoff-mode preprocessing")
    args = p.parse_args(argv)
    path = config.PROCESSED_DIR / f"model_features_{args.scoring}.parquet"
    if not path.exists():
        p.error(f"Missing {path}; first run preprocessing and feature_engineering")
    features = pd.read_parquet(path)
    result = coverage_by_season(features)
    dest = config.REPORTS_DIR / f"feature_coverage_by_season_{args.scoring}.csv"
    result.to_csv(dest, index=False)
    print(f"Wrote {dest}")
    core = ["injury_reported", "injury_prev_week_reported", "injury_prev_week_out",
            "prior_out_reports_5w", "game_total_line", "game_spread_abs",
            "team_spread_line", "team_implied_total"]
    table = (result[result.feature.isin(core)].pivot(index="season", columns="feature",
                                                    values="observed_fraction") * 100).round(1)
    print("\nPercent of player-week rows with available features:\n", table.to_string())
    def seen(name: str) -> int:
        return int(result.loc[result.feature.eq(name), "observed_rows"].sum())
    if seen("injury_prev_week_reported") == 0:
        print("WARNING: No lagged injury data. Inspect data/raw/injuries and its manifest entries.")
    if seen("injury_reported") == 0:
        print("NOTE: Current-week injury status has no verified pregame snapshots; "
              "prior-week injury features are separate.")
    if seen("game_total_line") == 0:
        print("NOTE: Historical lines are missing or were disabled during preprocessing. "
              "For a KICKOFF-TIME model only, rerun preprocessing with --include-market-lines.")
    if args.expect_market and not all(seen(x) > 0 for x in
                                      ("game_total_line", "game_spread_abs", "team_spread_line", "team_implied_total")):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
