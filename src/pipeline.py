"""One-command workflow for already downloaded NFL data.

Examples:
    python -m src.pipeline
    python -m src.pipeline --quick
    python -m src.pipeline --prepare --injury-mode asof

This does not download nflverse data or launch Streamlit. All original research
commands remain available as individual ``python -m src.<module>`` calls.
"""
from __future__ import annotations

import argparse
import subprocess
import sys

import config


def commands(*, scoring: str = "ppr", prepare: bool = False,
             injury_mode: str = "asof", market_lines: bool = False,
             quick: bool = False, skip_trades: bool = False) -> list[list[str]]:
    jobs: list[list[str]] = []
    if prepare:
        prep = ["src.preprocessing", "--scoring", scoring, "--injury-mode", injury_mode]
        if market_lines:
            prep.append("--include-market-lines")
        jobs.append(prep)
        jobs.append(["src.feature_engineering", "--scoring", scoring])
    model = ["src.modeling", "--scoring", scoring, "--n-estimators", "40" if quick else "120"]
    if quick:
        model.append("--skip-ablation")
    jobs.append(model)
    jobs.append(["src.availability", "--scoring", scoring])
    if not skip_trades:
        for mode in ("independent", "block"):
            job = ["src.trades", "--scoring", scoring, "--backtest", "--horizon", "3", "--mode", mode]
            if quick:
                job += ["--simulations", "250", "--pairs-per-week", "2"]
            jobs.append(job)
    # Generate separate, held-out diagnostics. No 2025 data are used to fit
    # the 2024 residual quantiles for position-specific uncertainty.
    research = ["src.research_analysis", "--scoring", scoring, "--horizon", "3"]
    if skip_trades:
        research.append("--skip-trades")
    jobs.append(research)
    return jobs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scoring", choices=config.scoring_systems, default=config.default_scoring)
    parser.add_argument("--prepare", action="store_true", help="Rebuild processed data and features from existing cache")
    parser.add_argument("--injury-mode", choices=("asof", "official_week"), default="asof")
    parser.add_argument("--market-lines", action="store_true", help="Retrospective kickoff-time study ONLY")
    parser.add_argument("--quick", action="store_true", help="Fast smoke run; skip feature-group ablation")
    parser.add_argument("--skip-trades", action="store_true", help="Only train point and appearance models")
    args = parser.parse_args(argv)
    feature_path = config.PROCESSED_DIR / f"model_features_{args.scoring}.parquet"
    panel_path = config.PROCESSED_DIR / f"player_weeks_{args.scoring}.parquet"
    if not args.prepare and (not feature_path.exists() or not panel_path.exists()):
        parser.error("Processed data not found. Use --prepare after downloading the NFL data.")
    if args.prepare and args.injury_mode == "official_week":
        print("WARNING: official_week injury reports are retrospective, not timestamp-verified pregame data.", flush=True)
    if args.prepare and args.market_lines:
        print("WARNING: historical closing betting lines are for kickoff-time comparisons, NOT long-horizon trade forecasts.", flush=True)
    jobs = commands(scoring=args.scoring, prepare=args.prepare, injury_mode=args.injury_mode,
                    market_lines=args.market_lines, quick=args.quick, skip_trades=args.skip_trades)
    for index, job in enumerate(jobs, start=1):
        cmd = [sys.executable, "-m", *job]
        print(f"\n[{index}/{len(jobs)}] {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)
    print("\nFinished. Launch dashboard: python -m streamlit run app.py", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
