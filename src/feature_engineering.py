"""Build leakage-safe, pregame NFL fantasy-football model features.

Input:  player-game panel from src.preprocessing.prepare_player_weeks().
Output: one row per player-game, with six explicit groups of PREGAME features,
        identifiers, and the held-out target ``fantasy_points``.

No unshifted ``stat_*`` columns, game results, or same-game counting stats survive
in the final model dataset. All rolling player and opponent features use previous
completed games; injuries use only strictly pre-game report timestamps.

Forecasting a future NFL week is supported through ``make_future_rows``: it
constructs unlabeled candidates from the latest PRIOR weekly roster (or past
player appearances if roster data is absent) and adds them to the panel.

Caveats:
* Historical market lines may be closing odds: opt in only for forecasts made
  immediately before kickoff, not week-ahead forecasts.
* Roster-only players who never appeared in the box score have no training
  history; the separate availability model proposed by the team is not built.
* Previous out reports are not equivalent to the number of games missed.
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd

import config
from src.data_loader import load_raw
<<<<<<< HEAD
from src.preprocessing import _teams, _str, clean_schedules, load_cached_player_weeks
=======
from src.preprocessing import (_teams, _str, add_lagged_injury_features,
                               clean_schedules, load_cached_player_weeks)
>>>>>>> origin/brett

WINDOWS = sorted(set(config.rolling_windows) | {3, 5})

FEATURE_GROUPS: dict[str, list[str]] = {
    "recent_form": [
        *[f"form_ppg_last_{w}" for w in WINDOWS],
        "form_total_yards_last_5", "form_tds_last_5", "form_fp_std_last_5",
        "form_ppg_trend_3_vs_5",
    ],
    "workload": [
        "work_snaps_share_last_5", "work_offense_snaps_last_5",
        "work_touches_last_5", "work_targets_last_5", "work_carries_last_5",
        "work_target_share_last_5", "work_touches_trend_3_vs_5",
    ],
    "history": [
        "hist_career_ppg", "hist_games_prior", "hist_prev_season_ppg", "hist_seasons_prior",
    ],
    "injury": [
        "injury_reported", "injury_out", "injury_questionable", "injury_limited",
<<<<<<< HEAD
        "prior_out_reports_5w",
=======
        "injury_prev_week_reported", "injury_prev_week_out",
        "injury_prev_week_questionable", "injury_prev_week_limited",
        "prior_out_reports_5w", "injury_history_weeks_observed_5w",
>>>>>>> origin/brett
    ],
    "matchup": [
        "match_allowed_ppg_pos_last_6", "match_allowed_yards_pos_last_6",
        "match_defense_games_prior",
    ],
    "game_context": [
        "is_home", "rest_days", "game_total_line", "game_spread_abs",
<<<<<<< HEAD
        "team_implied_total",
=======
        "team_spread_line", "team_implied_total",
>>>>>>> origin/brett
    ],
}

IDENTITY = [
    "player_id", "player_name", "position", "team", "opponent_team", "season",
    "week", "game_date", "is_future", "fantasy_points",
]


def _past_rolling(
    df: pd.DataFrame, src: str, window: int, *, min_games: int = 1,
    op: str = "mean",
) -> pd.Series:
    """Rolling statistic from previous observations, excluding the row itself."""
    if src not in df:
        return pd.Series(np.nan, index=df.index, dtype=float)

    def compute(s: pd.Series) -> pd.Series:
        previous = pd.to_numeric(s, errors="coerce").shift(1)
        rolling = previous.rolling(window, min_periods=min_games)
        if op == "mean":
            return rolling.mean()
        if op == "std":
            return rolling.std(ddof=0)
        raise ValueError(f"Unknown rolling op: {op}")

    return df.groupby("player_id", sort=False)[src].transform(compute)


def _player_history(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for w in WINDOWS:
        df[f"form_ppg_last_{w}"] = _past_rolling(df, "stat_fantasy_points", w)
    df["form_total_yards_last_5"] = _past_rolling(df, "stat_total_yards", 5)
    df["form_tds_last_5"] = _past_rolling(df, "stat_total_tds", 5)
    df["form_fp_std_last_5"] = _past_rolling(df, "stat_fantasy_points", 5, min_games=2, op="std")
    df["form_ppg_trend_3_vs_5"] = df["form_ppg_last_3"] - df["form_ppg_last_5"]

    for new_col, raw_col in [
        ("work_snaps_share_last_5", "stat_snap_share"),
        ("work_offense_snaps_last_5", "stat_offense_snaps"),
        ("work_touches_last_5", "stat_touches"),
        ("work_targets_last_5", "stat_targets"),
        ("work_carries_last_5", "stat_carries"),
        ("work_target_share_last_5", "stat_target_share"),
    ]:
        df[new_col] = _past_rolling(df, raw_col, 5)
    df["work_touches_trend_3_vs_5"] = (
        _past_rolling(df, "stat_touches", 3) - df["work_touches_last_5"]
    )

    def prior_expanding(s: pd.Series) -> pd.Series:
        return pd.to_numeric(s, errors="coerce").shift(1).expanding(min_periods=1).mean()

    df["hist_career_ppg"] = df.groupby("player_id", sort=False)["stat_fantasy_points"].transform(prior_expanding)
    df["hist_games_prior"] = df.groupby("player_id", sort=False)["stat_fantasy_points"].transform(
        lambda s: s.notna().cumsum().shift(1, fill_value=0)
    ).astype(float)

    # Previous calendar season, not 'the last season the player happened to play'.
    played = df[df["fantasy_points"].notna()]
    season_ppg = (played.groupby(["player_id", "season"], as_index=False)["fantasy_points"]
                  .mean().rename(columns={"fantasy_points": "hist_prev_season_ppg"}))
    season_ppg["season"] += 1
    df = df.merge(season_ppg, on=["player_id", "season"], how="left", validate="many_to_one")

    # Count distinct seasons with at least one recorded completed game, strictly
    # earlier than the current season. Historical coverage begins in 2018.
    player_seasons = played[["player_id", "season"]].drop_duplicates()
    # Allow seasons with no games by using the player's observed season list.
    seen = {player: np.sort(group["season"].unique())
            for player, group in player_seasons.groupby("player_id")}
    df["hist_seasons_prior"] = [
        float(np.searchsorted(seen.get(player, np.array([], dtype=int)), year))
        for player, year in zip(df["player_id"], df["season"])
    ]
    return df


def _opponent_history(df: pd.DataFrame, schedules: pd.DataFrame | None, window: int) -> pd.DataFrame:
    """Opponent fantasy points/yards allowed to the given POSITION in prior games.

    Create a schedule-based defense-game grid. If a game has known player box
    scores but no player at a given position, that position's total is zero.
    If box scores are unavailable (e.g. future games), leave total unknown.
    """
    df = df.copy()
    columns = ["match_allowed_ppg_pos_last_6", "match_allowed_yards_pos_last_6",
               "match_defense_games_prior"]
    for c in columns:
        df[c] = np.nan

    # Each source player-game already has the opponent of that player's team.
    # In the absence of schedules, observed player games still give team-weeks.
    known = df[df["fantasy_points"].notna() & df["opponent_team"].notna()].copy()
    if known.empty:
        return df
    offense = (known.groupby(["season", "week", "opponent_team", "position"], as_index=False)
               .agg(allowed_points=("fantasy_points", "sum"),
                    allowed_yards=("stat_total_yards", "sum")))
    offense = offense.rename(columns={"opponent_team": "defense"})

    if schedules is not None and not schedules.empty:
        schedule = clean_schedules(schedules)
        games = schedule[["season", "week", "team", "game_date"]].rename(columns={"team": "defense"})
    else:
        games = (known[["season", "week", "opponent_team", "game_date"]]
                 .rename(columns={"opponent_team": "defense"}).drop_duplicates())

    # A game counts as known only if either offense produced recorded box scores.
    games_played = (known[["season", "week", "team"]].rename(columns={"team": "defense"})
                    .drop_duplicates().assign(game_observed=True))
    games = games.merge(games_played, on=["season", "week", "defense"], how="left", validate="one_to_one")
    if games.empty:
        return df
    poses = pd.DataFrame({"position": list(config.positions)})
    games = games.merge(poses, how="cross")
    games = games.merge(offense, on=["season", "week", "defense", "position"],
                        how="left", validate="one_to_one")
    completed = games["game_observed"].eq(True).fillna(False).astype(bool)
    games.loc[completed, "allowed_points"] = games.loc[completed, "allowed_points"].fillna(0.0)
    games.loc[completed, "allowed_yards"] = games.loc[completed, "allowed_yards"].fillna(0.0)
    games = games.sort_values(["defense", "position", "season", "week"])

    def roll_previous(series: pd.Series) -> pd.Series:
        return series.shift(1).rolling(window, min_periods=1).mean()

    grouped = games.groupby(["defense", "position"], sort=False)
    games["match_allowed_ppg_pos_last_6"] = grouped["allowed_points"].transform(roll_previous)
    games["match_allowed_yards_pos_last_6"] = grouped["allowed_yards"].transform(roll_previous)
    games["match_defense_games_prior"] = grouped["allowed_points"].transform(
        lambda s: s.notna().cumsum().shift(1, fill_value=0)
    ).astype(float)
    # Ensure current-game scores are never part of this week's matchup features.
    lookup = games[["season", "week", "defense", "position", *columns]]
    df = df.drop(columns=columns).merge(
        lookup, left_on=["season", "week", "opponent_team", "position"],
        right_on=["season", "week", "defense", "position"],
        how="left", validate="many_to_one",
    ).drop(columns="defense")
    return df


def build_features(panel: pd.DataFrame, schedules: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return a safe modeling dataset, excluding current-game raw data.

    Feature group names are exposed in FEATURE_GROUPS for reproducible
    ablation experiments. Models MUST select columns from FEATURE_GROUPS,
    rather than fitting every numeric column indiscriminately.
    """
    if panel.empty:
        raise ValueError("No player-games: run preprocessing with actual player stats first")
    mandatory = {"player_id", "season", "week", "fantasy_points", "position", "stat_fantasy_points"}
    missing = sorted(mandatory - set(panel))
    if missing:
        raise ValueError(f"Missing preprocessing fields: {missing}")
    df = panel.sort_values(["player_id", "season", "week"], kind="stable").reset_index(drop=True)
    if df.duplicated(["player_id", "season", "week"]).any():
        raise ValueError("Duplicated player-weeks would invalidate lagged features")
    df = _player_history(df)
    df = _opponent_history(df, schedules, int(config.opponent_window))

    # Absence of a game-context source is represented by missing features.
    # Missing injury source also remains missing; no fabricated 'healthy' labels.
    for field in [x for fields in FEATURE_GROUPS.values() for x in fields]:
        if field not in df:
            df[field] = np.nan
        df[field] = pd.to_numeric(df[field], errors="coerce")
    for field in IDENTITY:
        if field not in df:
            df[field] = pd.NaT if field == "game_date" else pd.NA
    return df[IDENTITY + [x for fields in FEATURE_GROUPS.values() for x in fields]].sort_values(
        ["season", "week", "player_id"]
    ).reset_index(drop=True)


def make_future_rows(
    historical_panel: pd.DataFrame,
    schedules: pd.DataFrame,
    *,
    season: int,
    week: int,
    rosters_weekly: pd.DataFrame | None = None,
    include_market_lines: bool = False,
<<<<<<< HEAD
=======
    injuries: pd.DataFrame | None = None,
>>>>>>> origin/brett
) -> pd.DataFrame:
    """Append UNLABELED rows for a scheduled future NFL week.

    Uses the latest *earlier-week* roster, never a future/current-week roster
    snapshot with uncertain publishing time. Falls back to last prior game
    records if rosters are unavailable, which can miss recently moved players.
    No future statistical targets are filled, and no next-week roster status is
    interpreted as a confirmed active designation.
    """
    if historical_panel.empty:
        raise ValueError("History required before generating future prediction rows")
    schedule = clean_schedules(schedules, include_market_lines=include_market_lines)
    target_games = schedule[(schedule["season"] == season) & (schedule["week"] == week)]
    if target_games.empty:
        raise ValueError(f"No regular-season scheduled games for season={season}, week={week}")
    cutoff = season * 19 + week
    history = historical_panel[(historical_panel["season"] * 19 + historical_panel["week"]) < cutoff].copy()
    if history.empty:
        raise ValueError("No historical player stats before requested week")

    candidates = pd.DataFrame()
    if rosters_weekly is not None and not rosters_weekly.empty:
        roster = rosters_weekly.copy()
        for field in ("gsis_id", "player_id"):
            if field in roster:
                roster["player_id"] = _str(roster[field])
                break
        if "player_id" in roster and "season" in roster and "week" in roster:
            roster["season"] = pd.to_numeric(roster["season"], errors="coerce")
            roster["week"] = pd.to_numeric(roster["week"], errors="coerce")
            roster = roster[(roster["season"] * 19 + roster["week"] < cutoff)].copy()
            if not roster.empty:
                roster["team"] = _teams(roster["team"] if "team" in roster else pd.Series(pd.NA, index=roster.index))
                roster["position"] = _str(roster["position"] if "position" in roster else pd.Series(pd.NA, index=roster.index)).str.upper()
                roster["player_name"] = _str(roster.get("player_name", roster.get("full_name", pd.Series(pd.NA, index=roster.index))))
                roster = roster.sort_values(["season", "week"]).drop_duplicates("player_id", keep="last")
                candidates = roster[["player_id", "player_name", "position", "team"]]

    # Supplement roster records with history, but do not override a known
    # roster team's latest record with potentially stale last-game team.
    last_seen = history.sort_values(["season", "week"]).drop_duplicates("player_id", keep="last")
    if candidates.empty:
        candidates = last_seen[["player_id", "player_name", "position", "team"]].copy()
        warnings.warn("No prior-week roster available; future team assignment is based on last game", stacklevel=2)
    else:
        candidates = pd.concat([candidates, last_seen[["player_id", "player_name", "position", "team"]]])
        candidates = candidates.drop_duplicates("player_id", keep="first")

    candidates = candidates[candidates["position"].isin(config.positions)].copy()
    candidates = candidates.merge(target_games, on="team", how="inner", validate="many_to_one", suffixes=("", "_game"))
    if candidates.empty:
        raise ValueError("No roster/last-game players matched this week's scheduled teams")
    candidates["season"] = season
    candidates["week"] = week
    candidates["fantasy_points"] = np.nan
    candidates["is_future"] = True
    # All raw current-game results must stay unavailable.
    for column in history.columns:
        if column.startswith("stat_"):
            candidates[column] = np.nan
    # Same-week injury statuses are never assumed from roster data. Without
    # dated report snapshots for future week, these fields stay missing.
    for field in ("injury_reported", "injury_out", "injury_questionable",
                  "injury_limited", "prior_out_reports_5w", "injury_status"):
        candidates[field] = np.nan
    future = candidates.reindex(columns=historical_panel.columns)
    # Match all-null column dtypes to the source to avoid pandas-version
    # dependent concat inference (especially nullable string and dates).
    for col in future.columns:
        if future[col].isna().all():
            typ = history[col].dtype
            if pd.api.types.is_datetime64_any_dtype(typ):
                future[col] = pd.Series(pd.NaT, index=future.index, dtype=typ)
            elif pd.api.types.is_float_dtype(typ):
                future[col] = pd.Series(np.nan, index=future.index, dtype=typ)
            elif isinstance(typ, pd.StringDtype):
                future[col] = pd.Series(pd.NA, index=future.index, dtype=typ)
<<<<<<< HEAD
    return pd.concat([history, future], ignore_index=True)
=======
    combined = pd.concat([history, future], ignore_index=True)
    if injuries is not None and not injuries.empty:
        combined = add_lagged_injury_features(combined, injuries)
    return combined
>>>>>>> origin/brett


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seasons", nargs="+", type=int,
                        default=list(range(config.first_season, config.test_season + 1)))
    parser.add_argument("--scoring", choices=config.scoring_systems, default=config.default_scoring)
    parser.add_argument("--future-season", type=int)
    parser.add_argument("--future-week", type=int)
    args = parser.parse_args(argv)
    panel_path = config.PROCESSED_DIR / f"player_weeks_{args.scoring}.parquet"
    if panel_path.exists():
        panel = pd.read_parquet(panel_path)
        panel = panel[panel["season"].isin(args.seasons)].copy()
    else:
        warnings.warn("No preprocessing file; reading raw cache directly", stacklevel=2)
        panel = load_cached_player_weeks(args.seasons, scoring=args.scoring)
    try:
        schedule = load_raw("schedules", args.seasons + ([args.future_season] if args.future_season else []))
    except FileNotFoundError:
        schedule = None
    if args.future_week is not None or args.future_season is not None:
        if args.future_week is None or args.future_season is None:
            parser.error("--future-season and --future-week must be supplied together")
        if schedule is None:
            parser.error("Need schedule cache to build future player rows")
        try:
            rosters = load_raw("rosters_weekly", args.seasons + [args.future_season])
        except FileNotFoundError:
            rosters = None
<<<<<<< HEAD
        panel = make_future_rows(panel, schedule, season=args.future_season,
                                 week=args.future_week, rosters_weekly=rosters)
=======
        try:
            injuries = load_raw("injuries", args.seasons + [args.future_season])
        except FileNotFoundError:
            injuries = None
        panel = make_future_rows(panel, schedule, season=args.future_season,
                                 week=args.future_week, rosters_weekly=rosters,
                                 injuries=injuries)
>>>>>>> origin/brett
    result = build_features(panel, schedules=schedule)
    suffix = f"_future_{args.future_season}_{args.future_week}" if args.future_week else ""
    out = config.PROCESSED_DIR / f"model_features_{args.scoring}{suffix}.parquet"
    result.to_parquet(out, index=False)
    print(f"Saved {len(result):,} rows / {sum(map(len, FEATURE_GROUPS.values()))} feature columns: {out}")
    for group, fields in FEATURE_GROUPS.items():
        print(f"{group:14s} {len(fields):>2} features, present avg ",
              f"{result[fields].notna().mean().mean():.1%}")
    print("WARNING: unlabeled future predictions require model inference + availability handling")
    return 0


if __name__ == "__main__":
<<<<<<< HEAD
    raise SystemExit(main())
=======
    raise SystemExit(main())
>>>>>>> origin/brett
