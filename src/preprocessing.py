"""Clean and join cached nflverse tables into a player-game observation panel.

Each labeled row is one *observed* regular-season player-game. We deliberately
DO NOT create zero-point labels for rostered players missing from player stats:
missing a game, a bye, and missing source data are different situations. An
availability model will later handle whether a player plays.

Only raw observations are stored in ``stat_*`` fields. Those fields must NEVER
be predictors. ``src.feature_engineering`` converts them into prior-game
features and excludes current-game raw fields from its final output.

Schedule betting lines are off by default: the historical closing line may not
have existed when a previous-week prediction was supposed to be made.
Injury reports are restricted conservatively to updates dated BEFORE game day.
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import config
from src.data_loader import load_raw, load_reference
from src.scoring import fantasy_points

POSITIONS = tuple(config.positions)
STAT_COLUMNS = (
    "passing_yards", "rushing_yards", "receiving_yards", "passing_tds",
    "rushing_tds", "receiving_tds", "targets", "receptions", "carries",
)
TEAM_ALIASES = config.team_aliases


def _col(df: pd.DataFrame, *choices: str, default=pd.NA) -> pd.Series:
    for name in choices:
        if name in df.columns:
            return df[name]
    return pd.Series(default, index=df.index)


def _require(df: pd.DataFrame, names: tuple[str, ...], table: str) -> None:
    missing = [name for name in names if name not in df.columns]
    if missing:
        raise ValueError(f"{table}: required columns missing: {missing}. Actual: {list(df.columns)}")


def _str(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().replace("", pd.NA)


def _teams(series: pd.Series) -> pd.Series:
    return _str(series).str.upper().replace(TEAM_ALIASES)


def _seasons_and_weeks(df: pd.DataFrame, table: str) -> pd.DataFrame:
    out = df.copy()
    _require(out, ("season", "week"), table)
    out["season"] = pd.to_numeric(out["season"], errors="coerce")
    out["week"] = pd.to_numeric(out["week"], errors="coerce")
    out = out[out["season"].notna() & out["week"].between(1, 18)].copy()
    out["season"] = out["season"].astype(int)
    out["week"] = out["week"].astype(int)
    return out


def _regular_only(df: pd.DataFrame) -> pd.DataFrame:
    # nflverse uses season_type for player stats/injuries/schedules and
    # game_type for snap counts / weekly rosters.
    field = next((x for x in ("season_type", "game_type") if x in df), None)
    if field is None:
        return df
    return df[_str(df[field]).str.upper().isin(("REG", "REGULAR", "R"))].copy()


def _no_conflicting_duplicates(df: pd.DataFrame, key: list[str], table: str) -> pd.DataFrame:
    """Drop exact duplicates but fail on multiple different records for a player-game."""
    df = df.drop_duplicates()
    repeats = df.duplicated(key, keep=False)
    if repeats.any():
        examples = df.loc[repeats, key].head(5).to_dict("records")
        raise ValueError(f"{table}: conflicting duplicate keys {key}; samples: {examples}")
    return df


def clean_player_stats(raw: pd.DataFrame, scoring: str | dict = config.default_scoring) -> pd.DataFrame:
    """Filter offensive regular-season players and compute the observed label."""
    _require(raw, ("season", "week"), "player_stats")
    if "player_id" not in raw and "gsis_id" not in raw:
        raise ValueError("player_stats must contain player_id or gsis_id; no player-name joins")
    if not any(x in raw for x in ("passing_yards", "rushing_yards", "receiving_yards")):
        raise ValueError("player_stats has no scoring stat columns; would produce false zero labels")

    df = _regular_only(_seasons_and_weeks(raw, "player_stats"))
    df["player_id"] = _str(_col(df, "player_id", "gsis_id"))
    df["position"] = _str(_col(df, "position")).str.upper()
    df["team"] = _teams(_col(df, "recent_team", "team"))
    df["opponent_team"] = _teams(_col(df, "opponent_team", "opponent"))
    df["player_name"] = _str(_col(df, "player_display_name", "player_name", "player"))
    df = df[df["player_id"].notna() & df["position"].isin(POSITIONS) & df["team"].notna()].copy()
    df = _no_conflicting_duplicates(df, ["player_id", "season", "week"], "player_stats")

    # Compute points from the team's existing scoring.py, not source-provided
    # fantasy_points_ppr (which may use a different scoring definition).
    df["fantasy_points"] = fantasy_points(df, scoring=scoring).astype(float)
    if scoring == "ppr" and "fantasy_points_ppr" in df:
        ref = pd.to_numeric(df["fantasy_points_ppr"], errors="coerce")
        mismatch = (ref - df["fantasy_points"]).abs() > 0.15
        if mismatch.any():
            warnings.warn(
                f"Calculated PPR differs from nflverse fantasy_points_ppr for {int(mismatch.sum())} "
                "rows; examine scoring definitions, especially fumbles and special teams.",
                stacklevel=2,
            )

    # All source statistics are deliberately prefixed stat_* so the training
    # model can only use derived, lagged features from feature_engineering.
    for stat in STAT_COLUMNS:
        if stat == "carries":
            source = _col(df, "carries", "rushing_attempts")
        else:
            source = _col(df, stat)
        df[f"stat_{stat}"] = pd.to_numeric(source, errors="coerce")
    df["stat_total_yards"] = (
        df[["stat_passing_yards", "stat_rushing_yards", "stat_receiving_yards"]]
        .fillna(0).sum(axis=1)
    )
    df["stat_total_tds"] = (
        df[["stat_passing_tds", "stat_rushing_tds", "stat_receiving_tds"]]
        .fillna(0).sum(axis=1)
    )
    df["stat_touches"] = df["stat_carries"].fillna(0) + df["stat_receptions"].fillna(0)
    df["stat_fantasy_points"] = df["fantasy_points"]

    columns = ["player_id", "player_name", "position", "team", "opponent_team",
               "season", "week", "fantasy_points"]
    columns += [f"stat_{x}" for x in STAT_COLUMNS]
    columns += ["stat_total_yards", "stat_total_tds", "stat_touches", "stat_fantasy_points"]
    return df[columns].sort_values(["season", "week", "player_id"]).reset_index(drop=True)


def clean_schedules(raw: pd.DataFrame | None, *, include_market_lines: bool = False) -> pd.DataFrame:
    """Two schedule rows per game, one for each offense (team/opponent)."""
    columns = ["season", "week", "team", "opponent_team", "game_date", "is_home",
               "rest_days", "game_total_line", "game_spread_abs", "team_implied_total"]
    if raw is None or raw.empty:
        return pd.DataFrame(columns=columns)
    _require(raw, ("season", "week", "home_team", "away_team"), "schedules")
    games = _regular_only(_seasons_and_weeks(raw, "schedules"))
    games["home_team"] = _teams(games["home_team"])
    games["away_team"] = _teams(games["away_team"])
    games["game_date"] = pd.to_datetime(_col(games, "gameday", "game_date"), errors="coerce").dt.normalize()
    games["total_line"] = pd.to_numeric(_col(games, "total_line"), errors="coerce")
    games["spread_home_favored"] = pd.to_numeric(_col(games, "spread_line"), errors="coerce")
    games["spread_abs"] = games["spread_home_favored"].abs()
    games = games.drop_duplicates(["season", "week", "home_team", "away_team"])

    sides = []
    for home in (True, False):
        side = games[["season", "week", "game_date", "total_line", "spread_abs", "spread_home_favored"]].copy()
        side["team"] = games["home_team"] if home else games["away_team"]
        side["opponent_team"] = games["away_team"] if home else games["home_team"]
        side["is_home"] = int(home)
        sides.append(side)
    result = pd.concat(sides, ignore_index=True)
    result = _no_conflicting_duplicates(result, ["season", "week", "team"], "schedules")
    result = result.sort_values(["team", "season", "game_date", "week"])
    # Calendar days since that team's previous game in the SAME season;
    # a week-one rest period is unknown rather than the whole offseason.
    result["rest_days"] = result.groupby(["team", "season"])["game_date"].diff().dt.days
    # Closing betting odds were available at kickoff but NOT necessarily when
    # forecasting a week earlier. Opt-in only with an appropriate forecast cutoff.
    result["game_total_line"] = result["total_line"] if include_market_lines else np.nan
    result["game_spread_abs"] = result["spread_abs"] if include_market_lines else np.nan
    # nflverse spread_line is positive when the HOME team is favored. The
    # sign is from the nflfastR schedules documentation, not the usual
    # negative-favorite sportsbook display convention.
    result["team_implied_total"] = (
        (result["total_line"] + np.where(result["is_home"] == 1, 1, -1) *
         result["spread_home_favored"]) / 2
        if include_market_lines else np.nan
    )
    return result[columns].reset_index(drop=True)


def clean_snap_counts(raw: pd.DataFrame | None, players: pd.DataFrame | None) -> pd.DataFrame:
    """Map PFR snap-count IDs to GSIS IDs using nflverse's players reference.

    Never join snap counts to box scores by name: two NFL players may share a
    name, and capitalization/spelling varies across vendors.
    """
    columns = ["player_id", "season", "week", "stat_snap_share", "stat_offense_snaps"]
    if raw is None or raw.empty:
        return pd.DataFrame(columns=columns)
    snaps = _regular_only(_seasons_and_weeks(raw, "snap_counts"))
    if "pfr_player_id" in snaps:
        if players is None or players.empty:
            warnings.warn("snap counts skipped: players ID crosswalk is unavailable", stacklevel=2)
            return pd.DataFrame(columns=columns)
        ref = players.copy()
        id_field = next((x for x in ("gsis_id", "player_id") if x in ref), None)
        pfr_field = next((x for x in ("pfr_id", "pfr_player_id") if x in ref), None)
        if not id_field or not pfr_field:
            warnings.warn("snap counts skipped: reference lacks PFR to GSIS crosswalk", stacklevel=2)
            return pd.DataFrame(columns=columns)
        ref = ref[[pfr_field, id_field]].copy()
        ref.columns = ["pfr_player_id", "player_id"]
        ref["pfr_player_id"] = _str(ref["pfr_player_id"])
        ref["player_id"] = _str(ref["player_id"])
        ref = ref.dropna().drop_duplicates()
        if ref["pfr_player_id"].duplicated().any():
            raise ValueError("Ambiguous PFR-to-GSIS player mapping; cannot safely join snaps")
        snaps["pfr_player_id"] = _str(snaps["pfr_player_id"])
        snaps = snaps.merge(ref, on="pfr_player_id", how="inner", validate="many_to_one")
    elif "gsis_id" in snaps or "player_id" in snaps:
        snaps["player_id"] = _str(_col(snaps, "gsis_id", "player_id"))
    else:
        warnings.warn("snap counts skipped: neither PFR nor GSIS identifier found", stacklevel=2)
        return pd.DataFrame(columns=columns)

    pct = _str(_col(snaps, "offense_pct")).str.replace("%", "", regex=False)
    nums = pd.to_numeric(pct, errors="coerce")
    # nflverse typically stores a numeric percentage (0–100). Some feeds use
    # a 0–1 fraction; handle both when there is clear evidence in the series.
    if (nums.dropna() > 1).any():
        nums = nums / 100
    if not bool(nums.dropna().between(0, 1).all()):
        raise ValueError("Snap percentages outside [0,100] in source data")
    snaps["stat_snap_share"] = nums.astype(float)
    snaps["stat_offense_snaps"] = pd.to_numeric(_col(snaps, "offense_snaps"), errors="coerce")
    snaps = snaps[snaps["player_id"].notna()].copy()
    snaps = snaps[columns]
    return _no_conflicting_duplicates(snaps, ["player_id", "season", "week"], "snap_counts")


def clean_injuries(raw: pd.DataFrame | None, schedule_by_team: pd.DataFrame) -> pd.DataFrame:
    """Latest known injury report per player-week strictly before game day.

    Excludes same-day reports rather than guessing UTC/local kickoff conversion.
    If a report lacks a trustworthy ``date_modified`` it is excluded.
    No report != confirmed healthy; model gets an explicit report-present flag.
    """
    columns = ["player_id", "season", "week", "injury_reported", "injury_out",
               "injury_questionable", "injury_limited", "injury_status"]
    if raw is None or raw.empty:
        return pd.DataFrame(columns=columns)
    if schedule_by_team.empty:
        warnings.warn("injuries skipped: game dates unavailable to check cutoff", stacklevel=2)
        return pd.DataFrame(columns=columns)
    df = _regular_only(_seasons_and_weeks(raw, "injuries"))
    if "gsis_id" not in df and "player_id" not in df:
        warnings.warn("injuries skipped: no GSIS player identifier", stacklevel=2)
        return pd.DataFrame(columns=columns)
    df["player_id"] = _str(_col(df, "gsis_id", "player_id"))
    df["team"] = _teams(_col(df, "team"))
    df["modified_at"] = pd.to_datetime(_col(df, "date_modified"), errors="coerce", utc=True).dt.tz_localize(None)
    date_lookup = schedule_by_team[["season", "week", "team", "game_date"]]
    df = df.merge(date_lookup, on=["season", "week", "team"], how="left", validate="many_to_one")
    df = df[(df["player_id"].notna()) & (df["modified_at"].notna()) &
            (df["game_date"].notna()) &
            (df["modified_at"].dt.normalize() < df["game_date"])].copy()
    if df.empty:
        return pd.DataFrame(columns=columns)
    # Multiple daily updates may have null columns. Use each field's last
    # non-empty value among safe updates, not simply the last row's nulls.
    for field in ("report_status", "practice_status"):
        df[field] = _str(_col(df, field)).str.lower()
    df = df.sort_values("modified_at")

    def last_observed(s: pd.Series):
        nonnull = s.dropna()
        return nonnull.iloc[-1] if not nonnull.empty else pd.NA

    injury = (df.groupby(["player_id", "season", "week"], as_index=False)
                .agg(report_status=("report_status", last_observed),
                     practice_status=("practice_status", last_observed)))
    status = injury["report_status"].fillna("not designated")
    injury["injury_reported"] = 1
    injury["injury_out"] = status.str.contains(r"\bout\b", case=False, regex=True).astype(int)
    injury["injury_questionable"] = status.str.contains("questionable|doubtful", case=False, regex=True).astype(int)
    injury["injury_limited"] = injury["practice_status"].fillna("").str.contains("limited", case=False).astype(int)
    injury["injury_status"] = status.astype("string")
    return injury[columns]


def add_prior_injury_counts(df: pd.DataFrame, injuries: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """Count reported OUT designations in the preceding N NFL *calendar weeks*.

    Counts come from injury reports even when a player has NO box-score row
    that week. This is distinct from (and not an estimate of) games missed.
    """
    out = df.copy()
    out[f"prior_out_reports_{window}w"] = 0.0
    if injuries.empty:
        out[f"prior_out_reports_{window}w"] = np.nan
        return out
    events = injuries[["player_id", "season", "week", "injury_out"]].copy()
    events["order"] = events["season"].astype(int) * 19 + events["week"].astype(int)
    out["_inj_order"] = out["season"].astype(int) * 19 + out["week"].astype(int)
    for player, loc in out.groupby("player_id").groups.items():
        sample = events[events["player_id"] == player].sort_values("order")
        if sample.empty:
            continue
        ords = sample["order"].to_numpy(dtype=int)
        counts = np.r_[0, sample["injury_out"].to_numpy(dtype=int).cumsum()]
        requested = out.loc[loc, "_inj_order"].to_numpy(dtype=int)
        left = np.searchsorted(ords, requested - window, side="left")
        right = np.searchsorted(ords, requested, side="left")
        out.loc[loc, f"prior_out_reports_{window}w"] = counts[right] - counts[left]
    return out.drop(columns="_inj_order")


def prepare_player_weeks(
    player_stats: pd.DataFrame,
    *,
    snap_counts: pd.DataFrame | None = None,
    injuries: pd.DataFrame | None = None,
    schedules: pd.DataFrame | None = None,
    players: pd.DataFrame | None = None,
    scoring: str | dict = config.default_scoring,
    include_market_lines: bool = False,
) -> pd.DataFrame:
    """Combine tables without using current game outcomes as model features."""
    df = clean_player_stats(player_stats, scoring=scoring)
    by_team = clean_schedules(schedules, include_market_lines=include_market_lines)
    if not by_team.empty:
        # The schedule is authoritative for matchups, including relocations.
        # Ignore source opponent_team if inconsistent and the schedule exists.
        df = df.merge(by_team.drop(columns="opponent_team").rename(columns={"team": "_team"}),
                      left_on=["season", "week", "team"],
                      right_on=["season", "week", "_team"], how="left", validate="many_to_one")
        df.drop(columns="_team", inplace=True)
        opp_lookup = by_team[["season", "week", "team", "opponent_team"]].rename(columns={"team": "_team"})
        df = df.merge(opp_lookup, left_on=["season", "week", "team"],
                      right_on=["season", "week", "_team"],
                      how="left", suffixes=("", "_schedule"), validate="many_to_one")
        df["opponent_team"] = df["opponent_team_schedule"].combine_first(df["opponent_team"])
        df.drop(columns=["opponent_team_schedule", "_team"], inplace=True)
    else:
        df["game_date"] = pd.NaT
        df["is_home"] = np.nan
        df["rest_days"] = np.nan
        df["game_total_line"] = np.nan
        df["game_spread_abs"] = np.nan
        df["team_implied_total"] = np.nan

    snapped = clean_snap_counts(snap_counts, players)
    if not snapped.empty:
        df = df.merge(snapped, on=["player_id", "season", "week"], how="left", validate="one_to_one")
    else:
        df["stat_snap_share"] = np.nan
        df["stat_offense_snaps"] = np.nan

    # Team usage shares are outcomes of this game, and are only safe AFTER
    # rolling/shift-based transformations in feature_engineering.
    df["stat_team_targets"] = df.groupby(["season", "week", "team"])["stat_targets"].transform("sum")
    df["stat_target_share"] = (df["stat_targets"] / df["stat_team_targets"].replace(0, np.nan))

    reports = clean_injuries(injuries, by_team)
    if not reports.empty:
        df = df.merge(reports, on=["player_id", "season", "week"], how="left", validate="one_to_one")
        # No report within a covered season means 'not reported'. In
        # uncovered seasons it means 'unknown', not 'healthy'.
        has_source = df["season"].isin(reports["season"].unique())
        df["injury_reported"] = df["injury_reported"].fillna(0).astype(float)
        df.loc[~has_source, "injury_reported"] = np.nan
    else:
        for column in ("injury_out", "injury_questionable", "injury_limited", "injury_status"):
            df[column] = pd.NA
        df["injury_reported"] = np.nan
    df = add_prior_injury_counts(df, reports)
    df["is_future"] = False
    return df.sort_values(["season", "week", "player_id"]).reset_index(drop=True)


def load_cached_player_weeks(
    seasons: list[int], *, scoring: str = config.default_scoring,
    include_market_lines: bool = False,
) -> pd.DataFrame:
    """Read locally cached files through the team's existing data_loader API."""
    def optional(table: str):
        try:
            return load_raw(table, seasons)
        except FileNotFoundError:
            warnings.warn(f"{table} cache missing; associated features will be unavailable", stacklevel=2)
            return None

    try:
        players = load_reference("players")
    except FileNotFoundError:
        players = None
        warnings.warn("players reference cache missing; snap-ID mapping unavailable", stacklevel=2)
    return prepare_player_weeks(
        load_raw("player_stats", seasons),
        snap_counts=optional("snap_counts"),
        injuries=optional("injuries"),
        schedules=optional("schedules"),
        players=players,
        scoring=scoring,
        include_market_lines=include_market_lines,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seasons", type=int, nargs="+", default=list(range(config.first_season, config.test_season + 1)))
    parser.add_argument("--scoring", choices=config.scoring_systems, default=config.default_scoring)
    parser.add_argument("--include-market-lines", action="store_true",
                        help="Opt in to historical closing odds; requires a kickoff-time forecast design")
    args = parser.parse_args(argv)
    df = load_cached_player_weeks(args.seasons, scoring=args.scoring,
                                  include_market_lines=args.include_market_lines)
    target = config.PROCESSED_DIR / f"player_weeks_{args.scoring}.parquet"
    df.to_parquet(target, index=False)
    print(f"Saved {len(df):,} labeled player-games to {target}")
    print("Years:", df.groupby("season").size().to_dict())
    print("Positions:", df.groupby("position").size().to_dict())
    print("Snap coverage:", f"{df['stat_snap_share'].notna().mean():.1%}")
    print("Dated pregame injury reports:", int(df["injury_reported"].sum()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
