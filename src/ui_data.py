"""Small, testable helpers for the player-comparison screen.

The dashboard reads existing *origin-time* trade forecasts, not final-game
statistics. Player labels are display-only; model joins use player IDs.
"""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd

from src.trades import expand_origin_forecasts

SCORING = ("ppr", "half_ppr", "standard")
REQUIRED = {"player_id", "season", "week", "position", "projection_if_playing", "probability_appear"}


def saved_forecast_files(reports_dir: Path, scoring: str) -> list[Path]:
    """Return one available report per horizon (prefer block-generated anchors)."""
    if scoring not in SCORING:
        raise ValueError("Unknown scoring format")
    choices: dict[int, Path] = {}
    for path in Path(reports_dir).glob(f"trade_origin_forecasts_*_*w_{scoring}.csv"):
        match = re.fullmatch(rf"trade_origin_forecasts_(block|independent)_(\d+)w_{scoring}\.csv", path.name)
        if not match:
            continue
        method, weeks = match.group(1), int(match.group(2))
        if weeks not in choices or method == "block":
            choices[weeks] = path
    return [choices[weeks] for weeks in sorted(choices)]


def validate_forecasts(source: pd.DataFrame) -> pd.DataFrame:
    """Normalize cached/uploaded forecast data without dropping missing targets."""
    missing = REQUIRED - set(source)
    if missing:
        raise ValueError(f"Forecast file is missing: {', '.join(sorted(missing))}")
    out = source.copy()
    out["player_id"] = out["player_id"].astype("string").str.strip()
    out["position"] = out["position"].astype("string").str.upper().str.strip()
    for col in ("season", "week", "projection_if_playing", "probability_appear"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if out.empty or out[list(REQUIRED)].isna().any().any():
        raise ValueError("Forecasts contain missing player, week, or prediction values")
    if not out.week.between(1, 18).all() or not out.season.between(2000, 2100).all():
        raise ValueError("Forecasts must have valid NFL season/week values")
    if not np.isfinite(out[["projection_if_playing", "probability_appear"]].to_numpy(dtype=float)).all():
        raise ValueError("Forecasts must contain finite numeric predictions")
    if not out.probability_appear.between(0, 1).all():
        raise ValueError("Appearance probabilities must be between 0 and 1")
    if out.duplicated(["player_id", "season", "week"]).any():
        raise ValueError("Forecasts contain duplicate player-season-week records")
    out["season"] = out["season"].astype(int)
    out["week"] = out["week"].astype(int)
    return out


def player_names(reports_dir: Path, scoring: str, *, reference: pd.DataFrame | None = None) -> dict[str, str]:
    """Read friendly names from historical predictions and optional player reference."""
    name_map = {}
    for name in ("validation_predictions", "test_predictions"):
        path = Path(reports_dir) / f"{name}_{scoring}.csv"
        if not path.exists():
            continue
        try:
            df = pd.read_csv(path, dtype={"player_id": "string"}, usecols=["player_id", "player_name"])
        except (ValueError, OSError):
            continue
        for player_id, display in df[["player_id", "player_name"]].dropna().drop_duplicates().itertuples(index=False):
            if str(display).strip():
                name_map[str(player_id)] = str(display).strip()
    if reference is not None and not reference.empty:
        id_col = next((col for col in ("gsis_id", "player_id") if col in reference), None)
        name_col = next((col for col in ("display_name", "player_display_name", "player_name", "full_name") if col in reference), None)
        if id_col and name_col:
            for player_id, display in reference[[id_col, name_col]].dropna().drop_duplicates().itertuples(index=False):
                if str(display).strip():
                    name_map.setdefault(str(player_id), str(display).strip())
    return name_map


def player_options(anchors: pd.DataFrame, names: dict[str, str], position: str = "All") -> tuple[list[str], dict[str, str]]:
    """Unique IDs plus searchable labels (name, position, team)."""
    eligible = anchors if position == "All" else anchors[anchors.position.eq(position)]
    eligible = eligible.drop_duplicates("player_id").sort_values(["position", "player_id"])
    labels = {}
    for row in eligible.itertuples(index=False):
        pid = str(row.player_id)
        person = names.get(pid, f"Unknown player ({pid})")
        team = getattr(row, "team", None)
        team_text = str(team) if pd.notna(team) else "Unknown team"
        labels[pid] = f"{person} · {row.position} · {team_text}"
    # Avoid labels pointing to multiple IDs, e.g. players sharing a name/team.
    counts = pd.Series(list(labels.values())).value_counts() if labels else pd.Series(dtype=int)
    for pid, label in list(labels.items()):
        if counts.get(label, 0) > 1:
            labels[pid] = f"{label} · {pid}"
    return sorted(labels, key=lambda pid: (labels[pid].casefold(), pid)), labels


def selected_origin(forecasts: pd.DataFrame, season: int, origin_week: int) -> pd.DataFrame:
    origin = forecasts[forecasts.season.eq(int(season)) & forecasts.week.eq(int(origin_week))].copy()
    if origin.empty:
        raise ValueError("No origin forecasts for the chosen season and week")
    return origin


def comparison_weeks(origin: pd.DataFrame, schedules: pd.DataFrame | None, *, horizon: int, uploaded: pd.DataFrame | None = None) -> pd.DataFrame:
    """Use scheduled historical games, or already-specified weekly uploads.

    Never infer future schedules from games players *actually played*.
    """
    if uploaded is not None:
        first_week = int(origin.week.iloc[0]); last_week = first_week + int(horizon) - 1
        selected = uploaded[uploaded.week.between(first_week, last_week) & uploaded.player_id.isin(origin.player_id)].copy()
        return selected
    if schedules is None or schedules.empty:
        raise ValueError("Schedule cache is required for historical multi-week comparisons")
    return expand_origin_forecasts(origin, schedules, horizon=int(horizon))


def expected_points_by_player(weekly: pd.DataFrame) -> pd.DataFrame:
    frame = weekly.copy()
    frame["expected_points"] = frame["projection_if_playing"] * frame["probability_appear"]
    return frame.groupby("player_id", as_index=False).agg(
        scheduled_games=("week", "nunique"), expected_points=("expected_points", "sum")
    )
