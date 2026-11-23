"""
Download tables from nflverse, cache in data/raw
Tables: player_stats, snap_counts, injuries, schedules, players, rosters_weekly

# Parquet files are used for caching in place of CSV's, they are faster for read/write and preserve data types.
"""

import argparse # for running the file with options
import datetime as dt # for date handling, can determine a refresh of a file
import json # read/write json files
import os # for file path handling
import sys # running the file from command line
from dataclasses import dataclass, asdict # records for each downloaded table
from pathlib import Path # for file path handling
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

def _nfl():
    import nflreadpy as nfl 
    return nfl

season_tables = {
    "player_stats": lambda s: _nfl().load_player_stats([s], summary_level="week"),
    "snap_counts": lambda s: _nfl().load_snap_counts([s]),
    "injuries": lambda s: _nfl().load_injuries([s]),
    "schedules": lambda s: _nfl().load_schedules([s]),
    "rosters_weekly": lambda s: _nfl().load_rosters_weekly([s]),
}

reference_tables = {
    "players": lambda: _nfl().load_players(),
}

# Where each table comes from
sources = {
    "player_stats": "nflverse-data release 'stats_player' (stats_player_week_<season>.parquet)",
    "snap_counts": "nflverse-data release 'snap_counts' (Pro-Football-Reference snap counts)",
    "injuries": "nflverse-data release 'injuries' (official NFL injury reports)",
    "schedules": "nflverse-data release 'schedules' (games.parquet, incl. betting lines)",
    "players": "nflverse-data release 'players' (player IDs and bio data)",
    "rosters_weekly": "nflverse-data release 'weekly_rosters' (team and roster status per week)",
}

@dataclass
# describes the result of a fetch operation for a table
class FetchResult:
    table: str # which table
    season: int | None # which season
    status: str # cached, downloaded, failed (used old copy), missing
    rows: int = 0
    max_week: int | None = None
    message: str = ""

# Helper functions

# Return the NFL season currently in progress. If it fails, it will return the current year if it's March or later, otherwise the previous year.
# Season runs through February, so March is the first month of the new season. This is a fallback in case nflverse changes their API or you are offline.
def current_season() -> int:
    """Season currently in progress (nflverse's own definition), with a date fallback."""
    try:
        return int(_nfl().get_current_season())
    except Exception as exc:  # offline or API change
        today = dt.date.today()
        fallback = today.year if today.month >= 3 else today.year - 1
        print(f"WARNING: could not ask nflreadpy for the current season ({exc}); using {fallback}")
        return fallback


# Build the file path for one table and season. Creates the folder if none exists
def raw_path(table: str, season: int | None = None) -> Path:
    folder = config.RAW_DIR / table
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{table}_{season}.parquet" if season is not None else f"{table}.parquet"
    return folder / name

# Return the current UTC time. This is used for timestamps in the cache.
def current_utc_time() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)

# The manifest keeps track of status, rows, latest week, and downloads for every file
# Load manifest
def read_manifest() -> dict:
    if config.MANIFEST_PATH.exists():
        return json.loads(config.MANIFEST_PATH.read_text())
    return {"files": {}, "last_refresh": None}

# Save manifest to a temp file and then swap it into place 
def write_manifest(manifest: dict) -> None:
    tmp = config.MANIFEST_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, default=str))
    os.replace(tmp, config.MANIFEST_PATH)

# Creates the manifest lookup key for a table and season. If season is None, it will return just the table name.
def manifest_key(table: str, season: int | None) -> str:
    return f"{table}|{season}" if season is not None else table

# How many hours old is a file.
def file_age_hours(path: Path) -> float:
    return (current_utc_time().timestamp() - path.stat().st_mtime) / 3600.0


# Decides on refreshing the download for up to date data. Returns True if the file should be downloaded, False if it can be used from cache.
def needs_download(table: str, season: int | None, cur_season: int, force: bool = False) -> bool:
    """Refresh.

    * force                          -> always download
    * file missing                   -> download
    * completed season (< current)   -> never re-download (history does not change)
    * current season                 -> re-download only if older than the max age
    * reference table (season None)  -> re-download if older than max days 
    """
    path = raw_path(table, season)
    if force or not path.exists():
        return True
    if season is None:
        return file_age_hours(path) > config.reference_max_age_days * 24
    if season < cur_season:
        return False
    return file_age_hours(path) > config.current_season_max_age_hours

# Save a table as a parquet file using the same temp then swap approach as the manifest. 
def save_parquet(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)   # atomic: a crash mid-write never leaves a corrupt file

# Nflverse tables are returned as a custom object, but we want to work with pandas DataFrames.
def to_pandas(obj) -> pd.DataFrame:
    return obj.to_pandas() if hasattr(obj, "to_pandas") else pd.DataFrame(obj)

# Fetching
# Handle one table and season, honouring the incremental policy. Returns a FetchResult record. Never raises an exception.
def fetch(table: str, season: int | None, cur_season: int, force: bool = False,
          manifest: dict | None = None) -> FetchResult:
    """Fetch one table(-season) honouring the incremental policy; never raises."""
    own_manifest = manifest is None
    manifest = manifest if manifest is not None else read_manifest()
    path = raw_path(table, season)
    key = manifest_key(table, season)

    # If the file is already downloaded and still valid, return it from cache. Otherwise, download it and update the manifest.
    if not needs_download(table, season, cur_season, force):
        info = manifest["files"].get(key, {})

        # If the manifest entry is missing or incomplete, rebuild it from the cached file.
        if not info or info.get("status") == "missing" or not info.get("rows"):
            df = pd.read_parquet(path)
            max_week = int(df["week"].max()) if "week" in df.columns and df["week"].notna().any() else None
            info = {"table": table, "season": season, "status": "downloaded", "rows": int(len(df)),
                    "max_week": max_week, "source": sources[table], "error": None,
                    "fetched_utc": dt.datetime.fromtimestamp(path.stat().st_mtime, dt.timezone.utc).isoformat(),
                    "note": "manifest entry rebuilt from the cached file"}
            manifest["files"][key] = info

            # If we rebuilt the manifest, write it back to disk so that future runs don't have to do this again.
            if own_manifest:
                write_manifest(manifest)
        return FetchResult(table, season, "cached", info.get("rows", 0), info.get("max_week"),
                           "served from local cache")

    # Download the table from nflverse, save it to parquet, and update the manifest. 
    # If the download fails, use the cached file if it exists, otherwise mark it as missing.
    loader = (lambda: season_tables[table](season)) if season is not None else reference_tables[table]
    try:
        df = to_pandas(loader())
        if df.empty:
            raise ValueError("download returned zero rows")
        save_parquet(df, path)
        max_week = int(df["week"].max()) if "week" in df.columns and df["week"].notna().any() else None
        manifest["files"][key] = {
            "table": table, "season": season, "status": "downloaded", "rows": int(len(df)),
            "max_week": max_week, "fetched_utc": current_utc_time().isoformat(), "source": sources[table],
            "error": None,
        }
        result = FetchResult(table, season, "downloaded", len(df), max_week, "downloaded")
    except Exception as exc:  # network error, 404 for a not-yet-published season
        msg = f"{type(exc).__name__}: {exc}"
        if path.exists():
            prev = manifest["files"].get(key, {})
            manifest["files"][key] = {**prev, "table": table, "season": season,
                                      "status": "stale_cache_used", "error": msg,
                                      "last_failed_refresh_utc": current_utc_time().isoformat()}
            rows = prev.get("rows") or len(pd.read_parquet(path, columns=None))
            result = FetchResult(table, season, "stale_cache_used", int(rows), prev.get("max_week"), msg)
        else:
            manifest["files"][key] = {"table": table, "season": season, "status": "missing",
                                      "error": msg, "last_failed_refresh_utc": current_utc_time().isoformat()}
            result = FetchResult(table, season, "missing", 0, None, msg)
        print(f"WARNING: {table} {season}: {msg}")

    if own_manifest:
        write_manifest(manifest)
    return result

# Runs the whole download, update all information
def update_all(seasons: list[int] | None = None, force: bool = False,
               *, tables: list[str] | None = None) -> list[FetchResult]:
    """Bring the local raw-data cache up to date. Safe to run repeatedly."""
    cur = current_season()
    seasons = seasons or list(range(config.first_season, cur + 1))
    manifest = read_manifest()
    if tables is None:
        requested_tables = list(reference_tables) + list(season_tables)
    else:
        requested_tables = list(dict.fromkeys(tables))
        unknown = set(requested_tables) - (set(reference_tables) | set(season_tables))
        if unknown:
            raise ValueError(f"Unknown data tables: {sorted(unknown)}")
    results: list[FetchResult] = []
    for table in reference_tables:
        if table in requested_tables:
            results.append(fetch(table, None, cur, force, manifest))
    for season in seasons:
        for table in season_tables:
            if table in requested_tables:
                results.append(fetch(table, season, cur, force, manifest))
    manifest["last_refresh"] = {
        "utc": current_utc_time().isoformat(),
        "current_season": cur,
        "ok": all(r.status in ("cached", "downloaded") for r in results),
        "n_downloaded": sum(r.status == "downloaded" for r in results),
        "n_cached": sum(r.status == "cached" for r in results),
        "n_stale": sum(r.status == "stale_cache_used" for r in results),
        "n_missing": sum(r.status == "missing" for r in results),
    }
    write_manifest(manifest)
    return results


# Read and load all the saved per-season files for one table
def load_raw(table: str, seasons: list[int] | None = None) -> pd.DataFrame:
    """Concatenate the cached per-season parquet files of ``table``."""
    folder = config.RAW_DIR / table
    frames = []
    for path in sorted(folder.glob(f"{table}_*.parquet")):
        season = int(path.stem.rsplit("_", 1)[1])
        if seasons is None or season in seasons:
            frames.append(pd.read_parquet(path))
    if not frames:
        raise FileNotFoundError(
            f"No cached '{table}' files in {folder}. Run `python -m src.data_loader` first.")
    return pd.concat(frames, ignore_index=True)

# Read a table without seasons, player ID table by default.
def load_reference(table: str = "players") -> pd.DataFrame:
    path = raw_path(table)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run `python -m src.data_loader` first.")
    return pd.read_parquet(path)


# Main function
# Reads the options, download data, print summary 
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # download everything or only the seasons specified, force re-download even if the cache is fresh
    ap.add_argument("--force", action="store_true", help="re-download everything")
    ap.add_argument("--seasons", type=int, nargs="*", help="limit to these seasons")
    ap.add_argument("--tables", nargs="+", choices=sorted(set(season_tables) | set(reference_tables)),
                    help="download only selected tables, e.g. --tables injuries")
    ap.add_argument("--require-complete", action="store_true",
                    help="return a nonzero exit code if any requested download is missing or stale")
    args = ap.parse_args(argv)
    results = update_all(args.seasons, args.force, tables=args.tables)
    # download every table for every season
    for r in results:
        print(f"{r.table:13s} {str(r.season or '-'):>5s}  {r.status:17s} rows={r.rows:>7,}  "
              f"max_week={r.max_week}  {r.message if r.status in ('stale_cache_used','missing') else ''}")
    bad = [r for r in results if r.status in ("missing", "stale_cache_used")]
    if bad:
        print(f"\nWARNING: {len(bad)} file(s) missing or stale - see {config.MANIFEST_PATH}")
    return 1 if (bad and args.require_complete) else 0

# count any files that were missing
if __name__ == "__main__":
    raise SystemExit(main())
