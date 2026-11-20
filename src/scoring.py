"""
Fantasy scoring: turns raw box-score stats into fantasy points.

This is where the target variable of the whole project is computed. Switching between
PPR, half-PPR, standard (or a custom league) only changes one argument.
"""

import sys # lets `import config` work however the file is started
from pathlib import Path # for file path handling
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

# Raw nflverse columns that are added together into the combined stats the scoring rules use
fumble_lost_cols = ["sack_fumbles_lost", "rushing_fumbles_lost", "receiving_fumbles_lost"]
two_point_cols = ["passing_2pt_conversions", "rushing_2pt_conversions", "receiving_2pt_conversions"]
# Raw columns used as they are
direct_cols = ["passing_yards", "passing_tds", "passing_interceptions", "rushing_yards",
               "rushing_tds", "receptions", "receiving_yards", "receiving_tds", "special_teams_tds"]


# Return the scoring rules (points per stat). Accepts a preset name ('ppr', 'half_ppr', 'standard')
# or a custom dict. A custom dict only needs the stats it changes; the rest come from PPR.
def get_scoring(scoring: str | dict = config.default_scoring) -> dict[str, float]:
    """Return a rule dict from a preset name or a custom dict."""
    if isinstance(scoring, dict):
        unknown = set(scoring) - set(config.scoring_systems["ppr"])
        if unknown:
            raise ValueError(f"Unknown scoring keys: {sorted(unknown)}")
        merged = dict(config.scoring_systems["ppr"])   # start from PPR, then apply the custom values
        merged.update(scoring)
        return merged
    # Accept small spelling differences: "Half-PPR", "half ppr" and "half_ppr" all work
    key = scoring.lower().replace("-", "_").replace(" ", "_")
    if key not in config.scoring_systems:
        raise ValueError(f"Unknown scoring '{scoring}'. Choose from {list(config.scoring_systems)} or pass a dict.")
    return dict(config.scoring_systems[key])


# Collect the stats the scoring rules refer to, one column per stat. Missing columns count as 0.
def score_components(df: pd.DataFrame) -> pd.DataFrame:
    """Collect the raw stats the scoring rules refer to (missing columns count as 0)."""
    # Read one column as numbers; blanks and missing columns become 0
    def col(name: str) -> pd.Series:
        return pd.to_numeric(df[name], errors="coerce").fillna(0.0) if name in df.columns else pd.Series(0.0, index=df.index)

    comps = {name: col(name) for name in direct_cols}
    comps["fumbles_lost"] = sum(col(c) for c in fumble_lost_cols)
    comps["two_point_conversions"] = sum(col(c) for c in two_point_cols)
    return pd.DataFrame(comps, index=df.index)


# Fantasy points for every row (one player in one game): each stat times its points, added up
def fantasy_points(df: pd.DataFrame, scoring: str | dict = config.default_scoring) -> pd.Series:
    """Fantasy points for every row of a weekly player-stats frame."""
    rules = get_scoring(scoring)
    comps = score_components(df)
    total = pd.Series(0.0, index=df.index)
    for stat, weight in rules.items():
        total = total + comps[stat] * weight
    return total.round(2)