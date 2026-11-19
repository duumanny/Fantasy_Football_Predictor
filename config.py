"""
Configuration for everything that may be changed about the data and how it is 
evalutated. (scoring rules, seasons, league settings...)

"""
from pathlib import Path

# Paths
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MANIFEST_PATH = RAW_DIR / "manifest.json"

for d in [RAW_DIR, PROCESSED_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Data
first_season = 2018
# set hours before data is considered stale, redownloaded after expiriation
current_season_max_age_hours = 8
# reference tables are refreshed every 7 days 
reference_max_age_days = 7

positions = ['QB', 'RB', 'WR', 'TE']

# Teams with past name changes
team_aliases = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
# Raiders, Chargers, Rams


# Define training/test seasons
train_seasons = list(range(2019, 2024)) 
validation_season = 2024
test_season = 2025


# Scoring definitions
scoring_systems: dict[str, dict[str, float]] = {
  "ppr": {
    "passing_yards": 0.04, "passing_tds": 4.0, "passing_interceptions": -2.0,
    "rushing_yards": 0.1, "rushing_tds": 6.0,
    "receptions": 1.0, "receiving_yards": 0.1, "receiving_tds": 6.0,
    "fumbles_lost": -2.0, "two_point_conversions": 2.0, "special_teams_tds": 6.0
  },
  "half_ppr": {
    "passing_yards": 0.04, "passing_tds": 4.0, "passing_interceptions": -2.0,
    "rushing_yards": 0.1, "rushing_tds": 6.0,
    "receptions": 0.5, "receiving_yards": 0.1, "receiving_tds": 6.0,
    "fumbles_lost": -2.0, "two_point_conversions": 2.0, "special_teams_tds": 6.0,
    },
  "standard": {
    "passing_yards": 0.04, "passing_tds": 4.0, "passing_interceptions": -2.0,
    "rushing_yards": 0.1, "rushing_tds": 6.0,
    "receptions": 0.0, "receiving_yards": 0.1, "receiving_tds": 6.0,
    "fumbles_lost": -2.0, "two_point_conversions": 2.0, "special_teams_tds": 6.0,
    },
}
default_scoring = "ppr" # when not specified, ppr will be default scoring setting

# Feature engineering
rolling_windows = (3, 4, 8) # previous games n for fantasy points 
opponent_window = 6 # n games of history used for matchups between players and opponents

# Trade analyzer values
league_teams = 12
starter_slots = {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "FLEX": 1}   # FLEX = RB/WR/TE
default_horizon = 3
last_regular_week = 18
random_state = 18



