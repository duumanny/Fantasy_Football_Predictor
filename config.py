"""
Configuration for everything that may be changed about the data and how it is 
evalutated. (scoring rules, seasons, league settings...)

"""

# Data
first_season = 2018


positions = ['QB', 'RB', 'WR', 'TE']

# Teams with past name changes
team_aliases = {"OAK": "LV", "SD: LAC", "STL": "LA"}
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



