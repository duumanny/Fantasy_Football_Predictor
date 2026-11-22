"""Fourth & Regression research dashboard. Start: python -m streamlit run app.py.

Primary workflow: choose players by name from saved historical origin forecasts.
Optional: upload future *as-of-date* weekly forecasts
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import config
from src.trades import load_residual_library, simulate_trade
from src.ui_data import (
    comparison_weeks, expected_points_by_player, player_names,
    player_options, saved_forecast_files, selected_origin, validate_forecasts,
)

APP_SCORING = "ppr"  # All saved models and reports currently use full PPR.

st.set_page_config(page_title="Fourth & Regression", page_icon="🏈", layout="wide")


@st.cache_data(show_spinner=False)
def read_csv(filename: str, modified: float) -> pd.DataFrame:
    return pd.read_csv(filename, dtype={"player_id": "string"})


def csv_file(path: Path) -> pd.DataFrame | None:
    return read_csv(str(path), path.stat().st_mtime) if path.exists() else None


@st.cache_data(show_spinner=False)
def read_parquet(filename: str, modified: float) -> pd.DataFrame:
    return pd.read_parquet(filename)


def lookup_names(scoring: str) -> dict[str, str]:
    ref_path = config.RAW_DIR / "players" / "players.parquet"
    ref = read_parquet(str(ref_path), ref_path.stat().st_mtime) if ref_path.exists() else None
    return player_names(config.REPORTS_DIR, scoring, reference=ref)


def load_schedule(season: int) -> pd.DataFrame | None:
    path = config.RAW_DIR / "schedules" / f"schedules_{season}.parquet"
    if not path.exists():
        return None
    return read_parquet(str(path), path.stat().st_mtime)


def show_compare(scoring: str):
    st.subheader("Compare two players")
    st.caption("Select players by name. Comparison odds come from historical model residuals and Monte Carlo simulation—not guaranteed trade outcomes.")
    source = st.radio("Forecast source", ["Saved historical forecasts", "Upload my own forecasts"], horizontal=True)
    saved_path = None
    if source == "Saved historical forecasts":
        files = saved_forecast_files(config.REPORTS_DIR, scoring)
        if not files:
            st.info("No saved trade forecasts yet. Run `python -m src.pipeline` to train and generate the 2025 forecast report.")
            return
        saved_path = files[-1]
        origin_table = csv_file(saved_path)
        if origin_table is None:
            return
        st.info(f"Historical evaluation: {saved_path.name}. Games have already occurred; these are not live forecasts.")
        model_file = config.MODELS_DIR / f"weekly_points_model_{scoring}.joblib"
        if model_file.exists() and model_file.stat().st_mtime > saved_path.stat().st_mtime:
            st.warning("Your saved trade forecasts predate your latest trained model. Rerun `python -m src.trades --backtest --mode block --horizon 3` to update them.")
    else:
        upload = st.file_uploader("Upload a pregame forecast CSV (optional advanced workflow)", type="csv")
        if upload is None:
            st.caption("Columns required: player_id, season, week, position, projection_if_playing, probability_appear. Optional: player_name, team.")
            return
        try:
            origin_table = pd.read_csv(upload, dtype={"player_id": "string"})
        except Exception as exc:
            st.error(f"Couldn't read CSV: {exc}")
            return

    try:
        forecasts = validate_forecasts(origin_table)
    except ValueError as exc:
        st.error(str(exc))
        return

    years = sorted(forecasts.season.unique().tolist(), reverse=True)
    c1, c2, c3 = st.columns([1, 1, 1])
    season = c1.selectbox("Season", years, key="compare_season")
    weeks = sorted(forecasts.loc[forecasts.season.eq(season), "week"].unique().tolist())
    week = c2.selectbox("Starting week", weeks, key="compare_week")
    horizon = c3.selectbox("Compare over", list(range(1, min(6, 19 - int(week)) + 1)),
                           format_func=lambda n: f"{n} week{'s' if n > 1 else ''}",
                           index=min(2, min(6, 19 - int(week)) - 1), key="compare_horizon")
    try:
        origin = selected_origin(forecasts, int(season), int(week))
    except ValueError as exc:
        st.error(str(exc))
        return
    names = lookup_names(scoring)
    if "player_name" in forecasts:
        for pid, display in forecasts[["player_id", "player_name"]].dropna().drop_duplicates().itertuples(index=False):
            names[str(pid)] = str(display)
    selected_pos = st.selectbox("Filter positions", ["All", "QB", "RB", "WR", "TE"])
    same_position = st.checkbox("Compare players at the same position", value=True,
                                help="Same-position comparisons avoid misleading QB-versus-TE point totals. The simulator still omits replacement-player value.")
    ids, labels = player_options(origin, names, selected_pos)
    if len(ids) < 2:
        st.warning("Choose a position with at least two eligible players, or change the starting week.")
        return
    left, right = st.columns(2)
    giving = left.selectbox("Player you give", ids, format_func=lambda pid: labels[pid], key=f"give_{season}_{week}_{selected_pos}")
    give_pos = origin.loc[origin.player_id.eq(giving), "position"].iloc[0]
    receiving_ids = [pid for pid in ids if pid != giving and (
        not same_position or origin.loc[origin.player_id.eq(pid), "position"].iloc[0] == give_pos
    )]
    if not receiving_ids:
        st.warning("No other eligible player at that position. Disable same-position comparison to compare across positions.")
        return
    receiving = right.selectbox("Player you receive", receiving_ids,
                                format_func=lambda pid: labels[pid], key=f"receive_{season}_{week}_{selected_pos}_{giving}_{same_position}")
    mode_label = st.radio("How should uncertainty be simulated?",
                          ["Consecutive-week blocks", "Independent weekly errors"], horizontal=True)
    mode = "block" if mode_label.startswith("Consecutive") else "independent"
    calibration = csv_file(config.REPORTS_DIR / f"validation_predictions_{scoring}.csv")
    if calibration is None:
        st.warning("Missing 2024 validation residuals. Run `python -m src.pipeline` first.")
        return
    try:
        if saved_path is not None:
            weekly = comparison_weeks(origin, load_schedule(int(season)), horizon=int(horizon))
        else:
            weekly = comparison_weeks(origin, None, horizon=int(horizon), uploaded=forecasts)
        weekly = weekly[weekly.player_id.isin([giving, receiving])].copy()
        if weekly.player_id.nunique() != 2:
            st.warning("One selected player has no scheduled forecast games in this period. Try another week or player.")
            return
    except (ValueError, KeyError, FileNotFoundError) as exc:
        st.warning(f"Cannot build comparison: {exc}. For historical comparisons, keep the cached season schedule in data/raw/schedules/.")
        return
    summary = expected_points_by_player(weekly).set_index("player_id")
    a, b = st.columns(2)
    for container, pid in [(a, giving), (b, receiving)]:
        container.metric(labels[pid], f"{summary.loc[pid, 'expected_points']:.1f} expected points")
        container.caption(f"{int(summary.loc[pid, 'scheduled_games'])} scheduled game(s) across {horizon} week(s), adjusted for predicted appearance")

    if st.button("Compare players", type="primary", use_container_width=True):
        try:
            result = simulate_trade(weekly, load_residual_library(calibration),
                                    give_player_id=giving, receive_player_id=receiving,
                                    origin_week=int(week), horizon=int(horizon),
                                    mode=mode, simulations=3000)
        except (ValueError, KeyError) as exc:
            st.error(str(exc))
            return
        r1, r2, r3 = st.columns(3)
        r1.metric("Chance receiving side scores more", f"{100 * result['probability_receiving_outscores_giving']:.1f}%")
        r2.metric("Expected point difference", f"{result['expected_advantage']:+.1f}")
        r3.metric("90% interval of difference",
                  f"{result['advantage_90_lower']:+.1f} to {result['advantage_90_upper']:+.1f}")
        if mode == "block" and not result["both_used_consecutive_error_blocks"]:
            st.warning("Insufficient consecutive historical errors: independent sampling was used for at least one position.")
        st.caption("A positive difference favors the player received. This is a simplified points comparison, not a full roster-value trade recommendation.")
    with st.expander("Weekly forecasts used in the comparison"):
        view = weekly.copy()
        view["player"] = view.player_id.astype(str).map(labels)
        view["expected_points"] = view.projection_if_playing * view.probability_appear
        columns = ["player", "week", "projection_if_playing", "probability_appear", "expected_points"]
        st.dataframe(view[columns].sort_values(["week", "player"]), hide_index=True, use_container_width=True)
    if saved_path is not None:
        st.caption("2025 origin-time simulation; the model's starting-week forecasts are held constant over the horizon. Future injuries, role changes, and opponents are not reforecast.")


def show_models(scoring: str):
    st.subheader("Model performance")
    comparisons = csv_file(config.REPORTS_DIR / f"validation_model_comparison_{scoring}.csv")
    if comparisons is None:
        st.info("Run `python -m src.pipeline` to generate model results.")
        return
    st.caption("2024 validation for model selection; 2025 held-out evaluation. Lower MAE is better.")
    st.dataframe(comparisons, hide_index=True, use_container_width=True)
    positions = csv_file(config.REPORTS_DIR / f"test_metrics_{scoring}.csv")
    if positions is not None:
        st.markdown("**2025 error by position**")
        df = positions[positions.position.ne("ALL")]
        if not df.empty:
            st.bar_chart(df.pivot(index="position", columns="model", values="mae"))
    ablation = csv_file(config.REPORTS_DIR / f"validation_group_ablation_{scoring}.csv")
    if ablation is not None and "experiment" in ablation:
        st.markdown("**Feature-group contribution (2024)**")
        df = ablation[ablation.experiment.eq("leave_one_out")]
        if not df.empty:
            st.bar_chart(df.set_index("feature_group")["mae_minus_full"])
            st.caption("Positive MAE change on removal means the group helped; negative means removing it improved validation accuracy.")
    with st.expander("Inspect individual historical predictions"):
        players = csv_file(config.REPORTS_DIR / f"test_predictions_{scoring}.csv")
        if players is not None:
            positions = st.selectbox("Position", ["All", "QB", "RB", "WR", "TE"], key="history_pos")
            if positions != "All":
                players = players[players.position.eq(positions)]
            names = sorted(players.player_name.dropna().unique()) if "player_name" in players else []
            name = st.selectbox("Player", ["All", *names], key="history_player")
            if name != "All":
                players = players[players.player_name.eq(name)]
            st.dataframe(players, hide_index=True, use_container_width=True)
            if name != "All" and len(players):
                st.line_chart(players.sort_values("week").set_index("week")[["actual_points", "model_predicted_points"]])


def show_position_uncertainty(scoring: str):
    st.subheader("Uncertainty by position")
    path = config.REPORTS_DIR / f"position_uncertainty_{scoring}.csv"
    report = csv_file(path)
    if report is None:
        st.info("Run `python -m src.research_analysis` to generate position-specific uncertainty results from your existing reports.")
        return
    required = {"position", "calibration_n", "test_n", "mae", "rmse", "error_sd", "abs_error_p90",
                "coverage_80", "coverage_90", "mean_width_80", "mean_width_90"}
    if not required.issubset(report):
        st.error("The position report is outdated. Rerun `python -m src.research_analysis`.")
        return
    st.caption("80% and 90% residual intervals estimated from 2024 validation errors and evaluated on 2025 observed player-game scores. The 2025 targets were not used to set the interval cutoffs.")
    level = st.radio("Interval", [80, 90], horizontal=True, format_func=lambda x: f"{x}% interval")
    actual_col = f"coverage_{level}"
    width_col = f"mean_width_{level}"
    cols = ["position", "test_n", "calibration_n", "mae", "rmse", "error_sd", "abs_error_p90", actual_col, width_col]
    view = report[cols].copy()
    view[actual_col] = 100 * view[actual_col]
    st.dataframe(view.round(2).rename(columns={"test_n": "2025 games", "calibration_n": "2024 games",
                                     "mae": "MAE (pts)", "rmse": "RMSE (pts)",
                                     "error_sd": "Error SD (pts)",
                                     "abs_error_p90": "90th percentile absolute error (pts)",
                                     actual_col: f"Actual {level}% coverage (%)",
                                     width_col: f"Mean interval width ({level}%)"}),
                 hide_index=True, use_container_width=True)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(view.position, view[actual_col])
    ax.axhline(level, color="black", linestyle="--", linewidth=1.4,
               label=f"Target: {level}%")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Observed interval coverage (%)")
    ax.set_xlabel("Player position")
    ax.legend(loc="lower right")
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)
    st.caption("Error SD and 90th-percentile absolute error measure how widely weekly prediction errors vary. Lower MAE is not by itself evidence that a position has less relative uncertainty. These intervals are conditional on player stat appearances, not full game-day availability, and are empirical—not guaranteed coverage.")


def show_calibration(scoring: str):
    st.subheader("Historical trade probability calibration")
    summary = csv_file(config.REPORTS_DIR / f"trade_calibration_summary_3w_{scoring}.csv")
    bands = csv_file(config.REPORTS_DIR / f"trade_calibration_bins_3w_{scoring}.csv")
    if summary is None or bands is None:
        st.info("Run `python -m src.research_analysis` to generate reliability curves and probability-band counts from your existing trade backtests.")
        return
    st.caption("Held-out 2025, three-week, hypothetical one-for-one comparisons. A stated 70% chance should correspond to roughly 70% observed wins across comparable historical predictions.")
    st.dataframe(summary.round(3).rename(columns={
        "error_mode": "Simulation method", "comparisons": "Comparisons",
        "brier_score": "Brier score", "expected_calibration_error": "ECE",
        "coverage_80": "80% interval coverage", "coverage_90": "90% interval coverage",
        "ties": "Ties", "tie_fraction": "Tie fraction",
        "mean_predicted_win_probability": "Avg predicted chance",
        "observed_win_rate": "Actual win rate", "occupied_bins": "Bands used",
    }), hide_index=True, use_container_width=True)
    method = st.radio("Reliability curve method", [x for x in ("independent", "block")
                                                   if x in bands.error_mode.unique()],
                      horizontal=True, format_func=lambda v: "Independent weekly errors" if v == "independent" else "Consecutive-week blocks")
    subset = bands[bands.error_mode.eq(method)].sort_values("bin").copy()
    if subset.empty:
        st.warning("No probability bands for this method")
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1.3, label="Perfect calibration")
    ax.plot(subset.predicted_probability, subset.observed_rate, marker="o", label="Observed win frequency")
    for row in subset.itertuples(index=False):
        ax.annotate(f"n={int(row.n)}", (row.predicted_probability, row.observed_rate),
                    xytext=(3, 7), textcoords="offset points", fontsize=8)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Average predicted win probability",
           ylabel="Actual fraction of trades won")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)

    st.markdown("**How many comparisons are in each probability band?**")
    st.bar_chart(subset.set_index("probability_band")["n"])
    table = subset[["probability_band", "n", "predicted_probability", "observed_rate", "calibration_gap"]].copy()
    table[["predicted_probability", "observed_rate", "calibration_gap"]] *= 100
    st.dataframe(table.round(1).rename(columns={"probability_band": "Probability band", "n": "Number of trades",
                                       "predicted_probability": "Average forecast (%)",
                                       "observed_rate": "Observed win rate (%)",
                                       "calibration_gap": "Observed - predicted (pp)"}),
                 hide_index=True, use_container_width=True)
    if subset.n.min() < 10:
        st.warning("One or more probability bands contain fewer than 10 comparisons. Their observed win rates are especially unstable.")
    st.caption("Brier score measures squared probability error (lower is better). ECE is the count-weighted average absolute gap between forecast and observed rates within the displayed bands (lower is better). ECE depends on binning, so it is a descriptive diagnostic, not proof of calibration.")
    st.caption("A tie counts as 'receiving side did not win.' Pair outcomes overlap across players and weeks and are not independent. The simulator also holds forecasts fixed over the horizon and does not account for full roster value.")


st.title("🏈 Fourth & Regression")
st.caption("Fantasy football research · Full PPR scoring · Weekly projections, model comparison, and trade uncertainty")
# The dashboard always reads the _ppr reports and models. A scoring selector is
# deliberately omitted because the app does not train or convert other formats.
compare_tab, models_tab, uncertainty_tab, calibration_tab = st.tabs(["Compare players", "Model results", "Position uncertainty", "Trade calibration"])
with compare_tab:
    show_compare(APP_SCORING)
with models_tab:
    show_models(APP_SCORING)
with uncertainty_tab:
    show_position_uncertainty(APP_SCORING)
with calibration_tab:
    show_calibration(APP_SCORING)
