"""Streamlit decision-support prototype: models, held-out errors, trade calibration.

Start after training: ``streamlit run app.py``. Reports are NEVER silently
presented as current NFL forecasts. A user may upload a separate as-of-date
weekly forecast table for illustrative one-for-one trade Monte Carlo.
"""
from pathlib import Path

import pandas as pd
import streamlit as st

import config
from src.trades import load_residual_library, simulate_trade

st.set_page_config(page_title="Fourth & Regression | Fantasy Football", layout="wide")
st.title("Fourth & Regression — Fantasy Football Predictor")
st.caption("CSCI 490 · NFL weekly forecasting and probability calibration prototype")

scoring = st.sidebar.selectbox("Fantasy scoring", ["ppr", "half_ppr", "standard"])
reports = Path(config.REPORTS_DIR)


def report(filename: str) -> pd.DataFrame | None:
    path = reports / filename
    return pd.read_csv(path) if path.exists() else None


def no_file(hint: str) -> None:
    st.info(hint)


projections, models, trades, comparison = st.tabs([
    "2025 prediction errors", "Model results", "Trade backtests", "Compare a trade"
])

with projections:
    st.subheader("Held-out historical player predictions (2025)")
    st.caption("These games have ALREADY been played; results are for model evaluation, not live forecasts.")
    frame = report(f"test_predictions_{scoring}.csv")
    if frame is None:
        no_file("Run `python -m src.modeling` to create 2025 test predictions.")
    else:
        left, right = st.columns([1, 3])
        position = left.selectbox("Position", ["All", "QB", "RB", "WR", "TE"])
        if position != "All":
            frame = frame[frame.position.eq(position)]
        if "player_name" in frame:
            choices = sorted(frame.player_name.dropna().unique())
            name = left.selectbox("Player", ["All players", *choices])
            if name != "All players":
                frame = frame[frame.player_name.eq(name)]
        right.dataframe(frame, hide_index=True, use_container_width=True)
        if "week" in frame and {"actual_points", "model_predicted_points"}.issubset(frame):
            if frame.player_id.nunique() == 1:
                chart = frame.sort_values("week").set_index("week")[["actual_points", "model_predicted_points"]]
                st.line_chart(chart)
            else:
                st.caption("Select a single player for the actual-vs-predicted chart.")

with models:
    st.subheader("Chronological model evaluation")
    valid = report(f"validation_model_comparison_{scoring}.csv")
    by_position = report(f"test_metrics_{scoring}.csv")
    ablations = report(f"validation_group_ablation_{scoring}.csv")
    if valid is None:
        no_file("Run `python -m src.modeling` first.")
    else:
        st.caption("2024 model selection · 2025 held-out test · Lower MAE is better")
        st.dataframe(valid, hide_index=True)
    if by_position is not None:
        st.markdown("**2025 errors by player position**")
        st.dataframe(by_position, hide_index=True)
        nonoverall = by_position[by_position.position.ne("ALL")]
        if not nonoverall.empty:
            st.bar_chart(nonoverall.pivot(index="position", columns="model", values="mae"))
    if ablations is not None:
        st.markdown("**2024 feature-group ablation**")
        st.caption("Positive MAE difference when group is removed means the group helped on 2024 validation.")
        removed = ablations[ablations.experiment.eq("leave_one_out")]
        st.dataframe(removed, hide_index=True)
        if not removed.empty:
            st.bar_chart(removed.set_index("feature_group")["mae_minus_full"])

with trades:
    st.subheader("Historical three-week trade calibration (2025)")
    st.caption("Illustrative same-position, one-for-one pairs; NOT actual executed trades or guaranteed odds.")
    results = []
    for mode in ("independent", "block"):
        filename = f"trade_backtest_{mode}_3w_{scoring}.csv"
        data = report(filename)
        if data is not None and len(data):
            results.append(data)
    if not results:
        no_file("Run `python -m src.trades --backtest --mode independent` and then `--mode block`.")
    else:
        all_results = pd.concat(results, ignore_index=True)
        st.dataframe(all_results.groupby("error_mode", as_index=False).agg(
            trade_pairs=("receiving_won", "size"),
            predicted_win_probability=("probability_receiving_outscores_giving", "mean"),
            actual_win_rate=("receiving_won", "mean"),
            coverage_80=("inside_80_interval", "mean"),
            coverage_90=("inside_90_interval", "mean"),
        ), hide_index=True)
        st.caption("Nominal targets: 80% and 90%. Pair examples reuse players and are statistically dependent.")
        show_mode = st.selectbox("Error simulation", sorted(all_results.error_mode.unique()))
        selected = all_results[all_results.error_mode.eq(show_mode)].copy()
        selected["bucket"] = (selected.probability_receiving_outscores_giving * 10).clip(upper=9.999).astype(int)
        reliability = selected.groupby("bucket", as_index=False).agg(
            predicted_probability=("probability_receiving_outscores_giving", "mean"),
            observed_win_rate=("receiving_won", "mean"), n=("receiving_won", "size"),
        )
        st.markdown("**Trade probability reliability**")
        st.line_chart(reliability.set_index("predicted_probability")["observed_win_rate"])
        st.dataframe(reliability, hide_index=True)

with comparison:
    st.subheader("Illustrative one-for-one trade evaluation")
    st.caption("Upload a CSV containing **pregame** forecasts, with columns: player_id, week, position, "
               "projection_if_playing, probability_appear. Weeks without a scheduled game are omitted.")
    uploaded = st.file_uploader("Multi-week forecast CSV", type="csv")
    reference = report(f"validation_predictions_{scoring}.csv")
    if reference is None:
        no_file("Run `python -m src.modeling` first to create 2024 calibration residuals.")
    elif uploaded is not None:
        forecast = pd.read_csv(uploaded)
        required = {"player_id", "week", "position", "projection_if_playing", "probability_appear"}
        if not required.issubset(forecast):
            st.error(f"CSV is missing: {sorted(required-set(forecast))}")
        else:
            players = sorted(forecast.player_id.astype(str).unique())
            c1, c2 = st.columns(2)
            giving = c1.selectbox("Give away", players)
            receiving = c2.selectbox("Receive", players, index=min(1, len(players)-1))
            start = int(forecast.week.min())
            origin_week = st.number_input("Trade begins week", min_value=1, max_value=18, value=start)
            max_horizon = 19-int(origin_week)
            horizon = st.number_input("Weeks", min_value=1, max_value=max_horizon, value=min(3, max_horizon))
            mode = st.radio("Residual model", ["block", "independent"], horizontal=True)
            if st.button("Simulate trade", type="primary"):
                try:
                    result = simulate_trade(forecast, load_residual_library(reference),
                                            give_player_id=giving, receive_player_id=receiving,
                                            origin_week=int(origin_week), horizon=int(horizon),
                                            mode=mode, simulations=3000)
                    a, b, c = st.columns(3)
                    a.metric("Chance receiving side outscores giving side", f"{100 * result['probability_receiving_outscores_giving']:.1f}%")
                    b.metric("Expected point advantage", f"{result['expected_advantage']:+.1f}")
                    c.metric("90% interval of advantage", f"[{result['advantage_90_lower']:.1f}, {result['advantage_90_upper']:.1f}]")
                    if mode == "block" and not result["both_used_consecutive_error_blocks"]:
                        st.warning("Not enough consecutive calibration games: at least one side used independent errors instead.")
                    st.caption("These are simulated probabilities, not yet validated odds for a specific trade. "
                               "League roster composition and replacement value are omitted.")
                except (ValueError, KeyError) as exc:
                    st.error(str(exc))
