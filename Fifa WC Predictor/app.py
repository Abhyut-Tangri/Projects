"""
FIFA World Cup 2026 — Match Outcome Predictor
Streamlit application: prediction, team stats, WC 2026 simulation, model metrics.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_pipeline import (
    FEATURE_COLS,
    MODELS_DIR,
    EloSystem,
    build_features,
    compute_team_stats,
    get_h2h_record,
    load_data,
)
from model import (
    LABEL_NAMES,
    load_model,
    predict_match,
    save_model,
    train_model,
)
from wc_2026_predictions import (
    ALL_WC_TEAMS,
    WC2026_GROUPS,
    run_monte_carlo,
    run_single_tournament,
)

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Page config & CSS
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="FIFA WC 2026 Predictor",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    /* Main background */
    .main { background-color: #0e1117; }

    /* Card-style containers */
    .metric-card {
        background: linear-gradient(135deg, #1a1d2e 0%, #16213e 100%);
        border: 1px solid #2d3561;
        border-radius: 12px;
        padding: 18px 22px;
        text-align: center;
        margin: 4px;
    }
    .metric-card h2 { color: #e2b714; margin: 4px 0; font-size: 2rem; }
    .metric-card p  { color: #a8b2d8; margin: 0; font-size: 0.85rem; }

    /* Outcome banners */
    .outcome-home { background: linear-gradient(90deg,#1a6b3c,#145232); border-left: 5px solid #2ecc71; border-radius: 8px; padding: 14px 20px; color: #fff; }
    .outcome-draw { background: linear-gradient(90deg,#5a4a1a,#3d3214); border-left: 5px solid #f1c40f; border-radius: 8px; padding: 14px 20px; color: #fff; }
    .outcome-away { background: linear-gradient(90deg,#1a3a6b,#0d2448); border-left: 5px solid #3498db; border-radius: 8px; padding: 14px 20px; color: #fff; }

    /* Section headers */
    .section-header {
        font-size: 1.1rem; font-weight: 700; color: #e2b714;
        border-bottom: 2px solid #2d3561; padding-bottom: 6px; margin-bottom: 14px;
    }

    /* Probability bar */
    .prob-row { display: flex; align-items: center; margin: 6px 0; }
    .prob-label { width: 110px; color: #a8b2d8; font-size: 0.85rem; }
    .prob-bar-bg { flex: 1; background: #1e2130; border-radius: 6px; height: 22px; overflow: hidden; }
    .prob-bar-fill { height: 100%; border-radius: 6px; display: flex; align-items: center; justify-content: flex-end; padding-right: 8px; font-size: 0.8rem; font-weight: 700; color: #fff; }

    /* Form badges */
    .badge-W { background:#1e6b3c; color:#2ecc71; border-radius:4px; padding:2px 7px; font-weight:700; font-size:0.8rem; margin:2px; }
    .badge-D { background:#5a4a00; color:#f1c40f; border-radius:4px; padding:2px 7px; font-weight:700; font-size:0.8rem; margin:2px; }
    .badge-L { background:#6b1e1e; color:#e74c3c; border-radius:4px; padding:2px 7px; font-weight:700; font-size:0.8rem; margin:2px; }

    div[data-testid="stSelectbox"] label { color: #a8b2d8 !important; }
    div[data-testid="stButton"] button { border-radius: 8px; font-weight: 600; }
    .stTabs [data-baseweb="tab"] { color: #a8b2d8; font-weight: 600; }
    .stTabs [aria-selected="true"] { color: #e2b714 !important; border-bottom-color: #e2b714 !important; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached data / model loading
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner="Loading historical match data …")
def _load_raw_data() -> pd.DataFrame:
    return load_data()


@st.cache_data(show_spinner="Building features & Elo ratings …")
def _build_feature_data(raw_hash: int) -> tuple:
    df = _load_raw_data()
    feat_df, elo = build_features(df, start_year=2000)
    team_stats = compute_team_stats(feat_df, elo)
    return feat_df, elo, team_stats


@st.cache_resource(show_spinner="Loading model …")
def _load_cached_model():
    return load_model()


def _get_raw_hash(df: pd.DataFrame) -> int:
    return len(df)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------


def render_sidebar(model_trained: bool) -> None:
    with st.sidebar:
        st.image("https://upload.wikimedia.org/wikipedia/en/thumb/e/e3/"
                 "2026_FIFA_World_Cup_emblem.svg/220px-2026_FIFA_World_Cup_emblem.svg.png",
                 width=140)
        st.title("⚽ WC 2026 Predictor")
        st.caption("Powered by XGBoost + Elo Ratings")

        st.divider()
        if model_trained:
            st.success("Model ready", icon="✅")
        else:
            st.warning("Model not trained yet", icon="⚠️")

        st.divider()
        st.markdown("**About**")
        st.caption(
            "Uses historical international football data to compute dynamic "
            "Elo ratings and train a gradient-boosting classifier that predicts "
            "Home Win / Draw / Away Win probabilities."
        )
        st.caption("Data: [martj42/international_results](https://github.com/martj42/international_results)")


# ---------------------------------------------------------------------------
# Tab 1: Match Predictor
# ---------------------------------------------------------------------------


def render_predictor(model, elo: EloSystem, feat_df: pd.DataFrame, team_stats: Dict) -> None:
    st.header("Match Outcome Predictor")

    all_teams = sorted(elo.ratings.keys())
    default_home = all_teams.index("Brazil") if "Brazil" in all_teams else 0
    default_away = all_teams.index("Argentina") if "Argentina" in all_teams else 1

    col1, col_vs, col2 = st.columns([5, 1, 5])
    with col1:
        home_team = st.selectbox("🏠 Home Team", all_teams, index=default_home, key="home_sel")
    with col_vs:
        st.markdown("<br><h2 style='text-align:center;color:#e2b714'>VS</h2>", unsafe_allow_html=True)
    with col2:
        away_options = [t for t in all_teams if t != home_team]
        away_idx = away_options.index("Argentina") if "Argentina" in away_options else 0
        away_team = st.selectbox("✈️ Away Team", away_options, index=away_idx, key="away_sel")

    neutral = st.checkbox("Neutral venue (World Cup / Tournament)", value=True)
    st.divider()

    if model is None:
        st.warning("Please train the model first (see the **Model Performance** tab).")
        return

    h_stats = team_stats.get(home_team, {"win_rate": 0.5, "goal_diff": 0.0})
    a_stats = team_stats.get(away_team, {"win_rate": 0.5, "goal_diff": 0.0})
    h2h_df = get_h2h_record(feat_df, home_team, away_team)
    h2h_wr = _compute_h2h_wr(h2h_df, home_team)

    probs = predict_match(
        model,
        elo.get(home_team), elo.get(away_team),
        neutral,
        h_stats["win_rate"], a_stats["win_rate"],
        h_stats["goal_diff"], a_stats["goal_diff"],
        h2h_wr,
    )

    predicted = max(probs, key=probs.get)
    label_map = {"home_win": f"🏠 {home_team} Win", "draw": "🤝 Draw", "away_win": f"✈️ {away_team} Win"}
    css_map = {"home_win": "outcome-home", "draw": "outcome-draw", "away_win": "outcome-away"}

    st.markdown(
        f'<div class="{css_map[predicted]}"><h3>{label_map[predicted]}</h3>'
        f'<p style="margin:0;color:#ccc">Most likely outcome based on model prediction</p></div>',
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)

    # Probability bars + donut chart
    left, right = st.columns([1, 1])
    with left:
        st.markdown('<p class="section-header">Prediction Probabilities</p>', unsafe_allow_html=True)
        outcomes = [
            (f"🏠 {home_team} Win", probs["home_win"], "#2ecc71"),
            ("🤝 Draw", probs["draw"], "#f1c40f"),
            (f"✈️ {away_team} Win", probs["away_win"], "#3498db"),
        ]
        for label, p, color in outcomes:
            pct = p * 100
            st.markdown(
                f"""
                <div class="prob-row">
                  <span class="prob-label">{label}</span>
                  <div class="prob-bar-bg">
                    <div class="prob-bar-fill" style="width:{pct:.1f}%;background:{color}">
                      {pct:.1f}%
                    </div>
                  </div>
                </div>""",
                unsafe_allow_html=True,
            )

    with right:
        fig = go.Figure(go.Pie(
            labels=[f"{home_team} Win", "Draw", f"{away_team} Win"],
            values=[probs["home_win"], probs["draw"], probs["away_win"]],
            marker_colors=["#2ecc71", "#f1c40f", "#3498db"],
            hole=0.55,
            textinfo="label+percent",
            textfont_size=12,
        ))
        fig.update_layout(
            height=260, margin=dict(t=10, b=10, l=10, r=10),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(font_color="#a8b2d8"),
            showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # Team cards
    c1, c2 = st.columns(2)
    _render_team_card(c1, home_team, elo, team_stats, feat_df, label="Home")
    _render_team_card(c2, away_team, elo, team_stats, feat_df, label="Away")

    # H2H
    if not h2h_df.empty:
        st.divider()
        st.markdown('<p class="section-header">Head-to-Head History</p>', unsafe_allow_html=True)
        display = h2h_df.copy()
        display["Score"] = display["home_score"].astype(str) + " – " + display["away_score"].astype(str)
        display["date"] = display["date"].dt.strftime("%Y-%m-%d")
        st.dataframe(
            display[["date", "home_team", "Score", "away_team", "tournament"]].rename(
                columns={"date": "Date", "home_team": "Home", "away_team": "Away", "tournament": "Tournament"}
            ),
            hide_index=True, use_container_width=True,
        )


def _compute_h2h_wr(h2h_df: pd.DataFrame, home_team: str) -> float:
    if h2h_df.empty:
        return 0.5
    pts = []
    for row in h2h_df.itertuples(index=False):
        gd = (row.home_score - row.away_score) if row.home_team == home_team else (row.away_score - row.home_score)
        pts.append(1.0 if gd > 0 else (0.5 if gd == 0 else 0.0))
    return float(np.mean(pts))


def _render_team_card(
    container, team: str, elo: EloSystem, team_stats: Dict, feat_df: pd.DataFrame, label: str
) -> None:
    with container:
        st.markdown(f'<p class="section-header">{label}: {team}</p>', unsafe_allow_html=True)
        rank_df = elo.ranked_table()
        rank = rank_df[rank_df["team"] == team].index[0] + 1 if team in rank_df["team"].values else "N/A"
        rating = elo.get(team)
        stats = team_stats.get(team, {"win_rate": 0.5, "goal_diff": 0.0})

        m1, m2, m3 = st.columns(3)
        m1.metric("Elo Rating", f"{rating:.0f}")
        m2.metric("Global Rank", f"#{rank}")
        m3.metric("Recent Form", f"{stats['win_rate']*100:.0f}%")

        mask = (feat_df["home_team"] == team) | (feat_df["away_team"] == team)
        recent = feat_df[mask].tail(5)
        if not recent.empty:
            badges = []
            for row in recent.itertuples(index=False):
                gd = (row.home_score - row.away_score) if row.home_team == team else (row.away_score - row.home_score)
                letter = "W" if gd > 0 else ("D" if gd == 0 else "L")
                opp = row.away_team if row.home_team == team else row.home_team
                badges.append(f'<span class="badge-{letter}" title="{letter} vs {opp}">{letter}</span>')
            st.markdown("Last 5: " + "".join(badges), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Tab 2: WC 2026 Predictions
# ---------------------------------------------------------------------------


def render_wc_predictions(model, elo: EloSystem, team_stats: Dict) -> None:
    st.header("FIFA World Cup 2026 — Full Tournament Prediction")

    if model is None:
        st.warning("Train the model first.")
        return

    col1, col2 = st.columns([3, 1])
    with col2:
        n_sims = st.selectbox("Monte Carlo simulations", [500, 1000, 2000], index=1)
        run_mc = st.button("🔄 Run Simulation", type="primary", use_container_width=True)

    tab_gs, tab_ko, tab_mc = st.tabs(["📊 Group Stage", "🏆 Knockout Bracket", "🎲 Monte Carlo Odds"])

    with tab_gs:
        st.subheader("Group Stage — Most Likely Standings")
        _render_group_stage(model, elo, team_stats, seed=42)

    with tab_ko:
        st.subheader("Predicted Knockout Bracket")
        _render_knockout_bracket(model, elo, team_stats, seed=42)

    with tab_mc:
        st.subheader(f"Championship Odds ({n_sims} Simulations)")
        if run_mc or "mc_results" in st.session_state:
            if run_mc:
                log_path = Path("results") / "simulation_log.txt"
                with st.spinner(f"Running {n_sims} tournament simulations …"):
                    mc_df = run_monte_carlo(model, elo, team_stats, n=n_sims, log_path=log_path)
                st.session_state["mc_results"] = mc_df
                st.success(f"Results saved to `{log_path}`", icon="💾")
            mc_df = st.session_state["mc_results"]
            _render_mc_odds(mc_df)
        else:
            st.info("Click **Run Simulation** to compute championship odds via Monte Carlo.")


@st.cache_data(show_spinner="Simulating group stage …", ttl=3600)
def _cached_single_tournament(_model_path_mtime: float, seed: int) -> Dict:
    from data_pipeline import load_data, build_features, compute_team_stats
    from model import load_model
    model, _ = load_model()
    raw = load_data()
    feat_df, elo = build_features(raw, start_year=2000)
    team_stats = compute_team_stats(feat_df, elo)
    return run_single_tournament(model, elo, team_stats, seed=seed)


def _render_group_stage(model, elo, team_stats, seed: int) -> None:
    result = run_single_tournament(model, elo, team_stats, seed=seed)
    group_results = result["group_results"]
    group_ids = sorted(group_results.keys())
    cols_per_row = 3

    for row_start in range(0, len(group_ids), cols_per_row):
        cols = st.columns(cols_per_row)
        for col_idx, gid in enumerate(group_ids[row_start: row_start + cols_per_row]):
            with cols[col_idx]:
                st.markdown(f"**Group {gid}**")
                rows = [r.as_dict() for r in group_results[gid]["standings"]]
                gdf = pd.DataFrame(rows)
                # Highlight top 2
                def highlight(row):
                    if row.name < 2:
                        return ["background-color: #1a3a1a"] * len(row)
                    elif row.name == 2:
                        return ["background-color: #2a2a10"] * len(row)
                    return [""] * len(row)

                st.dataframe(
                    gdf.style.apply(highlight, axis=1),
                    hide_index=True, height=185,
                )


def _render_knockout_bracket(model, elo, team_stats, seed: int) -> None:
    result = run_single_tournament(model, elo, team_stats, seed=seed)

    rounds = [
        ("Round of 32", result["r32"]),
        ("Round of 16", result["r16"]),
        ("Quarterfinals", result["qf"]),
        ("Semifinals", result["sf"]),
        ("Final", result["final"]),
    ]

    for round_name, matches in rounds:
        st.markdown(f"#### {round_name}")
        cols = st.columns(min(len(matches), 4))
        for idx, m in enumerate(matches):
            with cols[idx % len(cols)]:
                winner_color = "#2ecc71" if m["winner"] == m["home"] else "#3498db"
                p = m["probs"]
                pct_h = p["home_win"] * 100
                pct_a = p["away_win"] * 100
                st.markdown(
                    f"""
                    <div style="background:#1a1d2e;border-radius:8px;padding:10px;margin:4px;border:1px solid #2d3561">
                      <div style="font-size:0.8rem;color:#a8b2d8;margin-bottom:4px">{round_name}</div>
                      <div style="font-weight:700;{'color:#2ecc71' if m['winner']==m['home'] else 'color:#fff'}">{m['home']}</div>
                      <div style="font-size:0.75rem;color:#888">{pct_h:.0f}% vs {pct_a:.0f}%</div>
                      <div style="font-weight:700;{'color:#3498db' if m['winner']==m['away'] else 'color:#fff'}">{m['away']}</div>
                      <div style="margin-top:6px;font-size:0.8rem;color:{winner_color};font-weight:700">
                        ✓ {m['winner']}
                      </div>
                    </div>""",
                    unsafe_allow_html=True,
                )
        st.divider()

    champion = result["champion"]
    runner_up = result["runner_up"]
    st.markdown(
        f"""
        <div style="background:linear-gradient(135deg,#b8860b,#8b6914);border-radius:12px;
                    padding:24px;text-align:center;margin:12px 0">
          <h2 style="color:#fff;margin:0">🏆 Predicted Champion</h2>
          <h1 style="color:#fff;font-size:2.5rem;margin:8px 0">{champion}</h1>
          <p style="color:#ffe58a;margin:0">Runner-up: {runner_up}</p>
        </div>""",
        unsafe_allow_html=True,
    )


def _render_mc_odds(mc_df: pd.DataFrame) -> None:
    top10 = mc_df.head(15)

    fig = px.bar(
        top10,
        x="Champion %",
        y="Team",
        orientation="h",
        color="Champion %",
        color_continuous_scale=[[0, "#1a3a6b"], [0.5, "#e2b714"], [1, "#2ecc71"]],
        text="Champion %",
        title="Top 15 Teams by Championship Probability",
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(
        height=480,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(autorange="reversed", tickfont=dict(color="#a8b2d8")),
        xaxis=dict(tickfont=dict(color="#a8b2d8")),
        font_color="#a8b2d8",
        coloraxis_showscale=False,
        margin=dict(l=120, r=60, t=50, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Full Championship Odds Table")
    display_cols = ["Team", "Group Qualify %", "Round of 16 %", "Quarterfinal %",
                    "Semifinal %", "Final %", "Champion %"]
    st.dataframe(mc_df[display_cols], hide_index=True, use_container_width=True, height=450)


# ---------------------------------------------------------------------------
# Tab 3: Team Analysis
# ---------------------------------------------------------------------------


def render_team_analysis(elo: EloSystem, feat_df: pd.DataFrame, team_stats: Dict) -> None:
    st.header("Team Analysis")

    all_teams = sorted(elo.ratings.keys())
    team = st.selectbox("Select Team", all_teams,
                        index=all_teams.index("Brazil") if "Brazil" in all_teams else 0)

    st.divider()
    rank_df = elo.ranked_table()
    rank = rank_df[rank_df["team"] == team].index[0] + 1 if team in rank_df["team"].values else "N/A"
    stats = team_stats.get(team, {"win_rate": 0.5, "goal_diff": 0.0})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Elo Rating", f"{elo.get(team):.0f}")
    c2.metric("World Rank", f"#{rank}")
    c3.metric("Recent Win Rate", f"{stats['win_rate']*100:.0f}%")
    c4.metric("Avg Goal Diff", f"{stats['goal_diff']:+.2f}")

    st.divider()

    # Elo trend
    mask = (feat_df["home_team"] == team) | (feat_df["away_team"] == team)
    team_matches = feat_df[mask].copy()
    if not team_matches.empty:
        team_matches["team_elo"] = team_matches.apply(
            lambda r: r["home_elo"] if r["home_team"] == team else r["away_elo"], axis=1
        )
        team_matches["opponent"] = team_matches.apply(
            lambda r: r["away_team"] if r["home_team"] == team else r["home_team"], axis=1
        )

        col_trend, col_form = st.columns([3, 1])

        with col_trend:
            st.markdown('<p class="section-header">Elo Rating Over Time</p>', unsafe_allow_html=True)
            fig = px.line(
                team_matches.tail(100),
                x="date", y="team_elo",
                title=f"{team} — Elo Rating (last 100 matches)",
                line_shape="spline",
            )
            fig.update_traces(line_color="#e2b714", line_width=2)
            fig.update_layout(
                height=320,
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(showgrid=True, gridcolor="#2d3561", tickfont=dict(color="#a8b2d8")),
                yaxis=dict(showgrid=True, gridcolor="#2d3561", tickfont=dict(color="#a8b2d8")),
                font_color="#a8b2d8",
                margin=dict(t=40, b=20),
                title_font_color="#e2b714",
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_form:
            st.markdown('<p class="section-header">Last 10 Results</p>', unsafe_allow_html=True)
            recent10 = team_matches.tail(10)
            for row in recent10.itertuples(index=False):
                gd = (row.home_score - row.away_score) if row.home_team == team else (row.away_score - row.home_score)
                letter = "W" if gd > 0 else ("D" if gd == 0 else "L")
                opp = row.away_team if row.home_team == team else row.home_team
                hs, as_ = (row.home_score, row.away_score) if row.home_team == team else (row.away_score, row.home_score)
                color = {"W": "#2ecc71", "D": "#f1c40f", "L": "#e74c3c"}[letter]
                st.markdown(
                    f'<div style="margin:3px 0;font-size:0.82rem">'
                    f'<span style="color:{color};font-weight:700">{letter}</span> '
                    f'<span style="color:#ccc">{hs}–{as_}</span> '
                    f'<span style="color:#888">vs {opp}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    # Elo rank radar vs WC opponents
    if team in ALL_WC_TEAMS:
        st.divider()
        st.markdown('<p class="section-header">Rating vs Group Opponents</p>', unsafe_allow_html=True)
        for gid, members in WC2026_GROUPS.items():
            if team in members:
                opponents = [t for t in members if t != team]
                labels = [team] + opponents
                values = [elo.get(t) for t in labels]
                fig = go.Figure(go.Bar(
                    x=labels, y=values,
                    marker_color=["#e2b714" if t == team else "#3498db" for t in labels],
                    text=[f"{v:.0f}" for v in values],
                    textposition="outside",
                ))
                fig.update_layout(
                    title=f"Group {gid} Elo Ratings",
                    height=280,
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    yaxis=dict(showgrid=True, gridcolor="#2d3561", tickfont=dict(color="#a8b2d8")),
                    xaxis=dict(tickfont=dict(color="#a8b2d8")),
                    font_color="#a8b2d8",
                    margin=dict(t=40, b=20),
                    title_font_color="#e2b714",
                )
                st.plotly_chart(fig, use_container_width=True)
                break


# ---------------------------------------------------------------------------
# Tab 4: Model Performance
# ---------------------------------------------------------------------------


def render_model_performance() -> None:
    st.header("Model Performance & Training")

    model, metrics = _load_cached_model()

    col_train, col_info = st.columns([1, 2])
    with col_train:
        if st.button("🚀 Train / Retrain Model", type="primary", use_container_width=True):
            _run_training()
            st.cache_resource.clear()
            st.rerun()

        st.caption(
            "Training downloads data (~45k matches), computes Elo ratings, "
            "engineers features, and tunes XGBoost via RandomizedSearchCV "
            "(25 iterations, 3-fold CV). Takes ~2–5 minutes."
        )

    if metrics:
        with col_info:
            a, b, c = st.columns(3)
            a.metric("Accuracy", f"{metrics['accuracy']*100:.1f}%")
            b.metric("F1-Macro", f"{metrics['f1_macro']:.3f}")
            c.metric("Test Set Size", f"{metrics['test_size']:,}")

        st.divider()

        col_cm, col_fi = st.columns(2)

        with col_cm:
            st.markdown('<p class="section-header">Confusion Matrix</p>', unsafe_allow_html=True)
            cm = np.array(metrics["confusion_matrix"])
            fig = px.imshow(
                cm,
                labels=dict(x="Predicted", y="Actual", color="Count"),
                x=LABEL_NAMES, y=LABEL_NAMES,
                color_continuous_scale="Blues",
                text_auto=True,
            )
            fig.update_layout(
                height=320,
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#a8b2d8",
                margin=dict(t=30, b=20),
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_fi:
            st.markdown('<p class="section-header">Feature Importances</p>', unsafe_allow_html=True)
            fi = metrics.get("feature_importances", {})
            fi_df = pd.DataFrame(fi.items(), columns=["Feature", "Importance"]).sort_values("Importance")
            fig = px.bar(
                fi_df, x="Importance", y="Feature", orientation="h",
                color="Importance", color_continuous_scale="Viridis",
            )
            fig.update_layout(
                height=320,
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                yaxis=dict(tickfont=dict(color="#a8b2d8")),
                xaxis=dict(tickfont=dict(color="#a8b2d8")),
                font_color="#a8b2d8",
                coloraxis_showscale=False,
                margin=dict(t=10, b=20, l=120),
            )
            st.plotly_chart(fig, use_container_width=True)

        st.divider()
        st.markdown('<p class="section-header">Per-Class Metrics</p>', unsafe_allow_html=True)
        cr = metrics.get("classification_report", {})
        rows = []
        for label in LABEL_NAMES:
            if label in cr:
                rows.append({
                    "Class": label,
                    "Precision": f"{cr[label]['precision']:.3f}",
                    "Recall": f"{cr[label]['recall']:.3f}",
                    "F1-Score": f"{cr[label]['f1-score']:.3f}",
                    "Support": int(cr[label]["support"]),
                })
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

        with st.expander("Best Hyperparameters"):
            st.json(metrics.get("best_params", {}))
    else:
        st.info("No trained model found. Click **Train / Retrain Model** to get started.")


def _run_training() -> None:
    progress = st.progress(0, "Loading data …")
    raw = load_data()
    progress.progress(20, "Building features …")
    feat_df, elo = build_features(raw, start_year=2000)
    elo.save()
    progress.progress(60, "Training model …")
    model, metrics = train_model(feat_df, n_iter=25)
    progress.progress(90, "Saving …")
    save_model(model, metrics)
    progress.progress(100, "Done!")
    st.success(f"Training complete — accuracy={metrics['accuracy']*100:.1f}%  F1={metrics['f1_macro']:.3f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    raw_df = _load_raw_data()
    feat_df, elo, team_stats = _build_feature_data(_get_raw_hash(raw_df))
    model, metrics = _load_cached_model()

    render_sidebar(model is not None)

    tab_pred, tab_wc, tab_team, tab_model = st.tabs([
        "⚽ Match Predictor",
        "🏆 WC 2026 Predictions",
        "📈 Team Analysis",
        "🔬 Model Performance",
    ])

    with tab_pred:
        render_predictor(model, elo, feat_df, team_stats)

    with tab_wc:
        render_wc_predictions(model, elo, team_stats)

    with tab_team:
        render_team_analysis(elo, feat_df, team_stats)

    with tab_model:
        render_model_performance()


if __name__ == "__main__":
    main()
