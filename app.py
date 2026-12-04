"""
World Cup 2026 Prediction Dashboard

Run locally:
    pip install -r requirements.txt
    streamlit run app.py

Share online (free): push to GitHub, deploy at https://share.streamlit.io
See README.md section "Web dashboard".
"""

from __future__ import annotations

import html
import json
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from world_cup_model.config import (
    ELO_CSV,
    ELO_PRIOR_STRENGTH,
    GROUPS_2026,
    HOST_COUNTRIES,
    KELLY_FRACTION_DIVISOR,
    N_SIMULATIONS,
    OUTPUT_DIR,
    RESULTS_CSV,
    SAMPLE_OUTRIGHT_ODDS,
)
from world_cup_model.data.clean import build_clean_dataset
from world_cup_model.evaluation.market import (
    has_odds_api_key,
    run_outright_benchmark,
)
from world_cup_model.features.ratings import (
    build_feature_matrix,
    current_team_elos,
    elo_to_prior,
    load_elo_data,
)
from world_cup_model.model.dixon_coles import fit_model, predict_match_probabilities
from world_cup_model.simulation.tournament import run_tournament

ROOT = Path(__file__).resolve().parent
WIN_PROBS_PATH = ROOT / "world_cup_model" / "outputs" / "win_probs.json"


# ---------------------------------------------------------------------------
# Cached model run
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_saved_results() -> dict | None:
    if WIN_PROBS_PATH.exists():
        return json.loads(WIN_PROBS_PATH.read_text(encoding="utf-8"))
    return None


@st.cache_data(show_spinner="Loading match data and Elo ratings…")
def load_training_data(results_path: str, elo_path: str | None) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    df = build_clean_dataset(results_path, decay_rate=0.002, min_date="2018-01-01")
    elo_df = None
    if elo_path and os.path.exists(elo_path):
        elo_df = load_elo_data(elo_path)
        df = build_feature_matrix(df, elo_df)
    return df, elo_df


@st.cache_data(show_spinner="Fitting Dixon-Coles model…")
def fit_ratings(
    elo_strength: float,
    results_path: str,
    elo_path: str | None,
):
    """Fit only (cached) — used for match predictor without re-simulating."""
    df, elo_df = load_training_data(results_path, elo_path)
    teams = sorted(set(df["home_team"]) | set(df["away_team"]))
    elo_priors = elo_to_prior(current_team_elos(elo_df, teams)) if elo_df is not None else None
    return fit_model(df, elo_priors=elo_priors, elo_prior_strength=elo_strength)


@st.cache_data(show_spinner="Fitting Dixon-Coles model and simulating tournaments…")
def run_pipeline(
    n_sims: int,
    elo_strength: float,
    results_path: str,
    elo_path: str | None,
) -> dict:
    params = fit_ratings(elo_strength, results_path, elo_path)
    df, _ = load_training_data(results_path, elo_path)
    sim_out = run_tournament(params, GROUPS_2026, n_sims=n_sims)
    return {
        "params": params,
        "sim_out": sim_out,
        "n_matches": len(df),
        "weight_sum": float(df["weight"].sum()),
        "converged": params.converged,
        "home_adv": params.home_adv,
        "rho": params.rho,
    }



def sim_to_dataframe(sim_out: dict, metric: str = "win_probs") -> pd.DataFrame:
    data = sim_out[metric]
    df = pd.DataFrame({"team": list(data.keys()), "probability": list(data.values())})
    return df.sort_values("probability", ascending=False).reset_index(drop=True)


@st.cache_data(show_spinner="Comparing model to market odds…", ttl=300)
def load_market_benchmark(
    win_probs: dict[str, float],
    use_live: bool,
    odds_path: str,
) -> dict:
    return run_outright_benchmark(
        win_probs,
        odds_path=odds_path,
        use_live=use_live,
    )


# ---------------------------------------------------------------------------
# Visual system: "chalk on turf"
# ---------------------------------------------------------------------------
TURF = "#123A2B"
TURF_DEEP = "#0C2A1F"
TURF_LINE = "#2C5443"
CHALK = "#ECEFE4"
CHALK_DIM = "#9DB0A2"
KIT_YELLOW = "#F2C230"
CARD_RED = "#E0533D"

STYLE = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wght@400;500;600;700&family=Big+Shoulders+Display:wght@600;700;800&display=swap');

:root {{
  --turf: {TURF}; --turf-deep: {TURF_DEEP}; --turf-line: {TURF_LINE};
  --chalk: {CHALK}; --chalk-dim: {CHALK_DIM};
  --kit: {KIT_YELLOW}; --card: {CARD_RED};
  --display: 'Big Shoulders Display', 'Arial Narrow', sans-serif;
}}

[data-testid="stAppViewContainer"] {{ background: var(--turf); }}
.block-container {{ padding-top: 2.5rem; max-width: 1180px; }}
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li {{ font-variant-numeric: tabular-nums; }}

h1, h2, h3 {{ font-family: var(--display) !important; letter-spacing: .005em; }}

/* Tabs: chalk underline, yellow for the active one */
[data-testid="stTabs"] [data-baseweb="tab-list"] {{ gap: 1.75rem; border-bottom: 2px solid var(--turf-line); }}
[data-testid="stTabs"] [data-baseweb="tab"] {{ padding: .6rem 0; }}
[data-testid="stTabs"] [data-baseweb="tab"] p {{ font-family: var(--display); font-size: 1.3rem; font-weight: 700; color: var(--chalk-dim); }}
[data-testid="stTabs"] [aria-selected="true"] p {{ color: var(--chalk); }}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{ background: var(--kit); height: 3px; }}
[data-testid="stTabs"] [data-baseweb="tab-border"] {{ display: none; }}

[data-testid="stMetricValue"] {{ font-family: var(--display); font-size: 2.1rem; font-weight: 700; }}
[data-testid="stMetricLabel"] p {{ color: var(--chalk-dim); }}

[data-testid="stSidebar"] h2 {{ font-size: 1.7rem; }}
:focus-visible {{ outline: 2px solid var(--kit) !important; outline-offset: 2px; }}

/* ---------- Title ladder (hero) ---------- */
.wc-head {{ margin-bottom: 1.75rem; max-width: 62ch; }}
.wc-head h1 {{ font-size: clamp(2.6rem, 5vw, 4rem); line-height: .95; margin: 0 0 .6rem; padding: 0; font-weight: 800; }}
.wc-head p {{ color: var(--chalk-dim); font-size: 1.02rem; line-height: 1.5; margin: 0; }}

[data-testid="stMarkdownContainer"] > ol.ladder {{ list-style: none; margin: 0 0 1rem; padding: 0; width: 100%; }}
.ladder li {{
  display: grid; grid-template-columns: 2.2rem minmax(9rem, 24rem) 1fr 5.2rem;
  align-items: baseline; column-gap: 1rem;
  border-bottom: 1px solid var(--turf-line); padding: .35rem 0 .3rem;
}}
.ladder .rank {{ color: var(--chalk-dim); font-variant-numeric: tabular-nums; font-size: .9rem; }}
.ladder .team {{
  font-family: var(--display); font-weight: 700; line-height: 1; color: var(--chalk);
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}}
.ladder .track {{ align-self: center; height: 4px; background: rgba(236,239,228,.08); position: relative; }}
.ladder .fill {{ position: absolute; inset: 0 auto 0 0; background: var(--chalk); }}
.ladder .pct {{
  font-family: var(--display); font-weight: 700; font-size: 1.45rem; text-align: right;
  font-variant-numeric: tabular-nums; color: var(--chalk);
}}
.ladder li.lead .team, .ladder li.lead .pct {{ color: var(--kit); }}
.ladder li.lead .fill {{ background: var(--kit); }}
.ladder.compact li {{ grid-template-columns: 1.6rem 1fr 4rem; }}
.ladder.compact .track {{ display: none; }}
.ladder.compact .team {{ font-size: 1.35rem; }}
.ladder.compact .pct {{ font-size: 1.2rem; }}
.ladder-note {{ color: var(--chalk-dim); font-size: .9rem; margin: .25rem 0 2rem; }}

/* ---------- Group cards ---------- */
.groups {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 1rem; }}
.group {{ border: 1px solid var(--turf-line); background: var(--turf-deep); padding: .9rem 1rem 1rem; }}
.group h4 {{ font-family: var(--display); font-size: 1.5rem; font-weight: 800; margin: 0 0 .5rem; padding: 0; color: var(--chalk); }}
.group .row {{ display: grid; grid-template-columns: 1fr 3rem; align-items: center; gap: .5rem; padding: .3rem 0; }}
.group .name {{ font-size: .95rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.group .host {{ color: var(--chalk-dim); font-size: .8rem; margin-left: .35rem; }}
.group .val {{ text-align: right; font-variant-numeric: tabular-nums; font-weight: 600; }}
.group .bar {{ grid-column: 1 / -1; height: 3px; background: rgba(236,239,228,.08); margin-top: .15rem; }}
.group .bar span {{ display: block; height: 100%; background: var(--chalk-dim); }}
.group .row.top .bar span {{ background: var(--kit); }}

/* ---------- Match strip ---------- */
.match {{ margin-top: 1rem; }}
.scoreline {{ display: grid; grid-template-columns: 1fr auto 1fr; align-items: end; gap: 1.5rem; margin-bottom: 1.25rem; }}
.scoreline .side {{ font-family: var(--display); font-weight: 800; font-size: clamp(1.8rem, 4vw, 3rem); line-height: 1; }}
.scoreline .side.away {{ text-align: right; }}
.scoreline .xg {{ text-align: center; }}
.scoreline .xg b {{ display: block; font-family: var(--display); font-size: clamp(2.4rem, 5vw, 3.6rem); line-height: 1; font-weight: 800; font-variant-numeric: tabular-nums; }}
.scoreline .xg span {{ color: var(--chalk-dim); font-size: .85rem; }}
.strip {{ display: flex; height: 3.25rem; border: 1px solid var(--turf-line); }}
.strip div {{ display: flex; align-items: center; padding: 0 .8rem; font-family: var(--display); font-weight: 700; font-size: 1.4rem; min-width: 0; overflow: hidden; white-space: nowrap; transition: flex-basis .35s ease; }}
.strip .h {{ background: var(--chalk); color: var(--turf-deep); }}
.strip .d {{ background: var(--turf-line); color: var(--chalk); justify-content: center; }}
.strip .a {{ background: var(--kit); color: var(--turf-deep); justify-content: flex-end; }}
.strip-key {{ display: flex; justify-content: space-between; color: var(--chalk-dim); font-size: .88rem; margin-top: .45rem; }}

.prose {{ max-width: 68ch; line-height: 1.6; }}
.prose h3 {{ font-size: 1.6rem; margin-top: 1.6rem; }}
.prose ol li {{ margin-bottom: .45rem; }}

@media (max-width: 640px) {{
  .ladder li {{ grid-template-columns: 1.6rem 1fr 4rem; }}
  .ladder .track {{ display: none; }}
  .scoreline {{ grid-template-columns: 1fr; text-align: left; }}
  .scoreline .side.away, .scoreline .xg {{ text-align: left; }}
}}
@media (prefers-reduced-motion: reduce) {{ .strip div {{ transition: none; }} }}
</style>
"""


SHORT_NAMES = {
    "Democratic Republic of the Congo": "DR Congo",
    "Bosnia and Herzegovina": "Bosnia-Herzegovina",
}


def short_name(team: str) -> str:
    return SHORT_NAMES.get(team, team)


def pct(p: float, digits: int = 1) -> str:
    return f"{p * 100:.{digits}f}%"


def ladder_html(df: pd.DataFrame, n: int, scale_type: bool = True, compact: bool = False) -> str:
    """Ranked list; in the hero, each team's name is sized by its probability."""
    top = df.head(n)
    p_max = max(float(top["probability"].max()), 1e-9)
    rows = []
    for i, r in enumerate(top.itertuples(index=False)):
        share = float(r.probability) / p_max
        size = 1.15 + 2.85 * share if scale_type else 1.35  # rem
        cls = "lead" if i == 0 else ""
        rows.append(
            f'<li class="{cls}"><span class="rank">{i + 1}</span>'
            f'<span class="team" style="font-size:{size:.2f}rem" title="{html.escape(str(r.team))}">'
            f'{html.escape(short_name(str(r.team)))}</span>'
            f'<span class="track"><span class="fill" style="width:{share * 100:.1f}%"></span></span>'
            f'<span class="pct">{pct(r.probability)}</span></li>'
        )
    return f'<ol class="ladder{" compact" if compact else ""}">{"".join(rows)}</ol>'


def groups_html(sim_out: dict) -> str:
    cards = []
    adv = sim_out["group_advance"]
    for letter, teams in GROUPS_2026.items():
        best = max(teams, key=lambda t: adv.get(t, 0))
        rows = []
        for t in teams:
            p = adv.get(t, 0.0)
            host = '<span class="host">host</span>' if t in HOST_COUNTRIES else ""
            rows.append(
                f'<div class="row{" top" if t == best else ""}">'
                f'<span class="name" title="{html.escape(t)}">{html.escape(short_name(t))}{host}</span><span class="val">{p * 100:.0f}%</span>'
                f'<span class="bar"><span style="width:{p * 100:.1f}%"></span></span></div>'
            )
        cards.append(f'<section class="group"><h4>Group {letter}</h4>{"".join(rows)}</section>')
    return f'<div class="groups">{"".join(cards)}</div>'


def match_html(home: str, away: str, res: dict) -> str:
    ph, pd_, pa = res["p_home"], res["p_draw"], res["p_away"]

    def seg(cls: str, p: float) -> str:
        label = pct(p, 0) if p >= 0.07 else ""
        return f'<div class="{cls}" style="flex-basis:{p * 100:.2f}%">{label}</div>'

    return (
        '<div class="match">'
        '<div class="scoreline">'
        f'<div class="side">{html.escape(home)}</div>'
        f'<div class="xg"><b>{res["lambda_home"]:.2f}–{res["lambda_away"]:.2f}</b><span>expected goals</span></div>'
        f'<div class="side away">{html.escape(away)}</div>'
        "</div>"
        f'<div class="strip" role="img" aria-label="{html.escape(home)} win {pct(ph)}, draw {pct(pd_)}, {html.escape(away)} win {pct(pa)}">'
        f'{seg("h", ph)}{seg("d", pd_)}{seg("a", pa)}</div>'
        f'<div class="strip-key"><span>{html.escape(home)} win {pct(ph)}</span>'
        f'<span>Draw {pct(pd_)}</span><span>{html.escape(away)} win {pct(pa)}</span></div>'
        "</div>"
    )


def render_model_vs_market_chart(comparison: pd.DataFrame) -> None:
    """Grouped bars (matplotlib renders reliably on Streamlit Cloud)."""
    teams = comparison["team"].tolist()
    model_pct = comparison["model_prob"].to_numpy(dtype=float) * 100
    market_pct = comparison["market_prob"].to_numpy(dtype=float) * 100

    x = np.arange(len(teams))
    width = 0.38

    with plt.rc_context({
        "font.family": "sans-serif",
        "text.color": CHALK, "axes.labelcolor": CHALK_DIM,
        "xtick.color": CHALK, "ytick.color": CHALK_DIM,
        "axes.edgecolor": TURF_LINE,
    }):
        fig, ax = plt.subplots(figsize=(12, 4.2))
        fig.patch.set_alpha(0.0)
        ax.set_facecolor("none")
        ax.bar(x - width / 2, model_pct, width, label="Model", color=KIT_YELLOW)
        ax.bar(x + width / 2, market_pct, width, label="Market", color=CHALK_DIM)
        ax.set_ylabel("Win probability (%)")
        ax.set_xticks(x)
        ax.set_xticklabels(teams, rotation=40, ha="right")
        ax.set_xlim(-0.6, len(teams) - 0.4)
        ax.grid(axis="y", color=TURF_LINE, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="both", length=0)
        legend = ax.legend(loc="upper right", frameon=False)
        for text in legend.get_texts():
            text.set_color(CHALK)
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)


def format_benchmark_table(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ("model_prob", "market_prob", "edge", "kelly", "fractional_kelly"):
        if col in out.columns:
            out[col] = (out[col] * 100).round(2)
    out = out.rename(
        columns={
            "team": "Team",
            "model_prob": "Model (%)",
            "market_prob": "Market (%)",
            "edge": "Edge (pp)",
            "decimal_odds": "Decimal odds",
            "kelly": "Kelly (%)",
            "fractional_kelly": f"Frac. Kelly (÷{KELLY_FRACTION_DIVISOR:.0f}) (%)",
            "flagged": "Flagged",
        }
    )
    display_cols = [
        "Team", "Model (%)", "Market (%)", "Edge (pp)",
        "Decimal odds", "Kelly (%)", f"Frac. Kelly (÷{KELLY_FRACTION_DIVISOR:.0f}) (%)",
        "Flagged",
    ]
    return out[[c for c in display_cols if c in out.columns]]


def all_rounds_table(sim_out: dict) -> pd.DataFrame:
    stages = [
        ("group_advance", "Out of group"), ("r16_probs", "Round of 16"),
        ("qf_probs", "Quarters"), ("semi_probs", "Semis"),
        ("finalist_probs", "Final"), ("win_probs", "Champion"),
    ]
    teams = sorted(sim_out["win_probs"], key=lambda t: -sim_out["win_probs"][t])
    data = {"Team": teams}
    for key, label in stages:
        if key in sim_out:
            data[label] = [sim_out[key].get(t, 0.0) * 100 for t in teams]
    return pd.DataFrame(data)


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="World Cup 2026 Forecast",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(STYLE, unsafe_allow_html=True)

# --- Sidebar ---
with st.sidebar:
    st.header("Run the model")
    data_ok = os.path.exists(RESULTS_CSV)
    elo_ok = os.path.exists(ELO_CSV)
    st.caption(
        ("Match results loaded." if data_ok else "Match results missing.")
        + " "
        + ("Elo ratings loaded." if elo_ok else "Elo ratings missing.")
    )
    if not data_ok:
        st.warning(
            "Add `results.csv` to `world_cup_model/data_files/` to run the model. "
            "Saved results still show below."
        )

    n_sims = st.slider("Tournaments to simulate", 1_000, 100_000, min(N_SIMULATIONS, 20_000), 1_000)
    elo_strength = st.slider(
        "Elo prior strength", 0.0, 50.0, float(ELO_PRIOR_STRENGTH), 5.0,
        help="How strongly team ratings are pulled toward eloratings.net. 0 uses match results only.",
    )
    use_saved = st.checkbox("Show last saved results", value=True)
    run_clicked = st.button("Run model", type="primary", disabled=not data_ok, width="stretch")

    st.divider()
    st.markdown(
        "**How it works**\n\n"
        "1. Rate each team's attack and defence from weighted international results.\n"
        "2. Pull those ratings toward Elo so thin data doesn't mislead.\n"
        "3. Play the whole 2026 bracket thousands of times and count the outcomes."
    )

# --- Load results ---
sim_out: dict | None = None
meta: dict = {}

if run_clicked and data_ok:
    t0 = time.time()
    with st.spinner(f"Simulating {n_sims:,} tournaments…"):
        out = run_pipeline(n_sims, elo_strength, RESULTS_CSV, ELO_CSV if elo_ok else None)
    params = out["params"]
    sim_out = out["sim_out"]
    meta = {
        "elapsed": time.time() - t0,
        "converged": out["converged"],
        "home_adv": out["home_adv"],
        "rho": out["rho"],
        "n_matches": out["n_matches"],
        "n_sims": n_sims,
    }
    # Persist for next visit
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(WIN_PROBS_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {k: sim_out[k] for k in (
                "win_probs", "finalist_probs", "semi_probs",
                "qf_probs", "r16_probs", "group_advance",
            )},
            f,
            indent=2,
        )
    load_saved_results.clear()
    st.toast(f"Simulated {n_sims:,} tournaments in {meta['elapsed']:.1f}s. Results saved.")

elif use_saved:
    saved = load_saved_results()
    if saved:
        sim_out = saved
        meta["source"] = "saved"
    elif not data_ok:
        st.error("No saved results yet. Add the data files, then select **Run model**.")
        st.stop()

if sim_out is None:
    if data_ok:
        st.info("Select **Run model** in the sidebar, or turn on **Show last saved results**.")
    st.stop()

# --- Hero: title ladder ---
win_df = sim_to_dataframe(sim_out, "win_probs")
if meta.get("source") == "saved":
    provenance = "Showing the last saved run."
else:
    provenance = (
        f"This run: {meta['n_sims']:,} tournaments from {meta['n_matches']:,} matches, "
        f"home advantage {meta['home_adv']:.3f}, "
        f"fit {'converged' if meta['converged'] else 'did not converge'}."
    )

st.markdown(
    '<header class="wc-head"><h1>Who wins the 2026 World Cup?</h1>'
    "<p>Title chances for all 48 teams, from simulating the full group stage and knockout "
    f"bracket many times over. Name size follows the odds. {provenance}</p></header>",
    unsafe_allow_html=True,
)
st.markdown(ladder_html(win_df, 12), unsafe_allow_html=True)
top4 = win_df.head(4)["probability"].sum()
st.markdown(
    f'<p class="ladder-note">The top four hold {pct(top4)} of the title between them. '
    "Every other team is in the tables below.</p>",
    unsafe_allow_html=True,
)

# --- Tabs ---
tab_rounds, tab_groups, tab_match, tab_market, tab_about = st.tabs(
    ["Round by round", "Groups", "Match predictor", "Against the market", "Method"]
)

with tab_rounds:
    c1, c2, c3 = st.columns(3, gap="large")
    for col, (key, title) in zip(
        (c1, c2, c3),
        (("finalist_probs", "Reach the final"), ("semi_probs", "Reach the semis"),
         ("group_advance", "Get out of the group")),
    ):
        with col:
            st.subheader(title)
            st.markdown(
                ladder_html(sim_to_dataframe(sim_out, key), 10, scale_type=False, compact=True),
                unsafe_allow_html=True,
            )

    st.subheader("All 48 teams")
    rounds = all_rounds_table(sim_out)
    st.dataframe(
        rounds,
        width="stretch",
        hide_index=True,
        height=420,
        column_config={
            c: st.column_config.ProgressColumn(c, format="%.1f%%", min_value=0, max_value=100)
            for c in rounds.columns if c != "Team"
        },
    )

with tab_groups:
    st.caption("Chance of each team getting out of its group: top two, plus the eight best third-placed teams.")
    st.markdown(groups_html(sim_out), unsafe_allow_html=True)

with tab_match:
    all_teams = sorted({t for teams in GROUPS_2026.values() for t in teams})

    if not data_ok:
        st.warning("The match predictor needs `results.csv` in `world_cup_model/data_files/`.")
    else:
        _params = fit_ratings(elo_strength, RESULTS_CSV, ELO_CSV if elo_ok else None)
        c1, c2, c3 = st.columns([2, 2, 1.2])
        with c1:
            home = st.selectbox(
                "Home team",
                all_teams,
                index=all_teams.index("Argentina") if "Argentina" in all_teams else 0,
            )
        with c2:
            away = st.selectbox(
                "Away team",
                all_teams,
                index=all_teams.index("Brazil") if "Brazil" in all_teams else 1,
            )
        with c3:
            st.write("")
            neutral = st.checkbox("Neutral venue", value=True)

        if home == away:
            st.error("Pick two different teams.")
        else:
            res = predict_match_probabilities(home, away, _params, neutral=neutral)
            st.markdown(match_html(home, away, res), unsafe_allow_html=True)

with tab_market:
    st.caption(
        "Model title chances next to the bookmakers' outright odds, with the margin removed. "
        "Kelly sizing uses the model's probability against the offered price. "
        "These are model estimates, not betting advice."
    )

    api_available = has_odds_api_key()
    odds_source = st.radio(
        "Odds source",
        options=(
            ["Live (The Odds API)"] if api_available else []
        ) + ["Sample file (demo)"],
        horizontal=True,
    )
    use_live = odds_source.startswith("Live")
    if not api_available:
        st.info(
            "Using the bundled sample odds. Set `ODDS_API_KEY` in your environment for live prices."
        )

    try:
        benchmark = load_market_benchmark(
            sim_out["win_probs"],
            use_live=use_live,
            odds_path=SAMPLE_OUTRIGHT_ODDS,
        )
    except Exception as exc:
        st.error(f"Could not load market odds: {exc}")
        benchmark = None

    if benchmark:
        metrics = benchmark["metrics"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Teams matched", f"{metrics['n_matched']}/{metrics['n_model_teams']}")
        m2.metric("Mean abs. error", f"{metrics['mae']:.3f}" if metrics["n_matched"] else "–")
        m3.metric("Correlation", f"{metrics['correlation']:.3f}" if metrics["n_matched"] else "–")
        m4.metric("Edges flagged", metrics["n_flagged"])
        st.caption(f"Odds from {benchmark['source'].replace(chr(92), '/').split('/')[-1]}")

        comparison = benchmark["comparison"].dropna(subset=["market_prob"]).head(16).copy()
        if not comparison.empty:
            st.subheader("Model against market, top 16")
            render_model_vs_market_chart(comparison)

        col_all, col_edges = st.columns(2, gap="large")
        with col_all:
            st.subheader("Every matched team")
            st.dataframe(
                format_benchmark_table(benchmark["comparison"]),
                width="stretch",
                hide_index=True,
            )
        with col_edges:
            st.subheader("Flagged edges")
            flagged = benchmark["flagged_edges"]
            if flagged.empty:
                st.write("No team's edge clears the threshold set in `config.py`.")
            else:
                st.dataframe(
                    format_benchmark_table(flagged),
                    width="stretch",
                    hide_index=True,
                )

with tab_about:
    st.markdown(
        """
<div class="prose">

### What the model does

1. **Data.** International results from the Mart Jürisoo dataset, filtered to competitive matches since 2018.
2. **Dixon-Coles ratings.** Each team gets an attack and a defence strength fitted from goals scored and conceded, with a correction for low-scoring draws.
3. **Tournament weighting.** World Cup and continental finals count for more than regional qualifiers, so beating weak opponents doesn't inflate a rating.
4. **Elo priors.** Ratings from [eloratings.net](https://eloratings.net) anchor teams with little recent data.
5. **Simulation.** The 48-team group stage and knockout bracket are played thousands of times to count how often each team advances, reaches each round and wins.
6. **Market check.** Title chances are compared with bookmaker outright odds, live from The Odds API or from bundled sample data, with edges flagged and fractional Kelly stakes sized.

### Built with

Python, pandas, SciPy, scikit-learn and Streamlit. The code lives in `world_cup_model/`, split into `data/`, `model/`, `simulation/` and `evaluation/`, with settings in `config.py`.

### Read this first

These numbers are model estimates, not betting advice. The group draw is set in `config.py`.

</div>
""",
        unsafe_allow_html=True,
    )
