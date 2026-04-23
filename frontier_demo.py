"""
frontier_demo.py — Policy Frontier Live Demo
IEOR 290 · UC Berkeley · Chicago TNP 2024

Single-page Streamlit app for live presentation of the dynamic waiting
policy frontier. Shows how policy choices map onto the wait/match tradeoff
space and why the recommended rule sits at a sweet spot.

Run:
    streamlit run frontier_demo.py
"""

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE = Path(__file__).parent
DATA = BASE / "data"

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DW Policy Frontier · Chicago TNP 2024",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
  /* Header */
  .hero-title  { font-size:2.1rem; font-weight:700; color:#0C1927; line-height:1.15; margin-bottom:0; }
  .hero-sub    { font-size:1.05rem; color:#5C7892; margin-top:0.2rem; margin-bottom:1.6rem; }

  /* Section headers */
  .sec-head {
    font-size:1.15rem; font-weight:600; color:#0C1927;
    border-bottom:2.5px solid #D4A017; padding-bottom:0.25rem;
    margin:1.6rem 0 0.9rem;
  }

  /* Rule display box */
  .rule-box {
    background:#0C1927; color:#E5EDF5;
    border-left:4px solid #D4A017;
    padding:0.9rem 1.2rem; border-radius:6px;
    font-size:1.05rem; font-family:monospace;
    margin-bottom:0.7rem; line-height:1.5;
  }

  /* Callout badge */
  .badge-rec {
    display:inline-block;
    background:#D4A017; color:#0C1927;
    font-size:0.78rem; font-weight:700;
    padding:0.15rem 0.55rem; border-radius:4px;
    letter-spacing:0.06em; margin-bottom:0.4rem;
  }
  .badge-sel {
    display:inline-block;
    background:#F97316; color:#fff;
    font-size:0.78rem; font-weight:700;
    padding:0.15rem 0.55rem; border-radius:4px;
    letter-spacing:0.06em; margin-bottom:0.4rem;
  }

  /* Dim caption */
  .dim { font-size:0.82rem; color:#6B7280; margin-top:0.3rem; }

  /* Radio / checkbox label size */
  div[data-testid="stRadio"] label    { font-size:1rem !important; }
  div[data-testid="stCheckbox"] label { font-size:1rem !important; }
</style>
""",
    unsafe_allow_html=True,
)

# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════

def load_csv(path: Path, label: str) -> pd.DataFrame | None:
    if not path.exists():
        st.warning(f"⚠️ **{label}** not found — expected: `{path}`")
        return None
    return pd.read_csv(path)


def _parse_rule(rules_json) -> dict:
    """Extract the first rule's key dimensions from a policy_rules_json string."""
    try:
        raw = str(rules_json) if not pd.isna(rules_json) else "[]"
    except TypeError:
        raw = str(rules_json)
    try:
        rules = json.loads(raw)
    except Exception:
        return {}
    if not rules:
        return {}
    r = rules[0]
    return {
        "density_min": r["density_range"][0] if r.get("density_range") else None,
        "density_max": r["density_range"][1] if r.get("density_range") else None,
        "matchability_min": r["matchability_range"][0] if r.get("matchability_range") else None,
        "segments": r.get("segments"),  # None or list
        "wait_minutes": r.get("wait_minutes"),
    }


def rule_to_english(rules_json, policy_name: str) -> str:
    """Convert policy_rules_json to a single readable English sentence."""
    if policy_name == "immediate":
        return "Dispatch every request immediately — no waiting added."
    if policy_name == "fixed":
        return "Wait 15 minutes for every request, regardless of state."
    try:
        rules = json.loads(str(rules_json))
        if not rules:
            return "Dispatch immediately."
        r = rules[0]
        clauses = []
        if r.get("density_range"):
            lo, hi = r["density_range"]
            clauses.append(f"density ∈ [{int(lo)}, {int(hi)}]")
        if r.get("matchability_range"):
            clauses.append(f"p̂ ≥ {r['matchability_range'][0]}")
        if r.get("segments"):
            seg_str = ", ".join(r["segments"])
            clauses.append(f"segment = [{seg_str}]")
        wait = r.get("wait_minutes", 0)
        if clauses:
            cond = " and ".join(clauses)
            return f"Wait {int(wait)} min if {cond}; otherwise dispatch immediately."
        return f"Wait {int(wait)} min for all requests."
    except Exception:
        return str(rules_json)


def pct(v: float) -> str:
    return f"{v * 100:.2f}%"


def mins(v: float) -> str:
    return f"{v:.2f} min"


def _is_null(v) -> bool:
    """True if v is None, NaN, or any other null-like scalar."""
    if v is None:
        return True
    try:
        return bool(pd.isna(v))  # handles NaN float; raises on lists
    except (TypeError, ValueError):
        return False  # v is a list or other non-scalar — not null


def _segs_eq(row_segs, target_segs) -> bool:
    """Compare segment lists, handling None/NaN on both sides."""
    row_null = _is_null(row_segs)
    tgt_null = target_segs is None
    if row_null and tgt_null:
        return True
    if row_null or tgt_null:
        return False
    try:
        return sorted(row_segs) == sorted(target_segs)
    except TypeError:
        return False


def _match_eq(row_m, target_m) -> bool:
    """Compare matchability thresholds, treating NaN same as None."""
    row_null = _is_null(row_m)
    tgt_null = target_m is None
    if row_null and tgt_null:
        return True
    if row_null or tgt_null:
        return False
    return abs(float(row_m) - float(target_m)) < 1e-9


# ══════════════════════════════════════════════════════════════════════════════
# Load & prepare data
# ══════════════════════════════════════════════════════════════════════════════

cands   = load_csv(DATA / "policy_frontier_candidates.csv", "policy_frontier_candidates.csv")
frontier_df = load_csv(DATA / "policy_frontier.csv",            "policy_frontier.csv")
rec_df  = load_csv(DATA / "recommended_policy.csv",         "recommended_policy.csv")
summary = load_csv(DATA / "policy_summary.csv",             "policy_summary.csv")

if cands is None:
    st.stop()

# Parse rule dimensions for every candidate row
parsed = cands["policy_rules_json"].apply(_parse_rule)
for key in ("density_min", "density_max", "matchability_min", "segments", "wait_minutes"):
    cands[f"_r_{key}"] = parsed.apply(lambda d, k=key: d.get(k))

# Separate anchors from adaptive candidates
imm_row   = cands[cands.policy_name == "immediate"].iloc[0]
fixed_row = cands[cands.policy_name == "fixed"].iloc[0] if "fixed" in cands.policy_name.values else None
df_adap   = cands[cands.policy_name == "adaptive"].reset_index(drop=True)

# Recommended policy (from validation-split frontier selection)
rec_row = rec_df.iloc[0] if rec_df is not None and len(rec_df) else None

# Final test-split performance for the adaptive rule (from policy_summary)
test_adaptive = None
if summary is not None and "adaptive" in summary.policy_name.values:
    test_adaptive = summary[summary.policy_name == "adaptive"].iloc[0]
test_immediate = None
if summary is not None and "immediate" in summary.policy_name.values:
    test_immediate = summary[summary.policy_name == "immediate"].iloc[0]

# ══════════════════════════════════════════════════════════════════════════════
# Title
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    '<div class="hero-title">🏙️ Dynamic Waiting — Policy Frontier</div>'
    '<div class="hero-sub">Chicago TNP 2024 &nbsp;·&nbsp; Weekday commute windows &nbsp;·&nbsp; IEOR 290</div>',
    unsafe_allow_html=True,
)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — Controls
# ══════════════════════════════════════════════════════════════════════════════
# Control rationale:
#
#   1. density_scope  → biggest horizontal spread on the frontier: wait swings
#      from ~0.06 min (density=9 only, tiny slice) to 10.9 min (density 2–9, all
#      trips). The single most dramatic dimension for a live demo.
#
#   2. require_matchability  → toggles between "wait everyone in range" vs "wait
#      only high-p̂ requests". Cuts avg wait ~4× while keeping most of the gain.
#      Visually shows the "targeted vs. blunt" tradeoff instantly.
#
#   3. segment_scope  → narrows the rule to a specific trip type. Shows the audience
#      that the policy can be surgically narrow (downtown only) or city-wide.
#      Creates a clear movement along both axes.
#
#   4. detour_budget  → 3 mi vs 5 mi shifts the ENTIRE candidate cloud ~7 pp upward.
#      Most impactful on match rate; leaves wait unchanged. Great final reveal.
#
#   NOT exposed: wait_minutes — always 15.0 across all candidates; zero demo value.

st.markdown('<div class="sec-head">① Build a Policy — Adjust the Controls</div>', unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns([1.1, 0.9, 1.2, 1.0])

with c1:
    density_scope = st.radio(
        "**Density scope**",
        options=["Low only  (λ = 2)", "Medium-to-high  (λ = 2–9)", "High only  (λ = 9)"],
        index=1,
        help="Which request-density band does the waiting rule activate on?",
    )

with c2:
    require_m = st.checkbox(
        "**Require high matchability**\n\np̂ ≥ 0.82",
        value=True,
        help="If checked, only high-matchability requests (p̂ ≥ 0.82) are held to wait.",
    )

with c3:
    segment_scope = st.radio(
        "**Segment scope**",
        options=["All segments", "Downtown in/outbound only", "Longer mid-density only"],
        index=0,
        help="Which trip-type segments does the rule apply to?",
    )

with c4:
    detour_budget = st.radio(
        "**Detour budget**",
        options=["Tight  (3 miles)", "Relaxed  (5 miles)"],
        index=1,
        help="Maximum trip-mile gap allowed for a compatible matched pair.",
    )

# Map control labels → filter values
DENSITY_MAP = {
    "Low only  (λ = 2)":         (2.0, 2.0),
    "Medium-to-high  (λ = 2–9)": (2.0, 9.0),
    "High only  (λ = 9)":        (9.0, 9.0),
}
SEGMENT_MAP = {
    "All segments":               None,
    "Downtown in/outbound only":  ["downtown_inbound_or_outbound"],
    "Longer mid-density only":    ["longer_trip_mid_density"],
}

d_min, d_max = DENSITY_MAP[density_scope]
seg_target   = SEGMENT_MAP[segment_scope]
gap_target   = 3.0 if "3 miles" in detour_budget else 5.0
m_min        = 0.82 if require_m else None

# Find matching candidate (exact lookup — controls cover the full grid)
def _matches_controls(row) -> bool:
    if row["_r_density_min"] != d_min:          return False
    if row["_r_density_max"] != d_max:          return False
    if row["max_trip_gap_miles"] != gap_target: return False
    if not _match_eq(row["_r_matchability_min"], m_min): return False
    if not _segs_eq(row["_r_segments"], seg_target):     return False
    return True

hit = df_adap[df_adap.apply(_matches_controls, axis=1)]
sel_row = hit.iloc[0] if len(hit) else None

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Frontier Plot
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="sec-head">② The Decision Space — Every Point Is a Policy</div>', unsafe_allow_html=True)

fig = go.Figure()

# ── 1. All adaptive candidates — light gray cloud ──────────────────────────
hover_cands = df_adap[
    ["policy_definition", "uplift_vs_immediate", "avg_matched_trip_gap_miles", "batched_trip_share"]
].values

fig.add_trace(
    go.Scatter(
        x=df_adap["avg_policy_wait_minutes"],
        y=df_adap["simulated_match_rate"],
        mode="markers",
        name="All candidate policies",
        marker=dict(color="rgba(160,175,190,0.35)", size=11,
                    line=dict(color="rgba(130,145,160,0.25)", width=1)),
        customdata=hover_cands,
        hovertemplate=(
            "<b>Candidate policy</b><br>"
            "Rule: %{customdata[0]}<br>"
            "Match rate: %{y:.1%}<br>"
            "Avg wait: %{x:.2f} min<br>"
            "Uplift vs immediate: %{customdata[1]:+.1%}<br>"
            "Avg trip-gap: %{customdata[2]:.2f} mi<extra></extra>"
        ),
    )
)

# ── 2. Pareto frontier line ────────────────────────────────────────────────
if frontier_df is not None:
    front_adap = (
        frontier_df[frontier_df.policy_name == "adaptive"]
        .sort_values("avg_policy_wait_minutes")
    )
    if len(front_adap):
        # Anchor the line at the immediate baseline (0,0 wait)
        fx = [float(imm_row["avg_policy_wait_minutes"])] + list(front_adap["avg_policy_wait_minutes"])
        fy = [float(imm_row["simulated_match_rate"])]    + list(front_adap["simulated_match_rate"])
        fig.add_trace(
            go.Scatter(
                x=fx, y=fy,
                mode="lines",
                name="Pareto frontier",
                line=dict(color="#418FD5", width=3.5, dash="solid"),
                hoverinfo="skip",
            )
        )

# ── 3. Immediate baseline ──────────────────────────────────────────────────
fig.add_trace(
    go.Scatter(
        x=[float(imm_row["avg_policy_wait_minutes"])],
        y=[float(imm_row["simulated_match_rate"])],
        mode="markers",
        name="Immediate dispatch (baseline)",
        marker=dict(color="#1E3A8A", size=18, symbol="circle",
                    line=dict(color="white", width=2.5)),
        hovertemplate=(
            "<b>Immediate dispatch</b><br>"
            "No waiting — baseline anchor<br>"
            "Match rate: %{y:.1%}<br>"
            "Avg wait: 0.00 min<extra></extra>"
        ),
    )
)

# ── 4. Fixed batching ──────────────────────────────────────────────────────
if fixed_row is not None:
    fig.add_trace(
        go.Scatter(
            x=[float(fixed_row["avg_policy_wait_minutes"])],
            y=[float(fixed_row["simulated_match_rate"])],
            mode="markers",
            name="Fixed batching (upper bound)",
            marker=dict(color="#7C3AED", size=18, symbol="diamond",
                        line=dict(color="white", width=2)),
            customdata=[[fixed_row["policy_definition"], float(fixed_row["uplift_vs_immediate"])]],
            hovertemplate=(
                "<b>Fixed batching — 15 min, all requests</b><br>"
                "Blunt upper-bound benchmark<br>"
                "Match rate: %{y:.1%}<br>"
                "Avg wait: %{x:.2f} min<br>"
                "Uplift: %{customdata[1]:+.1%}<extra></extra>"
            ),
        )
    )

# ── 5. Recommended policy — red star ──────────────────────────────────────
if rec_row is not None:
    rec_x = float(rec_row["avg_policy_wait_minutes"])
    rec_y = float(rec_row["simulated_match_rate"])
    rec_def = str(rec_row["policy_definition"])
    rec_upl = float(rec_row["uplift_vs_immediate"])
    fig.add_trace(
        go.Scatter(
            x=[rec_x], y=[rec_y],
            mode="markers",
            name="★ Recommended policy",
            marker=dict(color="#DC2626", size=30, symbol="star",
                        line=dict(color="white", width=2.5)),
            hovertemplate=(
                "<b>★ Recommended policy</b><br>"
                f"Rule: {rec_def}<br>"
                "Match rate: %{y:.1%}<br>"
                "Avg wait: %{x:.2f} min<br>"
                f"Uplift: {rec_upl:+.1%}<extra></extra>"
            ),
        )
    )
    # Static label anchored to the recommended point
    fig.add_annotation(
        x=rec_x, y=rec_y,
        text="★ Recommended",
        showarrow=True, arrowhead=2, arrowcolor="#DC2626",
        ax=60, ay=-40,
        font=dict(size=13, color="#DC2626", family="Inter, sans-serif"),
        bgcolor="rgba(255,255,255,0.85)", bordercolor="#DC2626", borderwidth=1.2,
        borderpad=4,
    )

# ── 6. Currently selected policy — orange pulse ───────────────────────────
if sel_row is not None:
    sel_x   = float(sel_row["avg_policy_wait_minutes"])
    sel_y   = float(sel_row["simulated_match_rate"])
    sel_def = str(sel_row["policy_definition"])
    sel_upl = float(sel_row["uplift_vs_immediate"])
    sel_gap = float(sel_row.get("avg_matched_trip_gap_miles", 0))

    # Halo ring for visual pulse effect
    fig.add_trace(
        go.Scatter(
            x=[sel_x], y=[sel_y],
            mode="markers",
            name="",
            marker=dict(color="rgba(249,115,22,0.18)", size=46, symbol="circle"),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[sel_x], y=[sel_y],
            mode="markers",
            name="◉ Your selected policy",
            marker=dict(color="#F97316", size=22, symbol="circle",
                        line=dict(color="white", width=3)),
            hovertemplate=(
                "<b>◉ Your selected policy</b><br>"
                f"Rule: {sel_def}<br>"
                "Match rate: %{y:.1%}<br>"
                "Avg wait: %{x:.2f} min<br>"
                f"Uplift vs immediate: {sel_upl:+.1%}<br>"
                f"Avg matched trip-gap: {sel_gap:.2f} mi<extra></extra>"
            ),
        )
    )
    # Dynamic annotation that moves with the selected point
    fig.add_annotation(
        x=sel_x, y=sel_y,
        text="◉ Your policy",
        showarrow=True, arrowhead=2, arrowcolor="#F97316",
        ax=-65, ay=35,
        font=dict(size=13, color="#F97316", family="Inter, sans-serif"),
        bgcolor="rgba(255,255,255,0.85)", bordercolor="#F97316", borderwidth=1.2,
        borderpad=4,
    )

# ── Budget constraint line ─────────────────────────────────────────────────
fig.add_vline(
    x=7.5,
    line_dash="dot", line_color="#9CA3AF", line_width=1.8,
    annotation_text="Wait budget limit  (7.5 min)",
    annotation_position="top right",
    annotation_font=dict(size=11, color="#6B7280"),
)

# ── Layout ─────────────────────────────────────────────────────────────────
fig.update_layout(
    template="plotly_white",
    height=540,
    font=dict(family="Inter, Helvetica, Arial, sans-serif", size=14),
    xaxis=dict(
        title=dict(text="Average added wait  (minutes)", font=dict(size=15)),
        tickfont=dict(size=13),
        gridcolor="#E5E7EB",
        zeroline=True, zerolinecolor="#D1D5DB",
        range=[-0.4, 12.5],
    ),
    yaxis=dict(
        title=dict(text="Simulated match rate", font=dict(size=15)),
        tickformat=".0%",
        tickfont=dict(size=13),
        gridcolor="#E5E7EB",
        range=[0.57, 0.88],
    ),
    legend=dict(
        orientation="v", x=1.01, y=1,
        font=dict(size=13), bgcolor="rgba(255,255,255,0.9)",
        bordercolor="#E5E7EB", borderwidth=1,
    ),
    plot_bgcolor="white",
    paper_bgcolor="white",
    margin=dict(l=65, r=220, t=30, b=60),
)

st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — Policy Explanation
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="sec-head">③ Policy Breakdown</div>', unsafe_allow_html=True)

left, right = st.columns(2, gap="large")

# ── Left: selected policy ─────────────────────────────────────────────────
with left:
    st.markdown('<span class="badge-sel">◉ YOUR SELECTED POLICY</span>', unsafe_allow_html=True)
    if sel_row is not None:
        rule_text = rule_to_english(sel_row["policy_rules_json"], sel_row["policy_name"])
        st.markdown(f'<div class="rule-box">{rule_text}</div>', unsafe_allow_html=True)

        m1, m2, m3 = st.columns(3)
        m1.metric("Match rate",         pct(float(sel_row["simulated_match_rate"])))
        m2.metric("Avg wait",            mins(float(sel_row["avg_policy_wait_minutes"])))
        m3.metric("Uplift vs immediate", f"{float(sel_row['uplift_vs_immediate'])*100:+.2f} pp")

        if "avg_matched_trip_gap_miles" in sel_row:
            st.markdown(
                f'<div class="dim">Avg matched trip-gap proxy: '
                f'{float(sel_row["avg_matched_trip_gap_miles"]):.2f} miles &nbsp;·&nbsp; '
                f'Batched share: {float(sel_row["batched_trip_share"])*100:.1f}% of trips</div>',
                unsafe_allow_html=True,
            )

        # Visual flag: is this the recommended policy?
        if rec_row is not None:
            same = (
                abs(float(sel_row["avg_policy_wait_minutes"]) - float(rec_row["avg_policy_wait_minutes"])) < 1e-6
                and abs(float(sel_row["simulated_match_rate"]) - float(rec_row["simulated_match_rate"])) < 1e-6
            )
            if same:
                st.success("✓ This is the recommended policy.")
    else:
        st.info("No candidate matches the current control combination.")

# ── Right: recommended policy ─────────────────────────────────────────────
with right:
    st.markdown('<span class="badge-rec">★ RECOMMENDED POLICY</span>', unsafe_allow_html=True)
    if rec_row is not None:
        rule_text_rec = rule_to_english(rec_row["policy_rules_json"], rec_row["policy_name"])
        st.markdown(f'<div class="rule-box">{rule_text_rec}</div>', unsafe_allow_html=True)

        # Show HELD-OUT TEST performance if available; fall back to validation numbers
        if test_adaptive is not None and test_immediate is not None:
            t_match  = float(test_adaptive["simulated_match_rate"])
            t_wait   = float(test_adaptive["avg_policy_wait_minutes"])
            t_uplift = float(test_adaptive["uplift_vs_immediate"])
            m1, m2, m3 = st.columns(3)
            m1.metric("Match rate (test)",  pct(t_match))
            m2.metric("Avg wait (test)",     mins(t_wait))
            m3.metric("Uplift (test)",       f"{t_uplift*100:+.2f} pp")
            st.markdown(
                '<div class="dim">Numbers above are from the held-out test split '
                '(255,235 trips) — the policy was selected on the validation split only.</div>',
                unsafe_allow_html=True,
            )
        else:
            m1, m2, m3 = st.columns(3)
            m1.metric("Match rate",         pct(float(rec_row["simulated_match_rate"])))
            m2.metric("Avg wait",            mins(float(rec_row["avg_policy_wait_minutes"])))
            m3.metric("Uplift vs immediate", f"{float(rec_row['uplift_vs_immediate'])*100:+.2f} pp")

        # Bootstrap CI strip
        st.markdown(
            '<div class="dim" style="margin-top:0.5rem;">'
            '95% day-block bootstrap CI on uplift: &nbsp;<b>[4.04, 4.41] pp</b>'
            "&nbsp;·&nbsp;"
            "Avg matched trip-gap: 2.01 miles"
            "</div>",
            unsafe_allow_html=True,
        )
