"""
Tool 1 — Spare Parts XAI Decision-Support System
Streamlit multi-page dashboard: 6 pages, cached engine pipeline.
"""
import io
import logging
import warnings
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Spare Parts XAI | Decision Support",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Engine imports ─────────────────────────────────────────────────────────────
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from engine.data_loader  import DataLoader
from engine.evidence     import EvidenceExtractor
from engine.trends       import TrendAnalyzer
from engine.duplicates   import DuplicateDetector
from engine.reasoning    import ReasoningEngine
from engine.scoring      import RiskScorer
from engine.prediction   import PredictionEngine, ACTION_COLORS
from utils.constants     import (
    WAREHOUSE_FILE, FORECAST_FILE,
    REASON_LABELS, RISK_COLORS, ABC_COLORS, TREND_COLORS,
    ALL_REASONS,
)

# ── CSS styling ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.metric-card {
    background: #1e1e2e;
    border-radius: 10px;
    padding: 16px 20px;
    text-align: center;
    border-left: 4px solid #7aa2f7;
}
.risk-high   { color: #d62728; font-weight: bold; }
.risk-medium { color: #ff7f0e; font-weight: bold; }
.risk-low    { color: #2ca02c; font-weight: bold; }
.reason-chip {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 12px;
    font-size: 0.75em;
    background: #2a2a3e;
    margin: 2px;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Engine orchestration (cached — runs once per session)
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def run_all_engines(_progress_placeholder) -> dict:
    """
    Runs all 5 engines sequentially.
    Cached so it executes once per Streamlit session.
    """
    results: dict = {}
    bar    = _progress_placeholder.progress(0, text="Initialising…")

    def cb(frac: float, msg: str):
        bar.progress(min(frac, 1.0), text=msg)

    # ── Step 1: Load data ──────────────────────────────────────────────────
    bar.progress(0.00, "Step 1/5 · Loading data files…")
    loader = DataLoader()
    master_df, txn_df = loader.load(
        progress_callback=lambda f, m: cb(f * 0.15, m)
    )
    warnings_list = loader.validate()
    results["master_df"]   = master_df
    results["txn_df"]      = txn_df
    results["warnings"]    = warnings_list

    # ── Step 2: Evidence extraction ────────────────────────────────────────
    bar.progress(0.15, "Step 2/5 · Extracting evidence metrics…")
    extractor   = EvidenceExtractor(master_df, txn_df)
    evidence_df = extractor.extract_all(
        progress_callback=lambda f, m: cb(0.15 + f * 0.10, m)
    )
    results["evidence_df"] = evidence_df

    # ── Step 3: Trend analysis ─────────────────────────────────────────────
    bar.progress(0.25, "Step 3/5 · Analysing consumption trends…")
    analyzer = TrendAnalyzer(txn_df)
    trend_df = analyzer.analyze_all(
        master_df,
        progress_callback=lambda f, m: cb(0.25 + f * 0.15, m),
    )
    results["trend_df"]  = trend_df
    results["analyzer"]  = analyzer

    # ── Step 4: Duplicate / family detection ──────────────────────────────
    bar.progress(0.40, "Step 4/5 · Detecting duplicate part families (MiniLM)…")
    detector  = DuplicateDetector(master_df)
    family_df = detector.detect_families(
        progress_callback=lambda f, m: cb(0.40 + f * 0.35, m)
    )
    results["family_df"] = family_df

    # ── Step 5: Reasoning + Scoring ────────────────────────────────────────
    bar.progress(0.75, "Step 5/5 · Applying reasoning rules…")
    engine     = ReasoningEngine(master_df, evidence_df, trend_df, family_df)
    reasons_df = engine.apply_all_rules(
        progress_callback=lambda f, m: cb(0.75 + f * 0.10, m)
    )
    results["reasons_df"] = reasons_df

    bar.progress(0.85, "Step 5/5 · Training XGBoost risk scorer…")
    scorer    = RiskScorer(reasons_df)
    scored_df = scorer.run()
    results["scored_df"]  = scored_df
    results["scorer"]     = scorer

    # ── Step 6: Predictions ────────────────────────────────────────────────
    bar.progress(0.87, "Step 6/6 · Demand forecast + obsolescence model (XGBoost AUC validated)…")
    pred_engine = PredictionEngine(master_df, txn_df, evidence_df, trend_df, reasons_df)
    pred_df     = pred_engine.run_all(
        progress_callback=lambda f, m: cb(0.87 + f * 0.08, m)
    )
    results["pred_df"]     = pred_df
    results["pred_engine"] = pred_engine

    # ── Final merge ────────────────────────────────────────────────────────
    bar.progress(0.97, "Merging results…")
    final_df = reasons_df.merge(scored_df, on="Material", how="left")
    final_df = final_df.merge(pred_df, on="Material", how="left")
    final_df["reasons_str"] = final_df["reasons"].apply(
        lambda r: " | ".join(REASON_LABELS.get(x, x) for x in r) if r else ""
    )
    results["final_df"] = final_df

    bar.progress(1.0, f"✅ Analysis complete — {len(final_df):,} materials processed.")
    return results


def _get_results() -> Optional[dict]:
    return st.session_state.get("results")


# ══════════════════════════════════════════════════════════════════════════════
# Sidebar navigation
# ══════════════════════════════════════════════════════════════════════════════

def render_sidebar() -> str:
    st.sidebar.title("🔍 Spare Parts XAI")
    st.sidebar.caption("Decision-Support System — Plant 538")
    st.sidebar.divider()

    pages = [
        "🏠  Home / Run Analysis",
        "📊  Summary Dashboard",
        "🚩  Flagged Materials",
        "🔎  Material Detail",
        "👥  Part Family Browser",
        "📈  Predictions",
        "📤  Export",
    ]
    choice = st.sidebar.radio("Navigate", pages, label_visibility="collapsed")

    st.sidebar.divider()
    results = _get_results()
    if results:
        final = results["final_df"]
        flagged = final["is_flagged"].sum()
        st.sidebar.metric("Total Materials", f"{len(final):,}")
        st.sidebar.metric("Flagged", f"{flagged:,}")
        st.sidebar.metric(
            "High Risk",
            f"{(final['risk_tier'] == 'High').sum():,}",
        )

    return choice


# ══════════════════════════════════════════════════════════════════════════════
# Page 1 — Home / Run Analysis
# ══════════════════════════════════════════════════════════════════════════════

def page_home():
    st.title("🔍 Spare Parts XAI — Decision-Support System")
    st.caption("Plant 538 · Storage Location OKSP · FY23–FY26 · Powered by MiniLM-L6-v2 + XGBoost")

    st.divider()

    # File status
    col1, col2 = st.columns(2)
    with col1:
        exists1 = WAREHOUSE_FILE.exists()
        st.subheader("📦 Warehouse Data File")
        if exists1:
            size_mb = WAREHOUSE_FILE.stat().st_size / 1e6
            st.success(f"✅ Found — {size_mb:.1f} MB")
            st.code(str(WAREHOUSE_FILE), language=None)
        else:
            st.error(f"❌ Not found: {WAREHOUSE_FILE}")

    with col2:
        exists2 = FORECAST_FILE.exists()
        st.subheader("📈 Demand Forecast Framework")
        if exists2:
            size_mb = FORECAST_FILE.stat().st_size / 1e6
            st.success(f"✅ Found — {size_mb:.1f} MB")
            st.code(str(FORECAST_FILE), language=None)
        else:
            st.error(f"❌ Not found: {FORECAST_FILE}")

    st.divider()

    # Architecture overview
    with st.expander("ℹ️ What this tool does", expanded=False):
        st.markdown("""
**Tool 1** runs 6 sequential engines:

| # | Engine | What it does |
|---|---|---|
| 1 | **Data Loader** | Reads both xlsx files, merges into 50,119-material master |
| 2 | **Evidence Extractor** | Computes days dormant, stock balance, event count per material |
| 3 | **Trend Analyzer** | Classifies each material as Increasing / Stable / Declining |
| 4 | **Duplicate Detector** | Embeds descriptions with `all-MiniLM-L6-v2`, groups into part families |
| 5 | **Reasoning + Scoring** | Applies 6 explainable rules, then formula-based confidence scoring |
| 6 | **Prediction Engine** | Demand forecast · stock runout · XGBoost obsolescence model · recommended actions |

**Output:** Every material gets: `Reasons` + `Risk Tier` + `Confidence Score (0-100%)` + `Recommended Action`.
No automated deletions — this is a **decision intelligence engine**.
        """)

    progress_placeholder = st.empty()

    already_run = _get_results() is not None

    if already_run:
        st.success("✅ Analysis already completed this session. Navigate using the sidebar.")
        if st.button("🔄 Re-run Analysis (clears cache)"):
            st.cache_resource.clear()
            st.session_state.pop("results", None)
            st.rerun()
        return

    if not (exists1 and exists2):
        st.error("Both data files must be present before running.")
        return

    if st.button("▶️  Run Full Analysis", type="primary", use_container_width=True):
        with st.spinner("Running all engines…"):
            results = run_all_engines(progress_placeholder)
        st.session_state["results"] = results

        if results.get("warnings"):
            with st.expander("⚠️ Data Quality Warnings"):
                for w in results["warnings"]:
                    st.warning(w)

        final = results["final_df"]
        st.success(
            f"✅ Analysis complete — **{len(final):,}** materials processed. "
            f"**{final['is_flagged'].sum():,}** flagged."
        )
        st.info("👈 Navigate to **Summary Dashboard** in the sidebar.")


# ══════════════════════════════════════════════════════════════════════════════
# Page 2 — Summary Dashboard
# ══════════════════════════════════════════════════════════════════════════════

def page_summary():
    st.title("📊 Summary Dashboard")

    results = _get_results()
    if results is None:
        st.info("Run the analysis first — go to **Home / Run Analysis**.")
        return

    final = results["final_df"]
    flagged = final[final["is_flagged"]]

    # ── KPI row ────────────────────────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Materials",   f"{len(final):,}")
    c2.metric("Flagged",           f"{len(flagged):,}",
              f"{len(flagged)/len(final)*100:.1f}%")
    c3.metric("🔴 High Risk",
              f"{(final['risk_tier']=='High').sum():,}")
    c4.metric("🟠 Medium Risk",
              f"{(final['risk_tier']=='Medium').sum():,}")
    c5.metric("🟢 Low Risk",
              f"{(final['risk_tier']=='Low').sum():,}")

    st.divider()

    # ── Row 2: Risk donut + Reason bar ─────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        tier_counts = final["risk_tier"].value_counts().reset_index()
        tier_counts.columns = ["Risk Tier", "Count"]
        fig_donut = px.pie(
            tier_counts,
            names="Risk Tier",
            values="Count",
            hole=0.45,
            color="Risk Tier",
            color_discrete_map=RISK_COLORS,
            title="Materials by Risk Tier",
        )
        fig_donut.update_traces(textposition="outside", textinfo="percent+label")
        st.plotly_chart(fig_donut, use_container_width=True)

    with col2:
        reason_counts = []
        for code, label in REASON_LABELS.items():
            count = flagged["reasons"].apply(lambda r: code in r).sum()
            reason_counts.append({"Reason": label, "Count": int(count)})
        rc_df = pd.DataFrame(reason_counts).sort_values("Count", ascending=True)

        fig_reasons = px.bar(
            rc_df,
            x="Count",
            y="Reason",
            orientation="h",
            title="Flagged Materials by Reason",
            color="Count",
            color_continuous_scale="Reds",
        )
        fig_reasons.update_layout(coloraxis_showscale=False, yaxis_title="")
        st.plotly_chart(fig_reasons, use_container_width=True)

    # ── Row 3: ABC class + Trend distribution ─────────────────────────────
    col3, col4 = st.columns(2)

    with col3:
        abc_counts = (
            flagged["ABC_Class"]
            .value_counts()
            .reset_index()
        )
        abc_counts.columns = ["ABC Class", "Count"]
        fig_abc = px.bar(
            abc_counts,
            x="ABC Class",
            y="Count",
            color="ABC Class",
            color_discrete_map=ABC_COLORS,
            title="Flagged Materials by ABC Class",
        )
        st.plotly_chart(fig_abc, use_container_width=True)

    with col4:
        trend_counts = (
            final["trend_label"]
            .value_counts()
            .reset_index()
        )
        trend_counts.columns = ["Trend", "Count"]
        fig_trend = px.bar(
            trend_counts,
            x="Trend",
            y="Count",
            color="Trend",
            color_discrete_map=TREND_COLORS,
            title="All Materials — Trend Distribution",
        )
        st.plotly_chart(fig_trend, use_container_width=True)

    # ── Auto-insights ──────────────────────────────────────────────────────
    st.divider()
    st.subheader("🔑 Key Insights")

    never_used = flagged["reasons"].apply(lambda r: "REASON_NEVER_USED" in r).sum()
    with_stock  = (
        final[
            (final["consumption_event_count"] == 0) &
            (final["stock_balance"] > 0)
        ]
    )
    top_reason  = max(reason_counts, key=lambda x: x["Count"])
    a_flagged   = (flagged["ABC_Class"] == "A").sum()

    st.markdown(f"""
- **{never_used:,}** materials have **never been consumed** in 3.5 years.
  Of these, **{len(with_stock):,}** still have positive stock balance.
- Top reason: **{top_reason['Reason']}** ({top_reason['Count']:,} materials)
- **{a_flagged:,}** A-class materials flagged — these carry highest value risk.
- **{len(flagged):,}** materials ({len(flagged)/len(final)*100:.1f}%) recommended for review.
    """)

    # ── Feature importance (if scorer available) ───────────────────────────
    scorer = results.get("scorer")
    if scorer:
        fi_df = scorer.get_feature_importance_df()
        if not fi_df.empty:
            with st.expander("📐 XGBoost Feature Importances"):
                fig_fi = px.bar(
                    fi_df.head(9),
                    x="importance",
                    y="label",
                    orientation="h",
                    title="Feature Importances (XGBoost)",
                    color="importance",
                    color_continuous_scale="Blues",
                )
                fig_fi.update_layout(
                    coloraxis_showscale=False,
                    yaxis_title="",
                    yaxis={"categoryorder": "total ascending"},
                )
                st.plotly_chart(fig_fi, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# Page 3 — Flagged Materials Table
# ══════════════════════════════════════════════════════════════════════════════

def page_flagged_table():
    st.title("🚩 Flagged Materials")

    results = _get_results()
    if results is None:
        st.info("Run the analysis first — go to **Home / Run Analysis**.")
        return

    final = results["final_df"]
    flagged = final[final["is_flagged"]].copy()

    st.markdown(f"**{len(flagged):,}** materials flagged for review.")

    # ── Filters ────────────────────────────────────────────────────────────
    with st.expander("🔧 Filters", expanded=True):
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            sel_risk = st.multiselect(
                "Risk Tier", ["High", "Medium", "Low"],
                default=["High", "Medium", "Low"]
            )
        with fc2:
            sel_abc = st.multiselect(
                "ABC Class",
                sorted(flagged["ABC_Class"].unique()),
                default=sorted(flagged["ABC_Class"].unique()),
            )
        with fc3:
            sel_reasons = st.multiselect(
                "Reason",
                list(REASON_LABELS.values()),
                default=[],
                placeholder="All reasons",
            )

        fc4, fc5, fc6 = st.columns(3)
        with fc4:
            sel_trend = st.multiselect(
                "Trend",
                ["Increasing", "Stable", "Declining", "No History"],
                default=["Increasing", "Stable", "Declining", "No History"],
            )
        with fc5:
            min_conf = st.slider("Min Confidence %", 0, 100, 0)
        with fc6:
            from engine.prediction import (
                ACTION_SCRAP, ACTION_RETURN_SUPP, ACTION_REDUCE_STOCK,
                ACTION_ENG_REVIEW, ACTION_CLEAN_MASTER, ACTION_MONITOR, ACTION_KEEP,
            )
            all_actions = [
                ACTION_SCRAP, ACTION_RETURN_SUPP, ACTION_REDUCE_STOCK,
                ACTION_ENG_REVIEW, ACTION_CLEAN_MASTER, ACTION_MONITOR, ACTION_KEEP,
            ]
            if "recommended_action" in flagged.columns:
                avail_actions = sorted(flagged["recommended_action"].dropna().unique())
            else:
                avail_actions = all_actions
            sel_actions = st.multiselect(
                "Recommended Action",
                avail_actions,
                default=[],
                placeholder="All actions",
            )

    # Apply filters
    mask = (
        flagged["risk_tier"].isin(sel_risk) &
        flagged["ABC_Class"].isin(sel_abc) &
        flagged["trend_label"].isin(sel_trend) &
        (flagged["confidence"] >= min_conf)
    )

    if sel_reasons:
        reason_codes = {v: k for k, v in REASON_LABELS.items()}
        sel_codes = [reason_codes[r] for r in sel_reasons if r in reason_codes]
        reason_mask = flagged["reasons"].apply(
            lambda r: any(c in r for c in sel_codes)
        )
        mask = mask & reason_mask

    if sel_actions and "recommended_action" in flagged.columns:
        mask = mask & flagged["recommended_action"].isin(sel_actions)

    display = flagged[mask].sort_values(
        ["confidence"], ascending=False
    ).reset_index(drop=True)

    st.markdown(f"**Showing {len(display):,}** of {len(flagged):,} flagged materials")

    # ── Display columns ────────────────────────────────────────────────────
    show_cols = [
        "Material", "Description", "ABC_Class", "risk_tier", "confidence",
        "reasons_str", "trend_label", "stock_balance",
        "Monthly_Forecast", "days_since_last_consumption",
        "consumption_event_count", "recommended_action", "obsolescence_prob",
        "runout_status",
    ]
    show_cols = [c for c in show_cols if c in display.columns]

    col_cfg = {
        "Conf %": st.column_config.ProgressColumn(
            "Conf %", min_value=0, max_value=100, format="%.1f"
        ),
    }
    if "obsolescence_prob" in display.columns:
        col_cfg["Obsol %"] = st.column_config.ProgressColumn(
            "Obsol %", min_value=0, max_value=100, format="%.1f"
        )

    st.dataframe(
        display[show_cols].rename(columns={
            "ABC_Class":                   "ABC",
            "risk_tier":                   "Risk",
            "confidence":                  "Conf %",
            "reasons_str":                 "Reasons",
            "trend_label":                 "Trend",
            "stock_balance":               "Stock",
            "Monthly_Forecast":            "Mthly Fcst",
            "days_since_last_consumption": "Days Dormant",
            "consumption_event_count":     "Events",
            "recommended_action":          "Action",
            "obsolescence_prob":           "Obsol %",
            "runout_status":               "Runout",
        }),
        use_container_width=True,
        height=520,
        column_config=col_cfg,
    )

    # ── Quick select for detail view ───────────────────────────────────────
    if len(display) > 0:
        st.divider()
        sel_mat = st.selectbox(
            "Select a material to view details →",
            options=display["Material"].tolist(),
            format_func=lambda m: f"{m} — {display.loc[display['Material']==m, 'Description'].iloc[0][:60]}",
        )
        if st.button("Open Material Detail", type="secondary"):
            st.session_state["selected_material"] = sel_mat
            st.info("Navigate to **Material Detail** in the sidebar.")


# ══════════════════════════════════════════════════════════════════════════════
# Page 4 — Material Detail
# ══════════════════════════════════════════════════════════════════════════════

def page_material_detail():
    st.title("🔎 Material Detail View")

    results = _get_results()
    if results is None:
        st.info("Run the analysis first — go to **Home / Run Analysis**.")
        return

    final    = results["final_df"]
    analyzer = results.get("analyzer")

    # Material selector
    default_mat = st.session_state.get("selected_material", final["Material"].iloc[0])
    if default_mat not in final["Material"].values:
        default_mat = final["Material"].iloc[0]

    all_mats   = final["Material"].tolist()
    sel_index  = all_mats.index(default_mat) if default_mat in all_mats else 0

    sel_mat = st.selectbox(
        "Select Material",
        options=all_mats,
        index=sel_index,
        format_func=lambda m: f"{m}",
    )
    st.session_state["selected_material"] = sel_mat

    row = final[final["Material"] == sel_mat].iloc[0]

    st.divider()
    col_left, col_right = st.columns([3, 2])

    # ── LEFT: Evidence Card ────────────────────────────────────────────────
    with col_left:
        risk_color = RISK_COLORS.get(row.get("risk_tier", "None"), "#aec7e8")
        abc_color  = ABC_COLORS.get(row.get("ABC_Class", "Unknown"), "#aec7e8")

        st.markdown(
            f"### {row['Material']}"
            f"&nbsp;&nbsp;<span style='background:{abc_color};color:white;"
            f"padding:2px 8px;border-radius:4px;font-size:0.8em'>"
            f"{row.get('ABC_Class','?')}</span>"
            f"&nbsp;<span style='background:{risk_color};color:white;"
            f"padding:2px 8px;border-radius:4px;font-size:0.8em'>"
            f"{row.get('risk_tier','None')}</span>",
            unsafe_allow_html=True,
        )
        st.markdown(f"**{row['Description']}**")

        # Evidence metrics
        st.subheader("📋 Evidence Metrics")
        e1, e2, e3 = st.columns(3)
        days_d = row.get("days_since_last_consumption", 9999)
        e1.metric("Days Since Last Use",
                  "Never" if days_d >= 9999 else f"{days_d:,.0f} days")
        e2.metric("Consumption Events", f"{row.get('consumption_event_count', 0):,.0f}")
        e3.metric("Stock Balance",       f"{row.get('stock_balance', 0):,.1f}")

        e4, e5, e6 = st.columns(3)
        e4.metric("Total Consumed (FY23-26)",
                  f"{row.get('total_consumed_qty', 0):,.0f}")
        e5.metric("Days Since Last Receipt",
                  f"{row.get('days_since_last_receipt', 9999):,.0f}")
        e6.metric("Storage Age",
                  str(row.get("storage_age_category", "Unknown")))

        # Forecast parameters
        if pd.notna(row.get("Monthly_Forecast")):
            st.subheader("📈 Forecast Parameters")
            f1, f2, f3 = st.columns(3)
            f1.metric("Monthly Forecast",   f"{row.get('Monthly_Forecast', 0):.2f}")
            f2.metric("Safety Stock (95%)", f"{row.get('Safety_Stock_95', 0):.2f}")
            f3.metric("Reorder Point",       f"{row.get('Reorder_Point', 0):.2f}")

            f4, f5, f6 = st.columns(3)
            f4.metric("CV",          f"{row.get('CV', 0):.2f}")
            f5.metric("Zero Ratio",  f"{row.get('Zero_Ratio', 0)*100:.0f}%")
            f6.metric("Demand Pattern", str(row.get("Demand_Pattern", "Unknown")))

        # Reasons
        reasons = row.get("reasons", [])
        if reasons:
            st.subheader("⚠️ Flagging Reasons")
            for code in reasons:
                label = REASON_LABELS.get(code, code)
                color = RISK_COLORS.get(row.get("risk_tier", "None"), "#ff7f0e")
                st.markdown(
                    f"<span style='background:{color}22;border-left:4px solid {color};"
                    f"padding:6px 12px;display:block;border-radius:4px;margin:4px 0'>"
                    f"🔸 **{label}**</span>",
                    unsafe_allow_html=True,
                )

        # Risk score
        st.subheader("🎯 Risk Score")
        conf = float(row.get("confidence", 0))
        st.progress(int(conf), text=f"{conf:.1f}% confidence — **{row.get('risk_tier','None')} Risk**")

        # ── Predictions card ──────────────────────────────────────────────
        if "recommended_action" in row.index or "recommended_action" in final.columns:
            st.subheader("🔮 Predictions")
            p1, p2 = st.columns(2)

            obsol = row.get("obsolescence_prob", None)
            if obsol is not None and not (isinstance(obsol, float) and obsol != obsol):
                p1.metric("Obsolescence Probability", f"{float(obsol):.1f}%")
            else:
                p1.metric("Obsolescence Probability", "N/A")

            runout = row.get("runout_status", None)
            p2.metric("Stock Runout", str(runout) if runout else "—")

            # Recommended action card
            action = row.get("recommended_action", None)
            if action:
                from engine.prediction import ACTION_COLORS as _AC
                act_color = _AC.get(action, "#1f77b4")
                st.markdown(
                    f"<div style='background:{act_color}22;border-left:4px solid {act_color};"
                    f"padding:10px 14px;border-radius:6px;margin:6px 0'>"
                    f"<b>Recommended Action:</b> "
                    f"<span style='color:{act_color}'><b>{action}</b></span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                justif = row.get("action_justification", "")
                if justif:
                    st.caption(justif)

            # Forecast metrics
            fcst_m = row.get("forecast_monthly", None)
            if fcst_m is not None and not (isinstance(fcst_m, float) and fcst_m != fcst_m):
                f1, f2, f3 = st.columns(3)
                f1.metric("Forecast / Month", f"{float(fcst_m):.2f}")
                f2.metric("Forecast 6 months", f"{float(row.get('forecast_6m', 0)):.1f}")
                f3.metric("Forecast 12 months", f"{float(row.get('forecast_12m', 0)):.1f}")
                method = row.get("forecast_method", "")
                if method:
                    st.caption(f"Method: {method}  |  Trend factor: {row.get('trend_factor', 1.0):.2f}×")

        # Similar materials
        top_sims  = row.get("top_similar_materials", [])
        top_scores = row.get("top_similar_scores", [])
        if top_sims:
            st.subheader("👥 Similar Materials (Part Family)")
            sim_rows = []
            for sm, ss in zip(top_sims, top_scores):
                sim_row = final[final["Material"] == sm]
                if sim_row.empty:
                    continue
                sim_rows.append({
                    "Material":    sm,
                    "Description": sim_row.iloc[0]["Description"][:60],
                    "Similarity":  f"{ss:.2%}",
                    "Risk":        sim_row.iloc[0].get("risk_tier", "None"),
                    "Days Dormant": sim_row.iloc[0].get("days_since_last_consumption", 9999),
                })
            if sim_rows:
                st.dataframe(pd.DataFrame(sim_rows), use_container_width=True)

    # ── RIGHT: Charts ─────────────────────────────────────────────────────
    with col_right:
        st.subheader("📉 Monthly Consumption (40 months)")
        if analyzer:
            series_df = analyzer.get_monthly_series(sel_mat)
            if not series_df.empty and series_df["consumed_qty"].sum() > 0:
                fig_ts = px.bar(
                    series_df,
                    x="YearMonth",
                    y="consumed_qty",
                    labels={"YearMonth": "Month", "consumed_qty": "Qty Consumed"},
                    color="consumed_qty",
                    color_continuous_scale="Blues",
                )
                fig_ts.update_layout(
                    showlegend=False,
                    coloraxis_showscale=False,
                    xaxis_tickangle=-45,
                    height=350,
                )
                st.plotly_chart(fig_ts, use_container_width=True)
            else:
                st.info("No consumption history for this material.")

        # Trend badge
        trend = row.get("trend_label", "No History")
        trend_color = TREND_COLORS.get(trend, "#aec7e8")
        st.markdown(
            f"<div style='text-align:center;padding:10px;"
            f"background:{trend_color}22;border-radius:8px;"
            f"border:1px solid {trend_color}'>"
            f"<b>Trend:</b> <span style='color:{trend_color}'>{trend}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

        if pd.notna(row.get("trend_slope")):
            st.caption(
                f"Slope: {row['trend_slope']:.4f} | last 12m vs prior 12m"
            )

        # Forecast bar chart
        fcst_m  = row.get("forecast_monthly")
        fcst_6  = row.get("forecast_6m")
        fcst_12 = row.get("forecast_12m")
        if fcst_m is not None and not (isinstance(fcst_m, float) and fcst_m != fcst_m) and float(fcst_m) > 0:
            st.subheader("📦 Forward Forecast")
            fcst_chart = pd.DataFrame({
                "Horizon":  ["3 months", "6 months", "12 months"],
                "Forecast": [
                    float(row.get("forecast_3m",  0)),
                    float(row.get("forecast_6m",  0)),
                    float(row.get("forecast_12m", 0)),
                ],
            })
            fig_fcst = px.bar(
                fcst_chart,
                x="Horizon",
                y="Forecast",
                color="Forecast",
                color_continuous_scale="Greens",
                labels={"Forecast": "Projected Qty"},
                height=280,
            )
            fig_fcst.update_layout(
                coloraxis_showscale=False,
                showlegend=False,
                margin=dict(t=20, b=20),
            )
            st.plotly_chart(fig_fcst, use_container_width=True)

        # Runout date marker
        runout_date = row.get("runout_date")
        if runout_date:
            st.info(f"📅 Estimated stock runout: **{runout_date}**")


# ══════════════════════════════════════════════════════════════════════════════
# Page 5 — Part Family Browser
# ══════════════════════════════════════════════════════════════════════════════

def page_family_browser():
    st.title("👥 Part Family Browser")

    results = _get_results()
    if results is None:
        st.info("Run the analysis first — go to **Home / Run Analysis**.")
        return

    final = results["final_df"]

    families = final[final["is_duplicate_flag"] & (final["family_id"].notna())]
    if families.empty:
        st.info("No duplicate families detected.")
        return

    # ── KPI row ────────────────────────────────────────────────────────────
    fam_counts = families["family_id"].value_counts()
    n_families = len(fam_counts)
    n_in_fams  = families["is_duplicate_flag"].sum()

    # Mixed families (have both active and dormant members)
    active_mats  = set(final[final["days_since_last_consumption"] <= 365]["Material"])
    def _is_mixed(fid):
        members = families[families["family_id"] == fid]["Material"]
        has_active  = any(m in active_mats for m in members)
        has_dormant = any(m not in active_mats for m in members)
        return has_active and has_dormant

    mixed_fams = sum(1 for fid in fam_counts.index if _is_mixed(fid))

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Families",         f"{n_families:,}")
    k2.metric("Mixed (Active+Dormant)", f"{mixed_fams:,}")
    k3.metric("Materials in Families",  f"{n_in_fams:,}")
    k4.metric("Solo Materials",         f"{(~final['is_duplicate_flag']).sum():,}")

    st.divider()

    # ── Family selector ────────────────────────────────────────────────────
    family_ids = fam_counts.index.tolist()

    def _family_label(fid):
        members = families[families["family_id"] == fid]
        count   = len(members)
        sample  = members["Description"].iloc[0][:40]
        return f"{fid} ({count} members) — {sample}…"

    sel_fid = st.selectbox(
        "Select a Part Family",
        family_ids,
        format_func=_family_label,
    )

    if sel_fid:
        members_df = final[final["family_id"] == sel_fid].copy()
        members_df["Active"] = members_df["Material"].isin(active_mats)
        members_df["Active"] = members_df["Active"].map({True: "✅ Active", False: "⚠️ Dormant"})

        show_cols = [
            "Material", "Description", "Active", "risk_tier",
            "confidence", "days_since_last_consumption",
            "stock_balance", "ABC_Class",
        ]
        show_cols = [c for c in show_cols if c in members_df.columns]

        st.subheader(f"Family: {sel_fid} — {len(members_df)} members")
        st.dataframe(
            members_df[show_cols].rename(columns={
                "risk_tier":                   "Risk",
                "confidence":                  "Conf %",
                "days_since_last_consumption": "Days Dormant",
                "stock_balance":               "Stock",
                "ABC_Class":                   "ABC",
            }),
            use_container_width=True,
            column_config={
                "Conf %": st.column_config.ProgressColumn(
                    "Conf %", min_value=0, max_value=100, format="%.1f"
                ),
            },
        )

        # Similarity heatmap (only for small families)
        if len(members_df) <= 15 and results.get("family_df") is not None:
            st.subheader("🔥 Pairwise Similarity Heatmap")
            st.caption("Cosine similarity between member descriptions")

            detector = DuplicateDetector.__new__(DuplicateDetector)
            detector.master_df  = results["master_df"]
            detector.embeddings = None

            # Try to load cached embeddings for heatmap
            from utils.constants import EMBED_CACHE, MATID_CACHE
            import pickle, numpy as np

            if EMBED_CACHE.exists() and MATID_CACHE.exists():
                with open(MATID_CACHE, "rb") as f:
                    all_ids = pickle.load(f)
                embeddings = np.load(str(EMBED_CACHE))
                id_to_idx  = {m: i for i, m in enumerate(all_ids)}

                member_ids = members_df["Material"].tolist()
                indices    = [id_to_idx[m] for m in member_ids if m in id_to_idx]

                if len(indices) >= 2:
                    sub_emb = embeddings[indices]
                    sim_mat = sub_emb @ sub_emb.T
                    labels  = [f"{m[:15]}" for m in member_ids if m in id_to_idx]

                    fig_hm = go.Figure(
                        data=go.Heatmap(
                            z=sim_mat,
                            x=labels,
                            y=labels,
                            colorscale="RdYlGn",
                            zmin=0,
                            zmax=1,
                        )
                    )
                    fig_hm.update_layout(height=400)
                    st.plotly_chart(fig_hm, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# Page 6 — Predictions Dashboard
# ══════════════════════════════════════════════════════════════════════════════

def page_predictions():
    st.title("📈 Predictions Dashboard")
    st.caption("Forward-looking: demand forecast · stock runout · obsolescence probability · recommended actions")

    results = _get_results()
    if results is None:
        st.info("Run the analysis first — go to **Home / Run Analysis**.")
        return

    final       = results["final_df"]
    pred_engine = results.get("pred_engine")

    from engine.prediction import (
        ACTION_SCRAP, ACTION_RETURN_SUPP, ACTION_REDUCE_STOCK,
        ACTION_ENG_REVIEW, ACTION_CLEAN_MASTER, ACTION_MONITOR, ACTION_KEEP,
    )

    # ── KPI row ────────────────────────────────────────────────────────────
    high_obsol   = int((final["obsolescence_prob"] >= 70).sum()) if "obsolescence_prob" in final.columns else 0
    needs_scrap  = int((final["recommended_action"] == ACTION_SCRAP).sum()) if "recommended_action" in final.columns else 0
    runout_12m   = int(
        final[final["runout_months"].notna() & (final["runout_months"] <= 12)].shape[0]
    ) if "runout_months" in final.columns else 0
    eng_reviews  = int((final["recommended_action"] == ACTION_ENG_REVIEW).sum()) if "recommended_action" in final.columns else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("High Obsolescence ≥70%",       f"{high_obsol:,}")
    c2.metric("Scrap / Write-off",             f"{needs_scrap:,}")
    c3.metric("Stock Depletes < 12 months",    f"{runout_12m:,}")
    c4.metric("Engineering Reviews Needed",    f"{eng_reviews:,}")

    if pred_engine and pred_engine.obsol_auc:
        st.caption(
            f"🤖 Obsolescence model (time-split XGBoost) · "
            f"Training AUC = **{pred_engine.obsol_auc:.3f}** "
            f"(train: Oct 2022–Jan 2025 → label: Feb 2025–Jan 2026)"
        )

    st.divider()

    # ── Row 1: Action distribution + Obsolescence histogram ───────────────
    col1, col2 = st.columns(2)

    with col1:
        if "recommended_action" in final.columns:
            act_counts = final["recommended_action"].value_counts().reset_index()
            act_counts.columns = ["Action", "Count"]
            fig_act = px.bar(
                act_counts,
                x="Count",
                y="Action",
                orientation="h",
                title="Recommended Actions — All Materials",
                color="Action",
                color_discrete_map=ACTION_COLORS,
            )
            fig_act.update_layout(showlegend=False, yaxis_title="",
                                  yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig_act, use_container_width=True)
        else:
            st.info("No recommended actions computed.")

    with col2:
        if "obsolescence_prob" in final.columns:
            fig_hist = px.histogram(
                final[final["obsolescence_prob"].notna()],
                x="obsolescence_prob",
                nbins=25,
                title="Obsolescence Probability Distribution",
                labels={"obsolescence_prob": "Obsolescence Probability (%)"},
                color_discrete_sequence=["#ff7f0e"],
            )
            fig_hist.add_vline(x=70, line_dash="dash", line_color="red",
                               annotation_text="70% threshold")
            fig_hist.update_layout(bargap=0.05)
            st.plotly_chart(fig_hist, use_container_width=True)

    # ── Row 2: Runout status donut + Forecast method bar ──────────────────
    col3, col4 = st.columns(2)

    with col3:
        if "runout_status" in final.columns:
            rc = final["runout_status"].value_counts().reset_index()
            rc.columns = ["Status", "Count"]
            fig_runout = px.pie(
                rc, names="Status", values="Count",
                hole=0.4,
                title="Stock Runout Status Distribution",
            )
            fig_runout.update_traces(textposition="outside", textinfo="percent+label")
            st.plotly_chart(fig_runout, use_container_width=True)

    with col4:
        if "forecast_method" in final.columns:
            mc = final["forecast_method"].value_counts().reset_index()
            mc.columns = ["Method", "Count"]
            fig_method = px.bar(
                mc, x="Count", y="Method", orientation="h",
                title="Forecast Method Applied",
                color_discrete_sequence=["#1f77b4"],
            )
            fig_method.update_layout(yaxis_title="",
                                     yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig_method, use_container_width=True)

    st.divider()

    # ── Top obsolescence risk table (materials with stock) ────────────────
    st.subheader("🔝 Highest Obsolescence Risk — Materials with Stock")

    if "obsolescence_prob" in final.columns:
        top_tbl = (
            final[final["stock_balance"] > 0]
            .nlargest(50, "obsolescence_prob")
        )
        top_cols = [
            "Material", "Description", "ABC_Class", "obsolescence_prob",
            "recommended_action", "runout_status", "forecast_monthly",
            "stock_balance", "risk_tier",
        ]
        top_cols = [c for c in top_cols if c in top_tbl.columns]

        st.dataframe(
            top_tbl[top_cols].rename(columns={
                "ABC_Class":          "ABC",
                "obsolescence_prob":  "Obsol %",
                "recommended_action": "Action",
                "runout_status":      "Runout",
                "forecast_monthly":   "Fcst/Month",
                "stock_balance":      "Stock",
                "risk_tier":          "Risk",
            }),
            use_container_width=True,
            height=420,
            column_config={
                "Obsol %": st.column_config.ProgressColumn(
                    "Obsol %", min_value=0, max_value=100, format="%.1f"
                ),
            },
        )

    # ── Materials running out soon ────────────────────────────────────────
    st.divider()
    st.subheader("⏳ Materials Running Out Within 6 Months")

    if "runout_months" in final.columns:
        soon = final[
            final["runout_months"].notna() &
            (final["runout_months"] > 0) &
            (final["runout_months"] <= 6)
        ].sort_values("runout_months")

        if soon.empty:
            st.success("No materials projected to run out within 6 months.")
        else:
            soon_cols = [
                "Material", "Description", "stock_balance", "forecast_monthly",
                "runout_months", "runout_date", "ABC_Class",
            ]
            soon_cols = [c for c in soon_cols if c in soon.columns]
            st.dataframe(
                soon[soon_cols].rename(columns={
                    "stock_balance":    "Stock",
                    "forecast_monthly": "Fcst/Month",
                    "runout_months":    "Months Left",
                    "runout_date":      "Runout Date",
                    "ABC_Class":        "ABC",
                }),
                use_container_width=True,
                height=350,
            )


# ══════════════════════════════════════════════════════════════════════════════
# Page 7 — Export
# ══════════════════════════════════════════════════════════════════════════════

def page_export():
    st.title("📤 Export Flagged Materials")

    results = _get_results()
    if results is None:
        st.info("Run the analysis first — go to **Home / Run Analysis**.")
        return

    final   = results["final_df"]
    flagged = final[final["is_flagged"]].copy()

    st.markdown(f"**{len(flagged):,}** flagged materials ready to export.")

    # Filters reminder
    col1, col2 = st.columns(2)
    with col1:
        sel_risk = st.multiselect(
            "Filter by Risk Tier",
            ["High", "Medium", "Low"],
            default=["High", "Medium", "Low"],
        )
    with col2:
        fmt = st.radio("Format", ["Excel (.xlsx)", "CSV (.csv)"], horizontal=True)

    export_df = flagged[flagged["risk_tier"].isin(sel_risk)].copy()

    # Serialise lists to strings for export
    export_df["reasons"] = export_df["reasons"].apply(
        lambda r: " | ".join(r) if isinstance(r, list) else ""
    )
    export_df["top_similar_materials"] = export_df["top_similar_materials"].apply(
        lambda r: ", ".join(r) if isinstance(r, list) else ""
    )
    export_df["top_similar_scores"] = export_df["top_similar_scores"].apply(
        lambda r: ", ".join(f"{s:.2f}" for s in r) if isinstance(r, list) else ""
    )

    st.markdown(f"**Exporting {len(export_df):,}** materials.")
    st.dataframe(export_df.head(20), use_container_width=True)

    if fmt == "Excel (.xlsx)":
        # Build summary sheet
        tier_summary = final["risk_tier"].value_counts().reset_index()
        tier_summary.columns = ["Risk Tier", "Count"]

        family_summary = (
            final[final["is_duplicate_flag"]]
            .groupby("family_id")
            .agg(
                members=("Material", "count"),
                active_members=("Material", lambda m:
                    sum(1 for x in m if
                        final.loc[final["Material"]==x, "days_since_last_consumption"]
                        .fillna(9999).iloc[0] <= 365)
                ),
            )
            .reset_index()
        )

        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="xlsxwriter") as writer:
            export_df.to_excel(writer, sheet_name="Flagged Materials", index=False)
            tier_summary.to_excel(writer, sheet_name="Summary", index=False)
            family_summary.to_excel(writer, sheet_name="Part Families", index=False)

        st.download_button(
            label="⬇️  Download Excel",
            data=buf.getvalue(),
            file_name="flagged_materials.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
        )
    else:
        csv_data = export_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️  Download CSV",
            data=csv_data,
            file_name="flagged_materials.csv",
            mime="text/csv",
            type="primary",
        )


# ══════════════════════════════════════════════════════════════════════════════
# Router
# ══════════════════════════════════════════════════════════════════════════════

def main():
    choice = render_sidebar()

    if   "Home"        in choice: page_home()
    elif "Summary"     in choice: page_summary()
    elif "Flagged"     in choice: page_flagged_table()
    elif "Detail"      in choice: page_material_detail()
    elif "Family"      in choice: page_family_browser()
    elif "Predictions" in choice: page_predictions()
    elif "Export"      in choice: page_export()
    else:                         page_home()


if __name__ == "__main__":
    main()
