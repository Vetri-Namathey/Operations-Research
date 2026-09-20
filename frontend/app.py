"""
frontend/app.py

Interactive Operations Research Web Dashboard for Texas Electric Power Dispatch,
Spatial Transmission Allocation, and Multi-Objective Goal Programming.

Run via:
  streamlit run frontend/app.py
  or
  streamlit run app.py
"""

import os
import sys
import io
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

# Add root directory to sys.path so backend imports succeed
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from backend.data_loader import (
    load_tx_fleet,
    get_optimization_set,
    standardize_fleet_frame,
    DEMAND_D_MWH,
    RENEWABLE_CODES
)
from backend.model1_dispatch import (
    solve_model1,
    compute_emission_frontier
)
from backend.model2_transmission import (
    solve_model2_transmission,
    TEXAS_DEMAND_CENTERS,
    DEFAULT_WHEELING_RATE_USD_PER_MWH_KM
)
from backend.model3_goal_programming import (
    solve_model3_goal_programming
)
from backend.analytics import (
    get_fleet_kpis,
    fleet_summary_by_fuel,
    data_quality_report,
    plot_installed_capacity_by_source,
    plot_unit_size_distribution,
    plot_merit_order_curve,
    plot_cost_vs_emissions,
    plot_cost_source_breakdown
)
from frontend.components import (
    render_header,
    render_kpi_card,
    render_shadow_price_box,
    render_footer,
    plot_fuel_mix_donut
)

# Page configuration
st.set_page_config(
    page_title="Texas Power Dispatch & Transmission OR Framework",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load CSS
css_path = os.path.join(os.path.dirname(__file__), "styles.css")
if os.path.exists(css_path):
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


# Cache dataset loading
@st.cache_data(show_spinner=False)
def get_cached_data():
    df = load_tx_fleet()
    eligible = get_optimization_set(df)
    kpis = get_fleet_kpis(df)
    return df, eligible, kpis


@st.cache_data(show_spinner=False)
def load_uploaded_fleet(file_bytes: bytes) -> pd.DataFrame:
    """Reads an uploaded CSV (full processed schema or the simple schema) into the
    frame the models expect. See backend.data_loader.standardize_fleet_frame."""
    return standardize_fleet_frame(pd.read_csv(io.BytesIO(file_bytes)))


STAT_OPTIONS = {
    "fuel_table": "Summary statistics by fuel",
    "describe": "Descriptive statistics (numeric columns)",
    "quality": "Data quality & eligibility report",
    "capacity": "Chart: installed capacity by fuel",
    "size": "Chart: unit-size distribution",
    "merit": "Chart: merit-order supply curve",
    "cost_em": "Chart: cost vs. emission intensity",
    "provenance": "Chart: fuel-cost data provenance",
}
_CHART_FUNCS = {
    "capacity": (plot_installed_capacity_by_source, "all"),
    "size": (plot_unit_size_distribution, "all"),
    "merit": (plot_merit_order_curve, "eligible"),
    "cost_em": (plot_cost_vs_emissions, "eligible"),
    "provenance": (plot_cost_source_breakdown, "all"),
}


@st.cache_data(show_spinner=False)
def chart_png(kind: str, fleet_df: pd.DataFrame, eligible_df: pd.DataFrame) -> bytes:
    """Renders one analytics chart to PNG bytes. Cached per dataset, so reruns don't
    rebuild figures, and every figure is closed (no matplotlib figure leak)."""
    func, which = _CHART_FUNCS[kind]
    fig = func(fleet_df if which == "all" else eligible_df)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


@st.cache_data(show_spinner=False)
def get_cached_frontier(fleet_df: pd.DataFrame) -> pd.DataFrame:
    """Caches the 7-point emission-cap frontier sweep so it isn't re-solved
    (7 extra LP solves) on every unrelated widget interaction anywhere in the
    app -- st.tabs() bodies all execute on every rerun regardless of which
    tab is visually active."""
    return compute_emission_frontier(df=fleet_df)


df, eligible, kpis = get_cached_data()

# --------------------------------------------------------------------------
# SIDEBAR
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div style="font-size:44px;line-height:1;margin-bottom:4px;">⚡</div>', unsafe_allow_html=True)
    st.title("OR Power Suite")
    st.caption("Operations Research Framework (23MNG336)")

    st.markdown("---")
    st.markdown("### 👥 Group 13 Team")
    st.markdown(
        """
        - **K S Venkatram** (`CB.SC.U4AIE23236`)
        - **Sanggit Saaran K C S** (`CB.SC.U4AIE23247`)
        - **Vishal Seshadri B** (`CB.SC.U4AIE23260`)
        - **Surya HA** (`CB.SC.U4AIE23267`)
        """
    )
    st.caption("Batch: AIE-C · Course: 23MNG336")
    st.markdown("---")

    # --------------------------------------------------------------------
    # Dataset source: cached fleet CSV, or an uploaded replacement.
    # Placed before "Data Pipeline Status" and every tab, so a successful
    # upload is reflected everywhere in the app on this same rerun.
    # --------------------------------------------------------------------
    st.markdown("### 📂 Dataset Source")
    uploaded = st.file_uploader(
        "Load generator dataset (CSV)",
        type="csv",
        help="Optional. Replaces the built-in Texas fleet for this session. Accepts the full "
             "processed schema (Datasets/processed_tx_fleet.csv) or the simple template below "
             "(missing derived columns are computed automatically)."
    )
    dataset_label = "cached Texas fleet"
    if uploaded is not None:
        try:
            df = load_uploaded_fleet(uploaded.getvalue())
            eligible = get_optimization_set(df)
            kpis = get_fleet_kpis(df)
            dataset_label = f"uploaded: {uploaded.name}"
            st.success(f"Loaded {kpis['total_units']:,} generators, {kpis['total_mw']:,.0f} MW")
            st.caption(f"Source: uploaded — **{uploaded.name}**")
        except Exception as exc:
            st.error(f"Could not load '{uploaded.name}' — {exc}")
            st.caption(f"Falling back to cached dataset: {kpis['total_units']:,} generators, {kpis['total_mw']:,.0f} MW")
    else:
        st.info(f"Loaded {kpis['total_units']:,} generators, {kpis['total_mw']:,.0f} MW")
        st.caption("Source: cached `Datasets/processed_tx_fleet.csv`")

    _template = (
        get_cached_data()[0]
        [["Plant Code", "Generator ID", "Nameplate Capacity (MW)", "Energy Source 1",
          "Latitude", "Longitude", "cost_per_mwh_filled", "emission_rate_t_per_mwh", "capacity_factor_clipped"]]
        .rename(columns={"cost_per_mwh_filled": "cost_per_mwh", "capacity_factor_clipped": "capacity_factor"})
        .head(25)
    )
    st.download_button(
        "⬇ Download simple CSV template",
        data=_template.to_csv(index=False),
        file_name="generator_dataset_template.csv",
        mime="text/csv",
        use_container_width=True,
    )

    # A different dataset invalidates every previously solved model and generated statistic.
    _sig = (dataset_label, len(df), round(float(kpis["total_mw"]), 1))
    if st.session_state.get("dataset_sig") != _sig:
        for _k in ("m1_result", "m2_result", "m3_result", "stats_selection"):
            st.session_state.pop(_k, None)
        st.session_state["dataset_sig"] = _sig

    st.markdown("---")
    st.markdown("### 📁 Data Pipeline Status")
    st.success(f"✓ {kpis['total_units']:,} Generators Loaded")
    st.info(f"✓ {kpis['total_mw']/1000:,.1f} GW Nameplate Capacity")
    st.info(f"✓ {len(eligible):,} Units in Optimization Set")
    st.info(f"✓ {eligible['max_energy_mwh'].sum()/1e6:,.0f} TWh deliverable energy")

    if st.button("🔄 Clear Cache & Reload Data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

# --------------------------------------------------------------------------
# MAIN APP
# --------------------------------------------------------------------------
render_header(kpis['total_units'], kpis['total_mw'])

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Fleet Analytics & Profiling",
    "⚡ Model 1: Economic Dispatch (LP)",
    "🌐 Model 2: Spatial Transmission",
    "🎯 Model 3: Goal Programming",
    "📑 Policy Scenarios & Exports"
])

# ==========================================================================
# TAB 1: FLEET PROFILING
# ==========================================================================
with tab1:
    st.subheader("Texas Generating Fleet Profile (2024)")
    st.markdown(
        "Descriptive statistics and merit-order supply characteristics joining **EIA-860**, **EIA-923**, and **EPA eGRID**."
    )
    
    # KPI Row
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Total Generators", f"{kpis['total_units']:,}", "Operable units in dataset", "neutral")
    with c2:
        render_kpi_card("Total Capacity", f"{kpis['total_mw']/1000:,.1f} GW", f"{kpis['total_mw']:,.0f} MW nameplate", "positive")
    with c3:
        render_kpi_card("Renewable Share", f"{kpis['renewable_share_pct']:.1f}%", f"{kpis['renewable_mw']/1000:,.1f} GW wind/solar/hydro", "positive")
    with c4:
        render_kpi_card("Fossil Fleet", f"{kpis['fossil_share_pct']:.1f}%", f"{kpis['fossil_mw']/1000:,.1f} GW gas & coal", "neutral")
    with c5:
        render_kpi_card("Annual Retail Demand", f"{DEMAND_D_MWH/1e6:,.1f} TWh",
                        f"Texas 2024 (EIA) · fleet can deliver {eligible['max_energy_mwh'].sum()/1e6:,.0f} TWh", "neutral")
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    # ------------------------------------------------------------------
    # Statistics on demand: the user picks analyses, then generates them.
    # ------------------------------------------------------------------
    st.markdown("#### 🧮 Statistics on demand")
    st.caption("Choose which analyses to run on the dataset currently loaded, then press **Generate statistics**.")
    stat_choice = st.multiselect(
        "Analyses to generate",
        options=list(STAT_OPTIONS.keys()),
        default=["fuel_table", "capacity"],
        format_func=lambda k: STAT_OPTIONS[k],
        key="stat_choice",
    )
    sb1, sb2, _sb3 = st.columns([1.2, 0.8, 3])
    with sb1:
        if st.button("📊 Generate statistics", type="primary", use_container_width=True,
                     disabled=not stat_choice, key="btn_generate_stats"):
            st.session_state["stats_selection"] = list(stat_choice)
    with sb2:
        if st.button("Clear results", use_container_width=True, key="btn_clear_stats"):
            st.session_state.pop("stats_selection", None)

    selected_stats = st.session_state.get("stats_selection")
    if not selected_stats:
        st.info("No statistics generated yet. Pick analyses above and click **Generate statistics**.")
    else:
        if "fuel_table" in selected_stats:
            st.markdown("##### Summary statistics by fuel")
            st.dataframe(fleet_summary_by_fuel(df), use_container_width=True, hide_index=True)
        if "describe" in selected_stats:
            st.markdown("##### Descriptive statistics (numeric columns)")
            _num_cols = ["Nameplate Capacity (MW)", "cost_per_mwh_filled", "emission_rate_t_per_mwh",
                         "capacity_factor_clipped", "max_energy_mwh"]
            st.dataframe(df[_num_cols].describe().T.round(3), use_container_width=True)
        if "quality" in selected_stats:
            st.markdown("##### Data quality & eligibility")
            st.dataframe(data_quality_report(df), use_container_width=True, hide_index=True)
        chart_keys = [k for k in ("capacity", "size", "merit", "cost_em", "provenance") if k in selected_stats]
        for i in range(0, len(chart_keys), 2):
            for col, key in zip(st.columns(2), chart_keys[i:i + 2]):
                with col:
                    st.image(chart_png(key, df, eligible), use_container_width=True)

    with st.expander("🔍 View Filterable Fleet Master Table (First 100 rows)"):
        _fuel_options = sorted(df["Energy Source 1"].dropna().unique())
        _fuel_default = [f for f in ["NG", "WND", "SUN", "NUC", "SUB"] if f in _fuel_options] or _fuel_options[:5]
        fuel_filter = st.multiselect("Filter by Energy Source", options=_fuel_options, default=_fuel_default)
        filtered_view = df[df["Energy Source 1"].isin(fuel_filter)]
        _table_cols = [c for c in [
            "Plant Code", "Generator ID", "Energy Source 1", "Prime Mover",
            "Nameplate Capacity (MW)", "cost_per_mwh_filled", "emission_rate_t_per_mwh",
            "capacity_factor_clipped", "cost_source", "Latitude", "Longitude"
        ] if c in filtered_view.columns]
        st.dataframe(filtered_view[_table_cols].head(100), use_container_width=True)

# ==========================================================================
# TAB 2: MODEL 1 - LP ECONOMIC DISPATCH
# ==========================================================================
with tab2:
    st.subheader("Model 1 — Emission-Constrained Economic Dispatch (LP)")
    st.markdown(
        """
        Solves least-cost generation dispatch subject to statewide demand, individual generator nameplate capacities and capacity factors,
        a renewable portfolio quota ($\rho$), and a carbon emission ceiling ($E$).
        """
    )
    
    col_ctrl, col_res = st.columns([1, 2.5])
    
    with col_ctrl:
        st.markdown("#### ⚙️ Policy Parameters")
        # Integer GWh slider: the default (Texas 2024 retail sales) lands exactly on the grid,
        # so the UI reproduces the documented results, and there is no float step-alignment risk.
        m1_demand_gwh = st.slider(
            "Statewide Demand (GWh / year)",
            min_value=300_000,
            max_value=600_000,
            value=int(round(DEMAND_D_MWH / 1000.0)),
            step=1,
            help="Annual electricity demand (GWh). Default = Texas 2024 retail sales (EIA), 505.431 TWh."
        )
        st.caption(f"= {m1_demand_gwh / 1000:,.3f} TWh per year")
        m1_demand = float(m1_demand_gwh) * 1000.0
        
        m1_cap_pct = st.slider(
            "Carbon Emission Cap (E as % of Uncapped Baseline)",
            min_value=60,
            max_value=100,
            value=90,
            step=2,
            help="Ceiling on total statewide fleet CO2 emissions relative to uncapped least-cost dispatch."
        ) / 100.0
        
        m1_rho = st.slider(
            "Renewable Generation Floor (ρ)",
            min_value=0.0,
            max_value=0.50,
            value=0.20,
            step=0.05,
            help="Minimum fraction of total dispatched generation that must come from wind, solar, or hydro."
        )
        
        m1_ranging = st.checkbox("Compute Cost-Coefficient Ranging Sensitivity", value=True)
        run_m1 = st.button("🚀 Solve Model 1 Dispatch", type="primary", use_container_width=True)

    # Persist the current policy-parameter slider values so Tab 3 (Model 2) can
    # read one consistent demand / renewable-floor figure, regardless of whether
    # Model 1 has actually been solved yet.
    st.session_state["m1_demand"] = m1_demand
    st.session_state["m1_rho"] = m1_rho
    st.session_state["m1_cap_pct"] = m1_cap_pct

    if run_m1:
        with st.spinner("Solving Model 1 (CBC linear program)..."):
            m1_res = solve_model1(
                df=eligible,
                demand_mwh=m1_demand,
                emission_cap_fraction=m1_cap_pct,
                rho_floor=m1_rho,
                compute_ranging=m1_ranging
            )
        st.session_state["m1_result"] = m1_res

    with col_res:
        m1_res = st.session_state.get("m1_result")
        if m1_res is None:
            st.info("Set the policy parameters and click **Solve Model 1 Dispatch** to run the optimization.")
        elif m1_res["status"] == "Optimal":
            # KPIs
            m_c1, m_c2, m_c3, m_c4 = st.columns(4)
            with m_c1:
                render_kpi_card(
                    "Total System Cost",
                    f"${m1_res['total_cost']/1e9:.2f} B",
                    f"+${m1_res['cost_increase_usd']/1e6:,.1f} M (+{m1_res['cost_increase_pct']:.1%})",
                    "negative" if m1_res['cost_increase_usd'] > 0 else "neutral"
                )
            with m_c2:
                render_kpi_card(
                    "Fleet CO₂ Emissions",
                    f"{m1_res['total_emissions_tonnes']/1e6:.2f} Mt",
                    f"-{m1_res['emission_reduction_tonnes']/1e6:,.2f} Mt (-{m1_res['emission_reduction_pct']:.1%})",
                    "positive"
                )
            with m_c3:
                render_kpi_card(
                    "Renewable Penetration",
                    f"{m1_res['renewable_share']:.2%}",
                    f"Floor target: {m1_rho:.0%}",
                    "positive"
                )
            with m_c4:
                render_kpi_card(
                    "Implicit Carbon Price",
                    f"${m1_res['implicit_carbon_price']:.2f} / t",
                    f"Marginal cap cost (−π_E)",
                    "positive" if m1_res['implicit_carbon_price'] > 0 else "neutral"
                )
                
            # Dual variable badge
            render_shadow_price_box(
                m1_res['implicit_carbon_price'],
                m1_res['system_marginal_cost'],
                m1_res['renewable_shadow_price']
            )
            
            # Mix & Top Dispatched
            p_c1, p_c2 = st.columns([1.2, 1.8])
            with p_c1:
                donut_fig = plot_fuel_mix_donut(m1_res["fuel_mix"])
                st.pyplot(donut_fig, use_container_width=True)
                plt.close(donut_fig)
            with p_c2:
                st.markdown("##### ⚡ Generation Mix by Fuel Type")
                disp_mix = m1_res["fuel_mix"].copy()
                disp_mix["dispatched_gwh"] = disp_mix["dispatched_mwh"] / 1000.0
                disp_mix["generation_share_pct"] = disp_mix["generation_share"] * 100.0
                st.dataframe(
                    disp_mix[["Energy Source 1", "dispatched_gwh", "generation_share_pct", "avg_cost_per_mwh", "emissions_tonnes"]].rename(
                        columns={
                            "Energy Source 1": "Fuel",
                            "dispatched_gwh": "Dispatched (GWh)",
                            "generation_share_pct": "Share (%)",
                            "avg_cost_per_mwh": "Avg $/MWh",
                            "emissions_tonnes": "Emissions (t CO2)"
                        }
                    ),
                    use_container_width=True
                )
                
            # Generator dispatch state
            st.markdown(
                f"**Generator Status:** 🟢 **{m1_res['binding_generators']:,}** Binding at Max Capacity | "
                f"⚪ **{m1_res['idle_generators']:,}** Idle (0 MWh) | "
                f"🔵 **{max(0, m1_res['interior_generators']):,}** Marginal / Interior Units"
            )
            
            # Ranging Table
            if m1_ranging and m1_res["ranging"]:
                st.markdown("---")
                st.subheader("🎯 Cost Coefficient Ranging (Allowable Perturbations)")
                st.caption(
                    "Allowable decrease and increase in unit generation cost ($/MWh) before optimal dispatch basis alters."
                )
                ranging_df = pd.DataFrame(m1_res["ranging"])
                st.dataframe(ranging_df, use_container_width=True)
        else:
            st.error(f"❌ Optimization Infeasible: {m1_res.get('message')}")
            if "min_feasible_emissions" in m1_res:
                st.warning(
                    f"Minimum feasible emissions achievable by this fleet is {m1_res['min_feasible_emissions']/1e6:,.2f} Mt CO₂. "
                    f"Selected cap ({m1_res.get('emission_cap', 0)/1e6:,.2f} Mt CO₂) is below physical fleet limits."
                )

# ==========================================================================
# TAB 3: MODEL 2 - SPATIAL TRANSMISSION & TRANSPORTATION PROBLEM
# ==========================================================================
with tab3:
    st.subheader("Model 2 — Power Transmission & Spatial Allocation (Transportation LP)")
    st.markdown(
        f"""
        Solves power wheeling and transmission delivery from {len(eligible):,} generators to major Texas demand centers
        (Houston, DFW, San Antonio, Austin, El Paso, Corpus Christi, Lubbock) based on **Great-Circle Haversine distances**.
        """
    )
    
    t_c1, t_c2 = st.columns([1, 2.5])
    with t_c1:
        st.markdown("#### ⚙️ Transmission Settings")
        _tau_min, _tau_step = 0.005, 0.001
        _tau_default = round((float(DEFAULT_WHEELING_RATE_USD_PER_MWH_KM) - _tau_min) / _tau_step) * _tau_step + _tau_min
        tau_val = st.slider(
            "Transmission Wheeling Rate (τ in $/MWh/km)",
            min_value=_tau_min,
            max_value=0.050,
            value=round(_tau_default, 3),
            step=_tau_step,
            format="$%.3f"
        )
        co_opt = st.radio(
            "Optimization Mode",
            options=["Co-Optimized (Generation + Transmission)", "Pure Wheeling Minimization (τ · d_ij)"],
            index=0
        )

        # Demand and renewable floor are linked to Tab 2's current sliders so both
        # tabs always reflect one consistent scenario. Falls back to Tab 2's own
        # slider defaults if Tab 2's block hasn't set them yet this run.
        linked_demand = st.session_state.get("m1_demand", float(DEMAND_D_MWH))
        linked_rho = st.session_state.get("m1_rho", 0.20)
        m1_result = st.session_state.get("m1_result")
        model1_ready = m1_result is not None and m1_result.get("status") == "Optimal"

        st.caption(
            f"Linked from Model 1: demand = {linked_demand/1e6:,.1f} TWh, renewable floor = {linked_rho:.0%}"
        )
        if not model1_ready:
            st.warning("Run Model 1 first to set a consistent demand and emission scenario.")

        run_m2 = st.button(
            "🚀 Solve Model 2 Transmission",
            type="primary",
            use_container_width=True,
            disabled=not model1_ready
        )

    if run_m2 and model1_ready:
        with st.spinner("Solving Model 2 (transportation LP across demand centers)..."):
            m2_res = solve_model2_transmission(
                df=eligible,
                total_demand_mwh=linked_demand,
                tau_wheeling_rate=tau_val,
                co_optimize=("Co-Optimized" in co_opt),
                emission_cap_tonnes=m1_result["emission_cap"],
                rho_floor=linked_rho
            )
        st.session_state["m2_result"] = m2_res

    with t_c2:
        m2_res = st.session_state.get("m2_result")
        if m2_res is None:
            st.info("Set transmission parameters and click **Solve Model 2 Transmission** to run the optimization.")
        elif m2_res["status"] == "Optimal":
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                render_kpi_card("Total Delivered Cost", f"${m2_res['total_delivered_cost']/1e9:.2f} B", f"${m2_res['avg_delivered_cost_per_mwh']:.2f} / MWh delivered", "neutral")
            with k2:
                render_kpi_card("Generation Cost", f"${m2_res['total_generation_cost']/1e9:.2f} B", "Energy production cost", "neutral")
            with k3:
                render_kpi_card("Transmission Wheeling", f"${m2_res['total_transmission_cost']/1e6:.1f} M", f"{tau_val*1000:.1f} $/MWh per 1,000 km", "neutral")
            with k4:
                render_kpi_card("Avg Wheeling Distance", f"{m2_res['weighted_avg_distance_km']:.1f} km", "Fleet-to-demand center", "positive")
                
            st.markdown("##### 🏙️ Regional Demand Center Deliveries & Locational Marginal Prices (LMP)")
            city_df = m2_res["city_summary"].copy()
            st.dataframe(
                city_df[[
                    "Demand Center", "Zone", "Delivered Share (%)", "Avg Delivery Distance (km)",
                    "Generation Cost ($M)", "Transmission Cost ($M)", "Locational Marginal Price ($/MWh)", "Renewable Share (%)"
                ]],
                use_container_width=True
            )
            
            st.markdown("##### 🛣️ Top Dispatched Plant-to-City Transmission Corridors")
            st.dataframe(m2_res["top_corridors"].head(15), use_container_width=True)
        else:
            st.error(f"❌ Model 2 Failed: {m2_res.get('message')}")

# ==========================================================================
# TAB 4: MODEL 3 - MULTI-OBJECTIVE GOAL PROGRAMMING
# ==========================================================================
with tab4:
    st.subheader("Model 3 — Multi-Objective Goal Programming")
    st.markdown(
        """
        Reconciles conflicting economic, carbon reduction, and renewable expansion targets when strict LP constraints cause infeasibility.
        Formulates weighted normalized deviational penalties:
        $$\\min P = w_1 \\frac{d_1^+}{T_C} + w_2 \\frac{d_2^+}{T_E} + w_3 \\frac{d_3^-}{T_R}$$
        """
    )
    
    g_c1, g_c2 = st.columns([1, 2.5])
    
    with g_c1:
        st.markdown("#### 🎯 Aspiration Targets")
        g_cost_pct = st.slider("Cost Target (T_C as % of baseline)", 80, 105, 95, 1) / 100.0
        g_emiss_pct = st.slider("Emissions Target (T_E as % of baseline)", 60, 100, 85, 1) / 100.0
        g_renew_pct = st.slider("Renewable Target (T_R % of demand)", 20, 50, 35, 1) / 100.0
        
        st.markdown("#### ⚖️ Priority Weights")
        w_cost = st.slider("Weight on Cost Overrun (w₁)", 0.1, 5.0, 1.0, 0.1)
        w_emiss = st.slider("Weight on Emission Overrun (w₂)", 0.1, 5.0, 1.0, 0.1)
        w_renew = st.slider("Weight on Renewable Under-target (w₃)", 0.1, 5.0, 1.0, 0.1)
        
        run_m3 = st.button("🚀 Solve Goal Program", type="primary", use_container_width=True)

    if run_m3:
        with st.spinner("Solving Model 3 (weighted goal program)..."):
            m3_res = solve_model3_goal_programming(
                df=eligible,
                cost_target_pct_of_baseline=g_cost_pct,
                emissions_target_pct_of_baseline=g_emiss_pct,
                renewable_target_share=g_renew_pct,
                weight_cost=w_cost,
                weight_emissions=w_emiss,
                weight_renewable=w_renew
            )
        st.session_state["m3_result"] = m3_res

    with g_c2:
        m3_res = st.session_state.get("m3_result")
        if m3_res is None:
            st.info("Set aspiration targets and weights, then click **Solve Goal Program** to run the optimization.")
        elif m3_res["status"] == "Optimal":
            gk1, gk2, gk3 = st.columns(3)
            with gk1:
                render_kpi_card(
                    "Total System Cost",
                    f"${m3_res['actual_cost']/1e9:.2f} B",
                    f"Target: ${m3_res['target_cost']/1e9:.2f} B ({'✓ Met' if m3_res['cost_achieved'] else '⚠️ Over'})",
                    "positive" if m3_res['cost_achieved'] else "negative"
                )
            with gk2:
                render_kpi_card(
                    "Carbon Emissions",
                    f"{m3_res['actual_emissions']/1e6:.2f} Mt",
                    f"Target: {m3_res['target_emissions']/1e6:.2f} Mt ({'✓ Met' if m3_res['emissions_achieved'] else '⚠️ Over'})",
                    "positive" if m3_res['emissions_achieved'] else "negative"
                )
            with gk3:
                render_kpi_card(
                    "Renewable Generation",
                    f"{m3_res['actual_renewable_share']:.1%}",
                    f"Target: {g_renew_pct:.1%} ({'✓ Met' if m3_res['renewable_achieved'] else '⚠️ Under'})",
                    "positive" if m3_res['renewable_achieved'] else "negative"
                )
                
            st.markdown("##### 📋 Goal Achievement & Deviation Analysis")
            st.dataframe(m3_res["goals_summary"], use_container_width=True)
            
            st.markdown("##### ⚡ Resulting Generation Mix Under Goal Programming")
            st.dataframe(m3_res["fuel_mix"][["Energy Source 1", "dispatched_mwh", "generation_share", "avg_cost_per_mwh", "emissions_tonnes"]], use_container_width=True)
        else:
            st.error(f"❌ Model 3 Failed: {m3_res.get('message')}")

# ==========================================================================
# TAB 5: POLICY SCENARIOS & EXPORTS
# ==========================================================================
with tab5:
    st.subheader("Policy Scenario Frontier & Multi-Model Comparative Synthesis")
    
    st.markdown("#### 📈 Cost-Emission Pareto Frontier Sweep")
    with st.spinner("Computing sensitivity frontier across emission caps..."):
        frontier_df = get_cached_frontier(eligible)
        
    st.dataframe(frontier_df, use_container_width=True)
    
    # Frontier Chart
    fig_f, (ax_f1, ax_f2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=120)
    
    valid_f = frontier_df[frontier_df["Status"] == "Optimal"]
    ax_f1.plot(valid_f["Total Emissions (Mt CO2)"], valid_f["Total Cost ($ Billion)"], marker="o", color="#1E293B", linewidth=2.0)
    ax_f1.set_title("Cost-Emission Pareto Frontier", fontsize=11, fontweight="bold")
    ax_f1.set_xlabel("Emissions (Mt CO2)", fontsize=10, fontweight="bold")
    ax_f1.set_ylabel("Total Cost ($ Billion)", fontsize=10, fontweight="bold")
    ax_f1.grid(True, linestyle="--", alpha=0.5)
    
    ax_f2.plot(valid_f["Cap Fraction"] * 100, valid_f["Implicit Carbon Tax ($/t CO2)"], marker="s", color="#047857", linewidth=2.0)
    ax_f2.set_title("Implicit Carbon Tax Trajectory", fontsize=11, fontweight="bold")
    ax_f2.set_xlabel("Emission Cap (% of Baseline)", fontsize=10, fontweight="bold")
    ax_f2.set_ylabel("Shadow Carbon Tax ($/t CO2)", fontsize=10, fontweight="bold")
    ax_f2.grid(True, linestyle="--", alpha=0.5)
    
    plt.tight_layout()
    st.pyplot(fig_f, use_container_width=True)
    plt.close(fig_f)

    st.markdown("---")
    st.markdown("#### 🧾 Live model comparison (models solved in this session)")
    _r1 = st.session_state.get("m1_result")
    _r2 = st.session_state.get("m2_result")
    _r3 = st.session_state.get("m3_result")
    _cmp = []
    if _r1 and _r1.get("status") == "Optimal":
        _cmp.append({
            "Model": "1 · Economic dispatch (LP)",
            "Total cost ($B)": f"{_r1['total_cost']/1e9:.2f}",
            "Emissions (Mt CO2)": f"{_r1['total_emissions_tonnes']/1e6:.2f}",
            "Renewable share": f"{_r1['renewable_share']:.1%}",
            "Key result": f"Carbon price ${_r1['implicit_carbon_price']:.2f}/t; "
                          f"marginal cost ${_r1['system_marginal_cost']:.2f}/MWh",
        })
    if _r2 and _r2.get("status") == "Optimal":
        _ff = _r2["fuel_flow"]
        _ren2 = float(_ff.loc[_ff["Energy Source 1"].isin(RENEWABLE_CODES), "share"].sum())
        _cmp.append({
            "Model": "2 · Spatial transmission (transportation LP)",
            "Total cost ($B)": f"{_r2['total_delivered_cost']/1e9:.2f} (incl. wheeling)",
            "Emissions (Mt CO2)": "within Model 1 cap",
            "Renewable share": f"{_ren2:.1%}",
            "Key result": f"Avg wheeling distance {_r2['weighted_avg_distance_km']:.1f} km",
        })
    if _r3 and _r3.get("status") == "Optimal":
        _met = sum([_r3["cost_achieved"], _r3["emissions_achieved"], _r3["renewable_achieved"]])
        _cmp.append({
            "Model": "3 · Goal programming",
            "Total cost ($B)": f"{_r3['actual_cost']/1e9:.2f}",
            "Emissions (Mt CO2)": f"{_r3['actual_emissions']/1e6:.2f}",
            "Renewable share": f"{_r3['actual_renewable_share']:.1%}",
            "Key result": f"{_met}/3 goals met; weighted penalty {_r3['penalty_objective']:.4f}",
        })
    if _cmp:
        st.dataframe(pd.DataFrame(_cmp), use_container_width=True, hide_index=True)
    else:
        st.info("Solve one or more models in tabs 2-4 and they will be compared here side by side.")

    st.markdown("---")
    st.subheader("📥 Export Data Artifacts")
    
    e_c1, e_c2, e_c3 = st.columns(3)
    with e_c1:
        st.download_button(
            f"📥 Download Full Fleet CSV ({len(df):,} Units)",
            data=df.to_csv(index=False),
            file_name="texas_power_fleet_master.csv",
            mime="text/csv",
            use_container_width=True
        )
    with e_c2:
        m1_res_export = st.session_state.get("m1_result")
        if m1_res_export is not None and m1_res_export.get("status") == "Optimal":
            st.download_button(
                "📥 Download Model 1 Dispatch CSV",
                data=m1_res_export["solution_df"].to_csv(index=False),
                file_name="model1_dispatch_solution.csv",
                mime="text/csv",
                use_container_width=True
            )
        else:
            st.button(
                "📥 Download Model 1 Dispatch CSV",
                disabled=True,
                use_container_width=True,
                help="Run Model 1 in the Economic Dispatch tab first."
            )
    with e_c3:
        st.download_button(
            "📥 Download Emission Frontier CSV",
            data=frontier_df.to_csv(index=False),
            file_name="emission_frontier_scenarios.csv",
            mime="text/csv",
            use_container_width=True
        )

render_footer()
