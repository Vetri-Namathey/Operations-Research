"""
frontend/components.py

Reusable UI cards, metric displays, and plotting helper components for Streamlit.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def render_header(n_units: int = 0, total_mw: float = 0.0):
    """Renders the executive dashboard header banner (fleet size comes from the loaded data)."""
    fleet_txt = f"{n_units:,} generators ({total_mw / 1000:,.1f} GW)" if n_units else "the Texas generating fleet"
    st.markdown(
        f"""
        <div class="main-header">
            <h1>⚡ Texas Electric Power Dispatch & Spatial Transmission Allocation</h1>
            <p>
                Integrated Operations Research Framework applying <strong>Linear Programming (LP)</strong>,
                <strong>Transportation Modeling</strong>, and <strong>Multi-Objective Goal Programming</strong>
                across {fleet_txt} using empirical U.S. EIA Form 860/923 and EPA eGRID datasets.
            </p>
            <div class="team-badge">
                🎓 23MNG336 Operations Research · Group 13 (Batch AIE-C)
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_kpi_card(title: str, value: str, subtext: str = "", trend: str = "neutral"):
    """
    Renders a styled KPI card.
    trend: 'positive' (green), 'negative' (red), 'neutral' (slate)
    """
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">{title}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub {trend}">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_shadow_price_box(implicit_carbon_price: float, system_marginal_cost: float, renewable_dual: float):
    """Renders the dual variables / shadow price interpretation box."""
    st.markdown(
        f"""
        <div class="shadow-badge">
            <strong>🎯 Dual Variable & Shadow Price Interpretations:</strong><br>
            • <strong>Implicit Carbon Price (−π<sub>E</sub>):</strong> 
              <span style="font-size:16px; font-weight:700; color:#047857;">${implicit_carbon_price:,.2f} / tonne CO₂</span>
              <em>(Marginal system cost imposed by tightening the statewide emission ceiling by 1 tonne)</em><br>
            • <strong>System Marginal Cost of Load (π<sub>D</sub>):</strong> 
              <span style="font-size:16px; font-weight:700; color:#1D4ED8;">${system_marginal_cost:,.2f} / MWh</span>
              <em>(Marginal cost to supply one additional megawatt-hour of statewide demand)</em><br>
            • <strong>Renewable Quota Shadow Price (π<sub>R</sub>):</strong> 
              <span style="font-size:15px; font-weight:600; color:#B45309;">${renewable_dual:,.2f} / MWh</span>
              <em>(Dual of the renewable generation floor constraint)</em>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_footer():
    """Renders a closing footer for the dashboard."""
    st.markdown(
        """
        <div class="app-footer">
            <span>⚡ OR Power Suite</span>
            <span class="app-footer-dot">•</span>
            <span>Texas Electric Fleet Optimization Framework</span>
            <span class="app-footer-dot">•</span>
            <span>Data: U.S. EIA Form 860/923 &amp; EPA eGRID2023</span>
            <span class="app-footer-dot">•</span>
            <span>Solver: COIN-OR CBC via PuLP</span>
        </div>
        """,
        unsafe_allow_html=True
    )


def plot_fuel_mix_donut(fuel_mix_df: pd.DataFrame) -> plt.Figure:
    """Generates a clean donut chart of dispatched fuel mix."""
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=120)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    
    labels = fuel_mix_df["Energy Source 1"].tolist()
    values = fuel_mix_df["dispatched_mwh"].tolist()
    
    # Standard color map
    palette = ["#E0A050", "#2E8B57", "#F59E0B", "#6366F1", "#78350F", "#9A3412", "#0EA5E9", "#8B5CF6", "#64748B"]
    colors = [palette[i % len(palette)] for i in range(len(labels))]
    
    wedges, texts, autotexts = ax.pie(
        values,
        labels=labels,
        autopct="%1.1f%%",
        startangle=140,
        colors=colors,
        pctdistance=0.75,
        wedgeprops=dict(width=0.45, edgecolor="white", linewidth=2)
    )
    
    for t in texts:
        t.set_fontsize(9)
        t.set_fontweight("bold")
        t.set_color("#1E293B")
    for at in autotexts:
        at.set_fontsize(8.5)
        at.set_color("white")
        at.set_fontweight("bold")
        
    ax.set_title("Optimal Dispatched Generation Mix", fontsize=12, fontweight="bold", pad=10)
    plt.tight_layout()
    return fig
