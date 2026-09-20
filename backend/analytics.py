"""
backend/analytics.py

Fleet analytics, exploratory data profiling, and publication-ready charting utilities.
Powers both automated chart generation (results/dataset_analysis/) and the interactive Streamlit dashboard.
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import Dict, Any, Tuple, List, Optional

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.data_loader import (
    load_tx_fleet,
    get_optimization_set,
    RENEWABLE_CODES
)

# Visual style palette
DARK_GREEN = "#1A6B3C"
ACCENT_GREEN = "#2E8B57"
AMBER = "#C87A12"
MUTED_BLUE = "#2B5B84"
SLATE = "#4A5568"
GRID_COLOR = "#E2E8F0"

FUEL_COLORS = {
    "NG": "#E0A050",      # Natural Gas - Warm Gold
    "WND": "#2E8B57",     # Wind - Forest Green
    "SUN": "#F59E0B",     # Solar - Sunny Amber
    "SUB": "#78350F",     # Subbituminous Coal - Dark Brown
    "LIG": "#9A3412",     # Lignite Coal - Rust
    "NUC": "#6366F1",     # Nuclear - Indigo
    "WAT": "#0EA5E9",     # Hydro - Ocean Blue
    "MWH": "#8B5CF6",     # Storage - Purple
    "WH": "#64748B",      # Waste Heat - Gray
    "PUR": "#10B981",     # Purchased/Other Green
    "OTHER": "#94A3B8"
}


def apply_plot_style(ax: plt.Axes):
    """Applies modern minimalist styling to matplotlib axes."""
    ax.set_facecolor("white")
    ax.figure.set_facecolor("white")
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8, linestyle="-", alpha=0.8)
    ax.set_axisbelow(True)
    ax.grid(axis="x", visible=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#CBD5E1")
    ax.tick_params(colors="#334155", length=3, labelsize=9)


def get_fleet_kpis(df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """Computes high-level fleet KPIs."""
    if df is None:
        df = load_tx_fleet()
        
    total_units = len(df)
    total_mw = float(df["Nameplate Capacity (MW)"].sum())
    
    renew_mask = df["Energy Source 1"].isin(RENEWABLE_CODES)
    renew_mw = float(df.loc[renew_mask, "Nameplate Capacity (MW)"].sum())
    renew_share = (renew_mw / total_mw) * 100 if total_mw > 0 else 0.0
    
    fossil_mask = df["Energy Source 1"].isin({"NG", "SUB", "LIG", "BIT", "DFO", "RFO", "PC"})
    fossil_mw = float(df.loc[fossil_mask, "Nameplate Capacity (MW)"].sum())
    
    nuc_mask = df["Energy Source 1"] == "NUC"
    nuc_mw = float(df.loc[nuc_mask, "Nameplate Capacity (MW)"].sum())
    
    avg_cost = float(df["cost_per_mwh_filled"].dropna().mean())
    avg_emissions = float(df["emission_rate_t_per_mwh"].dropna().mean())
    
    return {
        "total_units": total_units,
        "total_mw": total_mw,
        "renewable_mw": renew_mw,
        "renewable_share_pct": renew_share,
        "fossil_mw": fossil_mw,
        "fossil_share_pct": (fossil_mw / total_mw) * 100 if total_mw > 0 else 0.0,
        "nuclear_mw": nuc_mw,
        "nuclear_share_pct": (nuc_mw / total_mw) * 100 if total_mw > 0 else 0.0,
        "avg_cost_usd_per_mwh": avg_cost,
        "avg_emission_rate_t_per_mwh": avg_emissions,
        "priced_units": int((df["cost_source"] != "unpriced").sum()),
        "priced_mw": float(df.loc[df["cost_source"] != "unpriced", "Nameplate Capacity (MW)"].sum())
    }


def fleet_summary_by_fuel(df: pd.DataFrame) -> pd.DataFrame:
    """Per-fuel summary: units, capacity, capacity share, capacity-weighted cost / emission rate."""
    total_mw = float(df["Nameplate Capacity (MW)"].sum()) or 1.0
    rows = []
    for fuel, g in df.groupby("Energy Source 1"):
        mw = float(g["Nameplate Capacity (MW)"].sum())
        priced = g[g["cost_per_mwh_filled"].notna()]
        w_cost = (float((priced["cost_per_mwh_filled"] * priced["Nameplate Capacity (MW)"]).sum()
                        / priced["Nameplate Capacity (MW)"].sum())
                  if priced["Nameplate Capacity (MW)"].sum() > 0 else float("nan"))
        w_em = (float((g["emission_rate_t_per_mwh"] * g["Nameplate Capacity (MW)"]).sum() / mw)
                if mw > 0 else float("nan"))
        rows.append({
            "Fuel": fuel,
            "Units": len(g),
            "Capacity (MW)": round(mw, 1),
            "Capacity share (%)": round(100.0 * mw / total_mw, 2),
            "Avg unit size (MW)": round(mw / len(g), 1),
            "Cost ($/MWh, MW-weighted)": round(w_cost, 2),
            "Emission (t/MWh, MW-weighted)": round(w_em, 4),
            "Avg capacity factor": round(float(g["capacity_factor_clipped"].mean()), 3),
        })
    return pd.DataFrame(rows).sort_values("Capacity (MW)", ascending=False).reset_index(drop=True)


def data_quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Missing-value and eligibility report for the columns the optimisation models rely on."""
    cols = ["Nameplate Capacity (MW)", "Energy Source 1", "Latitude", "Longitude",
            "cost_per_mwh_filled", "emission_rate_t_per_mwh", "capacity_factor_clipped", "max_energy_mwh"]
    rows = []
    for c in cols:
        if c in df.columns:
            n_missing = int(df[c].isna().sum())
            rows.append({"Column": c, "Missing": n_missing,
                         "Missing (%)": round(100.0 * n_missing / max(len(df), 1), 2)})
    unpriced = int((df["cost_source"] == "unpriced").sum())
    rows.append({"Column": "cost_source == 'unpriced' (excluded from optimisation)",
                 "Missing": unpriced, "Missing (%)": round(100.0 * unpriced / max(len(df), 1), 2)})
    return pd.DataFrame(rows)


def plot_installed_capacity_by_source(df: Optional[pd.DataFrame] = None) -> plt.Figure:
    """Generates horizontal bar chart of installed capacity by fuel source."""
    if df is None:
        df = load_tx_fleet()
        
    grouped = df.groupby("Energy Source 1").agg(
        mw=("Nameplate Capacity (MW)", "sum"),
        count=("Generator ID", "count")
    ).sort_values(by="mw", ascending=True)
    
    fig, ax = plt.subplots(figsize=(10, 6), dpi=120)
    apply_plot_style(ax)
    
    colors = [FUEL_COLORS.get(fuel, FUEL_COLORS["OTHER"]) for fuel in grouped.index]
    bars = ax.barh(grouped.index, grouped["mw"], color=colors, height=0.65, edgecolor="none")
    
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 1200, bar.get_y() + bar.get_height()/2.0, f"{w:,.0f} MW",
                va="center", ha="left", fontsize=9, color="#1E293B", fontweight="600")
        
    ax.set_title("Texas Power Fleet: Installed Capacity by Energy Source (2024)", fontsize=13, fontweight="bold", pad=15)
    ax.set_xlabel("Total Nameplate Capacity (MW)", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("Energy Source", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_xlim(0, grouped["mw"].max() * 1.15)
    plt.tight_layout()
    return fig


def plot_unit_size_distribution(df: Optional[pd.DataFrame] = None) -> plt.Figure:
    """Generates unit size distribution histogram / bar chart."""
    if df is None:
        df = load_tx_fleet()
        
    bins = [0, 10, 50, 100, 250, 500, np.inf]
    labels = ["< 10 MW", "10 - 50 MW", "50 - 100 MW", "100 - 250 MW", "250 - 500 MW", ">= 500 MW"]
    
    df_copy = df.copy()
    df_copy["size_bin"] = pd.cut(df_copy["Nameplate Capacity (MW)"], bins=bins, labels=labels, right=False)
    bin_stats = df_copy.groupby("size_bin", observed=False).agg(
        count=("Generator ID", "count"),
        mw=("Nameplate Capacity (MW)", "sum")
    )
    
    fig, ax1 = plt.subplots(figsize=(10, 5.5), dpi=120)
    apply_plot_style(ax1)
    
    x = np.arange(len(labels))
    width = 0.38
    
    bars1 = ax1.bar(x - width/2, bin_stats["count"], width=width, color=DARK_GREEN, label="Unit Count")
    ax1.set_ylabel("Number of Generators", fontsize=11, fontweight="bold", color=DARK_GREEN)
    ax1.tick_params(axis="y", labelcolor=DARK_GREEN)
    
    ax2 = ax1.twinx()
    bars2 = ax2.bar(x + width/2, bin_stats["mw"] / 1000, width=width, color=AMBER, label="Capacity (GW)")
    ax2.set_ylabel("Total Capacity (GW)", fontsize=11, fontweight="bold", color=AMBER)
    ax2.tick_params(axis="y", labelcolor=AMBER)
    ax2.grid(False)
    for side in ("top", "right", "left"):
        ax2.spines[side].set_visible(False)
        
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5, fontweight="500")
    ax1.set_title("Texas Fleet Unit Size Distribution (Small Units vs Megawatt Capacity)", fontsize=13, fontweight="bold", pad=15)
    ax1.set_xlabel("Nameplate Capacity Bin", fontsize=11, fontweight="bold", labelpad=8)
    
    plt.tight_layout()
    return fig


def plot_merit_order_curve(df: Optional[pd.DataFrame] = None) -> plt.Figure:
    """Generates the Merit Order Supply Curve (Short-Run Marginal Cost vs Cumulative MW)."""
    if df is None:
        df = get_optimization_set()
        
    mo = df.sort_values(by=["cost_per_mwh_filled", "Nameplate Capacity (MW)"]).copy().reset_index(drop=True)
    mo["cum_mw"] = mo["Nameplate Capacity (MW)"].cumsum()
    
    fig, ax = plt.subplots(figsize=(11, 5.8), dpi=120)
    apply_plot_style(ax)
    
    # Step plot for merit order
    ax.step(mo["cum_mw"], mo["cost_per_mwh_filled"], where="post", color="#1E293B", linewidth=2.0, label="Fleet Supply Curve")
    ax.fill_between(mo["cum_mw"], mo["cost_per_mwh_filled"], step="post", alpha=0.15, color=DARK_GREEN)
    
    # Highlight fuel clusters
    for fuel, col in [("WND", FUEL_COLORS["WND"]), ("SUN", FUEL_COLORS["SUN"]), ("NUC", FUEL_COLORS["NUC"]), ("NG", FUEL_COLORS["NG"]), ("SUB", FUEL_COLORS["SUB"])]:
        sub = mo[mo["Energy Source 1"] == fuel]
        if len(sub) > 0:
            mid_mw = (sub["cum_mw"].iloc[0] + sub["cum_mw"].iloc[-1]) / 2.0
            mid_cost = sub["cost_per_mwh_filled"].median()
            ax.scatter(sub["cum_mw"].iloc[::max(1, len(sub)//15)], sub["cost_per_mwh_filled"].iloc[::max(1, len(sub)//15)],
                       color=col, s=25, alpha=0.7, zorder=4, label=f"{fuel} units")
            
    ax.set_title("Texas Power Fleet: Short-Run Merit Order Dispatch Curve", fontsize=13, fontweight="bold", pad=15)
    ax.set_xlabel("Cumulative Installed Capacity (MW)", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("Variable Generation Cost ($/MWh)", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylim(-2, 70)
    ax.set_xlim(0, mo["cum_mw"].max() * 1.02)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", loc="upper left", fontsize=8.5)
    plt.tight_layout()
    return fig


def plot_cost_vs_emissions(df: Optional[pd.DataFrame] = None) -> plt.Figure:
    """Generates Cost vs Emission Intensity bubble scatter plot."""
    if df is None:
        df = get_optimization_set()
        
    fig, ax = plt.subplots(figsize=(10, 6), dpi=120)
    apply_plot_style(ax)
    
    for fuel, color in FUEL_COLORS.items():
        sub = df[df["Energy Source 1"] == fuel]
        if len(sub) == 0:
            continue
        sizes = np.clip(sub["Nameplate Capacity (MW)"] / 8.0, 15, 450)
        ax.scatter(
            sub["emission_rate_t_per_mwh"],
            sub["cost_per_mwh_filled"],
            s=sizes,
            color=color,
            alpha=0.6,
            edgecolors="white",
            linewidth=0.8,
            label=f"{fuel} ({len(sub):,} units)"
        )
        
    ax.set_title("Fleet Trade-Off: Variable Cost vs Carbon Emission Intensity", fontsize=13, fontweight="bold", pad=15)
    ax.set_xlabel("CO2 Emission Rate (tonnes / MWh)", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("Variable Generation Cost ($ / MWh)", fontsize=11, fontweight="bold", labelpad=8)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", loc="upper right", fontsize=8.5)
    plt.tight_layout()
    return fig


def plot_cost_source_breakdown(df: Optional[pd.DataFrame] = None) -> plt.Figure:
    """Generates breakdown of cost fill sources."""
    if df is None:
        df = load_tx_fleet()
        
    src_stats = df.groupby("cost_source").agg(
        mw=("Nameplate Capacity (MW)", "sum"),
        count=("Generator ID", "count")
    ).sort_values(by="mw", ascending=True)
    
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=120)
    apply_plot_style(ax)
    
    bars = ax.barh(src_stats.index, src_stats["mw"], color="#2B5B84", height=0.6, edgecolor="none")
    for bar in bars:
        w = bar.get_width()
        pct = (w / df["Nameplate Capacity (MW)"].sum()) * 100
        ax.text(w + 1000, bar.get_y() + bar.get_height()/2.0, f"{w:,.0f} MW ({pct:.1f}%)",
                va="center", ha="left", fontsize=9, color="#1E293B", fontweight="600")
        
    ax.set_title("Fuel-Cost Provenance & Imputation Breakdown", fontsize=13, fontweight="bold", pad=15)
    ax.set_xlabel("Capacity (MW)", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_xlim(0, src_stats["mw"].max() * 1.2)
    plt.tight_layout()
    return fig


def save_all_analytical_charts(output_dir: str = None):
    """Generates and saves all 5 analytical charts to the results directory."""
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "dataset_analysis")
    os.makedirs(output_dir, exist_ok=True)
    
    df = load_tx_fleet()
    eligible = get_optimization_set(df)
    
    f1 = plot_installed_capacity_by_source(df)
    f1.savefig(os.path.join(output_dir, "installed_capacity_by_source.png"), dpi=150, bbox_inches="tight")
    plt.close(f1)
    
    f2 = plot_unit_size_distribution(df)
    f2.savefig(os.path.join(output_dir, "unit_size_distribution.png"), dpi=150, bbox_inches="tight")
    plt.close(f2)
    
    f3 = plot_merit_order_curve(eligible)
    f3.savefig(os.path.join(output_dir, "merit_order_curve.png"), dpi=150, bbox_inches="tight")
    plt.close(f3)
    
    f4 = plot_cost_vs_emissions(eligible)
    f4.savefig(os.path.join(output_dir, "cost_vs_emission_scatter.png"), dpi=150, bbox_inches="tight")
    plt.close(f4)
    
    f5 = plot_cost_source_breakdown(df)
    f5.savefig(os.path.join(output_dir, "cost_source_breakdown.png"), dpi=150, bbox_inches="tight")
    plt.close(f5)
    
    print(f"Saved all 5 profiling charts to {output_dir}")


if __name__ == "__main__":
    save_all_analytical_charts()
