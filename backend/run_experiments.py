"""
backend/run_experiments.py

Master execution script that runs:
  1. Data Auditing & Profiling -> results/dataset_analysis/
  2. Model 1 (LP Economic Dispatch & Ranging) -> results/model1_dispatch/
  3. Model 2 (Spatial Transmission Transportation LP) -> results/model2_transmission/
  4. Model 3 (Multi-Objective Goal Programming) -> results/model3_goal_programming/
  5. Policy Scenario Matrix & Pareto Sweep -> results/policy_comparison/

Saves all analytical CSV tables and high-resolution PNG charts.
"""

import os
import sys

# Ensure UTF-8 output encoding on Windows if supported
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import pandas as pd
import numpy as np

# Ensure root in path
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from backend.data_loader import (
    load_tx_fleet,
    get_optimization_set,
    DEMAND_D_MWH,
    RENEWABLE_CODES
)
from backend.model1_dispatch import (
    solve_model1,
    compute_emission_frontier
)
from backend.model2_transmission import (
    solve_model2_transmission,
    TEXAS_DEMAND_CENTERS
)
from backend.model3_goal_programming import (
    solve_model3_goal_programming
)
from backend.analytics import (
    save_all_analytical_charts,
    get_fleet_kpis
)

RESULTS_DIR = os.path.join(ROOT_DIR, "results")


def run_all_and_save():
    print("=================================================================")
    print("  TEXAS POWER FLEET OPERATIONS RESEARCH SUITE - BATCH EXECUTION  ")
    print("=================================================================")
    
    # Create output directories
    dir_analysis = os.path.join(RESULTS_DIR, "dataset_analysis")
    dir_m1 = os.path.join(RESULTS_DIR, "model1_dispatch")
    dir_m2 = os.path.join(RESULTS_DIR, "model2_transmission")
    dir_m3 = os.path.join(RESULTS_DIR, "model3_goal_programming")
    dir_policy = os.path.join(RESULTS_DIR, "policy_comparison")
    
    for d in [dir_analysis, dir_m1, dir_m2, dir_m3, dir_policy]:
        os.makedirs(d, exist_ok=True)
        
    # ----------------------------------------------------------------------
    # 1. Dataset Profiling & Analytical Charts
    # ----------------------------------------------------------------------
    print("\n[1/5] Running fleet profiling and generating analytical charts...")
    df = load_tx_fleet()
    eligible = get_optimization_set(df)
    kpis = get_fleet_kpis(df)
    save_all_analytical_charts(dir_analysis)
    
    # Save KPI summary table
    kpi_df = pd.DataFrame([
        {"Metric": "Total Generators", "Value": f"{kpis['total_units']:,}"},
        {"Metric": "Total Installed Capacity (MW)", "Value": f"{kpis['total_mw']:,.1f}"},
        {"Metric": "Renewable Capacity (MW)", "Value": f"{kpis['renewable_mw']:,.1f} ({kpis['renewable_share_pct']:.1f}%)"},
        {"Metric": "Fossil Capacity (MW)", "Value": f"{kpis['fossil_mw']:,.1f} ({kpis['fossil_share_pct']:.1f}%)"},
        {"Metric": "Nuclear Capacity (MW)", "Value": f"{kpis['nuclear_mw']:,.1f} ({kpis['nuclear_share_pct']:.1f}%)"},
        {"Metric": "Eligible Optimization Generators", "Value": f"{len(eligible):,} ({eligible['Nameplate Capacity (MW)'].sum():,.1f} MW)"},
        {"Metric": "Texas Statewide Annual Demand (MWh)", "Value": f"{DEMAND_D_MWH:,.0f}"}
    ])
    kpi_df.to_csv(os.path.join(dir_analysis, "fleet_kpis_summary.csv"), index=False)
    print("  [OK] Saved fleet KPIs and 5 charts to results/dataset_analysis/")

    # ----------------------------------------------------------------------
    # 2. Model 1: LP Economic Dispatch & Sensitivity Ranging
    # ----------------------------------------------------------------------
    print("\n[2/5] Solving Model 1 (LP Economic Dispatch under 90% Emission Cap)...")
    m1_res = solve_model1(
        df=eligible,
        demand_mwh=DEMAND_D_MWH,
        emission_cap_fraction=0.90,
        rho_floor=0.20,
        compute_ranging=True,
        n_ranging_units=10
    )
    
    # Save Model 1 outputs
    m1_res["solution_df"].to_csv(os.path.join(dir_m1, "model1_dispatch_solution.csv"), index=False)
    m1_res["fuel_mix"].to_csv(os.path.join(dir_m1, "model1_fuel_mix_summary.csv"), index=False)
    m1_res["top_dispatched"].to_csv(os.path.join(dir_m1, "model1_top_dispatched_units.csv"), index=False)
    if m1_res["ranging"]:
        pd.DataFrame(m1_res["ranging"]).to_csv(os.path.join(dir_m1, "model1_cost_ranging_sensitivity.csv"), index=False)
        
    m1_summary = pd.DataFrame([{
        "Metric": "Total System Cost ($)", "Value": f"${m1_res['total_cost']:,.2f}",
        "Baseline Uncapped Cost ($)": f"${m1_res['baseline_cost']:,.2f}",
        "Cost Change ($)": f"+${m1_res['cost_increase_usd']:,.2f} (+{m1_res['cost_increase_pct']:.2%})",
        "Total Dispatched Generation (MWh)": f"{m1_res['total_generation_mwh']:,.1f}",
        "Fleet Carbon Emissions (tonnes CO2)": f"{m1_res['total_emissions_tonnes']:,.1f}",
        "Emission Reduction": f"-{m1_res['emission_reduction_tonnes']:,.1f} t (-{m1_res['emission_reduction_pct']:.2%})",
        "Renewable Penetration": f"{m1_res['renewable_share']:.2%}",
        "Implicit Carbon Price (-pi_E) ($/t CO2)": f"${m1_res['implicit_carbon_price']:.2f}",
        "System Marginal Cost of Load (pi_D) ($/MWh)": f"${m1_res['system_marginal_cost']:.2f}",
        "Binding Units (at Max Capacity)": f"{m1_res['binding_generators']:,}",
        "Idle Units (0 MWh)": f"{m1_res['idle_generators']:,}"
    }])
    m1_summary.to_csv(os.path.join(dir_m1, "model1_metrics_summary.csv"), index=False)
    print(f"  [OK] Model 1 solved (Cost: ${m1_res['total_cost']/1e9:.2f}B, Carbon Tax: ${m1_res['implicit_carbon_price']:.2f}/t). Saved to results/model1_dispatch/")

    # ----------------------------------------------------------------------
    # 3. Model 2: Spatial Transmission Transportation Problem
    # ----------------------------------------------------------------------
    print("\n[3/5] Solving Model 2 (Transportation LP for Power Transmission Allocation)...")
    m2_res = solve_model2_transmission(
        df=eligible,
        total_demand_mwh=DEMAND_D_MWH,
        tau_wheeling_rate=0.012,
        co_optimize=True
    )
    
    m2_res["city_summary"].to_csv(os.path.join(dir_m2, "model2_city_summary.csv"), index=False)
    m2_res["top_corridors"].to_csv(os.path.join(dir_m2, "model2_transmission_corridors.csv"), index=False)
    m2_res["fuel_flow"].to_csv(os.path.join(dir_m2, "model2_fuel_flow_summary.csv"), index=False)
    
    # Save flow matrix with generator and city labels
    cities = list(TEXAS_DEMAND_CENTERS.keys())
    flow_df = pd.DataFrame(m2_res["flow_matrix"], columns=cities)
    flow_df["Plant Code"] = eligible["Plant Code"].values
    flow_df["Generator ID"] = eligible["Generator ID"].values
    flow_df["Energy Source 1"] = eligible["Energy Source 1"].values
    flow_df.to_csv(os.path.join(dir_m2, "model2_flow_matrix.csv"), index=False)
    
    m2_summary = pd.DataFrame([{
        "Total Delivered Energy (MWh)": f"{m2_res['total_flow_mwh']:,.1f}",
        "Total Generation Cost ($)": f"${m2_res['total_generation_cost']:,.2f}",
        "Total Transmission Wheeling Cost ($)": f"${m2_res['total_transmission_cost']:,.2f}",
        "Total Delivered Cost ($)": f"${m2_res['total_delivered_cost']:,.2f}",
        "Avg Delivered Cost ($/MWh)": f"${m2_res['avg_delivered_cost_per_mwh']:.2f}",
        "Weighted Avg Transmission Distance (km)": f"{m2_res['weighted_avg_distance_km']:.1f}"
    }])
    m2_summary.to_csv(os.path.join(dir_m2, "model2_metrics_summary.csv"), index=False)
    print(f"  [OK] Model 2 solved (Delivered: ${m2_res['total_delivered_cost']/1e9:.2f}B, Wheeling: ${m2_res['total_transmission_cost']/1e6:.1f}M). Saved to results/model2_transmission/")

    # ----------------------------------------------------------------------
    # 4. Model 3: Multi-Objective Goal Programming
    # ----------------------------------------------------------------------
    print("\n[4/5] Solving Model 3 (Multi-Objective Goal Programming)...")
    m3_res = solve_model3_goal_programming(
        df=eligible,
        demand_mwh=DEMAND_D_MWH,
        cost_target_pct_of_baseline=0.95,
        emissions_target_pct_of_baseline=0.85,
        renewable_target_share=0.35,
        weight_cost=1.0,
        weight_emissions=1.0,
        weight_renewable=1.0
    )
    
    m3_res["goals_summary"].to_csv(os.path.join(dir_m3, "model3_goals_summary.csv"), index=False)
    m3_res["fuel_mix"].to_csv(os.path.join(dir_m3, "model3_fuel_mix.csv"), index=False)
    m3_res["solution_df"].to_csv(os.path.join(dir_m3, "model3_dispatch_solution.csv"), index=False)
    
    m3_summary = pd.DataFrame([{
        "Weighted Deviation Penalty": f"{m3_res['penalty_objective']:.6f}",
        "Actual Generation Cost ($)": f"${m3_res['actual_cost']:,.2f} (Target: ${m3_res['target_cost']:,.2f})",
        "Actual Carbon Emissions (t CO2)": f"{m3_res['actual_emissions']:,.1f} (Target: {m3_res['target_emissions']:,.1f})",
        "Actual Renewable Generation (MWh)": f"{m3_res['actual_renewable_mwh']:,.1f} ({m3_res['actual_renewable_share']:.2%})",
        "Cost Over-target d1+ ($)": f"${m3_res['d1_pos']:,.2f}",
        "Emissions Over-target d2+ (t)": f"{m3_res['d2_pos']:,.1f}",
        "Renewable Under-target d3- (MWh)": f"{m3_res['d3_neg']:,.1f}"
    }])
    m3_summary.to_csv(os.path.join(dir_m3, "model3_metrics_summary.csv"), index=False)
    print(f"  [OK] Model 3 solved (Penalty: {m3_res['penalty_objective']:.6f}). Saved to results/model3_goal_programming/")

    # ----------------------------------------------------------------------
    # 5. Policy Scenarios & Pareto Frontier Sweep
    # ----------------------------------------------------------------------
    print("\n[5/5] Computing Policy Scenarios Matrix & Emission Pareto Sweep...")
    frontier_df = compute_emission_frontier(
        df=eligible,
        cap_fractions=[1.0, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70]
    )
    frontier_df.to_csv(os.path.join(dir_policy, "emission_frontier_scenarios.csv"), index=False)
    
    # Comparative synthesis across 5 policy regimes
    base = solve_model1(df=eligible, demand_mwh=DEMAND_D_MWH, emission_cap_fraction=1.0, rho_floor=0.20)
    cap90 = solve_model1(df=eligible, demand_mwh=DEMAND_D_MWH, emission_cap_fraction=0.90, rho_floor=0.20)
    cap80 = solve_model1(df=eligible, demand_mwh=DEMAND_D_MWH, emission_cap_fraction=0.80, rho_floor=0.20)
    high_ren = solve_model1(df=eligible, demand_mwh=DEMAND_D_MWH, emission_cap_fraction=0.90, rho_floor=0.30)
    
    scenarios_list = [
        {
            "Policy Regime": "1. Uncapped Baseline",
            "Total Cost ($B)": f"${base['total_cost']/1e9:.2f}",
            "Cost Delta ($M)": "$0.0",
            "Emissions (Mt CO2)": f"{base['total_emissions_tonnes']/1e6:.2f}",
            "Emission Cut (%)": "0.0%",
            "Renewable Share (%)": f"{base['renewable_share']*100:.1f}%",
            "Implicit Carbon Tax ($/t)": f"${base['implicit_carbon_price']:.2f}",
            "System Marginal Cost ($/MWh)": f"${base['system_marginal_cost']:.2f}"
        },
        {
            "Policy Regime": "2. Moderate Cap (90% Ceiling)",
            "Total Cost ($B)": f"${cap90['total_cost']/1e9:.2f}",
            "Cost Delta ($M)": f"+${cap90['cost_increase_usd']/1e6:,.1f}",
            "Emissions (Mt CO2)": f"{cap90['total_emissions_tonnes']/1e6:.2f}",
            "Emission Cut (%)": "-10.0%",
            "Renewable Share (%)": f"{cap90['renewable_share']*100:.1f}%",
            "Implicit Carbon Tax ($/t)": f"${cap90['implicit_carbon_price']:.2f}",
            "System Marginal Cost ($/MWh)": f"${cap90['system_marginal_cost']:.2f}"
        },
        {
            "Policy Regime": "3. Aggressive Cap (80% Ceiling)",
            "Total Cost ($B)": f"${cap80['total_cost']/1e9:.2f}",
            "Cost Delta ($M)": f"+${cap80['cost_increase_usd']/1e6:,.1f}",
            "Emissions (Mt CO2)": f"{cap80['total_emissions_tonnes']/1e6:.2f}",
            "Emission Cut (%)": "-20.0%",
            "Renewable Share (%)": f"{cap80['renewable_share']*100:.1f}%",
            "Implicit Carbon Tax ($/t)": f"${cap80['implicit_carbon_price']:.2f}",
            "System Marginal Cost ($/MWh)": f"${cap80['system_marginal_cost']:.2f}"
        }
    ]
    
    if high_ren["status"] == "Optimal":
        scenarios_list.append({
            "Policy Regime": "4. High Renewable Floor (30% Quota)",
            "Total Cost ($B)": f"${high_ren['total_cost']/1e9:.2f}",
            "Cost Delta ($M)": f"+${high_ren['cost_increase_usd']/1e6:,.1f}",
            "Emissions (Mt CO2)": f"{high_ren['total_emissions_tonnes']/1e6:.2f}",
            "Emission Cut (%)": f"{-high_ren['emission_reduction_pct']*100:.1f}%",
            "Renewable Share (%)": f"{high_ren['renewable_share']*100:.1f}%",
            "Implicit Carbon Tax ($/t)": f"${high_ren['implicit_carbon_price']:.2f}",
            "System Marginal Cost ($/MWh)": f"${high_ren['system_marginal_cost']:.2f}"
        })
    else:
        scenarios_list.append({
            "Policy Regime": "4. High Renewable Floor (30% Quota)",
            "Total Cost ($B)": "Infeasible",
            "Cost Delta ($M)": "Infeasible",
            "Emissions (Mt CO2)": "Infeasible",
            "Emission Cut (%)": "Infeasible",
            "Renewable Share (%)": "Infeasible",
            "Implicit Carbon Tax ($/t)": "Infeasible",
            "System Marginal Cost ($/MWh)": "Infeasible"
        })
        
    scenarios_list.append({
        "Policy Regime": "5. Multi-Objective Goal Compromise",
        "Total Cost ($B)": f"${m3_res['actual_cost']/1e9:.2f}",
        "Cost Delta ($M)": f"+${(m3_res['actual_cost'] - base['total_cost'])/1e6:,.1f}",
        "Emissions (Mt CO2)": f"{m3_res['actual_emissions']/1e6:.2f}",
        "Emission Cut (%)": f"{((m3_res['actual_emissions'] - base['total_emissions_tonnes'])/base['total_emissions_tonnes'])*100:.1f}%",
        "Renewable Share (%)": f"{m3_res['actual_renewable_share']*100:.1f}%",
        "Implicit Carbon Tax ($/t)": "N/A (Multi-goal)",
        "System Marginal Cost ($/MWh)": "N/A (Goal Program)"
    })
    
    comparison = pd.DataFrame(scenarios_list)
    comparison.to_csv(os.path.join(dir_policy, "policy_scenarios_comparison.csv"), index=False)
    print("  [OK] Policy scenarios synthesis saved to results/policy_comparison/")

    print("\n=================================================================")
    print("  ALL EXPERIMENTS COMPLETED SUCCESSFULLY! RESULTS PERSISTED.    ")
    print("=================================================================\n")


if __name__ == "__main__":
    run_all_and_save()
