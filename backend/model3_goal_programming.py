"""
backend/model3_goal_programming.py

Model 3 -- Multi-Objective Goal Programming for Texas Power Fleet.
Reconciles conflicting economic, environmental, and renewable energy targets
when strict constraints cause infeasibility in traditional LP.

MATHEMATICAL FORMULATION:
-------------------------
Decision Variables:
  x_i >= 0 : Generation of unit i (MWh)
  d_1^+, d_1^- >= 0 : Over/under-achievement of Cost Target T_C ($)
  d_2^+, d_2^- >= 0 : Over/under-achievement of Emissions Target T_E (t CO2)
  d_3^+, d_3^- >= 0 : Over/under-achievement of Renewable Target T_R (MWh)

Objective:
  Minimize P = w_1 * (d_1^+ / T_C) + w_2 * (d_2^+ / T_E) + w_3 * (d_3^- / T_R)

System (Hard) Constraints:
  1. Demand Satisfaction: sum_{i in I} x_i >= D
  2. Unit Capacities:     x_i <= Cap_i * CF_i * 8760,   forall i in I
  3. Non-negativity:      x_i >= 0, d_k^+, d_k^- >= 0

Goal Constraints:
  1. Cost Target:      sum_{i in I} c_i * x_i - d_1^+ + d_1^- = T_C
  2. Emission Target:  sum_{i in I} e_i * x_i - d_2^+ + d_2^- = T_E
  3. Renewable Target: sum_{i in R} x_i       - d_3^+ + d_3^- = T_R
"""

import os
import sys
import pandas as pd
import numpy as np
import pulp
from typing import Dict, Any, Tuple, List, Optional

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.data_loader import (
    load_tx_fleet,
    get_optimization_set,
    DEMAND_D_MWH,
    RENEWABLE_CODES
)


def solve_model3_goal_programming(
    df: Optional[pd.DataFrame] = None,
    demand_mwh: float = DEMAND_D_MWH,
    target_cost_usd: Optional[float] = None,          # T_C
    target_emissions_tonnes: Optional[float] = None,  # T_E
    target_renewable_mwh: Optional[float] = None,     # T_R
    weight_cost: float = 1.0,                         # w_1
    weight_emissions: float = 1.0,                    # w_2
    weight_renewable: float = 1.0,                    # w_3
    cost_target_pct_of_baseline: float = 0.95,        # 5% cost reduction target default
    emissions_target_pct_of_baseline: float = 0.85,   # 15% emissions reduction target default
    renewable_target_share: float = 0.35              # 35% renewable target default
) -> Dict[str, Any]:
    """
    Solves Model 3 (Weighted Goal Programming).
    
    Parameters:
      df: Eligible generator DataFrame
      demand_mwh: Statewide electricity demand in MWh
      target_cost_usd: Cost aspiration level T_C ($)
      target_emissions_tonnes: Emissions aspiration level T_E (t CO2)
      target_renewable_mwh: Renewable generation aspiration level T_R (MWh)
      weight_cost: Priority weight for cost goal w_1
      weight_emissions: Priority weight for emission goal w_2
      weight_renewable: Priority weight for renewable goal w_3
      
    Returns:
      Dictionary containing achievement status, deviational variable values,
      resulting dispatch mix, and goal performance metrics.
    """
    if df is None:
        df = get_optimization_set()
        
    I = list(df.index)
    R = [i for i in I if df.loc[i, "Energy Source 1"] in RENEWABLE_CODES]
    
    c = df["cost_per_mwh_filled"].to_dict()
    e = df["emission_rate_t_per_mwh"].to_dict()
    cap_limit = df["max_energy_mwh"].to_dict()
    
    total_capacity = float(sum(cap_limit.values()))
    if demand_mwh > total_capacity:
        return {
            "status": "Infeasible",
            "message": (
                f"Demand ({demand_mwh/1e6:,.1f} TWh) exceeds the fleet's deliverable energy "
                f"({total_capacity/1e6:,.1f} TWh), so no goal compromise exists."
            ),
            "total_capacity_mwh": total_capacity,
            "demand_mwh": demand_mwh,
        }

    # -------------------------------------------------------------
    # 1. Baseline Reference Calculation (if targets are relative)
    # -------------------------------------------------------------
    # Solve standard least-cost to get anchor reference values
    ref_prob = pulp.LpProblem("Ref_LeastCost", pulp.LpMinimize)
    rx = {i: pulp.LpVariable(f"rx_{i}", lowBound=0) for i in I}
    ref_prob += pulp.lpSum(c[i] * rx[i] for i in I)
    ref_prob += pulp.lpSum(rx[i] for i in I) >= demand_mwh
    for i in I:
        ref_prob += rx[i] <= cap_limit[i]
    ref_prob.solve(pulp.PULP_CBC_CMD(msg=False))
    
    baseline_cost = pulp.value(ref_prob.objective)

    # Least-cost dispatch is not unique: break ties by the lowest emissions so the
    # baseline (and every relative target derived from it) is well defined.
    tie_prob = pulp.LpProblem("Ref_TieBreak", pulp.LpMinimize)
    tx = {i: pulp.LpVariable(f"tx_{i}", lowBound=0) for i in I}
    tie_prob += pulp.lpSum(e[i] * tx[i] for i in I)
    tie_prob += pulp.lpSum(c[i] * tx[i] for i in I) <= baseline_cost * (1 + 1e-8)
    tie_prob += pulp.lpSum(tx[i] for i in I) >= demand_mwh
    for i in I:
        tie_prob += tx[i] <= cap_limit[i]
    tie_prob.solve(pulp.PULP_CBC_CMD(msg=False))
    ref_vals = tx if pulp.LpStatus[tie_prob.status] == "Optimal" else rx
    baseline_emissions = sum(e[i] * ref_vals[i].value() for i in I)
    baseline_renewable_mwh = sum(ref_vals[i].value() for i in R)
    
    # Set default aspiration targets if not explicitly given
    if target_cost_usd is None:
        T_C = cost_target_pct_of_baseline * baseline_cost
    else:
        T_C = float(target_cost_usd)
        
    if target_emissions_tonnes is None:
        T_E = emissions_target_pct_of_baseline * baseline_emissions
    else:
        T_E = float(target_emissions_tonnes)
        
    if target_renewable_mwh is None:
        T_R = renewable_target_share * demand_mwh
    else:
        T_R = float(target_renewable_mwh)
        
    # Ensure targets are positive for normalisation
    T_C_norm = max(1.0, T_C)
    T_E_norm = max(1.0, T_E)
    T_R_norm = max(1.0, T_R)
    
    # Normalize weights
    total_w = weight_cost + weight_emissions + weight_renewable
    w1 = weight_cost / total_w if total_w > 0 else 1/3
    w2 = weight_emissions / total_w if total_w > 0 else 1/3
    w3 = weight_renewable / total_w if total_w > 0 else 1/3
    
    # -------------------------------------------------------------
    # 2. Build Goal Programming Model
    # -------------------------------------------------------------
    gp_prob = pulp.LpProblem("Model3_GoalProgramming", pulp.LpMinimize)
    
    # Decision variables. Generation is modelled in units of S MWh and each goal
    # row is divided by its target, so deviation variables are fractions of the
    # target. This keeps every coefficient O(1e-3..1e3); with raw MWh/$ units CBC
    # returned sub-optimal points (penalty off by up to ~1e-3).
    S = 1e6
    x = {i: pulp.LpVariable(f"x_{i}", lowBound=0) for i in I}
    d1_pos = pulp.LpVariable("d1_pos", lowBound=0)  # Cost overachievement (fraction of T_C)
    d1_neg = pulp.LpVariable("d1_neg", lowBound=0)  # Cost underachievement
    d2_pos = pulp.LpVariable("d2_pos", lowBound=0)  # Emissions overachievement (fraction of T_E)
    d2_neg = pulp.LpVariable("d2_neg", lowBound=0)  # Emissions underachievement
    d3_pos = pulp.LpVariable("d3_pos", lowBound=0)  # Renewable overachievement (fraction of T_R)
    d3_neg = pulp.LpVariable("d3_neg", lowBound=0)  # Renewable underachievement
    
    # Objective: Minimize weighted normalized unwanted deviations
    # (cost overshoot d1+, emissions overshoot d2+, renewable shortfall d3-)
    gp_prob += (w1 * d1_pos + w2 * d2_pos + w3 * d3_neg), "Goal_Penalty_Objective"
    
    # Hard System Constraints
    # Supply equals demand exactly: surplus generation is not a physical option and would
    # let zero-weight goals be "met" by dumping free output.
    gp_prob += pulp.lpSum(x[i] for i in I) == demand_mwh / S, "System_Demand"
    for i in I:
        gp_prob += x[i] <= cap_limit[i] / S, f"System_Capacity_{i}"
        
    # Goal Constraints (rows divided by T_norm; d variables are fractions of target)
    gp_prob += (pulp.lpSum(c[i] * S / T_C_norm * x[i] for i in I) - d1_pos + d1_neg == T_C / T_C_norm), "Cost_Goal"
    gp_prob += (pulp.lpSum(e[i] * S / T_E_norm * x[i] for i in I) - d2_pos + d2_neg == T_E / T_E_norm), "Emissions_Goal"
    gp_prob += (pulp.lpSum(S / T_R_norm * x[i] for i in R) - d3_pos + d3_neg == T_R / T_R_norm), "Renewable_Goal"
    
    # Solve
    gp_prob.solve(pulp.PULP_CBC_CMD(msg=False))
    status_str = pulp.LpStatus[gp_prob.status]
    
    if status_str != "Optimal":
        return {
            "status": "Infeasible",
            "message": f"Goal Programming model returned {status_str}."
        }

    # Second stage: many dispatches can share the optimal penalty. Hold the penalty at
    # its optimum (within solver tolerance) and pick the cheapest of them, so the
    # reported dispatch is unique. If this stage cannot be solved, keep stage 1.
    penalty_star = float(pulp.value(gp_prob.objective))
    stage1_vals = {v.name: v.varValue for v in gp_prob.variables()}
    gp_prob.constraints["Penalty_Lock"] = (
        (w1 * d1_pos + w2 * d2_pos + w3 * d3_neg) <= penalty_star * (1 + 1e-7) + 2e-8
    )
    gp_prob.setObjective(pulp.lpSum(c[i] * S / T_C_norm * x[i] for i in I))
    gp_prob.solve(pulp.PULP_CBC_CMD(msg=False))
    if pulp.LpStatus[gp_prob.status] != "Optimal":
        for v in gp_prob.variables():
            v.varValue = stage1_vals.get(v.name)
        
    # -------------------------------------------------------------
    # 3. Extract Metrics & Solution
    # -------------------------------------------------------------
    dispatch_vals = np.array([x[i].value() for i in I]) * S
    total_gen = float(dispatch_vals.sum())
    
    actual_cost = float(sum(c[i] * dispatch_vals[idx] for idx, i in enumerate(I)))
    actual_emissions = float(sum(e[i] * dispatch_vals[idx] for idx, i in enumerate(I)))
    actual_renewable_mwh = float(sum(dispatch_vals[idx] for idx, i in enumerate(I) if i in R))
    actual_renewable_share = actual_renewable_mwh / total_gen if total_gen > 0 else 0.0
    
    val_d1_pos = float(d1_pos.value()) * T_C_norm
    val_d1_neg = float(d1_neg.value()) * T_C_norm
    val_d2_pos = float(d2_pos.value()) * T_E_norm
    val_d2_neg = float(d2_neg.value()) * T_E_norm
    val_d3_pos = float(d3_pos.value()) * T_R_norm
    val_d3_neg = float(d3_neg.value()) * T_R_norm
    
    # Goal achievement metrics
    cost_deviation_pct = ((actual_cost - T_C) / T_C_norm) * 100
    emissions_deviation_pct = ((actual_emissions - T_E) / T_E_norm) * 100
    renewable_deviation_pct = ((actual_renewable_mwh - T_R) / T_R_norm) * 100
    
    # relative tolerance so solver round-off (~1e-8) is not reported as a violation
    TOL = 1e-6
    cost_achieved = actual_cost <= T_C * (1 + TOL)
    emissions_achieved = actual_emissions <= T_E * (1 + TOL)
    renewable_achieved = actual_renewable_mwh >= T_R * (1 - TOL)
    
    # Build solution DataFrame
    res_df = df.copy()
    res_df["dispatched_mwh"] = dispatch_vals
    res_df["total_cost_usd"] = res_df["dispatched_mwh"] * res_df["cost_per_mwh_filled"]
    res_df["total_emissions_tonnes"] = res_df["dispatched_mwh"] * res_df["emission_rate_t_per_mwh"]
    
    # Fuel mix breakdown
    fuel_mix = (
        res_df[res_df["dispatched_mwh"] > 0]
        .groupby("Energy Source 1")
        .agg(
            dispatched_mwh=("dispatched_mwh", "sum"),
            cost_usd=("total_cost_usd", "sum"),
            emissions_tonnes=("total_emissions_tonnes", "sum"),
            generators=("Generator ID", "count")
        )
        .reset_index()
    )
    fuel_mix["generation_share"] = fuel_mix["dispatched_mwh"] / total_gen
    fuel_mix["avg_cost_per_mwh"] = fuel_mix["cost_usd"] / fuel_mix["dispatched_mwh"]
    fuel_mix = fuel_mix.sort_values(by="dispatched_mwh", ascending=False)
    
    goals_summary = [
        {
            "Goal": "1. Total Generation Cost",
            "Target (Aspiration)": f"${T_C:,.2f} (${T_C/1e9:.2f}B)",
            "Achieved Value": f"${actual_cost:,.2f} (${actual_cost/1e9:.2f}B)",
            "Over-target (d+)": f"${val_d1_pos:,.2f}",
            "Under-target (d-)": f"${val_d1_neg:,.2f}",
            "Deviation (%)": f"{cost_deviation_pct:+.2f}%",
            "Status": "Satisfied" if cost_achieved else "Over Target"
        },
        {
            "Goal": "2. Carbon Emissions",
            "Target (Aspiration)": f"{T_E:,.1f} t ({T_E/1e6:.2f} Mt)",
            "Achieved Value": f"{actual_emissions:,.1f} t ({actual_emissions/1e6:.2f} Mt)",
            "Over-target (d+)": f"{val_d2_pos:,.1f} t",
            "Under-target (d-)": f"{val_d2_neg:,.1f} t",
            "Deviation (%)": f"{emissions_deviation_pct:+.2f}%",
            "Status": "Satisfied" if emissions_achieved else "Over Target"
        },
        {
            "Goal": "3. Renewable Generation",
            "Target (Aspiration)": f"{T_R:,.1f} MWh ({T_R/demand_mwh:.1%})",
            "Achieved Value": f"{actual_renewable_mwh:,.1f} MWh ({actual_renewable_share:.1%})",
            "Over-target (d+)": f"{val_d3_pos:,.1f} MWh",
            "Under-target (d-)": f"{val_d3_neg:,.1f} MWh",
            "Deviation (%)": f"{renewable_deviation_pct:+.2f}%",
            "Status": "Satisfied" if renewable_achieved else "Under Target"
        }
    ]
    goals_summary_df = pd.DataFrame(goals_summary)
    
    return {
        "status": "Optimal",
        "penalty_objective": float(w1 * d1_pos.value() + w2 * d2_pos.value() + w3 * d3_neg.value()),
        "baseline_cost": baseline_cost,
        "baseline_emissions": baseline_emissions,
        "baseline_renewable_mwh": baseline_renewable_mwh,
        "target_cost": T_C,
        "target_emissions": T_E,
        "target_renewable": T_R,
        "actual_cost": actual_cost,
        "actual_emissions": actual_emissions,
        "actual_renewable_mwh": actual_renewable_mwh,
        "actual_renewable_share": actual_renewable_share,
        "d1_pos": val_d1_pos,
        "d1_neg": val_d1_neg,
        "d2_pos": val_d2_pos,
        "d2_neg": val_d2_neg,
        "d3_pos": val_d3_pos,
        "d3_neg": val_d3_neg,
        "cost_achieved": cost_achieved,
        "emissions_achieved": emissions_achieved,
        "renewable_achieved": renewable_achieved,
        "weights": {"w_cost": w1, "w_emissions": w2, "w_renewable": w3},
        "goals_summary": goals_summary_df,
        "fuel_mix": fuel_mix,
        "solution_df": res_df
    }


if __name__ == "__main__":
    print("Solving Model 3 (Multi-Objective Goal Programming)...")
    res = solve_model3_goal_programming()
    if res["status"] == "Optimal":
        print(f"\n=======================================================")
        print(f"Model 3 Optimal Compromise Solution")
        print(f"=======================================================")
        print(f"Weighted Deviation Penalty : {res['penalty_objective']:.6f}")
        print(f"Actual Cost                : ${res['actual_cost']:,.2f} (Target: ${res['target_cost']:,.2f})")
        print(f"Actual Emissions           : {res['actual_emissions']:,.1f} t CO2 (Target: {res['target_emissions']:,.1f} t)")
        print(f"Actual Renewable Share     : {res['actual_renewable_share']:.2%} (Target: {res['target_renewable']/DEMAND_D_MWH:.2%})")
        print("\nGoals Summary Table:")
        print(res["goals_summary"][["Goal", "Target (Aspiration)", "Achieved Value", "Deviation (%)", "Status"]])
    else:
        print(f"Model 3 failed: {res['message']}")
