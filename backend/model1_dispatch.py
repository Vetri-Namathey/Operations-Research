"""
backend/model1_dispatch.py

Model 1 -- Emission-Constrained Economic Dispatch for the Texas (TX) power fleet.
Formulated as a Linear Program (LP) in PuLP and solved via CBC.

MATHEMATICAL FORMULATION:
-------------------------
Decision Variables:
  x_i >= 0 : Annual electricity generation of unit i (MWh)

Objective:
  Minimize Z = sum_{i in I} c_i * x_i  (Total Variable Generation Cost, $)

Subject to:
  1. Statewide Demand:       sum_{i in I} x_i >= D
  2. Generator Capacity:     x_i <= Cap_i * CF_i * 8760,   forall i in I
  3. Carbon Emission Cap:    sum_{i in I} e_i * x_i <= E
  4. Renewable Quota Floor:  sum_{i in R} x_i >= rho * sum_{i in I} x_i
  5. Non-negativity:         x_i >= 0,                     forall i in I

Dual Variables & Shadow Prices:
  - Emission Cap Dual (pi_E <= 0) -> Implicit Carbon Price = -pi_E ($/t CO2)
  - Demand Constraint Dual (pi_D >= 0) -> System Marginal Cost of Load ($/MWh)
  - Renewable Floor Dual (pi_R >= 0) -> Marginal cost of renewable quota ($/MWh)
"""

import os
import sys
import pandas as pd
import numpy as np
import pulp
from typing import Dict, Any, Tuple, List, Optional

# Support running directly or as module
if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.data_loader import (
    load_tx_fleet,
    get_optimization_set,
    DEMAND_D_MWH,
    RENEWABLE_CODES,
    HOURS_PER_YEAR
)

# Defaults
DEFAULT_DEMAND_MWH = DEMAND_D_MWH
DEFAULT_RHO_FLOOR = 0.20
DEFAULT_EMISSION_CAP_FRACTION = 0.90
RANGING_MAX_DELTA = 2000.0
RANGING_INITIAL_STEP = 0.5
RANGING_BISECTION_ITERS = 18


def solve_model1(
    df: Optional[pd.DataFrame] = None,
    demand_mwh: float = DEFAULT_DEMAND_MWH,
    emission_cap_tonnes: Optional[float] = None,
    emission_cap_fraction: Optional[float] = DEFAULT_EMISSION_CAP_FRACTION,
    rho_floor: float = DEFAULT_RHO_FLOOR,
    compute_ranging: bool = False,
    n_ranging_units: int = 5
) -> Dict[str, Any]:
    """
    Solves Model 1 (LP Economic Dispatch).
    
    Parameters:
      df: Eligible generator DataFrame (if None, loaded via get_optimization_set())
      demand_mwh: Target statewide electricity demand in MWh
      emission_cap_tonnes: Absolute CO2 cap in metric tonnes (overrides fraction if provided)
      emission_cap_fraction: Fraction of uncapped baseline emissions (e.g. 0.90 = 10% reduction)
      rho_floor: Minimum renewable generation share (0.0 to 1.0)
      compute_ranging: If True, computes allowable cost coefficient increases/decreases
      n_ranging_units: Number of top dispatched generators to range
      
    Returns:
      Dictionary containing status, objective, dispatch array, shadow prices, summary tables.
    """
    if df is None:
        df = get_optimization_set()
        
    I = list(df.index)
    R = [i for i in I if df.loc[i, "Energy Source 1"] in RENEWABLE_CODES]
    
    c = df["cost_per_mwh_filled"].to_dict()
    e = df["emission_rate_t_per_mwh"].to_dict()
    cap_limit = df["max_energy_mwh"].to_dict()
    
    # -------------------------------------------------------------
    # 1. Baseline Solve (No Emission Cap) to establish uncapped baseline
    # -------------------------------------------------------------
    base_prob = pulp.LpProblem("Model1_Baseline", pulp.LpMinimize)
    bx = {i: pulp.LpVariable(f"bx_{i}", lowBound=0) for i in I}
    
    base_prob += pulp.lpSum(c[i] * bx[i] for i in I), "Base_Cost"
    base_prob += pulp.lpSum(bx[i] for i in I) >= demand_mwh, "Base_Demand"
    for i in I:
        base_prob += bx[i] <= cap_limit[i], f"Base_Cap_{i}"
    base_prob += (pulp.lpSum(bx[i] for i in R) - rho_floor * pulp.lpSum(bx[i] for i in I)) >= 0, "Base_Renewable"
    
    base_status = base_prob.solve(pulp.PULP_CBC_CMD(msg=False))
    base_status_str = pulp.LpStatus[base_prob.status]
    
    if base_status_str != "Optimal":
        return {
            "status": "Infeasible",
            "message": (
                f"Baseline model is {base_status_str}. Demand exceeds fleet capacity, or the "
                f"renewable floor ({rho_floor:.0%}) exceeds what the available wind/solar/hydro can supply."
            ),
            "total_capacity_mwh": sum(cap_limit.values()),
            "demand_mwh": demand_mwh
        }
        
    baseline_cost = pulp.value(base_prob.objective)

    # The least-cost LP has many cost-tied optima, so its emissions depend on solver
    # tie-breaking. Fix the baseline by a second stage: among all least-cost
    # dispatches, take the one with the lowest emissions (a well-defined number).
    tie_prob = pulp.LpProblem("Model1_Baseline_TieBreak", pulp.LpMinimize)
    tx = {i: pulp.LpVariable(f"tx_{i}", lowBound=0) for i in I}
    tie_prob += pulp.lpSum(e[i] * tx[i] for i in I), "Base_Emissions"
    tie_prob += pulp.lpSum(c[i] * tx[i] for i in I) <= baseline_cost * (1 + 1e-8), "Base_CostLock"
    tie_prob += pulp.lpSum(tx[i] for i in I) >= demand_mwh, "TB_Demand"
    for i in I:
        tie_prob += tx[i] <= cap_limit[i], f"TB_Cap_{i}"
    tie_prob += (pulp.lpSum(tx[i] for i in R) - rho_floor * pulp.lpSum(tx[i] for i in I)) >= 0, "TB_Renewable"
    tie_prob.solve(pulp.PULP_CBC_CMD(msg=False))
    if pulp.LpStatus[tie_prob.status] == "Optimal":
        baseline_emissions = sum(e[i] * tx[i].value() for i in I)
    else:
        baseline_emissions = sum(e[i] * bx[i].value() for i in I)

    # Determine effective emission cap E
    if emission_cap_tonnes is not None:
        E = float(emission_cap_tonnes)
        cap_pct = (E / baseline_emissions) if baseline_emissions > 0 else 1.0
    elif emission_cap_fraction is not None:
        E = float(emission_cap_fraction * baseline_emissions)
        cap_pct = float(emission_cap_fraction)
    else:
        E = baseline_emissions
        cap_pct = 1.0
        
    # -------------------------------------------------------------
    # 2. Constrained Model 1 Solve
    # -------------------------------------------------------------
    prob = pulp.LpProblem("Model1_EmissionConstrained", pulp.LpMinimize)
    x = {i: pulp.LpVariable(f"x_{i}", lowBound=0) for i in I}
    
    prob += pulp.lpSum(c[i] * x[i] for i in I), "Total_Cost"
    prob += pulp.lpSum(x[i] for i in I) >= demand_mwh, "Demand"
    for i in I:
        prob += x[i] <= cap_limit[i], f"Capacity_{i}"
    prob += (pulp.lpSum(x[i] for i in R) - rho_floor * pulp.lpSum(x[i] for i in I)) >= 0, "Renewable_Floor"
    prob += pulp.lpSum(e[i] * x[i] for i in I) <= E, "Emission_Cap"
    
    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    status_str = pulp.LpStatus[prob.status]
    
    if status_str != "Optimal":
        # Infeasibility diagnosis: minimum possible emissions
        diag_prob = pulp.LpProblem("Model1_Diag", pulp.LpMinimize)
        dx = {i: pulp.LpVariable(f"dx_{i}", lowBound=0) for i in I}
        diag_prob += pulp.lpSum(e[i] * dx[i] for i in I), "Min_Emissions"
        diag_prob += pulp.lpSum(dx[i] for i in I) >= demand_mwh, "Diag_Demand"
        for i in I:
            diag_prob += dx[i] <= cap_limit[i], f"Diag_Cap_{i}"
        diag_prob += (pulp.lpSum(dx[i] for i in R) - rho_floor * pulp.lpSum(dx[i] for i in I)) >= 0, "Diag_Renewable"
        diag_prob.solve(pulp.PULP_CBC_CMD(msg=False))
        
        min_emissions = pulp.value(diag_prob.objective) if pulp.LpStatus[diag_prob.status] == "Optimal" else np.nan
        
        return {
            "status": "Infeasible",
            "message": f"Model 1 is {status_str} under emission cap {E:,.1f} tonnes CO2.",
            "baseline_cost": baseline_cost,
            "baseline_emissions": baseline_emissions,
            "emission_cap": E,
            "min_feasible_emissions": min_emissions,
            "demand_mwh": demand_mwh
        }
        
    # Extract Results
    Z = pulp.value(prob.objective)
    dispatch_vals = np.array([x[i].value() for i in I])
    total_gen = float(dispatch_vals.sum())
    total_emissions = float(sum(e[i] * dispatch_vals[idx] for idx, i in enumerate(I)))
    
    renewable_gen = float(sum(dispatch_vals[idx] for idx, i in enumerate(I) if i in R))
    renewable_share = renewable_gen / total_gen if total_gen > 0 else 0.0
    
    # Shadow prices / Duals
    demand_pi = float(prob.constraints["Demand"].pi) if "Demand" in prob.constraints else 0.0
    emission_pi = float(prob.constraints["Emission_Cap"].pi) if "Emission_Cap" in prob.constraints else 0.0
    renewable_pi = float(prob.constraints["Renewable_Floor"].pi) if "Renewable_Floor" in prob.constraints else 0.0
    implicit_carbon_price = -emission_pi  # $/t CO2
    
    # Build solution DataFrame
    res_df = df.copy()
    res_df["dispatched_mwh"] = dispatch_vals
    res_df["total_cost_usd"] = res_df["dispatched_mwh"] * res_df["cost_per_mwh_filled"]
    res_df["total_emissions_tonnes"] = res_df["dispatched_mwh"] * res_df["emission_rate_t_per_mwh"]
    res_df["capacity_utilization"] = np.where(
        res_df["max_energy_mwh"] > 0,
        res_df["dispatched_mwh"] / res_df["max_energy_mwh"],
        0.0
    )
    
    # Dispatched mix by fuel type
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
    
    # Top generators
    top_dispatched = res_df.sort_values(by="dispatched_mwh", ascending=False).head(10)[
        ["Plant Code", "Generator ID", "Energy Source 1", "dispatched_mwh", 
         "cost_per_mwh_filled", "emission_rate_t_per_mwh", "max_energy_mwh", "capacity_utilization"]
    ]
    
    # Status classifications
    tol = 1.0
    idle_count = int((res_df["dispatched_mwh"] <= tol).sum())
    binding_count = int(((res_df["dispatched_mwh"] >= res_df["max_energy_mwh"] - tol) & (res_df["max_energy_mwh"] > 0)).sum())
    interior_count = len(res_df) - idle_count - binding_count
    
    # Ranging Sensitivity Analysis (optional)
    ranging_results = []
    if compute_ranging:
        targets = res_df.sort_values(by="dispatched_mwh", ascending=False).head(n_ranging_units).index
        for idx in targets:
            base_coef = c[idx]
            base_disp = dispatch_vals[idx]
            cap_i = cap_limit[idx]
            
            def probe(delta):
                prob.objective[x[idx]] = base_coef + delta
                prob.solve(pulp.PULP_CBC_CMD(msg=False))
                v = x[idx].value()
                prob.objective[x[idx]] = base_coef
                return v
            
            def find_allowable(direction):
                step = RANGING_INITIAL_STEP
                bracket_hi = None
                tol_m = max(1.0, 0.001 * cap_i)
                while step <= RANGING_MAX_DELTA:
                    v = probe(direction * step)
                    if abs(v - base_disp) > tol_m:
                        bracket_hi = step
                        break
                    step *= 2.0
                if bracket_hi is None:
                    return None
                lo, hi = bracket_hi / 2.0, bracket_hi
                for _ in range(RANGING_BISECTION_ITERS):
                    mid = (lo + hi) / 2.0
                    v = probe(direction * mid)
                    if abs(v - base_disp) > tol_m:
                        hi = mid
                    else:
                        lo = mid
                return direction * lo

            dec = find_allowable(-1)
            inc = find_allowable(+1)
            row = res_df.loc[idx]
            ranging_results.append({
                "Plant Code": int(row["Plant Code"]),
                "Generator ID": str(row["Generator ID"]),
                "Fuel": row["Energy Source 1"],
                "Dispatched MWh": base_disp,
                "Current Cost ($/MWh)": base_coef,
                "Allowable Decrease ($/MWh)": dec,
                "Allowable Increase ($/MWh)": inc,
                "Lower Bound": "-inf" if dec is None else f"{base_coef + dec:.2f}",
                "Upper Bound": "+inf" if inc is None else f"{base_coef + inc:.2f}"
            })

    return {
        "status": "Optimal",
        "total_cost": Z,
        "total_generation_mwh": total_gen,
        "total_emissions_tonnes": total_emissions,
        "renewable_share": renewable_share,
        "renewable_gen_mwh": renewable_gen,
        "baseline_cost": baseline_cost,
        "baseline_emissions": baseline_emissions,
        "cost_increase_usd": Z - baseline_cost,
        "cost_increase_pct": (Z - baseline_cost) / baseline_cost if baseline_cost > 0 else 0.0,
        "emission_reduction_tonnes": baseline_emissions - total_emissions,
        "emission_reduction_pct": (baseline_emissions - total_emissions) / baseline_emissions if baseline_emissions > 0 else 0.0,
        "emission_cap": E,
        "emission_cap_fraction": cap_pct,
        "implicit_carbon_price": implicit_carbon_price,
        "system_marginal_cost": demand_pi,
        "renewable_shadow_price": renewable_pi,
        "idle_generators": idle_count,
        "binding_generators": binding_count,
        "interior_generators": interior_count,
        "fuel_mix": fuel_mix,
        "top_dispatched": top_dispatched,
        "solution_df": res_df,
        "ranging": ranging_results
    }


def compute_emission_frontier(
    df: Optional[pd.DataFrame] = None,
    cap_fractions: List[float] = [1.0, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70],
    demand_mwh: float = DEFAULT_DEMAND_MWH,
    rho_floor: float = DEFAULT_RHO_FLOOR
) -> pd.DataFrame:
    """
    Sweeps through multiple emission cap levels to compute the cost-emission Pareto frontier
    and the corresponding implicit carbon price trajectory.
    """
    if df is None:
        df = get_optimization_set()
        
    records = []
    for frac in sorted(cap_fractions, reverse=True):
        res = solve_model1(
            df=df,
            demand_mwh=demand_mwh,
            emission_cap_fraction=frac,
            rho_floor=rho_floor,
            compute_ranging=False
        )
        if res["status"] == "Optimal":
            records.append({
                "Cap Fraction": frac,
                "Cap Label": f"{frac:.0%}",
                "Emission Cap (Mt CO2)": res["emission_cap"] / 1e6,
                "Total Emissions (Mt CO2)": res["total_emissions_tonnes"] / 1e6,
                "Total Cost ($ Billion)": res["total_cost"] / 1e9,
                "Implicit Carbon Tax ($/t CO2)": res["implicit_carbon_price"],
                "System Marginal Cost ($/MWh)": res["system_marginal_cost"],
                "Renewable Share (%)": res["renewable_share"] * 100,
                "Status": "Optimal"
            })
        else:
            records.append({
                "Cap Fraction": frac,
                "Cap Label": f"{frac:.0%}",
                "Emission Cap (Mt CO2)": np.nan,
                "Total Emissions (Mt CO2)": np.nan,
                "Total Cost ($ Billion)": np.nan,
                "Implicit Carbon Tax ($/t CO2)": np.nan,
                "System Marginal Cost ($/MWh)": np.nan,
                "Renewable Share (%)": np.nan,
                "Status": "Infeasible"
            })
            
    return pd.DataFrame(records)


if __name__ == "__main__":
    print("Running Model 1 (CLI execution)...")
    res = solve_model1(compute_ranging=True)
    if res["status"] == "Optimal":
        print(f"\n=======================================================")
        print(f"Model 1 Optimal Solution (90% Emission Cap)")
        print(f"=======================================================")
        print(f"Total System Cost       : ${res['total_cost']:,.2f} (${res['total_cost']/1e9:.2f} B)")
        print(f"Total Generation        : {res['total_generation_mwh']:,.1f} MWh")
        print(f"Fleet Emissions         : {res['total_emissions_tonnes']:,.1f} t CO2 ({res['total_emissions_tonnes']/1e6:.2f} Mt)")
        print(f"Renewable Share         : {res['renewable_share']:.2%}")
        print(f"Implicit Carbon Price   : ${res['implicit_carbon_price']:.2f} / t CO2")
        print(f"System Marginal Cost    : ${res['system_marginal_cost']:.2f} / MWh")
        print(f"Idle / Binding / Interior: {res['idle_generators']:,} / {res['binding_generators']:,} / {res['interior_generators']:,}")
        print("\nFuel Mix Breakdown:")
        print(res["fuel_mix"][["Energy Source 1", "dispatched_mwh", "generation_share", "avg_cost_per_mwh"]])
    else:
        print(f"Model 1 failed: {res['message']}")
