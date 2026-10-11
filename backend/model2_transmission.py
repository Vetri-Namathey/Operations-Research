"""
backend/model2_transmission.py

Model 2 -- Transportation Problem for Power Transmission Allocation across Texas.
Formulated as a Linear Program (Transportation LP) in PuLP.

MATHEMATICAL FORMULATION:
-------------------------
Sets & Indices:
  i in I : Generators / Power Plants across Texas (with Lat_i, Lon_i)
  j in J : Major Texas Demand Centers (with Lat_j, Lon_j, Demand D_j)

Parameters:
  d_ij : Great-Circle Haversine distance from generator i to demand center j (km)
  tau  : Transmission wheeling cost coefficient ($/MWh/km)
  c_i  : Marginal generation cost of generator i ($/MWh)
  e_i  : CO2 emission intensity of generator i (t CO2/MWh)
  S_i  : Available capacity / supply upper bound of generator i (MWh)
  D_j  : Electricity demand requirement at demand center j (MWh)

Decision Variables:
  x_ij >= 0 : Flow / electricity transmitted from unit i to demand center j (MWh)

Objectives supported:
  1. Pure Transmission Minimization:
       min W = sum_{i in I} sum_{j in J} tau * d_ij * x_ij
  2. Co-Optimized Generation & Transmission Dispatch:
       min Z = sum_{i in I} sum_{j in J} (c_i + tau * d_ij) * x_ij

Constraints:
  1. Supply Limit:    sum_{j in J} x_ij <= S_i,    forall i in I
  2. Regional Demand: sum_{i in I} x_ij >= D_j,    forall j in J
  3. Emission Cap:    sum_i sum_j e_i * x_ij <= E  (optional)
  4. Renewable Floor: sum_{i in R} sum_j x_ij >= rho * sum_i sum_j x_ij (optional)
  5. Non-negativity:  x_ij >= 0

Dual Variables:
  - Demand Dual lambda_j -> Locational Marginal Price (LMP) at demand center j ($/MWh)
  - Supply Dual mu_i -> Generator nodal price ($/MWh)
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

EARTH_RADIUS_KM = 6371.0
DEFAULT_WHEELING_RATE_USD_PER_MWH_KM = 0.012  # $12 per MWh per 1,000 km

# Texas Major Demand Centers (ERCOT Weather/Load Zones)
TEXAS_DEMAND_CENTERS = {
    "Houston Metro": {
        "lat": 29.7604, "lon": -95.3698,
        "share": 0.285,  # 28.5% of statewide demand
        "zone": "Coast Zone"
    },
    "Dallas-Fort Worth": {
        "lat": 32.7767, "lon": -96.7970,
        "share": 0.315,  # 31.5% of statewide demand
        "zone": "North Central Zone"
    },
    "San Antonio Metro": {
        "lat": 29.4241, "lon": -98.4936,
        "share": 0.140,  # 14.0% of statewide demand
        "zone": "South Central Zone"
    },
    "Austin Metro": {
        "lat": 30.2672, "lon": -97.7431,
        "share": 0.120,  # 12.0% of statewide demand
        "zone": "Central Zone"
    },
    "El Paso / West TX": {
        "lat": 31.7619, "lon": -106.4850,
        "share": 0.060,  # 6.0% of statewide demand
        "zone": "Far West Zone"
    },
    "Corpus Christi": {
        "lat": 27.8006, "lon": -97.3964,
        "share": 0.045,  # 4.5% of statewide demand
        "zone": "South Zone"
    },
    "Lubbock / Panhandle": {
        "lat": 33.5779, "lon": -101.8552,
        "share": 0.035,  # 3.5% of statewide demand
        "zone": "West Zone"
    }
}


def haversine_distance_matrix(
    lat1: np.ndarray, lon1: np.ndarray,
    lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    """
    Computes pairwise Haversine distance matrix between coords1 (N,) and coords2 (M,).
    Returns (N, M) matrix in kilometers.
    """
    lat1_rad = np.radians(lat1[:, np.newaxis])
    lon1_rad = np.radians(lon1[:, np.newaxis])
    lat2_rad = np.radians(lat2[np.newaxis, :])
    lon2_rad = np.radians(lon2[np.newaxis, :])
    
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    
    a = np.sin(dlat / 2.0)**2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0)**2
    c = 2.0 * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))
    
    return EARTH_RADIUS_KM * c


def get_demand_distribution(total_demand_mwh: float = DEMAND_D_MWH) -> Dict[str, float]:
    """Returns demand requirements in MWh for each Texas load center."""
    return {city: info["share"] * total_demand_mwh for city, info in TEXAS_DEMAND_CENTERS.items()}


def solve_model2_transmission(
    df: Optional[pd.DataFrame] = None,
    total_demand_mwh: float = DEMAND_D_MWH,
    tau_wheeling_rate: float = DEFAULT_WHEELING_RATE_USD_PER_MWH_KM,
    co_optimize: bool = True,
    emission_cap_tonnes: Optional[float] = None,
    rho_floor: float = 0.20,
    supply_override: Optional[Dict[int, float]] = None
) -> Dict[str, Any]:
    """
    Solves Model 2 (Transportation / Transmission Allocation LP).
    
    Parameters:
      df: Eligible generator DataFrame
      total_demand_mwh: Total statewide electricity demand in MWh
      tau_wheeling_rate: Transmission cost in $/MWh/km
      co_optimize: If True, minimizes (c_i + tau*d_ij); if False, minimizes pure transmission tau*d_ij
      emission_cap_tonnes: Optional CO2 emission cap in tonnes
      rho_floor: Minimum renewable quota
      supply_override: Optional mapping of unit index -> fixed dispatch supply S_i
      
    Returns:
      Dictionary containing flow matrix, regional LMPs, transmission metrics, city deliveries.
    """
    if df is None:
        df = get_optimization_set()
        
    # Ensure valid coordinates
    df_coords = df[df["Latitude"].notna() & df["Longitude"].notna()].copy().reset_index(drop=True)
    if len(df_coords) == 0:
        # Fallback to mean TX coordinates if missing
        df_coords = df.copy().reset_index(drop=True)
        df_coords["Latitude"] = 31.0
        df_coords["Longitude"] = -99.0
        
    I = list(df_coords.index)
    cities = list(TEXAS_DEMAND_CENTERS.keys())
    city_lats = np.array([TEXAS_DEMAND_CENTERS[c]["lat"] for c in cities])
    city_lons = np.array([TEXAS_DEMAND_CENTERS[c]["lon"] for c in cities])
    
    # Distance matrix (N, M)
    gen_lats = df_coords["Latitude"].values
    gen_lons = df_coords["Longitude"].values
    D_matrix = haversine_distance_matrix(gen_lats, gen_lons, city_lats, city_lons)
    
    # Regional demands
    D_j = get_demand_distribution(total_demand_mwh)
    
    # Capacities / Supplies
    if supply_override is not None:
        S_i = {i: supply_override.get(i, df_coords.loc[i, "max_energy_mwh"]) for i in I}
    else:
        S_i = df_coords["max_energy_mwh"].to_dict()
        
    c_i = df_coords["cost_per_mwh_filled"].to_dict()
    e_i = df_coords["emission_rate_t_per_mwh"].to_dict()
    R = [i for i in I if df_coords.loc[i, "Energy Source 1"] in RENEWABLE_CODES]
    
    # -------------------------------------------------------------
    # Formulate PuLP LP
    # -------------------------------------------------------------
    prob = pulp.LpProblem("Model2_TransmissionAllocation", pulp.LpMinimize)
    
    # Decision variables x[i, j]
    x = {}
    for i in I:
        for j_idx, city in enumerate(cities):
            x[(i, city)] = pulp.LpVariable(f"flow_{i}_{j_idx}", lowBound=0)
            
    # Objective function
    if co_optimize:
        # Generation Cost + Transmission Wheeling Cost
        prob += pulp.lpSum(
            (c_i[i] + tau_wheeling_rate * D_matrix[i, j_idx]) * x[(i, city)]
            for i in I
            for j_idx, city in enumerate(cities)
        ), "Total_Delivered_Cost"
    else:
        # Pure Transmission Wheeling Cost
        prob += pulp.lpSum(
            (tau_wheeling_rate * D_matrix[i, j_idx]) * x[(i, city)]
            for i in I
            for j_idx, city in enumerate(cities)
        ), "Total_Transmission_Cost"
        
    # Constraints
    # 1. Supply constraints for each generator
    for i in I:
        prob += pulp.lpSum(x[(i, city)] for city in cities) <= S_i[i], f"Supply_{i}"
        
    # 2. Demand constraints for each city
    demand_cons = {}
    for j_idx, city in enumerate(cities):
        c_req = D_j[city]
        demand_cons[city] = pulp.lpSum(x[(i, city)] for i in I) >= c_req
        prob += demand_cons[city], f"Demand_{j_idx}"
        
    # 3. Optional Emission Cap
    if emission_cap_tonnes is not None:
        prob += pulp.lpSum(
            e_i[i] * x[(i, city)]
            for i in I
            for city in cities
        ) <= emission_cap_tonnes, "Emission_Cap"
        
    # 4. Optional Renewable Quota
    if rho_floor > 0:
        prob += (
            pulp.lpSum(x[(i, city)] for i in R for city in cities)
            - rho_floor * pulp.lpSum(x[(i, city)] for i in I for city in cities)
        ) >= 0, "Renewable_Floor"
        
    # Solve
    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    status_str = pulp.LpStatus[prob.status]
    
    if status_str != "Optimal":
        return {
            "status": "Infeasible",
            "message": f"Model 2 is {status_str}.",
            "total_demand_mwh": total_demand_mwh
        }
        
    # -------------------------------------------------------------
    # Extract Solution and Metrics
    # -------------------------------------------------------------
    # Extract flow matrix
    flow_matrix = np.zeros((len(I), len(cities)))
    for i in I:
        for j_idx, city in enumerate(cities):
            flow_matrix[i, j_idx] = x[(i, city)].value()
            
    total_flow_mwh = float(flow_matrix.sum())
    total_generation_cost = float(sum(c_i[i] * flow_matrix[i, :].sum() for i in I))
    total_transmission_cost = float(sum(
        tau_wheeling_rate * D_matrix[i, j_idx] * flow_matrix[i, j_idx]
        for i in I
        for j_idx in range(len(cities))
    ))
    total_delivered_cost = total_generation_cost + total_transmission_cost
    
    # Weighted average distance
    weighted_distance_km = float(
        np.sum(D_matrix * flow_matrix) / total_flow_mwh
    ) if total_flow_mwh > 0 else 0.0
    
    # City-level summary
    city_summary = []
    for j_idx, city in enumerate(cities):
        city_flow = float(flow_matrix[:, j_idx].sum())
        city_req = D_j[city]
        city_dist_avg = float(
            np.sum(D_matrix[:, j_idx] * flow_matrix[:, j_idx]) / city_flow
        ) if city_flow > 0 else 0.0
        
        city_gen_cost = float(sum(c_i[i] * flow_matrix[i, j_idx] for i in I))
        city_trans_cost = float(sum(tau_wheeling_rate * D_matrix[i, j_idx] * flow_matrix[i, j_idx] for i in I))
        
        # Locational Marginal Price (LMP) = dual of city demand constraint
        lmp = float(prob.constraints[f"Demand_{j_idx}"].pi or 0.0)
        
        # Renewables delivered to this city
        renew_flow = float(sum(flow_matrix[i, j_idx] for i in R))
        renew_share = renew_flow / city_flow if city_flow > 0 else 0.0
        
        city_summary.append({
            "Demand Center": city,
            "Zone": TEXAS_DEMAND_CENTERS[city]["zone"],
            "Latitude": TEXAS_DEMAND_CENTERS[city]["lat"],
            "Longitude": TEXAS_DEMAND_CENTERS[city]["lon"],
            "Demand Req (MWh)": city_req,
            "Delivered (MWh)": city_flow,
            "Delivered Share (%)": (city_flow / total_flow_mwh) * 100,
            "Avg Delivery Distance (km)": city_dist_avg,
            "Generation Cost ($M)": city_gen_cost / 1e6,
            "Transmission Cost ($M)": city_trans_cost / 1e6,
            "Delivered Cost ($/MWh)": (city_gen_cost + city_trans_cost) / city_flow if city_flow > 0 else 0.0,
            "Locational Marginal Price ($/MWh)": lmp,
            "Renewable Share (%)": renew_share * 100
        })
        
    city_summary_df = pd.DataFrame(city_summary)
    
    # Fuel flow breakdown
    df_coords["total_dispatched_mwh"] = flow_matrix.sum(axis=1)
    fuel_flow = df_coords[df_coords["total_dispatched_mwh"] > 0].groupby("Energy Source 1").agg(
        dispatched_mwh=("total_dispatched_mwh", "sum"),
        generators=("Generator ID", "count")
    ).reset_index()
    fuel_flow["share"] = fuel_flow["dispatched_mwh"] / total_flow_mwh
    
    # Top plant-to-city transmission corridors
    corridors = []
    for i in I:
        for j_idx, city in enumerate(cities):
            f = flow_matrix[i, j_idx]
            if f > 1000.0:  # corridors > 1,000 MWh
                row = df_coords.loc[i]
                corridors.append({
                    "Plant Code": int(row["Plant Code"]),
                    "Gen ID": str(row["Generator ID"]),
                    "Fuel": row["Energy Source 1"],
                    "Plant Lat": row["Latitude"],
                    "Plant Lon": row["Longitude"],
                    "Destination": city,
                    "Distance (km)": D_matrix[i, j_idx],
                    "Flow (MWh)": f,
                    "Transmission Cost ($)": tau_wheeling_rate * D_matrix[i, j_idx] * f
                })
    corridors_df = pd.DataFrame(
        corridors,
        columns=["Plant Code", "Gen ID", "Fuel", "Plant Lat", "Plant Lon",
                 "Destination", "Distance (km)", "Flow (MWh)", "Transmission Cost ($)"]
    ).sort_values(by="Flow (MWh)", ascending=False)
    
    return {
        "status": "Optimal",
        "total_flow_mwh": total_flow_mwh,
        "total_generation_cost": total_generation_cost,
        "total_transmission_cost": total_transmission_cost,
        "total_delivered_cost": total_delivered_cost,
        "avg_delivered_cost_per_mwh": total_delivered_cost / total_flow_mwh if total_flow_mwh > 0 else 0.0,
        "weighted_avg_distance_km": weighted_distance_km,
        "wheeling_rate_usd_per_mwh_km": tau_wheeling_rate,
        "city_summary": city_summary_df,
        "fuel_flow": fuel_flow,
        "top_corridors": corridors_df,
        "flow_matrix": flow_matrix,
        "distance_matrix": D_matrix
    }


if __name__ == "__main__":
    print("Solving Model 2 (Transportation / Power Transmission Allocation)...")
    res = solve_model2_transmission()
    if res["status"] == "Optimal":
        print(f"\n=======================================================")
        print(f"Model 2 Optimal Solution (Co-Optimized Transmission)")
        print(f"=======================================================")
        print(f"Total Delivered Energy   : {res['total_flow_mwh']:,.1f} MWh")
        print(f"Total Generation Cost    : ${res['total_generation_cost']:,.2f} (${res['total_generation_cost']/1e9:.2f} B)")
        print(f"Total Transmission Cost  : ${res['total_transmission_cost']:,.2f} (${res['total_transmission_cost']/1e6:.2f} M)")
        print(f"Total Delivered Cost     : ${res['total_delivered_cost']:,.2f} (${res['total_delivered_cost']/1e9:.2f} B)")
        print(f"Avg Wheeling Distance    : {res['weighted_avg_distance_km']:.1f} km")
        print("\nDemand Center Breakdown & LMPs:")
        print(res["city_summary"][["Demand Center", "Zone", "Delivered Share (%)", "Avg Delivery Distance (km)", "Locational Marginal Price ($/MWh)", "Renewable Share (%)"]])
    else:
        print(f"Model 2 failed: {res['message']}")
