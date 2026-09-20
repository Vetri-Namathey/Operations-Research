"""
backend/data_loader.py

Unified data loader and caching pipeline for the Texas (TX) power generation fleet.
Merges:
  1. EIA-860 Schedule 2 (Plant) -> Geographic coordinates (Latitude, Longitude)
  2. EIA-860 Schedule 3.1 (Operable) -> Generator capacity, fuel type, prime mover, status
  3. EPA eGRID2023 PLNT23 -> Plant CO2 emission rate (lb/MWh -> t/MWh)
  4. EIA-923 Schedule 1 -> Net Generation (MWh), Total Fuel Consumption (MMBtu) -> Heat Rate
  5. EIA-923 Schedule 5 -> Delivered Fuel Cost ($/MMBtu) -> Variable Generation Cost ($/MWh)
  6. Validated Cost-Fill Pipeline -> Assigns robust fallback prices and tracks cost sources

Saves/loads cached CSV in `Datasets/processed_tx_fleet.csv` for sub-second subsequent loads.
"""

import os
import pandas as pd
import numpy as np

# Base paths
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BACKEND_DIR, ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "Datasets")

PLANT_FILE = os.path.join(DATA_DIR, "eia8602024", "2___Plant_Y2024.xlsx")
GEN_FILE = os.path.join(DATA_DIR, "eia8602024", "3_1_Generator_Y2024.xlsx")
EGRID_FILE = os.path.join(DATA_DIR, "egrid2023_data_rev2.xlsx")
EIA923_FILE = os.path.join(DATA_DIR, "EIA923_Schedules_2_3_4_5_M_12_2024_Final.xlsx")
PROCESSED_CSV = os.path.join(DATA_DIR, "processed_tx_fleet.csv")

LB_PER_TONNE = 2204.62
HOURS_PER_YEAR = 8760.0
DATA_YEAR = 2024
STATE = "TX"
NG_MIN_PRICED_PLANTS = 5

ZERO_FUEL_CODES = {"WND", "SUN", "WAT", "MWH", "WH", "PUR"}
NUCLEAR_PLACEHOLDER_USD_PER_MWH = 7.0
COAL_CODES = {"SUB", "LIG", "BIT"}
RENEWABLE_CODES = {"WND", "SUN", "WAT", "GEO"}

COL_FUEL_TYPE = "Reported\nFuel Type Code"
COL_NETGEN = "Net Generation\n(Megawatthours)"
COL_TOT_MMBTU = "Total Fuel Consumption\nMMBtu"

# Texas 2024 total retail sales of electricity, EIA State Electricity Profile (MWh)
DEMAND_D_MWH = 505_431_317.0


def upper_str(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.upper()


def process_raw_datasets(save_cache: bool = True) -> pd.DataFrame:
    """
    Parses the 4 raw Excel workbooks and builds the audited, merged DataFrame.
    """
    print("Parsing raw datasets from Excel files...")
    
    # 1. EIA-860 Plant
    plant = pd.read_excel(PLANT_FILE, sheet_name="Plant", header=1)
    plant = plant[["Plant Code", "State", "Latitude", "Longitude"]].copy()
    plant["State"] = upper_str(plant["State"])
    
    # 2. EIA-860 Operable Generators
    gen = pd.read_excel(GEN_FILE, sheet_name="Operable", header=1)
    gen = gen[["Plant Code", "Generator ID", "Nameplate Capacity (MW)",
               "Energy Source 1", "Status", "Technology", "Prime Mover"]].copy()
    gen["Status"] = upper_str(gen["Status"])
    gen["Energy Source 1"] = upper_str(gen["Energy Source 1"])
    gen["Prime Mover"] = upper_str(gen["Prime Mover"])
    gen["Nameplate Capacity (MW)"] = pd.to_numeric(gen["Nameplate Capacity (MW)"], errors="coerce")
    
    # Filter to Operating generators
    operating = gen[gen["Status"] == "OP"].copy()
    df = operating.merge(plant, on="Plant Code", how="inner", validate="many_to_one")
    df = df[df["State"] == STATE].copy()
    
    # 3. EPA eGRID
    egrid = pd.read_excel(EGRID_FILE, sheet_name="PLNT23", header=1)
    egrid = egrid[["ORISPL", "PSTATABB", "PLCO2RTA", "PLNGENAN", "CAPFAC"]].copy()
    egrid = egrid.drop_duplicates(subset="ORISPL")
    df = df.merge(egrid, left_on="Plant Code", right_on="ORISPL", how="left", validate="many_to_one")
    df["PLCO2RTA"] = pd.to_numeric(df["PLCO2RTA"], errors="coerce")
    df["emission_rate_t_per_mwh"] = df["PLCO2RTA"].fillna(0.0) / LB_PER_TONNE
    
    # 4. EIA-923 Page 1 (Net Gen & Fuel Consumption -> Heat Rate)
    p1 = pd.read_excel(EIA923_FILE, sheet_name="Page 1 Generation and Fuel Data", header=5)
    p1 = p1[p1["YEAR"] == DATA_YEAR].copy()
    p1 = p1[["Plant Id", COL_FUEL_TYPE, COL_NETGEN, COL_TOT_MMBTU]].copy()
    p1["Plant Id"] = pd.to_numeric(p1["Plant Id"], errors="coerce")
    p1[COL_FUEL_TYPE] = upper_str(p1[COL_FUEL_TYPE])
    p1[COL_NETGEN] = pd.to_numeric(p1[COL_NETGEN], errors="coerce")
    p1[COL_TOT_MMBTU] = pd.to_numeric(p1[COL_TOT_MMBTU], errors="coerce")
    
    gen_fuel = (p1.groupby(["Plant Id", COL_FUEL_TYPE], as_index=False)
                  .agg(net_generation_mwh=(COL_NETGEN, "sum"),
                       total_fuel_mmbtu=(COL_TOT_MMBTU, "sum")))
    positive = gen_fuel["net_generation_mwh"] > 0
    gen_fuel["heat_rate"] = np.nan
    gen_fuel.loc[positive, "heat_rate"] = (
        gen_fuel.loc[positive, "total_fuel_mmbtu"] / gen_fuel.loc[positive, "net_generation_mwh"]
    )
    gen_fuel["heat_rate"] = pd.to_numeric(gen_fuel["heat_rate"], errors="coerce")
    
    # 5. EIA-923 Page 5 (Delivered Fuel Cost -> $/MMBtu)
    p5 = pd.read_excel(EIA923_FILE, sheet_name="Page 5 Fuel Receipts and Costs", header=4)
    p5 = p5[["Plant Id", "ENERGY_SOURCE", "QUANTITY", "FUEL_COST", "MONTH"]].copy()
    p5["Plant Id"] = pd.to_numeric(p5["Plant Id"], errors="coerce")
    p5["ENERGY_SOURCE"] = upper_str(p5["ENERGY_SOURCE"])
    p5["QUANTITY"] = pd.to_numeric(p5["QUANTITY"], errors="coerce")
    p5["FUEL_COST"] = pd.to_numeric(p5["FUEL_COST"], errors="coerce") / 100.0  # cents -> $
    p5 = p5[p5["QUANTITY"].notna() & (p5["QUANTITY"] > 0) & p5["FUEL_COST"].notna()].copy()
    p5["_weighted"] = p5["QUANTITY"] * p5["FUEL_COST"]
    fuel_cost = (p5.groupby(["Plant Id", "ENERGY_SOURCE"], as_index=False)
                   .agg(_num=("_weighted", "sum"), _den=("QUANTITY", "sum")))
    fuel_cost["fuel_cost_usd_per_mmbtu"] = fuel_cost["_num"] / fuel_cost["_den"]
    fuel_cost = fuel_cost[["Plant Id", "ENERGY_SOURCE", "fuel_cost_usd_per_mmbtu"]]
    
    # Merge Page 1 & Page 5 into df
    df = df.merge(gen_fuel, left_on=["Plant Code", "Energy Source 1"],
                  right_on=["Plant Id", COL_FUEL_TYPE], how="left", validate="many_to_one")
    df = df.drop(columns=["Plant Id", COL_FUEL_TYPE], errors="ignore")
    
    df = df.merge(fuel_cost, left_on=["Plant Code", "Energy Source 1"],
                  right_on=["Plant Id", "ENERGY_SOURCE"], how="left", validate="many_to_one")
    df = df.drop(columns=["Plant Id", "ENERGY_SOURCE"], errors="ignore")
    
    # Variable cost calculation
    df["cost_per_mwh"] = df["fuel_cost_usd_per_mmbtu"] * df["heat_rate"]
    
    # Capacity Factor
    group_cap = df.groupby(["Plant Code", "Energy Source 1"])["Nameplate Capacity (MW)"].transform("sum")
    cap_share = df["Nameplate Capacity (MW)"] / group_cap
    df["allocated_net_generation_mwh"] = df["net_generation_mwh"] * cap_share
    df["capacity_factor"] = df["allocated_net_generation_mwh"] / (
        df["Nameplate Capacity (MW)"] * HOURS_PER_YEAR
    )
    
    # 6. Validated Cost-Fill Pipeline
    df["cost_per_mwh_filled"] = df["cost_per_mwh"]
    df["cost_source"] = pd.NA
    df.loc[df["cost_per_mwh"].notna(), "cost_source"] = "measured"
    
    # Zero-fuel for renewables
    mask_zero = df["cost_source"].isna() & df["Energy Source 1"].isin(ZERO_FUEL_CODES)
    df.loc[mask_zero, "cost_per_mwh_filled"] = 0.0
    df.loc[mask_zero, "cost_source"] = "zero-fuel"
    
    # Nuclear benchmark
    mask_nuc = df["cost_source"].isna() & (df["Energy Source 1"] == "NUC")
    df.loc[mask_nuc, "cost_per_mwh_filled"] = NUCLEAR_PLACEHOLDER_USD_PER_MWH
    df.loc[mask_nuc, "cost_source"] = "published-nuclear"
    
    # Natural Gas prime mover averages
    ng_priced = df[(df["Energy Source 1"] == "NG") & (df["cost_source"] == "measured")]
    overall_ng_avg = ng_priced["cost_per_mwh"].mean() if len(ng_priced) else np.nan
    ng_avg_by_pm = (ng_priced.groupby("Prime Mover")
                             .agg(avg_cost=("cost_per_mwh", "mean"), plants=("Plant Code", "nunique")))
    reliable_pms = set(ng_avg_by_pm.index[ng_avg_by_pm["plants"] >= NG_MIN_PRICED_PLANTS])
    mask_ng = df["cost_source"].isna() & (df["Energy Source 1"] == "NG")
    reliable_mask = mask_ng & df["Prime Mover"].isin(reliable_pms)
    fallback_mask = mask_ng & ~df["Prime Mover"].isin(reliable_pms)
    for pm in reliable_pms:
        pm_mask = reliable_mask & (df["Prime Mover"] == pm)
        df.loc[pm_mask, "cost_per_mwh_filled"] = ng_avg_by_pm.loc[pm, "avg_cost"]
    df.loc[reliable_mask, "cost_source"] = "ng-primemover-avg"
    df.loc[fallback_mask, "cost_per_mwh_filled"] = overall_ng_avg
    df.loc[fallback_mask, "cost_source"] = "ng-overall-avg"
    
    # Coal averages
    coal_priced = df[df["Energy Source 1"].isin(COAL_CODES) & (df["cost_source"] == "measured")]
    coal_avg = coal_priced["cost_per_mwh"].mean() if len(coal_priced) else np.nan
    mask_coal = df["cost_source"].isna() & df["Energy Source 1"].isin(COAL_CODES)
    df.loc[mask_coal, "cost_per_mwh_filled"] = coal_avg
    df.loc[mask_coal, "cost_source"] = "coal-avg"
    
    df.loc[df["cost_source"].isna(), "cost_source"] = "unpriced"
    
    # Clip capacity factor between 0.0 and 1.0
    df["capacity_factor_clipped"] = df["capacity_factor"].clip(lower=0.0, upper=1.0)
    
    # Identify renewable flag
    df["is_renewable"] = df["Energy Source 1"].isin(RENEWABLE_CODES)
    
    # Maximum annual energy (MWh)
    df["max_energy_mwh"] = (
        df["Nameplate Capacity (MW)"] * 
        df["capacity_factor_clipped"].fillna(0.0) * 
        HOURS_PER_YEAR
    )
    
    if save_cache:
        os.makedirs(DATA_DIR, exist_ok=True)
        df.to_csv(PROCESSED_CSV, index=False)
        print(f"Cached processed dataset to {PROCESSED_CSV} ({len(df)} rows)")
        
    return df


def load_tx_fleet(force_reload: bool = False) -> pd.DataFrame:
    """
    Loads the Texas power generation fleet from the cached CSV if available,
    otherwise runs the full pipeline and saves the cache.
    """
    if not force_reload and os.path.exists(PROCESSED_CSV):
        df = pd.read_csv(PROCESSED_CSV)
        # Ensure proper dtypes
        df["Plant Code"] = pd.to_numeric(df["Plant Code"], errors="coerce")
        df["Nameplate Capacity (MW)"] = pd.to_numeric(df["Nameplate Capacity (MW)"], errors="coerce")
        df["cost_per_mwh_filled"] = pd.to_numeric(df["cost_per_mwh_filled"], errors="coerce")
        df["emission_rate_t_per_mwh"] = pd.to_numeric(df["emission_rate_t_per_mwh"], errors="coerce")
        df["capacity_factor_clipped"] = pd.to_numeric(df["capacity_factor_clipped"], errors="coerce")
        df["max_energy_mwh"] = pd.to_numeric(df["max_energy_mwh"], errors="coerce")
        df["is_renewable"] = df["is_renewable"].astype(bool)
        return df
    
    return process_raw_datasets(save_cache=True)


def get_optimization_set(df: pd.DataFrame = None) -> pd.DataFrame:
    """
    Returns the filtered dataset eligible for optimization:
      - cost_source != 'unpriced'
      - capacity_factor_clipped notna
      - Nameplate Capacity > 0
    """
    if df is None:
        df = load_tx_fleet()
    eligible = df[
        (df["cost_source"] != "unpriced") &
        (df["capacity_factor_clipped"].notna()) &
        (df["Nameplate Capacity (MW)"] > 0)
    ].copy().reset_index(drop=True)
    return eligible


UPLOAD_CORE_COLUMNS = [
    "Plant Code", "Generator ID", "Nameplate Capacity (MW)", "Energy Source 1",
    "Latitude", "Longitude",
]


def standardize_fleet_frame(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Turns a user-supplied generator table into the frame the optimisation models expect.

    Accepts either the full processed schema (Datasets/processed_tx_fleet.csv) or a
    simple schema. Required in the simple schema:
        Plant Code, Generator ID, Nameplate Capacity (MW), Energy Source 1,
        Latitude, Longitude,
        cost_per_mwh          (or cost_per_mwh_filled)            $/MWh
        emission_rate_t_per_mwh (or PLCO2RTA in lb/MWh)           t CO2/MWh
        capacity_factor       (or capacity_factor_clipped)        0-1
    Any of these that are missing are derived: cost_per_mwh_filled, cost_source,
    capacity_factor_clipped, is_renewable, max_energy_mwh, Prime Mover.
    A blank emission rate is treated as 0 (non-combustion plant), as in the pipeline.
    """
    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    missing = [c for c in UPLOAD_CORE_COLUMNS if c not in df.columns]
    if "cost_per_mwh_filled" not in df.columns and "cost_per_mwh" not in df.columns:
        missing.append("cost_per_mwh (or cost_per_mwh_filled)")
    if "emission_rate_t_per_mwh" not in df.columns and "PLCO2RTA" not in df.columns:
        missing.append("emission_rate_t_per_mwh (or PLCO2RTA)")
    if "capacity_factor_clipped" not in df.columns and "capacity_factor" not in df.columns:
        missing.append("capacity_factor (or capacity_factor_clipped)")
    if missing:
        raise ValueError("missing required column(s): " + ", ".join(missing))

    for col in ["Plant Code", "Nameplate Capacity (MW)", "Latitude", "Longitude"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["Generator ID"] = df["Generator ID"].astype(str)
    df["Energy Source 1"] = upper_str(df["Energy Source 1"])

    if "cost_per_mwh_filled" not in df.columns:
        df["cost_per_mwh_filled"] = df["cost_per_mwh"]
    df["cost_per_mwh_filled"] = pd.to_numeric(df["cost_per_mwh_filled"], errors="coerce")

    if "emission_rate_t_per_mwh" not in df.columns:
        df["emission_rate_t_per_mwh"] = pd.to_numeric(df["PLCO2RTA"], errors="coerce") / LB_PER_TONNE
    df["emission_rate_t_per_mwh"] = pd.to_numeric(df["emission_rate_t_per_mwh"], errors="coerce").fillna(0.0)

    if "capacity_factor_clipped" not in df.columns:
        df["capacity_factor_clipped"] = pd.to_numeric(df["capacity_factor"], errors="coerce").clip(0.0, 1.0)
    df["capacity_factor_clipped"] = pd.to_numeric(df["capacity_factor_clipped"], errors="coerce")

    if "cost_source" not in df.columns:
        df["cost_source"] = np.where(df["cost_per_mwh_filled"].notna(), "uploaded", "unpriced")
    if "Prime Mover" not in df.columns:
        df["Prime Mover"] = "NA"
    if "is_renewable" in df.columns:
        df["is_renewable"] = df["is_renewable"].astype(str).str.strip().str.lower().isin(["true", "1", "yes"])
    else:
        df["is_renewable"] = df["Energy Source 1"].isin(RENEWABLE_CODES)
    if "max_energy_mwh" not in df.columns:
        df["max_energy_mwh"] = (
            df["Nameplate Capacity (MW)"] * df["capacity_factor_clipped"].fillna(0.0) * HOURS_PER_YEAR
        )
    df["max_energy_mwh"] = pd.to_numeric(df["max_energy_mwh"], errors="coerce")

    df = df[df["Nameplate Capacity (MW)"].notna()].reset_index(drop=True)
    if df.empty:
        raise ValueError("no rows with a numeric 'Nameplate Capacity (MW)'")
    return df


if __name__ == "__main__":
    df = load_tx_fleet(force_reload=True)
    eligible = get_optimization_set(df)
    print("\n--- Data Loader Summary ---")
    print(f"Total Texas Generators  : {len(df):,}")
    print(f"Total Fleet Capacity    : {df['Nameplate Capacity (MW)'].sum():,.1f} MW")
    print(f"Eligible for Solver (I) : {len(eligible):,} units, {eligible['Nameplate Capacity (MW)'].sum():,.1f} MW")
    print(f"Total Available Energy  : {eligible['max_energy_mwh'].sum():,.0f} MWh vs Demand {DEMAND_D_MWH:,.0f} MWh")
