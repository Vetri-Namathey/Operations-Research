"""
model1_dispatch.py

Model 1 -- minimum-cost generation dispatch for the Texas (TX) fleet, as a
PuLP linear program.

Data pipeline mirrors build_charts.py / audit_data.py:
  * EIA-860 Schedule 2   (Plant)     -> plant location
  * EIA-860 Schedule 3.1 (Operable)  -> generator capacity / fuel / status
  * eGRID2023 PLNT23                 -> plant CO2 output rate
  * EIA-923 Page 1                   -> annual net generation and fuel consumption
  * EIA-923 Page 5                   -> delivered fuel cost -> cost_per_mwh
  * validated cost-fill pipeline     -> cost_source in {measured, zero-fuel,
    published-nuclear, ng-primemover-avg, ng-overall-avg, coal-avg, unpriced}

SETS
  i in I   every generator with a usable cost (cost_source != "unpriced")
  R subset of I  where Energy Source 1 in {WND, SUN, WAT, GEO}

DECISION VARIABLE
  x_i >= 0   generation of unit i, MWh (continuous)

OBJECTIVE
  minimize sum_i c_i * x_i

CONSTRAINTS
  demand         sum_i x_i                       >= D
  capacity_i     x_i                              <= Cap_i * CF_i * 8760
  emission cap   sum_i e_i * x_i                  <= E
  renewable floor sum_{i in R} x_i                >= rho * sum_i x_i

Run:  python model1_dispatch.py
"""

import os

import pandas as pd
import pulp

# ==========================================================================
# CONFIGURATION -- edit these to re-run the model under different scenarios
# ==========================================================================
STATE = "TX"

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "Datasets")
PLANT_FILE = os.path.join(DATA, "eia8602024", "2___Plant_Y2024.xlsx")
GEN_FILE = os.path.join(DATA, "eia8602024", "3_1_Generator_Y2024.xlsx")
EGRID_FILE = os.path.join(DATA, "egrid2023_data_rev2.xlsx")
EIA923_FILE = os.path.join(DATA, "EIA923_Schedules_2_3_4_5_M_12_2024_Final.xlsx")

LB_PER_TONNE = 2204.62
HOURS_PER_YEAR = 8760.0
DATA_YEAR = 2024
NG_MIN_PRICED_PLANTS = 5

ZERO_FUEL_CODES = {"WND", "SUN", "WAT", "MWH", "WH", "PUR"}
NUCLEAR_PLACEHOLDER_USD_PER_MWH = 7.0
COAL_CODES = {"SUB", "LIG", "BIT"}
RENEWABLE_CODES = {"WND", "SUN", "WAT", "GEO"}       # set R

COL_FUEL_TYPE = "Reported\nFuel Type Code"
COL_NETGEN = "Net Generation\n(Megawatthours)"
COL_TOT_MMBTU = "Total Fuel Consumption\nMMBtu"

# Texas 2024 total retail sales of electricity, EIA State Electricity Profile
# (https://www.eia.gov/electricity/state/texas/) -- demand D, MWh.
DEMAND_D_MWH = 505_431_317.0

# Renewable floor rho: share of total dispatched MWh that must come from R.
RHO_RENEWABLE_FLOOR = 0.20

# Emission ceiling E: by default this is computed as a FRACTION of the
# fleet's own uncapped-emissions baseline (see STEP 4 below), which is
# computed and printed before E is fixed. Set EMISSION_CAP_OVERRIDE_TONNES
# to a number to bypass the fraction and impose an absolute ceiling instead.
EMISSION_CAP_FRACTION = 0.90
EMISSION_CAP_OVERRIDE_TONNES = None

# Ranging (sensitivity) search parameters -- how far we probe c_i before
# declaring "no finite bound found within the search window".
RANGING_MAX_DELTA = 2000.0        # $/MWh
RANGING_INITIAL_STEP = 0.5        # $/MWh
RANGING_BISECTION_ITERS = 18
N_GENERATORS_TO_RANGE = 5


def header(text):
    print("\n" + "=" * 78)
    print(text)
    print("=" * 78)


def sub(text):
    print("\n--- {} ---".format(text))


def upper_str(series):
    return series.astype(str).str.strip().str.upper()


# ==========================================================================
# STEP 1 -- Build the merged, audited TX fleet (same pipeline as build_charts.py)
# ==========================================================================
header("STEP 1: Load and merge EIA-860 + eGRID + EIA-923")

plant = pd.read_excel(PLANT_FILE, sheet_name="Plant", header=1)
gen = pd.read_excel(GEN_FILE, sheet_name="Operable", header=1)
egrid = pd.read_excel(EGRID_FILE, sheet_name="PLNT23", header=1)

plant = plant[["Plant Code", "State", "Latitude", "Longitude"]].copy()
gen = gen[["Plant Code", "Generator ID", "Nameplate Capacity (MW)",
           "Energy Source 1", "Status", "Technology", "Prime Mover"]].copy()
egrid = egrid[["ORISPL", "PSTATABB", "PLCO2RTA", "PLNGENAN", "CAPFAC"]].copy()

gen["Status"] = upper_str(gen["Status"])
gen["Energy Source 1"] = upper_str(gen["Energy Source 1"])
gen["Prime Mover"] = upper_str(gen["Prime Mover"])
plant["State"] = upper_str(plant["State"])

operating = gen[gen["Status"] == "OP"].copy()
df = operating.merge(plant, on="Plant Code", how="inner", validate="many_to_one")
df = df[df["State"] == STATE].copy()
print("Operating {} generators: {:,}".format(STATE, len(df)))

egrid = egrid.drop_duplicates(subset="ORISPL")
df = df.merge(egrid, left_on="Plant Code", right_on="ORISPL", how="left", validate="many_to_one")
df["PLCO2RTA"] = pd.to_numeric(df["PLCO2RTA"], errors="coerce")
# eGRID leaves PLCO2RTA blank for non-combustion plants (renewables, nuclear) --
# that is a true zero emission rate, not a missing measurement.
df["emission_rate_t_per_mwh"] = df["PLCO2RTA"].fillna(0.0) / LB_PER_TONNE

df["Nameplate Capacity (MW)"] = pd.to_numeric(df["Nameplate Capacity (MW)"], errors="coerce")
df = df[df["Nameplate Capacity (MW)"].notna()].copy()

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
gen_fuel["heat_rate"] = pd.NA
gen_fuel.loc[positive, "heat_rate"] = (
    gen_fuel.loc[positive, "total_fuel_mmbtu"] / gen_fuel.loc[positive, "net_generation_mwh"])
gen_fuel["heat_rate"] = pd.to_numeric(gen_fuel["heat_rate"], errors="coerce")

p5 = pd.read_excel(EIA923_FILE, sheet_name="Page 5 Fuel Receipts and Costs", header=4)
p5 = p5[["Plant Id", "ENERGY_SOURCE", "QUANTITY", "FUEL_COST", "MONTH"]].copy()
p5["Plant Id"] = pd.to_numeric(p5["Plant Id"], errors="coerce")
p5["ENERGY_SOURCE"] = upper_str(p5["ENERGY_SOURCE"])
p5["QUANTITY"] = pd.to_numeric(p5["QUANTITY"], errors="coerce")
p5["FUEL_COST"] = pd.to_numeric(p5["FUEL_COST"], errors="coerce") / 100.0
p5 = p5[p5["QUANTITY"].notna() & (p5["QUANTITY"] > 0) & p5["FUEL_COST"].notna()].copy()
p5["_weighted"] = p5["QUANTITY"] * p5["FUEL_COST"]
fuel_cost = (p5.groupby(["Plant Id", "ENERGY_SOURCE"], as_index=False)
               .agg(_num=("_weighted", "sum"), _den=("QUANTITY", "sum")))
fuel_cost["fuel_cost_usd_per_mmbtu"] = fuel_cost["_num"] / fuel_cost["_den"]
fuel_cost = fuel_cost[["Plant Id", "ENERGY_SOURCE", "fuel_cost_usd_per_mmbtu"]]

df = df.merge(gen_fuel, left_on=["Plant Code", "Energy Source 1"],
              right_on=["Plant Id", COL_FUEL_TYPE], how="left", validate="many_to_one")
df = df.drop(columns=["Plant Id", COL_FUEL_TYPE])
df = df.merge(fuel_cost, left_on=["Plant Code", "Energy Source 1"],
              right_on=["Plant Id", "ENERGY_SOURCE"], how="left", validate="many_to_one")
df = df.drop(columns=["Plant Id", "ENERGY_SOURCE"])

df["cost_per_mwh"] = df["fuel_cost_usd_per_mmbtu"] * df["heat_rate"]

group_cap = df.groupby(["Plant Code", "Energy Source 1"])["Nameplate Capacity (MW)"].transform("sum")
cap_share = df["Nameplate Capacity (MW)"] / group_cap
df["allocated_net_generation_mwh"] = df["net_generation_mwh"] * cap_share
df["capacity_factor"] = df["allocated_net_generation_mwh"] / (
    df["Nameplate Capacity (MW)"] * HOURS_PER_YEAR)

print("Merged working frame: {:,} generators".format(len(df)))

# -- validated cost-fill pipeline (unchanged from build_charts.py) -----------
sub("Cost-fill pipeline")

df["cost_per_mwh_filled"] = df["cost_per_mwh"]
df["cost_source"] = pd.NA
df.loc[df["cost_per_mwh"].notna(), "cost_source"] = "measured"

mask = df["cost_source"].isna() & df["Energy Source 1"].isin(ZERO_FUEL_CODES)
df.loc[mask, "cost_per_mwh_filled"] = 0.0
df.loc[mask, "cost_source"] = "zero-fuel"

mask = df["cost_source"].isna() & (df["Energy Source 1"] == "NUC")
df.loc[mask, "cost_per_mwh_filled"] = NUCLEAR_PLACEHOLDER_USD_PER_MWH
df.loc[mask, "cost_source"] = "published-nuclear"

ng_priced = df[(df["Energy Source 1"] == "NG") & (df["cost_source"] == "measured")]
overall_ng_avg = ng_priced["cost_per_mwh"].mean() if len(ng_priced) else pd.NA
ng_avg_by_pm = (ng_priced.groupby("Prime Mover")
                         .agg(avg_cost=("cost_per_mwh", "mean"), plants=("Plant Code", "nunique")))
reliable_pms = set(ng_avg_by_pm.index[ng_avg_by_pm["plants"] >= NG_MIN_PRICED_PLANTS])
mask = df["cost_source"].isna() & (df["Energy Source 1"] == "NG")
reliable_mask = mask & df["Prime Mover"].isin(reliable_pms)
fallback_mask = mask & ~df["Prime Mover"].isin(reliable_pms)
for pm in reliable_pms:
    pm_mask = reliable_mask & (df["Prime Mover"] == pm)
    df.loc[pm_mask, "cost_per_mwh_filled"] = ng_avg_by_pm.loc[pm, "avg_cost"]
df.loc[reliable_mask, "cost_source"] = "ng-primemover-avg"
df.loc[fallback_mask, "cost_per_mwh_filled"] = overall_ng_avg
df.loc[fallback_mask, "cost_source"] = "ng-overall-avg"

coal_priced = df[df["Energy Source 1"].isin(COAL_CODES) & (df["cost_source"] == "measured")]
coal_avg = coal_priced["cost_per_mwh"].mean() if len(coal_priced) else pd.NA
mask = df["cost_source"].isna() & df["Energy Source 1"].isin(COAL_CODES)
df.loc[mask, "cost_per_mwh_filled"] = coal_avg
df.loc[mask, "cost_source"] = "coal-avg"

df.loc[df["cost_source"].isna(), "cost_source"] = "unpriced"

src_stats = df.groupby("cost_source").agg(units=("Generator ID", "size"),
                                           mw=("Nameplate Capacity (MW)", "sum"))
print("cost_source breakdown:")
for source, row in src_stats.iterrows():
    print("   {:<20} {:>6,} units   {:>10,.1f} MW".format(source, int(row["units"]), row["mw"]))


# ==========================================================================
# STEP 2 -- Assemble the optimization set I (exclude unpriced), clip CF
# ==========================================================================
header("STEP 2: Assemble optimization set I")

eligible = df[df["cost_source"] != "unpriced"].copy()
excluded_unpriced_n = int((df["cost_source"] == "unpriced").sum())
excluded_unpriced_mw = df.loc[df["cost_source"] == "unpriced", "Nameplate Capacity (MW)"].sum()
print("Excluded (cost_source == 'unpriced'): {:,} units, {:,.1f} MW".format(
    excluded_unpriced_n, excluded_unpriced_mw))

n_neg_cf = int((eligible["capacity_factor"] < 0).sum())
n_high_cf = int((eligible["capacity_factor"] > 1).sum())
print("capacity_factor clipping: {:,} negative values floored to 0, {:,} values above 1 capped to 1".format(
    n_neg_cf, n_high_cf))
eligible["capacity_factor_clipped"] = eligible["capacity_factor"].clip(lower=0.0, upper=1.0)

n_missing_cf = int(eligible["capacity_factor_clipped"].isna().sum())
missing_cf_mw = eligible.loc[eligible["capacity_factor_clipped"].isna(), "Nameplate Capacity (MW)"].sum()
print("Further excluded (no EIA-923 Page 1 match -> capacity_factor is NaN): "
      "{:,} units, {:,.1f} MW".format(n_missing_cf, missing_cf_mw))
eligible = eligible[eligible["capacity_factor_clipped"].notna()].copy()
eligible = eligible.reset_index(drop=True)

I = list(eligible.index)
R = [i for i in I if eligible.loc[i, "Energy Source 1"] in RENEWABLE_CODES]

c = eligible["cost_per_mwh_filled"].to_dict()
e = eligible["emission_rate_t_per_mwh"].to_dict()
Cap = eligible["Nameplate Capacity (MW)"].to_dict()
CF = eligible["capacity_factor_clipped"].to_dict()
cap_limit = {i: Cap[i] * CF[i] * HOURS_PER_YEAR for i in I}

print("\nFinal optimization set I: {:,} generators, {:,.1f} MW nameplate".format(
    len(I), eligible["Nameplate Capacity (MW)"].sum()))
print("Renewable subset R (WND/SUN/WAT/GEO): {:,} generators, {:,.1f} MW nameplate".format(
    len(R), eligible.loc[R, "Nameplate Capacity (MW)"].sum()))
print("Total available energy (sum Cap_i * CF_i * 8760): {:,.0f} MWh   vs demand D = {:,.0f} MWh".format(
    sum(cap_limit.values()), DEMAND_D_MWH))
print("Renewable available energy (same, restricted to R): {:,.0f} MWh".format(
    sum(cap_limit[i] for i in R)))


# ==========================================================================
# STEP 3 -- Model builder
# ==========================================================================
def build_model(include_emission_cap, emission_cap_value=None, demand_value=DEMAND_D_MWH):
    prob = pulp.LpProblem("Model1_MinCostDispatch", pulp.LpMinimize)
    x = {i: pulp.LpVariable("x_{}".format(i), lowBound=0) for i in I}

    prob += pulp.lpSum(c[i] * x[i] for i in I), "Total_Variable_Cost"

    demand_con = pulp.lpSum(x[i] for i in I) >= demand_value
    prob += demand_con, "Demand"

    for i in I:
        prob += x[i] <= cap_limit[i], "Capacity_{}".format(i)

    renewable_con = (pulp.lpSum(x[i] for i in R)
                      - RHO_RENEWABLE_FLOOR * pulp.lpSum(x[i] for i in I)) >= 0
    prob += renewable_con, "Renewable_Floor"

    if include_emission_cap:
        emission_con = pulp.lpSum(e[i] * x[i] for i in I) <= emission_cap_value
        prob += emission_con, "Emission_Cap"

    return prob, x


# ==========================================================================
# STEP 4 -- Baseline uncapped-emissions run (sets E)
# ==========================================================================
header("STEP 4: Baseline run WITHOUT an emission cap (sets E)")

base_prob, base_x = build_model(include_emission_cap=False)
base_status = base_prob.solve(pulp.PULP_CBC_CMD(msg=False))
base_status_name = pulp.LpStatus[base_prob.status]
print("Baseline status: {}".format(base_status_name))

if base_status_name != "Optimal":
    raise RuntimeError("Baseline model (no emission cap) is {} -- cannot set E. "
                        "Check demand/capacity/renewable-floor feasibility.".format(base_status_name))

baseline_cost = pulp.value(base_prob.objective)
baseline_emissions = sum(e[i] * base_x[i].value() for i in I)
print("Baseline total cost      : ${:,.2f}".format(baseline_cost))
print("Baseline total emissions : {:,.1f} t CO2  (fleet's uncapped emissions)".format(baseline_emissions))

if EMISSION_CAP_OVERRIDE_TONNES is not None:
    E = float(EMISSION_CAP_OVERRIDE_TONNES)
    print("EMISSION_CAP_OVERRIDE_TONNES set -> E = {:,.1f} t CO2 (override)".format(E))
else:
    E = EMISSION_CAP_FRACTION * baseline_emissions
    print("E = {:.0%} of baseline = {:,.1f} t CO2".format(EMISSION_CAP_FRACTION, E))


# ==========================================================================
# STEP 5 -- Full Model 1 solve
# ==========================================================================
header("STEP 5: Solve Model 1 (demand + capacity + emission cap + renewable floor)")

prob, x = build_model(include_emission_cap=True, emission_cap_value=E)
prob.solve(pulp.PULP_CBC_CMD(msg=False))
status_name = pulp.LpStatus[prob.status]
print("Solver status: {}".format(status_name))

if status_name != "Optimal":
    sub("Infeasibility diagnosis")
    diag_prob, diag_x = build_model(include_emission_cap=False)
    diag_prob.objective = pulp.lpSum(e[i] * diag_x[i] for i in I)
    diag_prob.solve(pulp.PULP_CBC_CMD(msg=False))
    diag_status = pulp.LpStatus[diag_prob.status]
    if diag_status == "Optimal":
        min_feasible_emissions = pulp.value(diag_prob.objective)
        print("Minimum feasible emissions given demand+capacity+renewable floor: {:,.1f} t CO2".format(
            min_feasible_emissions))
        if E < min_feasible_emissions:
            print("  -> E = {:,.1f} t CO2 is BELOW this minimum -- the emission cap is the "
                  "binding source of infeasibility.".format(E))
        else:
            print("  -> E is not below the minimum feasible emissions; infeasibility likely "
                  "comes from demand/capacity/renewable-floor interaction instead.")
    else:
        print("Even minimizing emissions alone is {} -- demand/capacity/renewable floor "
              "are infeasible together (independent of the emission cap).".format(diag_status))

    total_avail = sum(cap_limit.values())
    print("Total available energy: {:,.0f} MWh vs demand D = {:,.0f} MWh -> {}".format(
        total_avail, DEMAND_D_MWH,
        "OK" if total_avail >= DEMAND_D_MWH else "INSUFFICIENT -- capacity constraint cannot meet demand"))
    renewable_avail = sum(cap_limit[i] for i in R)
    print("Renewable available energy: {:,.0f} MWh vs rho * D = {:,.0f} MWh -> {}".format(
        renewable_avail, RHO_RENEWABLE_FLOOR * DEMAND_D_MWH,
        "OK" if renewable_avail >= RHO_RENEWABLE_FLOOR * DEMAND_D_MWH
        else "INSUFFICIENT -- renewable floor cannot be met from available renewable capacity"))
    raise SystemExit("Model 1 is {} -- see diagnosis above.".format(status_name))

# -- capture the optimal solution before anything perturbs the model --------
Z = pulp.value(prob.objective)
dispatch = {i: x[i].value() for i in I}
total_gen = sum(dispatch.values())
total_emissions = sum(e[i] * dispatch[i] for i in I)
renewable_gen = sum(dispatch[i] for i in R)
renewable_share = renewable_gen / total_gen if total_gen else 0.0

demand_pi = prob.constraints["Demand"].pi
emission_pi = prob.constraints["Emission_Cap"].pi
renewable_pi = prob.constraints["Renewable_Floor"].pi

TOL_MWH = 1.0


# ==========================================================================
# STEP 6 -- Output
# ==========================================================================
header("STEP 6: Model 1 results")

print("Total cost Z                 : ${:,.2f}".format(Z))
print("Total generation             : {:,.1f} MWh   (demand D = {:,.1f} MWh, surplus = {:,.1f} MWh)".format(
    total_gen, DEMAND_D_MWH, total_gen - DEMAND_D_MWH))
print("Total emissions              : {:,.1f} t CO2   (cap E = {:,.1f} t CO2, slack = {:,.1f} t CO2)".format(
    total_emissions, E, E - total_emissions))
print("Renewable share achieved     : {:.2%}   (floor rho = {:.2%})".format(renewable_share, RHO_RENEWABLE_FLOOR))

sub("Top 10 generators by dispatched MWh")
top10 = sorted(I, key=lambda i: dispatch[i], reverse=True)[:10]
print("{:<10} {:<6} {:<6} {:>14} {:>12} {:>12}".format(
    "PlantCode", "GenID", "Fuel", "Dispatch MWh", "$/MWh", "Cap limit MWh"))
for i in top10:
    row = eligible.loc[i]
    print("{:<10} {:<6} {:<6} {:>14,.1f} {:>12.2f} {:>12,.1f}".format(
        int(row["Plant Code"]), str(row["Generator ID"]), row["Energy Source 1"],
        dispatch[i], c[i], cap_limit[i]))

sub("Idle vs binding units")
idle = [i for i in I if dispatch[i] <= TOL_MWH]
binding = [i for i in I if dispatch[i] >= cap_limit[i] - TOL_MWH and cap_limit[i] > 0]
interior = [i for i in I if i not in idle and i not in binding]
print("Idle (x_i ~= 0)              : {:,} generators".format(len(idle)))
print("Binding (x_i ~= cap)         : {:,} generators".format(len(binding)))
print("Interior (0 < x_i < cap)     : {:,} generators".format(len(interior)))


# ==========================================================================
# STEP 7 -- Sensitivity analysis
# ==========================================================================
header("STEP 7: Sensitivity analysis (for the report)")

sub("Shadow price of the emission cap -- implicit carbon price")
print("Raw dual value of Emission_Cap constraint (<=) : {:.4f}".format(emission_pi))
print("  Convention: for a <= constraint in a minimization, CBC reports pi <= 0 -- the")
print("  objective's change per unit RELAXATION of the cap. The implicit carbon price")
print("  (marginal COST of tightening the cap by one tonne) is therefore -pi:")
print("IMPLICIT CARBON PRICE : {:.4f} $/t CO2".format(-emission_pi))

sub("Shadow price of the demand constraint -- system marginal cost")
print("Dual value of Demand constraint       : {:.4f} $/MWh".format(demand_pi))
print("  (marginal cost of serving one additional MWh of demand)")

sub("Shadow price of the renewable floor")
print("Dual value of Renewable_Floor constraint : {:.4f} $/MWh".format(renewable_pi))

sub("Finite-difference cross-check (independent verification of the duals)")
check_prob, check_x = build_model(include_emission_cap=True, emission_cap_value=E,
                                   demand_value=DEMAND_D_MWH + 1.0)
check_prob.solve(pulp.PULP_CBC_CMD(msg=False))
if pulp.LpStatus[check_prob.status] == "Optimal":
    dZ_dD = pulp.value(check_prob.objective) - Z
    print("dZ for +1 MWh demand    : {:.4f} $/MWh   (dual reported: {:.4f})".format(dZ_dD, demand_pi))
else:
    print("dZ for +1 MWh demand    : re-solve was {} -- skipped".format(pulp.LpStatus[check_prob.status]))

check_prob2, check_x2 = build_model(include_emission_cap=True, emission_cap_value=E + 1.0)
check_prob2.solve(pulp.PULP_CBC_CMD(msg=False))
if pulp.LpStatus[check_prob2.status] == "Optimal":
    dZ_dE = pulp.value(check_prob2.objective) - Z
    print("dZ for +1 t CO2 cap     : {:.4f} $/t     (dual reported: {:.4f})".format(dZ_dE, emission_pi))
else:
    print("dZ for +1 t CO2 cap     : re-solve was {} -- skipped".format(pulp.LpStatus[check_prob2.status]))

sub("Cost-coefficient ranging -- {} largest dispatched generators".format(N_GENERATORS_TO_RANGE))
print("(largest = highest dispatched MWh in the optimal solution; range = how far c_i can\n"
      " move, holding everything else fixed, before the optimal dispatch of that unit changes)")

targets = sorted(I, key=lambda i: dispatch[i], reverse=True)[:N_GENERATORS_TO_RANGE]


def dispatch_after_perturbation(var, base_coef, delta):
    prob.objective[var] = base_coef + delta
    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    val = var.value()
    prob.objective[var] = base_coef
    return val


def find_allowable_change(var, base_coef, base_dispatch, direction, cap_i):
    tol = max(1.0, 0.001 * cap_i) if cap_i else 1.0
    step = RANGING_INITIAL_STEP
    bracket_hi = None
    while step <= RANGING_MAX_DELTA:
        val = dispatch_after_perturbation(var, base_coef, direction * step)
        if abs(val - base_dispatch) > tol:
            bracket_hi = step
            break
        step *= 2.0
    if bracket_hi is None:
        return None
    lo, hi = bracket_hi / 2.0, bracket_hi
    for _ in range(RANGING_BISECTION_ITERS):
        mid = (lo + hi) / 2.0
        val = dispatch_after_perturbation(var, base_coef, direction * mid)
        if abs(val - base_dispatch) > tol:
            hi = mid
        else:
            lo = mid
    return direction * lo


print("\n{:<10} {:<6} {:<6} {:>10} {:>10} {:>16} {:>16}".format(
    "PlantCode", "GenID", "Fuel", "Dispatch", "c_i", "allow. decrease", "allow. increase"))
for i in targets:
    row = eligible.loc[i]
    base_coef = c[i]
    base_dispatch = dispatch[i]
    dec = find_allowable_change(x[i], base_coef, base_dispatch, direction=-1, cap_i=cap_limit[i])
    inc = find_allowable_change(x[i], base_coef, base_dispatch, direction=+1, cap_i=cap_limit[i])
    lo_bound = "-inf" if dec is None else "{:.2f}".format(base_coef + dec)
    hi_bound = "+inf" if inc is None else "{:.2f}".format(base_coef + inc)
    print("{:<10} {:<6} {:<6} {:>10,.1f} {:>10.2f} {:>16} {:>16}   (range: [{}, {}] $/MWh)".format(
        int(row["Plant Code"]), str(row["Generator ID"]), row["Energy Source 1"],
        base_dispatch, base_coef, lo_bound, hi_bound, lo_bound, hi_bound))

print("\nModel 1 complete.")
