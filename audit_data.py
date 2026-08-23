"""
audit_data.py

Data audit only -- NO PLOTS. Loads the four source datasets, runs coverage and
health checks, and prints a labelled report.

Sources and header rows (as established):
  * 2___Plant_Y2024.xlsx        sheet "Plant"                       header=1
  * 3_1_Generator_Y2024.xlsx    sheet "Operable"                    header=1
  * egrid2023_data_rev2.xlsx    sheet "PLNT23"                      header=1
  * EIA923_..._Final.xlsx       "Page 1 Generation and Fuel Data"   header=5
                                "Page 5 Fuel Receipts and Costs"    header=4

Run:  python audit_data.py
"""

import os

import pandas as pd

# --------------------------------------------------------------------------
# CONFIGURATION
# --------------------------------------------------------------------------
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

COL_FUEL_TYPE = "Reported\nFuel Type Code"
COL_NETGEN = "Net Generation\n(Megawatthours)"
COL_TOT_MMBTU = "Total Fuel Consumption\nMMBtu"

PLANT_COLS = ["Plant Code", "State", "Latitude", "Longitude"]
GEN_COLS = ["Plant Code", "Generator ID", "Nameplate Capacity (MW)",
            "Energy Source 1", "Status", "Technology", "State", "Prime Mover"]
EGRID_COLS = ["ORISPL", "PSTATABB", "PLCO2RTA", "PLNGENAN", "CAPFAC"]
P1_COLS = ["Plant Id", COL_FUEL_TYPE, COL_NETGEN, COL_TOT_MMBTU, "YEAR", "Plant State"]
P5_COLS = ["Plant Id", "ENERGY_SOURCE", "QUANTITY", "FUEL_COST", "MONTH", "Plant State"]

FOSSIL_CODES = {"NG", "BIT", "SUB", "LIG", "DFO", "RFO", "PC", "PG", "JF", "KER",
                "WC", "RC", "SGC", "SGP", "BFG", "OG", "WO", "SC", "ANT", "COG"}
RENEWABLE_CODES = {"WND", "SUN", "WAT", "GEO", "MWH", "PUR", "WDS", "WDL", "AB",
                   "OBG", "OBL", "OBS", "LFG", "SLW", "BLQ", "MSB", "MSW"}


def fuel_group(code):
    if code == "NUC":
        return "Nuclear"
    if code in FOSSIL_CODES:
        return "Fossil"
    if code in RENEWABLE_CODES:
        return "Renewable"
    return "Other"


def header(text):
    print("\n" + "=" * 78)
    print(text)
    print("=" * 78)


def sub(text):
    print("\n--- {} ---".format(text))


def upper_str(series):
    return series.astype(str).str.strip().str.upper()


def empty_cols(frame, cols, label):
    """Report which of `cols` are entirely null/blank in `frame`."""
    empties = []
    for c in cols:
        if c not in frame.columns:
            continue
        s = frame[c]
        if s.isna().all():
            empties.append(c)
        elif s.astype(str).str.strip().isin(["", "nan", "None"]).all():
            empties.append(c)
    if empties:
        print("   completely empty columns in use: {}".format(", ".join(empties)))
    else:
        print("   completely empty columns in use: none ({} checked)".format(label))


def key_dtype(frame, col):
    s = frame[col]
    kind = "numeric" if pd.api.types.is_numeric_dtype(s) else "STRING/object"
    flag = "" if pd.api.types.is_numeric_dtype(s) else "   <-- FLAG: object dtype, merges can fail silently"
    print("   join key '{}': present, dtype = {} ({}){}".format(col, s.dtype, kind, flag))
    non_null = s.dropna()
    if len(non_null):
        print("      non-null {:,} / {:,}, sample: {}".format(
            len(non_null), len(s), list(non_null.head(3))))


def mw(frame):
    return frame["Nameplate Capacity (MW)"].sum()


def line(label, count, megawatts):
    print("   {:<52} {:>7,} units   {:>12,.1f} MW".format(label, count, megawatts))


# ==========================================================================
# LOAD
# ==========================================================================
print("Loading four datasets (STATE = {}) ...".format(STATE))

plant_raw = pd.read_excel(PLANT_FILE, sheet_name="Plant", header=1)
gen_raw = pd.read_excel(GEN_FILE, sheet_name="Operable", header=1)
egrid_raw = pd.read_excel(EGRID_FILE, sheet_name="PLNT23", header=1)
p1_raw = pd.read_excel(EIA923_FILE, sheet_name="Page 1 Generation and Fuel Data", header=5)
p5_raw = pd.read_excel(EIA923_FILE, sheet_name="Page 5 Fuel Receipts and Costs", header=4)
print("Loaded.")

# Normalised working copies -------------------------------------------------
plant = plant_raw[PLANT_COLS].copy()
plant["State"] = upper_str(plant["State"])

gen = gen_raw[GEN_COLS].copy()
gen["Status"] = upper_str(gen["Status"])
gen["Energy Source 1"] = upper_str(gen["Energy Source 1"])
gen["State"] = upper_str(gen["State"])
gen["Nameplate Capacity (MW)"] = pd.to_numeric(gen["Nameplate Capacity (MW)"], errors="coerce")

egrid = egrid_raw[EGRID_COLS].copy()
egrid["PSTATABB"] = upper_str(egrid["PSTATABB"])
egrid["PLCO2RTA"] = pd.to_numeric(egrid["PLCO2RTA"], errors="coerce")

p1 = p1_raw[P1_COLS].copy()
p1["Plant Id"] = pd.to_numeric(p1["Plant Id"], errors="coerce")
p1[COL_FUEL_TYPE] = upper_str(p1[COL_FUEL_TYPE])
p1["Plant State"] = upper_str(p1["Plant State"])
p1[COL_NETGEN] = pd.to_numeric(p1[COL_NETGEN], errors="coerce")
p1[COL_TOT_MMBTU] = pd.to_numeric(p1[COL_TOT_MMBTU], errors="coerce")

p5 = p5_raw[P5_COLS].copy()
p5["Plant Id"] = pd.to_numeric(p5["Plant Id"], errors="coerce")
p5["ENERGY_SOURCE"] = upper_str(p5["ENERGY_SOURCE"])
p5["Plant State"] = upper_str(p5["Plant State"])
p5["FUEL_COST_RAW"] = p5["FUEL_COST"].astype(str).str.strip()
p5["QUANTITY"] = pd.to_numeric(p5["QUANTITY"], errors="coerce")
# FUEL_COST is cents per MMBtu (a coal delivery reads 548 -> $5.48/MMBtu).
p5["FUEL_COST"] = pd.to_numeric(p5["FUEL_COST"], errors="coerce") / 100.0


# ==========================================================================
# SECTION 1 -- Per-file sanity
# ==========================================================================
header("SECTION 1: Per-file sanity")

sub("1a. EIA-860 Plant sheet (2___Plant_Y2024.xlsx)")
plant_state = plant[plant["State"] == STATE]
print("   rows (all states): {:,}".format(len(plant)))
print("   rows (State == {}): {:,}".format(STATE, len(plant_state)))
empty_cols(plant_state, PLANT_COLS, "of the columns we use")
key_dtype(plant, "Plant Code")

sub("1b. EIA-860 Generator sheet (3_1_Generator_Y2024.xlsx, 'Operable')")
gen_state = gen[gen["State"] == STATE]
print("   rows (all states): {:,}".format(len(gen)))
print("   rows (State == {}): {:,}".format(STATE, len(gen_state)))
print("   count by Status in {}:".format(STATE))
status_counts = gen_state["Status"].value_counts()
for status, n in status_counts.items():
    cap = gen_state.loc[gen_state["Status"] == status, "Nameplate Capacity (MW)"].sum()
    print("      {:<6} {:>6,} units   {:>12,.1f} MW".format(status, n, cap))
n_op = int((gen_state["Status"] == "OP").sum())
print("   CONFIRMED Status == 'OP' in {}: {:,} generators".format(STATE, n_op))
empty_cols(gen_state, GEN_COLS, "of the columns we use")
key_dtype(gen, "Plant Code")

sub("1c. eGRID PLNT23 (egrid2023_data_rev2.xlsx)")
egrid_state = egrid[egrid["PSTATABB"] == STATE]
print("   rows (all states): {:,}".format(len(egrid)))
print("   rows (PSTATABB == {}): {:,}".format(STATE, len(egrid_state)))
empty_cols(egrid_state, EGRID_COLS, "of the columns we use")
key_dtype(egrid, "ORISPL")
dup_orispl = int(egrid["ORISPL"].duplicated().sum())
print("   duplicate ORISPL rows: {:,}{}".format(
    dup_orispl, "   <-- deduplicated before merging" if dup_orispl else ""))

sub("1d. EIA-923 Page 1 Generation and Fuel Data")
print("   rows (all): {:,}".format(len(p1)))
print("   rows with YEAR == {}: {:,}".format(DATA_YEAR, int((p1["YEAR"] == DATA_YEAR).sum())))
p1_state = p1[(p1["YEAR"] == DATA_YEAR) & (p1["Plant State"] == STATE)]
print("   rows (YEAR == {} and Plant State == {}): {:,}".format(DATA_YEAR, STATE, len(p1_state)))
empty_cols(p1_state, P1_COLS, "of the columns we use")
key_dtype(p1, "Plant Id")

sub("1e. EIA-923 Page 5 Fuel Receipts and Costs")
print("   rows (all): {:,}".format(len(p5)))
p5_state = p5[p5["Plant State"] == STATE]
print("   rows (Plant State == {}): {:,}".format(STATE, len(p5_state)))
print("   distinct plants on Page 5 nationwide: {:,}   in {}: {:,}".format(
    p5["Plant Id"].nunique(), STATE, p5_state["Plant Id"].nunique()))
empty_cols(p5_state, ["Plant Id", "ENERGY_SOURCE", "QUANTITY", "MONTH"], "of the columns we use")
key_dtype(p5, "Plant Id")


# ==========================================================================
# Build the merged fleet (mirrors build_charts.py)
# ==========================================================================
fleet = gen[(gen["Status"] == "OP") & (gen["State"] == STATE)].copy()
base_n = len(fleet)
base_mw = mw(fleet)

# -- EIA-860 Plant merge (coordinates)
fleet = fleet.merge(plant.rename(columns={"State": "Plant_State"}),
                    on="Plant Code", how="left", validate="many_to_one")

# -- eGRID merge
egrid_dedup = egrid.drop_duplicates(subset="ORISPL")
fleet = fleet.merge(egrid_dedup, left_on="Plant Code", right_on="ORISPL",
                    how="left", validate="many_to_one")
fleet["emission_rate_t_per_mwh"] = fleet["PLCO2RTA"] / LB_PER_TONNE

# -- EIA-923 Page 1 -> heat rate, at plant+fuel level
p1_year = p1[p1["YEAR"] == DATA_YEAR]
gen_fuel = (p1_year.groupby(["Plant Id", COL_FUEL_TYPE], as_index=False)
                   .agg(net_generation_mwh=(COL_NETGEN, "sum"),
                        total_fuel_mmbtu=(COL_TOT_MMBTU, "sum")))
positive = gen_fuel["net_generation_mwh"] > 0
gen_fuel["heat_rate"] = pd.NA
gen_fuel.loc[positive, "heat_rate"] = (
    gen_fuel.loc[positive, "total_fuel_mmbtu"] / gen_fuel.loc[positive, "net_generation_mwh"])
gen_fuel["heat_rate"] = pd.to_numeric(gen_fuel["heat_rate"], errors="coerce")

fleet = fleet.merge(gen_fuel, left_on=["Plant Code", "Energy Source 1"],
                    right_on=["Plant Id", COL_FUEL_TYPE],
                    how="left", validate="many_to_one")
fleet = fleet.drop(columns=["Plant Id", COL_FUEL_TYPE])

# -- EIA-923 Page 5 -> quantity-weighted fuel cost, at plant+fuel level
p5_usable = p5[p5["QUANTITY"].notna() & (p5["QUANTITY"] > 0) & p5["FUEL_COST"].notna()].copy()
p5_usable["_weighted"] = p5_usable["QUANTITY"] * p5_usable["FUEL_COST"]
fuel_cost = (p5_usable.groupby(["Plant Id", "ENERGY_SOURCE"], as_index=False)
                      .agg(_num=("_weighted", "sum"), _den=("QUANTITY", "sum")))
fuel_cost["fuel_cost_usd_per_mmbtu"] = fuel_cost["_num"] / fuel_cost["_den"]
fuel_cost = fuel_cost[["Plant Id", "ENERGY_SOURCE", "fuel_cost_usd_per_mmbtu"]]

fleet = fleet.merge(fuel_cost, left_on=["Plant Code", "Energy Source 1"],
                    right_on=["Plant Id", "ENERGY_SOURCE"],
                    how="left", validate="many_to_one")
fleet = fleet.drop(columns=["Plant Id", "ENERGY_SOURCE"])

fleet["cost_per_mwh"] = fleet["fuel_cost_usd_per_mmbtu"] * fleet["heat_rate"]

# -- capacity factor, with plant+fuel net generation allocated pro rata by MW
group_cap = fleet.groupby(["Plant Code", "Energy Source 1"])["Nameplate Capacity (MW)"].transform("sum")
cap_share = fleet["Nameplate Capacity (MW)"] / group_cap
fleet["allocated_net_generation_mwh"] = fleet["net_generation_mwh"] * cap_share
fleet["capacity_factor"] = fleet["allocated_net_generation_mwh"] / (
    fleet["Nameplate Capacity (MW)"] * HOURS_PER_YEAR)

fleet["fuel_group"] = fleet["Energy Source 1"].map(fuel_group)
fleet["Prime Mover"] = upper_str(fleet["Prime Mover"])


# ==========================================================================
# SECTION 2 -- Join coverage
# ==========================================================================
header("SECTION 2: Join coverage")

sub("2a. Base fleet (Status == 'OP', State == {})".format(STATE))
line("base fleet", base_n, base_mw)

sub("2b. EIA-860 Plant merge (coordinates)")
plant_matched = fleet["Plant_State"].notna()
has_coords = fleet["Latitude"].notna() & fleet["Longitude"].notna()
line("matched to a Plant row", int(plant_matched.sum()), mw(fleet[plant_matched]))
line("NOT matched to a Plant row", int((~plant_matched).sum()), mw(fleet[~plant_matched]))
line("with usable Latitude AND Longitude", int(has_coords.sum()), mw(fleet[has_coords]))
line("missing Latitude or Longitude", int((~has_coords).sum()), mw(fleet[~has_coords]))

sub("2c. eGRID PLNT23 merge (Plant Code = ORISPL)")
egrid_ok = fleet["ORISPL"].notna()
line("matched to eGRID", int(egrid_ok.sum()), mw(fleet[egrid_ok]))
line("NOT matched to eGRID", int((~egrid_ok).sum()), mw(fleet[~egrid_ok]))
print("   eGRID side: {:,} PLNT23 rows for {} covering {:,} distinct ORISPL".format(
    len(egrid_state), STATE, egrid_state["ORISPL"].nunique()))

sub("2d. EIA-923 Page 1 merge (heat rate / net generation)")
p1_ok = fleet["net_generation_mwh"].notna()
line("matched to Page 1 on (Plant Code, Energy Source 1)", int(p1_ok.sum()), mw(fleet[p1_ok]))
line("NOT matched to Page 1", int((~p1_ok).sum()), mw(fleet[~p1_ok]))
p1_state_groups = gen_fuel[gen_fuel["Plant Id"].isin(set(p1_state["Plant Id"]))]
print("   Page 1 side: {:,} plant+fuel groups for {} plants, {:,} distinct plants".format(
    len(p1_state_groups), STATE, p1_state_groups["Plant Id"].nunique()))

sub("2e. EIA-923 Page 5 merge (fuel cost -> cost_per_mwh)")
p5_ok = fleet["fuel_cost_usd_per_mmbtu"].notna()
cost_ok = fleet["cost_per_mwh"].notna()
line("matched to Page 5 on (Plant Code, Energy Source 1)", int(p5_ok.sum()), mw(fleet[p5_ok]))
line("NOT matched to Page 5", int((~p5_ok).sum()), mw(fleet[~p5_ok]))
line("end with a non-NaN cost_per_mwh", int(cost_ok.sum()), mw(fleet[cost_ok]))
line("end with NaN cost_per_mwh", int((~cost_ok).sum()), mw(fleet[~cost_ok]))
p5_state_groups = fuel_cost[fuel_cost["Plant Id"].isin(set(p5_state["Plant Id"]))]
print("   Page 5 side: {:,} priced plant+fuel groups across {:,} {} plants".format(
    len(p5_state_groups), p5_state_groups["Plant Id"].nunique(), STATE))
lost = int((p5_ok & ~cost_ok).sum())
if lost:
    print("   NOTE: {:,} units matched Page 5 but still have NaN cost (missing heat rate)".format(lost))


# ==========================================================================
# SECTION 3 -- Cost-coverage breakdown
# ==========================================================================
header("SECTION 3: Cost-coverage breakdown  [HEADLINE]")

priced = fleet[fleet["cost_per_mwh"].notna()]
unpriced = fleet[fleet["cost_per_mwh"].isna()]
cov_mw = 100.0 * mw(priced) / base_mw if base_mw else 0.0
cov_n = 100.0 * len(priced) / base_n if base_n else 0.0

line("PRICED   (non-NaN cost_per_mwh)", len(priced), mw(priced))
line("UNPRICED (NaN cost_per_mwh)", len(unpriced), mw(unpriced))
print()
print("   " + "*" * 60)
print("   *  COST COVERAGE BY CAPACITY : {:>6.1f} %  ({:,.0f} of {:,.0f} MW)".format(
    cov_mw, mw(priced), base_mw))
print("   *  COST COVERAGE BY UNIT COUNT: {:>6.1f} %  ({:,} of {:,} units)".format(
    cov_n, len(priced), base_n))
print("   " + "*" * 60)

sub("3a. Unpriced capacity by Energy Source 1 (sorted by MW descending)")
unp = (unpriced.groupby("Energy Source 1")
                .agg(units=("Generator ID", "size"),
                     mw_total=("Nameplate Capacity (MW)", "sum"))
                .sort_values("mw_total", ascending=False))
print("   {:<6} {:>7}  {:>14}  {:>9}".format("code", "units", "MW unpriced", "% fleet"))
for code, row in unp.iterrows():
    print("   {:<6} {:>7,}  {:>14,.1f}  {:>8.1f}%".format(
        code, int(row["units"]), row["mw_total"], 100.0 * row["mw_total"] / base_mw))
print("   {:<6} {:>7,}  {:>14,.1f}  {:>8.1f}%".format(
    "TOTAL", len(unpriced), mw(unpriced), 100.0 * mw(unpriced) / base_mw))

sub("3b. cost_per_mwh within the priced set, by Energy Source 1")
if len(priced):
    stats = (priced.groupby("Energy Source 1")["cost_per_mwh"]
                   .agg(["size", "min", "mean", "max"])
                   .sort_values("size", ascending=False))
    cap_by = priced.groupby("Energy Source 1")["Nameplate Capacity (MW)"].sum()
    print("   {:<6} {:>7}  {:>12}  {:>10}  {:>10}  {:>10}".format(
        "code", "units", "MW priced", "min $/MWh", "mean $/MWh", "max $/MWh"))
    for code, row in stats.iterrows():
        print("   {:<6} {:>7,}  {:>12,.1f}  {:>10.2f}  {:>10.2f}  {:>10.2f}".format(
            code, int(row["size"]), cap_by.get(code, 0.0),
            row["min"], row["mean"], row["max"]))
else:
    print("   no priced generators")


# ==========================================================================
# SECTION 3c -- Cost-fill pipeline (still no plots)
# ==========================================================================
header("SECTION 3c: Cost-fill pipeline")

ZERO_FUEL_CODES = {"WND", "SUN", "WAT", "MWH", "WH", "PUR"}
NUCLEAR_PLACEHOLDER_USD_PER_MWH = 7.0   # published-average placeholder, to be cited
COAL_CODES = {"SUB", "LIG", "BIT"}

fleet["cost_per_mwh_filled"] = fleet["cost_per_mwh"]
fleet["cost_source"] = pd.NA
fleet.loc[fleet["cost_per_mwh"].notna(), "cost_source"] = "measured"

sub("3c-1. Rule 1: zero-fuel fuels -> 0.00 $/MWh")
mask = fleet["cost_source"].isna() & fleet["Energy Source 1"].isin(ZERO_FUEL_CODES)
fleet.loc[mask, "cost_per_mwh_filled"] = 0.0
fleet.loc[mask, "cost_source"] = "zero-fuel"
print("   filled {:,} units, {:,.1f} MW, codes: {}".format(
    int(mask.sum()), mw(fleet[mask]), sorted(fleet.loc[mask, "Energy Source 1"].unique())))

sub("3c-2. Rule 2: NUC -> published-nuclear placeholder ({:.2f} $/MWh)".format(
    NUCLEAR_PLACEHOLDER_USD_PER_MWH))
mask = fleet["cost_source"].isna() & (fleet["Energy Source 1"] == "NUC")
fleet.loc[mask, "cost_per_mwh_filled"] = NUCLEAR_PLACEHOLDER_USD_PER_MWH
fleet.loc[mask, "cost_source"] = "published-nuclear"
print("   filled {:,} units, {:,.1f} MW".format(int(mask.sum()), mw(fleet[mask])))

sub("3c-3. Rule 3: NG -> fuel-type average per Prime Mover, from priced plants")
NG_MIN_PRICED_PLANTS = 5   # below this, fall back to the overall NG average

ng_priced = fleet[(fleet["Energy Source 1"] == "NG") & (fleet["cost_source"] == "measured")]
overall_ng_avg = ng_priced["cost_per_mwh"].mean() if len(ng_priced) else pd.NA
ng_avg_by_pm = (ng_priced.groupby("Prime Mover")
                         .agg(avg_cost=("cost_per_mwh", "mean"),
                              plants=("Plant Code", "nunique"),
                              units=("Generator ID", "size"))
               )
reliable_pms = set(ng_avg_by_pm.index[ng_avg_by_pm["plants"] >= NG_MIN_PRICED_PLANTS])

print("   priced NG averages by Prime Mover (from {:,} priced NG units); "
      "reliable threshold: >= {} priced plants".format(len(ng_priced), NG_MIN_PRICED_PLANTS))
for pm, row in ng_avg_by_pm.iterrows():
    reliable = row["plants"] >= NG_MIN_PRICED_PLANTS
    print("      {:<4}  avg = {:>7.2f} $/MWh   from {:>3,} priced plants, {:>3,} priced units   {}".format(
        pm, row["avg_cost"], int(row["plants"]), int(row["units"]),
        "OK" if reliable else "< {} plants -> falls back to overall NG avg".format(NG_MIN_PRICED_PLANTS)))
print("   overall NG average (all priced NG units, any Prime Mover): {:.2f} $/MWh".format(overall_ng_avg))

mask = fleet["cost_source"].isna() & (fleet["Energy Source 1"] == "NG")
target_pms = fleet.loc[mask, "Prime Mover"].unique()
no_priced_plant_pms = [pm for pm in target_pms if pm not in ng_avg_by_pm.index]
thin_sample_pms = [pm for pm in target_pms
                   if pm in ng_avg_by_pm.index and pm not in reliable_pms]
if no_priced_plant_pms:
    print("   Prime Mover(s) with NO priced NG plant: {} -> overall NG average".format(no_priced_plant_pms))
if thin_sample_pms:
    print("   Prime Mover(s) with < {} priced plants: {} -> overall NG average".format(
        NG_MIN_PRICED_PLANTS, thin_sample_pms))

reliable_mask = mask & fleet["Prime Mover"].isin(reliable_pms)
fallback_mask = mask & ~fleet["Prime Mover"].isin(reliable_pms)

for pm in reliable_pms:
    pm_mask = reliable_mask & (fleet["Prime Mover"] == pm)
    fleet.loc[pm_mask, "cost_per_mwh_filled"] = ng_avg_by_pm.loc[pm, "avg_cost"]
fleet.loc[reliable_mask, "cost_source"] = "ng-primemover-avg"
print("   ng-primemover-avg: filled {:,} units, {:,.1f} MW across Prime Movers {}".format(
    int(reliable_mask.sum()), mw(fleet[reliable_mask]), sorted(fleet.loc[reliable_mask, "Prime Mover"].unique())))

fleet.loc[fallback_mask, "cost_per_mwh_filled"] = overall_ng_avg
fleet.loc[fallback_mask, "cost_source"] = "ng-overall-avg"
print("   ng-overall-avg   : filled {:,} units, {:,.1f} MW across Prime Movers {}".format(
    int(fallback_mask.sum()), mw(fleet[fallback_mask]), sorted(fleet.loc[fallback_mask, "Prime Mover"].unique())))

sub("3c-4. Rule 4: coal (SUB, LIG, BIT) -> coal fuel-type average from priced plants")
coal_priced = fleet[fleet["Energy Source 1"].isin(COAL_CODES) & (fleet["cost_source"] == "measured")]
if len(coal_priced):
    coal_avg = coal_priced["cost_per_mwh"].mean()
    coal_plants = coal_priced["Plant Code"].nunique()
    print("   coal average = {:.2f} $/MWh, from {:,} priced plants, {:,} priced units (codes present: {})".format(
        coal_avg, coal_plants, len(coal_priced), sorted(coal_priced["Energy Source 1"].unique())))
else:
    coal_avg = pd.NA
    print("   NO priced coal plants at all -- coal average unavailable")

mask = fleet["cost_source"].isna() & fleet["Energy Source 1"].isin(COAL_CODES)
fleet.loc[mask, "cost_per_mwh_filled"] = coal_avg
fleet.loc[mask, "cost_source"] = "coal-avg"
print("   filled {:,} units, {:,.1f} MW, codes: {}".format(
    int(mask.sum()), mw(fleet[mask]), sorted(fleet.loc[mask, "Energy Source 1"].unique())))

sub("3c-5. Rule 5: anything still unfilled -> leave NaN, cost_source = 'unpriced'")
mask = fleet["cost_source"].isna()
fleet.loc[mask, "cost_source"] = "unpriced"
still_nan = fleet["cost_per_mwh_filled"].isna()
print("   still unpriced: {:,} units, {:,.1f} MW".format(int(still_nan.sum()), mw(fleet[still_nan])))
if int(still_nan.sum()):
    by_code = (fleet[still_nan].groupby("Energy Source 1")
                              .agg(units=("Generator ID", "size"),
                                   mw_total=("Nameplate Capacity (MW)", "sum"))
                              .sort_values("mw_total", ascending=False))
    for code, row in by_code.iterrows():
        print("      {:<6} {:>6,} units   {:>10,.1f} MW".format(code, int(row["units"]), row["mw_total"]))

sub("3c-6. cost_source breakdown -- units and MW per category")
src_stats = (fleet.groupby("cost_source")
                  .agg(units=("Generator ID", "size"),
                       mw_total=("Nameplate Capacity (MW)", "sum"))
                  .sort_values("mw_total", ascending=False))
print("   {:<20} {:>8}  {:>14}  {:>9}".format("cost_source", "units", "MW", "% fleet"))
for source, row in src_stats.iterrows():
    print("   {:<20} {:>8,}  {:>14,.1f}  {:>8.1f}%".format(
        source, int(row["units"]), row["mw_total"], 100.0 * row["mw_total"] / base_mw))

final_priced = fleet["cost_per_mwh_filled"].notna()
final_cov_mw = 100.0 * mw(fleet[final_priced]) / base_mw if base_mw else 0.0
final_cov_n = 100.0 * int(final_priced.sum()) / base_n if base_n else 0.0
print()
print("   " + "*" * 68)
print("   *  FINAL COVERAGE (measured + filled) BY CAPACITY : {:>6.1f} %  ({:,.0f} of {:,.0f} MW)".format(
    final_cov_mw, mw(fleet[final_priced]), base_mw))
print("   *  FINAL COVERAGE (measured + filled) BY UNIT COUNT: {:>6.1f} %  ({:,} of {:,} units)".format(
    final_cov_n, int(final_priced.sum()), base_n))
print("   " + "*" * 68)

sub("3c-7. min / max / mean cost_per_mwh_filled within each cost_source")
print("   {:<20} {:>8}  {:>10}  {:>10}  {:>10}".format(
    "cost_source", "units", "min $/MWh", "mean $/MWh", "max $/MWh"))
for source, grp in fleet.groupby("cost_source"):
    vals = grp["cost_per_mwh_filled"].dropna()
    if len(vals):
        print("   {:<20} {:>8,}  {:>10.2f}  {:>10.2f}  {:>10.2f}".format(
            source, len(vals), vals.min(), vals.mean(), vals.max()))
    else:
        print("   {:<20} {:>8,}  {:>10}  {:>10}  {:>10}".format(source, len(grp), "n/a", "n/a", "n/a"))

sub("3c-8. Sanity band check: filled costs outside [0, 100] $/MWh")
filled_only = fleet[fleet["cost_source"] != "measured"]
out_of_band = filled_only[(filled_only["cost_per_mwh_filled"] < 0)
                          | (filled_only["cost_per_mwh_filled"] > 100)]
print("   filled units outside [0, 100] $/MWh: {:,}".format(len(out_of_band)))
if len(out_of_band):
    for (source, code), grp in out_of_band.groupby(["cost_source", "Energy Source 1"]):
        v = grp["cost_per_mwh_filled"].iloc[0]
        print("      {:<20} fuel {:<4} {:>5,} units  {:>10,.1f} MW  fill value = {:.2f} $/MWh  <-- FLAG".format(
            source, code, len(grp), mw(grp), v))
else:
    print("   none -- all filled values within [0, 100] $/MWh")


# ==========================================================================
# SECTION 4 -- Derived-quantity health
# ==========================================================================
header("SECTION 4: Derived-quantity health")

sub("4a. heat_rate (MMBtu/MWh)")
hr = fleet["heat_rate"]
print("   NaN                        : {:,}".format(int(hr.isna().sum())))
print("   negative (< 0)             : {:,}".format(int((hr < 0).sum())))
print("   implausibly low (< 5)      : {:,}".format(int((hr < 5).sum())))
print("   implausibly high (> 20)    : {:,}".format(int((hr > 20).sum())))
print("   in plausible band [5, 20]  : {:,}".format(int(hr.between(5, 20).sum())))
for label, mask in [("negative", hr < 0), ("< 5", hr < 5), ("> 20", hr > 20)]:
    subset = fleet[mask]
    if not len(subset):
        print("   fuel codes with {} heat rate: none".format(label))
        continue
    counts = subset.groupby("Energy Source 1").size().sort_values(ascending=False)
    print("   fuel codes with {} heat rate: {}".format(
        label, ", ".join("{} ({:,})".format(c, n) for c, n in counts.items())))

sub("4b. capacity_factor (pro-rata allocated net generation)")
cf = fleet["capacity_factor"].dropna()
print("   non-NaN values             : {:,}   (NaN: {:,})".format(
    len(cf), int(fleet["capacity_factor"].isna().sum())))
print("   negative (< 0)             : {:,}".format(int((cf < 0).sum())))
print("   above 1.0                  : {:,}".format(int((cf > 1).sum())))
if len(cf):
    print("   distribution: min = {:.3f}   p25 = {:.3f}   median = {:.3f}   p75 = {:.3f}   max = {:.3f}".format(
        cf.min(), cf.quantile(0.25), cf.median(), cf.quantile(0.75), cf.max()))

sub("4c. cost_per_mwh (US$/MWh)")
cp = fleet["cost_per_mwh"].dropna()
if len(cp):
    print("   min = {:.2f}   mean = {:.2f}   max = {:.2f}".format(cp.min(), cp.mean(), cp.max()))
    neg = fleet[fleet["cost_per_mwh"] < 0]
    if len(neg):
        print("   NEGATIVE cost_per_mwh: {:,} units".format(len(neg)))
        for _, r in neg.iterrows():
            print("      plant {} unit {}  fuel {}  cost = {:.2f} $/MWh".format(
                int(r["Plant Code"]), r["Generator ID"], r["Energy Source 1"], r["cost_per_mwh"]))
    else:
        print("   negative values: none")
else:
    print("   no values")

sub("4d. emission rate (PLCO2RTA / 2204.62, t CO2/MWh)")
er = fleet["emission_rate_t_per_mwh"]
print("   NaN (pre-fill)             : {:,} of {:,}".format(int(er.isna().sum()), len(fleet)))
ern = er.dropna()
if len(ern):
    print("   min = {:.4f}   mean = {:.4f}   max = {:.4f}".format(ern.min(), ern.mean(), ern.max()))
print("   NaN breakdown by fuel group (checking renewables/nuclear are the NaN ones):")
grp = fleet.assign(is_nan=er.isna()).groupby("fuel_group")["is_nan"].agg(["sum", "size"])
for group, row in grp.iterrows():
    print("      {:<10} {:>6,} NaN of {:>6,} units  ({:>5.1f}% missing)".format(
        group, int(row["sum"]), int(row["size"]), 100.0 * row["sum"] / row["size"]))
nuc_ren = fleet[fleet["fuel_group"].isin(["Renewable", "Nuclear"])]
fossil = fleet[fleet["fuel_group"] == "Fossil"]
print("   renewables+nuclear with a NON-NaN emission rate: {:,}".format(
    int(nuc_ren["emission_rate_t_per_mwh"].notna().sum())))
print("   fossil units with a NaN emission rate           : {:,}".format(
    int(fossil["emission_rate_t_per_mwh"].isna().sum())))


# ==========================================================================
# SECTION 5 -- Fuel-code reconciliation
# ==========================================================================
header("SECTION 5: Fuel-code reconciliation (full lists, nothing truncated)")

fleet_codes = set(fleet["Energy Source 1"].dropna().unique())
state_plants = set(fleet["Plant Code"].dropna().unique())


def show(label, codes):
    codes = sorted(codes)
    print("   {} [{}]:".format(label, len(codes)))
    if codes:
        print("      {}".format(", ".join(codes)))
    else:
        print("      (none)")


# 5a: codes in the fleet whose plants never carry an eGRID emission rate
codes_no_egrid = set()
for code in fleet_codes:
    subset = fleet[fleet["Energy Source 1"] == code]
    if subset["ORISPL"].notna().sum() == 0:
        codes_no_egrid.add(code)
sub("5a. Energy Source 1 codes in the OP fleet with NO eGRID plant match at all")
show("codes", codes_no_egrid)

codes_no_rate = set()
for code in fleet_codes:
    subset = fleet[fleet["Energy Source 1"] == code]
    if subset["emission_rate_t_per_mwh"].notna().sum() == 0:
        codes_no_rate.add(code)
print("   (related) codes matched to eGRID but with NO emission rate on any unit:")
show("codes", codes_no_rate - codes_no_egrid)

# 5b: codes present in the fleet but never priced by Page 5
p5_state_codes = set(fuel_cost.loc[fuel_cost["Plant Id"].isin(state_plants), "ENERGY_SOURCE"].unique())
sub("5b. Energy Source 1 codes in the OP fleet but NOT priced in Page 5")
show("codes", fleet_codes - p5_state_codes)

# 5c: Page 5 codes that never matched a generator
sub("5c. Page 5 ENERGY_SOURCE codes ({} plants) that never matched a fleet generator".format(STATE))
p5_all_state_codes = set(p5_state["ENERGY_SOURCE"].dropna().unique())
show("codes (priced groups)", p5_state_codes - fleet_codes)
show("codes (any Page 5 row, incl. withheld price)", p5_all_state_codes - fleet_codes)


# ==========================================================================
# SECTION 6 -- Data oddities
# ==========================================================================
header("SECTION 6: Data oddities")

sub("6a. Page 5 rows with FUEL_COST withheld ('.') in {}".format(STATE))
withheld = p5_state[p5_state["FUEL_COST_RAW"] == "."]
print("   withheld rows : {:,} of {:,} {} Page 5 rows ({:.1f}%)".format(
    len(withheld), len(p5_state), STATE, 100.0 * len(withheld) / len(p5_state) if len(p5_state) else 0.0))
print("   plants affected: {:,} of {:,} {} Page 5 plants".format(
    withheld["Plant Id"].nunique(), p5_state["Plant Id"].nunique(), STATE))
fully_withheld = (set(p5_state["Plant Id"].unique())
                  - set(p5_state.loc[p5_state["FUEL_COST"].notna(), "Plant Id"].unique()))
print("   plants with EVERY price withheld: {:,}".format(len(fully_withheld)))

sub("6b. Negative FUEL_COST in {}".format(STATE))
neg_rows = p5_state[p5_state["FUEL_COST"] < 0]
print("   rows with negative FUEL_COST: {:,}".format(len(neg_rows)))
if len(neg_rows):
    print("   affected plants/fuels:")
    for (pid, es), grp2 in neg_rows.groupby(["Plant Id", "ENERGY_SOURCE"]):
        print("      plant {} fuel {}: {:,} rows, min = {:.2f} $/MMBtu".format(
            int(pid), es, len(grp2), grp2["FUEL_COST"].min()))
neg_groups = fuel_cost[fuel_cost["Plant Id"].isin(state_plants)
                       & (fuel_cost["fuel_cost_usd_per_mmbtu"] < 0)]
print("   plant-fuel GROUP averages that came out negative: {:,}".format(len(neg_groups)))
if len(neg_groups):
    for _, r in neg_groups.iterrows():
        print("      plant {} fuel {}: {:.3f} $/MMBtu".format(
            int(r["Plant Id"]), r["ENERGY_SOURCE"], r["fuel_cost_usd_per_mmbtu"]))
else:
    print("   -> no negative group average propagated into cost_per_mwh")

sub("6c. Duplicate (Plant Code + Generator ID) in the OP fleet")
dup_mask = fleet.duplicated(subset=["Plant Code", "Generator ID"], keep=False)
print("   duplicate rows: {:,}".format(int(dup_mask.sum())))
if int(dup_mask.sum()):
    for (pc, gid), grp2 in fleet[dup_mask].groupby(["Plant Code", "Generator ID"]):
        print("      plant {} unit {}: {:,} rows, fuels {}".format(
            int(pc), gid, len(grp2), sorted(grp2["Energy Source 1"].unique())))

sub("6d. Zero or null nameplate capacity in the fleet")
zero_cap = fleet[fleet["Nameplate Capacity (MW)"].isna() | (fleet["Nameplate Capacity (MW)"] <= 0)]
print("   units with null or <= 0 nameplate: {:,}".format(len(zero_cap)))
if len(zero_cap):
    for _, r in zero_cap.iterrows():
        print("      plant {} unit {}  fuel {}  nameplate = {}".format(
            int(r["Plant Code"]), r["Generator ID"], r["Energy Source 1"],
            r["Nameplate Capacity (MW)"]))


# ==========================================================================
# SUMMARY
# ==========================================================================
header("SUMMARY")

top_unpriced = unp.head(3)
top_txt = ", ".join("{} ({:,.0f} MW)".format(c, r["mw_total"]) for c, r in top_unpriced.iterrows())
verdict = ("large enough to model on its own" if cov_mw >= 50 else
           "NOT large enough to model on its own without a fallback")

print("""
The {state} base fleet is {n:,} operating generators totalling {mwt:,.0f} MW. Location
data is essentially complete and eGRID matches {eg:.0f}% of units by count, but the
derived variable cost covers only {covmw:.1f}% of fleet capacity ({pmw:,.0f} of {mwt:,.0f} MW)
across {pn:,} units ({covn:.1f}% by count). The single biggest data limitation is
EIA-923 Page 5: fuel receipts are only collected from larger plants, and within
{state} {wh:.0f}% of the delivery rows carry a withheld price ('.'), leaving only {ppl:,}
plants with any usable cost. Heat rate is not the constraint -- Page 1 matches
{p1n:,} of {n:,} units -- the price side is. The largest unpriced blocks are {top}.
On capacity share the priced fleet is {verdict}; treat the remainder either by
restricting the analysis to priced units and stating that scope, or by adding an
explicit fuel-average fallback price, which must be labelled as an assumption
rather than a measurement.
""".format(state=STATE, n=base_n, mwt=base_mw,
           eg=100.0 * int(egrid_ok.sum()) / base_n,
           covmw=cov_mw, pmw=mw(priced), pn=len(priced), covn=cov_n,
           wh=100.0 * len(withheld) / len(p5_state) if len(p5_state) else 0.0,
           ppl=p5_state_groups["Plant Id"].nunique(),
           p1n=int(p1_ok.sum()), top=top_txt, verdict=verdict).strip())

print("\nAudit complete. No plots were generated.")
