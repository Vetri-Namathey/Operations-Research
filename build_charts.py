"""
build_charts.py

Builds five charts describing the generating fleet of one US state, from:
  * EIA-860 Schedule 2   (Plant)     -> plant location
  * EIA-860 Schedule 3.1 (Operable)  -> generator capacity / fuel / status / prime mover
  * eGRID2023 PLNT23                 -> plant CO2 output rate, net generation, capacity factor
  * EIA-923 Page 1                   -> annual net generation and fuel consumption (heat rate)
  * EIA-923 Page 5                   -> delivered fuel cost (cents/MMBtu -> $/MMBtu)

Variable cost is DERIVED, not assumed:
    heat_rate     = Total Fuel Consumption MMBtu / Net Generation MWh
    cost_per_mwh  = weighted_fuel_cost_$/MMBtu * heat_rate

Where EIA-923 leaves cost_per_mwh as NaN, a validated fill pipeline (data-audited
separately -- see audit_data.py) assigns a fallback and records it in cost_source:
    measured            real EIA-923 derived cost
    zero-fuel            WND/SUN/WAT/MWH/WH/PUR -> 0.00 $/MWh (true zero, not missing)
    published-nuclear    NUC -> placeholder published average (to be cited)
    ng-primemover-avg     NG, Prime Mover average from >= 5 priced plants
    ng-overall-avg        NG, Prime Mover average from < 5 priced plants -> overall NG average
    coal-avg             SUB/LIG/BIT -> coal average from priced plants
    unpriced             no EIA-923 match at all -- left NaN, excluded from cost charts

Run:  python build_charts.py
"""

import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# CONFIGURATION
# --------------------------------------------------------------------------
STATE = "TX"          # <-- change this to run the whole script for another state

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "Datasets")
PLANT_FILE = os.path.join(DATA, "eia8602024", "2___Plant_Y2024.xlsx")
GEN_FILE = os.path.join(DATA, "eia8602024", "3_1_Generator_Y2024.xlsx")
EGRID_FILE = os.path.join(DATA, "egrid2023_data_rev2.xlsx")
EIA923_FILE = os.path.join(DATA, "EIA923_Schedules_2_3_4_5_M_12_2024_Final.xlsx")
OUT_DIR = os.path.join(HERE, "results", "dataset_analysis")
os.makedirs(OUT_DIR, exist_ok=True)

LB_PER_TONNE = 2204.62
HOURS_PER_YEAR = 8760.0
DATA_YEAR = 2024
NG_MIN_PRICED_PLANTS = 5   # below this, an NG Prime Mover falls back to the overall NG average

GREEN = "#1A6B3C"
AMBER = "#C87A12"
GRID_COLOR = "#E2E8E5"

# EIA-923 column names carry embedded newlines -- spelled out once here.
COL_FUEL_TYPE = "Reported\nFuel Type Code"
COL_NETGEN = "Net Generation\n(Megawatthours)"
COL_TOT_MMBTU = "Total Fuel Consumption\nMMBtu"

ZERO_FUEL_CODES = {"WND", "SUN", "WAT", "MWH", "WH", "PUR"}
NUCLEAR_PLACEHOLDER_USD_PER_MWH = 7.0
COAL_CODES = {"SUB", "LIG", "BIT"}

COST_SOURCE_ORDER = ["measured", "zero-fuel", "published-nuclear",
                     "ng-primemover-avg", "ng-overall-avg", "coal-avg", "unpriced"]
COST_SOURCE_LABELS = {
    "measured": "Measured",
    "zero-fuel": "Zero-fuel",
    "published-nuclear": "Published nuclear",
    "ng-primemover-avg": "NG (prime-mover avg)",
    "ng-overall-avg": "NG (overall avg)",
    "coal-avg": "Coal avg",
    "unpriced": "Unpriced",
}
COST_SOURCE_COLORS = {
    "measured": "#1A6B3C",
    "zero-fuel": "#4A9B6E",
    "published-nuclear": "#7FB88F",
    "ng-primemover-avg": "#C87A12",
    "ng-overall-avg": "#E0A050",
    "coal-avg": "#A8571A",
    "unpriced": "#B0B0B0",
}


def style_axes(ax):
    ax.set_facecolor("white")
    ax.figure.set_facecolor("white")
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.9, linestyle="-")
    ax.set_axisbelow(True)
    ax.grid(axis="x", visible=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#B0B0B0")
    ax.tick_params(colors="#333333", length=3, labelsize=9)


def set_labels(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=13, fontweight="bold", color="#1A1A1A", pad=12)
    ax.set_xlabel(xlabel, fontsize=11, fontweight="bold", color="#333333")
    ax.set_ylabel(ylabel, fontsize=11, fontweight="bold", color="#333333")


def save(fig, filename):
    path = os.path.join(OUT_DIR, filename)
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def upper_str(series):
    return series.astype(str).str.strip().str.upper()


# ==========================================================================
# STEP 1 -- Load and merge EIA-860 + eGRID
# ==========================================================================
print("STEP 1  Loading EIA-860 and eGRID (real headers on row 2 -> header=1) ...")

plant = pd.read_excel(PLANT_FILE, sheet_name="Plant", header=1)
print("   Plant sheet          : {:,} rows".format(len(plant)))

gen = pd.read_excel(GEN_FILE, sheet_name="Operable", header=1)
print("   Generator sheet      : {:,} rows".format(len(gen)))

egrid = pd.read_excel(EGRID_FILE, sheet_name="PLNT23", header=1)
print("   eGRID PLNT23 sheet   : {:,} rows".format(len(egrid)))

plant = plant[["Plant Code", "State", "Latitude", "Longitude"]].copy()
gen = gen[["Plant Code", "Generator ID", "Nameplate Capacity (MW)",
           "Energy Source 1", "Status", "Technology", "Prime Mover"]].copy()
egrid = egrid[["ORISPL", "PSTATABB", "PLCO2RTA", "PLNGENAN", "CAPFAC"]].copy()

gen["Status"] = upper_str(gen["Status"])
gen["Energy Source 1"] = upper_str(gen["Energy Source 1"])
gen["Prime Mover"] = upper_str(gen["Prime Mover"])
plant["State"] = upper_str(plant["State"])

operating = gen[gen["Status"] == "OP"].copy()
print("   Operating generators nationwide (Status == 'OP'): {:,}".format(len(operating)))

df = operating.merge(plant, on="Plant Code", how="inner", validate="many_to_one")
df = df[df["State"] == STATE].copy()
print("   After restricting to STATE = {}: {:,} generators".format(STATE, len(df)))

egrid = egrid.drop_duplicates(subset="ORISPL")
df = df.merge(egrid, left_on="Plant Code", right_on="ORISPL",
              how="left", validate="many_to_one")

# CO2 output rate: lb/MWh -> metric tons/MWh
df["PLCO2RTA"] = pd.to_numeric(df["PLCO2RTA"], errors="coerce")
df["Emission Rate (t CO2/MWh)"] = df["PLCO2RTA"] / LB_PER_TONNE
# Filled version for Chart 4: eGRID leaves this blank for non-combustion plants,
# which is a true zero, not a missing measurement.
df["PLCO2RTA_filled"] = df["PLCO2RTA"].fillna(0.0)
df["Emission Rate filled (t CO2/MWh)"] = df["PLCO2RTA_filled"] / LB_PER_TONNE

egrid_matched = int(df["ORISPL"].notna().sum())
egrid_unmatched = int(df["ORISPL"].isna().sum())
print("   eGRID match: {:,} generators matched, {:,} did NOT match".format(
    egrid_matched, egrid_unmatched))

df["Nameplate Capacity (MW)"] = pd.to_numeric(df["Nameplate Capacity (MW)"], errors="coerce")
df = df[df["Nameplate Capacity (MW)"].notna()].copy()
print("STEP 1  done -- working frame: {:,} generators\n".format(len(df)))


# ==========================================================================
# STEP 2 -- EIA-923: derive heat rate, fuel cost, cost per MWh
# ==========================================================================
print("STEP 2  Loading EIA-923 and deriving variable cost ...")

p1 = pd.read_excel(EIA923_FILE, sheet_name="Page 1 Generation and Fuel Data", header=5)
print("   Page 1 raw rows                     : {:,}".format(len(p1)))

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
gen_fuel["heat_rate_mmbtu_per_mwh"] = pd.NA
gen_fuel.loc[positive, "heat_rate_mmbtu_per_mwh"] = (
    gen_fuel.loc[positive, "total_fuel_mmbtu"] / gen_fuel.loc[positive, "net_generation_mwh"])
gen_fuel["heat_rate_mmbtu_per_mwh"] = pd.to_numeric(
    gen_fuel["heat_rate_mmbtu_per_mwh"], errors="coerce")

p5 = pd.read_excel(EIA923_FILE, sheet_name="Page 5 Fuel Receipts and Costs", header=4)
print("   Page 5 raw delivery rows            : {:,}".format(len(p5)))

p5 = p5[["Plant Id", "ENERGY_SOURCE", "QUANTITY", "FUEL_COST", "MONTH"]].copy()
p5["Plant Id"] = pd.to_numeric(p5["Plant Id"], errors="coerce")
p5["ENERGY_SOURCE"] = upper_str(p5["ENERGY_SOURCE"])
p5["QUANTITY"] = pd.to_numeric(p5["QUANTITY"], errors="coerce")
p5["FUEL_COST"] = pd.to_numeric(p5["FUEL_COST"], errors="coerce") / 100.0  # cents -> dollars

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

df["heat_rate"] = df["heat_rate_mmbtu_per_mwh"]
df["cost_per_mwh"] = df["fuel_cost_usd_per_mmbtu"] * df["heat_rate"]

group_cap = df.groupby(["Plant Code", "Energy Source 1"])["Nameplate Capacity (MW)"].transform("sum")
cap_share = df["Nameplate Capacity (MW)"] / group_cap
df["allocated_net_generation_mwh"] = df["net_generation_mwh"] * cap_share
df["capacity_factor"] = df["allocated_net_generation_mwh"] / (
    df["Nameplate Capacity (MW)"] * HOURS_PER_YEAR)

with_cost = int(df["cost_per_mwh"].notna().sum())
without_cost = int(df["cost_per_mwh"].isna().sum())
print("   Generators with a real (measured) cost_per_mwh : {:,}".format(with_cost))
print("   Generators with NO EIA-923 price match         : {:,}".format(without_cost))
print("STEP 2  done\n")


# ==========================================================================
# STEP 2b -- Cost-fill pipeline (rules fixed by prior audit; not modified here)
# ==========================================================================
print("STEP 2b Applying the validated cost-fill pipeline ...")

base_mw = df["Nameplate Capacity (MW)"].sum()

df["cost_per_mwh_filled"] = df["cost_per_mwh"]
df["cost_source"] = pd.NA
df.loc[df["cost_per_mwh"].notna(), "cost_source"] = "measured"

# Rule 1: zero-fuel fuels -> 0.00 $/MWh
mask = df["cost_source"].isna() & df["Energy Source 1"].isin(ZERO_FUEL_CODES)
df.loc[mask, "cost_per_mwh_filled"] = 0.0
df.loc[mask, "cost_source"] = "zero-fuel"

# Rule 2: NUC -> published-nuclear placeholder
mask = df["cost_source"].isna() & (df["Energy Source 1"] == "NUC")
df.loc[mask, "cost_per_mwh_filled"] = NUCLEAR_PLACEHOLDER_USD_PER_MWH
df.loc[mask, "cost_source"] = "published-nuclear"

# Rule 3: NG -> Prime Mover average from priced plants (>= 5 priced plants),
# else the overall NG average.
ng_priced = df[(df["Energy Source 1"] == "NG") & (df["cost_source"] == "measured")]
overall_ng_avg = ng_priced["cost_per_mwh"].mean() if len(ng_priced) else pd.NA
ng_avg_by_pm = (ng_priced.groupby("Prime Mover")
                         .agg(avg_cost=("cost_per_mwh", "mean"),
                              plants=("Plant Code", "nunique"))
               )
reliable_pms = set(ng_avg_by_pm.index[ng_avg_by_pm["plants"] >= NG_MIN_PRICED_PLANTS])
print("   NG Prime Mover averages (reliable = >= {} priced plants):".format(NG_MIN_PRICED_PLANTS))
for pm, row in ng_avg_by_pm.iterrows():
    ok = pm in reliable_pms
    print("      {:<4} avg = {:>6.2f} $/MWh  ({} priced plants)  {}".format(
        pm, row["avg_cost"], int(row["plants"]), "OK" if ok else "-> overall NG avg"))
print("   overall NG average: {:.2f} $/MWh".format(overall_ng_avg))

mask = df["cost_source"].isna() & (df["Energy Source 1"] == "NG")
reliable_mask = mask & df["Prime Mover"].isin(reliable_pms)
fallback_mask = mask & ~df["Prime Mover"].isin(reliable_pms)
for pm in reliable_pms:
    pm_mask = reliable_mask & (df["Prime Mover"] == pm)
    df.loc[pm_mask, "cost_per_mwh_filled"] = ng_avg_by_pm.loc[pm, "avg_cost"]
df.loc[reliable_mask, "cost_source"] = "ng-primemover-avg"
df.loc[fallback_mask, "cost_per_mwh_filled"] = overall_ng_avg
df.loc[fallback_mask, "cost_source"] = "ng-overall-avg"

# Rule 4: coal (SUB, LIG, BIT) -> coal average from priced plants
coal_priced = df[df["Energy Source 1"].isin(COAL_CODES) & (df["cost_source"] == "measured")]
coal_avg = coal_priced["cost_per_mwh"].mean() if len(coal_priced) else pd.NA
mask = df["cost_source"].isna() & df["Energy Source 1"].isin(COAL_CODES)
df.loc[mask, "cost_per_mwh_filled"] = coal_avg
df.loc[mask, "cost_source"] = "coal-avg"
print("   coal average: {:.2f} $/MWh (from {} priced plants)".format(coal_avg, coal_priced["Plant Code"].nunique()))

# Rule 5: anything still unfilled -> leave NaN, cost_source = "unpriced"
df.loc[df["cost_source"].isna(), "cost_source"] = "unpriced"

src_stats = (df.groupby("cost_source")
               .agg(units=("Generator ID", "size"), mw_total=("Nameplate Capacity (MW)", "sum"))
               .reindex(COST_SOURCE_ORDER))
print("   cost_source breakdown:")
for source, row in src_stats.iterrows():
    print("      {:<20} {:>6,} units   {:>10,.1f} MW   {:>5.1f}%".format(
        source, int(row["units"]), row["mw_total"], 100.0 * row["mw_total"] / base_mw))

final_priced = df["cost_per_mwh_filled"].notna()
final_cov_mw = 100.0 * df.loc[final_priced, "Nameplate Capacity (MW)"].sum() / base_mw
print("   FINAL cost coverage: {:.1f}% of fleet MW ({:,} of {:,} units)".format(
    final_cov_mw, int(final_priced.sum()), len(df)))
print("STEP 2b done\n")


# ==========================================================================
# STEP 3 -- Charts  (5 PNGs, no data changes below this point)
# ==========================================================================
print("STEP 3  Building charts ...")
saved_paths = []

with warnings.catch_warnings(record=True) as caught_warnings:
    warnings.simplefilter("always")

    # --- Chart 1: installed capacity by energy source ----------------------
    cap_by_source = (df.groupby("Energy Source 1")["Nameplate Capacity (MW)"]
                       .sum().sort_values(ascending=False))

    fig, ax = plt.subplots(figsize=(10, 6))
    style_axes(ax)
    ax.bar(cap_by_source.index.astype(str), cap_by_source.values, color=GREEN, width=0.7)
    set_labels(ax, "Installed Capacity by Energy Source — {}".format(STATE),
               "Energy Source 1 (EIA fuel code)", "Installed nameplate capacity (MW)")
    ax.margins(x=0.01)
    saved_paths.append(save(fig, "installed_capacity_by_source.png"))

    # --- Chart 2: unit size distribution ------------------------------------
    bin_edges = [0, 10, 50, 100, 500, float("inf")]
    bin_labels = ["<10", "10-50", "50-100", "100-500", ">500"]
    df["Capacity band (MW)"] = pd.cut(df["Nameplate Capacity (MW)"], bins=bin_edges,
                                      labels=bin_labels, right=False, include_lowest=True)
    band_counts = df["Capacity band (MW)"].value_counts().reindex(bin_labels).fillna(0)

    fig, ax = plt.subplots(figsize=(9, 6))
    style_axes(ax)
    ax.bar(bin_labels, band_counts.values, color=AMBER, width=0.65)
    set_labels(ax, "Generating Unit Size Distribution — {}".format(STATE),
               "Nameplate capacity band (MW)", "Number of generating units")
    for x, v in zip(bin_labels, band_counts.values):
        ax.annotate("{:,.0f}".format(v), (x, v), ha="center", va="bottom",
                    fontsize=9, color="#333333", xytext=(0, 3), textcoords="offset points")
    saved_paths.append(save(fig, "unit_size_distribution.png"))

    # --- Chart 3: merit-order supply curve, colored by cost_source ---------
    merit = df[df["cost_source"] != "unpriced"].sort_values(
        "cost_per_mwh_filled", kind="mergesort").reset_index(drop=True)
    excluded = df[df["cost_source"] == "unpriced"]
    excl_n, excl_mw = len(excluded), excluded["Nameplate Capacity (MW)"].sum()
    print("   Chart 3: {:,} units on the curve, {:,} excluded (unpriced)".format(len(merit), excl_n))

    merit["x_end"] = merit["Nameplate Capacity (MW)"].cumsum()
    merit["x_start"] = merit["x_end"] - merit["Nameplate Capacity (MW)"]
    merit["color"] = merit["cost_source"].map(COST_SOURCE_COLORS)

    fig, ax = plt.subplots(figsize=(11.5, 6.5))
    style_axes(ax)
    ax.hlines(y=merit["cost_per_mwh_filled"], xmin=merit["x_start"], xmax=merit["x_end"],
              colors=merit["color"], linewidth=2.2)
    if len(merit) > 1:
        y0 = merit["cost_per_mwh_filled"].iloc[:-1].to_numpy()
        y1 = merit["cost_per_mwh_filled"].iloc[1:].to_numpy()
        vcolor = merit["color"].iloc[1:].to_numpy()
        ax.vlines(x=merit["x_end"].iloc[:-1], ymin=np.minimum(y0, y1), ymax=np.maximum(y0, y1),
                  colors=vcolor, linewidth=2.2)
    set_labels(ax, "Merit-Order Supply Curve — {}".format(STATE),
               "Cumulative capacity (MW)", "Marginal cost (US$/MWh)")
    ax.margins(x=0.01)
    ax.set_ylim(bottom=0)

    legend_handles = []
    for source in COST_SOURCE_ORDER:
        if source == "unpriced":
            continue
        cat_mw = df.loc[df["cost_source"] == source, "Nameplate Capacity (MW)"].sum()
        if cat_mw <= 0:
            continue
        pct = 100.0 * cat_mw / base_mw
        legend_handles.append(plt.Line2D([0], [0], color=COST_SOURCE_COLORS[source], linewidth=3,
                                         label="{} ({:.1f}%)".format(COST_SOURCE_LABELS[source], pct)))
    legend = ax.legend(handles=legend_handles, frameon=False, loc="upper left", fontsize=9)
    for text in legend.get_texts():
        text.set_color("#333333")
    ax.annotate("{:,} units ({:,.1f} MW, {:.1f}%) excluded — no fuel cost available".format(
                    excl_n, excl_mw, 100.0 * excl_mw / base_mw),
                xy=(0.98, 0.02), xycoords="axes fraction", ha="right", va="bottom",
                fontsize=8, color="#666666")
    saved_paths.append(save(fig, "merit_order_curve.png"))

    # --- Chart 4: cost against direct-combustion emission rate -------------
    scatter_df = df[df["cost_source"] != "unpriced"].copy()
    print("   Chart 4: {:,} priced units plotted (PLCO2RTA filled with 0 where blank)".format(len(scatter_df)))

    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    style_axes(ax)
    for source in COST_SOURCE_ORDER:
        if source == "unpriced":
            continue
        sub = scatter_df[scatter_df["cost_source"] == source]
        if sub.empty:
            continue
        ax.scatter(sub["cost_per_mwh_filled"], sub["Emission Rate filled (t CO2/MWh)"],
                   s=28, alpha=0.7, color=COST_SOURCE_COLORS[source],
                   edgecolors="white", linewidths=0.4,
                   label="{} (n={:,})".format(COST_SOURCE_LABELS[source], len(sub)))
    set_labels(ax, "Cost against Direct-Combustion Emission Rate, per Generating Unit — {}".format(STATE),
               "Variable cost (US$/MWh)", "Emission rate (t CO2/MWh)")
    legend = ax.legend(frameon=False, loc="upper right", fontsize=9)
    for text in legend.get_texts():
        text.set_color("#333333")
    saved_paths.append(save(fig, "cost_vs_emission_scatter.png"))

    # --- Chart 5: cost_source provenance, horizontal stacked bar -----------
    shares = []
    for source in COST_SOURCE_ORDER:
        cat_mw = df.loc[df["cost_source"] == source, "Nameplate Capacity (MW)"].sum()
        shares.append((source, cat_mw, 100.0 * cat_mw / base_mw))

    fig, ax = plt.subplots(figsize=(11, 4.0))
    style_axes(ax)
    ax.grid(visible=False)
    ax.set_xlim(0, 100)
    ax.set_ylim(-1.55, 1.55)

    left = 0.0
    segments = []
    for source, cat_mw, pct in shares:
        color = COST_SOURCE_COLORS[source]
        ax.barh(0, pct, left=left, height=0.55, color=color, edgecolor="white", linewidth=1.2)
        segments.append((source, pct, left, left + pct))
        left += pct

    # Decide inline-vs-leader-line by the ACTUAL rendered text width against the
    # actual segment width in pixels, not a guessed percentage cutoff -- a fixed
    # threshold (e.g. >3%) can still overflow for a short segment with a long name.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # Vertical tiers for leader-line labels, cycled in x order. Consecutive
    # leader labels differ in sign (above/below); labels two apart differ in
    # distance too, so small clustered segments (which tend to sit next to
    # each other on the right end of the bar) don't land on the same row.
    leader_tiers = [0.62, -0.62, 1.10, -1.10]
    leader_i = 0
    for source, pct, seg_left, seg_right in segments:
        center = (seg_left + seg_right) / 2.0
        label = "{}\n{:.1f}%".format(COST_SOURCE_LABELS[source], pct)
        seg_width_px = ax.transData.transform((seg_right, 0))[0] - ax.transData.transform((seg_left, 0))[0]

        trial = ax.text(center, 0, label, ha="center", va="center",
                        fontsize=8.5, fontweight="bold", color="white")
        fig.canvas.draw()
        text_width_px = trial.get_window_extent(renderer=renderer).width
        trial.remove()

        if text_width_px <= seg_width_px - 6:
            ax.text(center, 0, label, ha="center", va="center",
                    fontsize=8.5, fontweight="bold", color="white")
        else:
            y_target = leader_tiers[leader_i % len(leader_tiers)]
            leader_i += 1
            ax.annotate(label, xy=(center, 0.28 * (1 if y_target > 0 else -1)),
                        xytext=(center, y_target),
                        ha="center", va="center", fontsize=8, color="#333333",
                        arrowprops=dict(arrowstyle="-", color="#999999", linewidth=0.8))

    ax.set_yticks([])
    ax.set_xlabel("Share of fleet nameplate capacity (%)", fontsize=11, fontweight="bold", color="#333333")
    ax.set_title("Fuel Cost Data Provenance, by Fleet Capacity — {}".format(STATE),
                 fontsize=13, fontweight="bold", color="#1A1A1A", pad=12)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#B0B0B0")

    pct_map = {s: p for s, _, p in shares}
    fuel_avg_pct = pct_map["ng-primemover-avg"] + pct_map["ng-overall-avg"] + pct_map["coal-avg"]
    priced_pct = 100.0 - pct_map["unpriced"]
    note = ("{:.1f}% of fleet MW priced — {:.1f}% measured (EIA-923), {:.1f}% true zero "
            "(renewables/storage), {:.1f}% fuel-type or prime-mover average, {:.1f}% published "
            "nuclear figure, {:.1f}% unpriced and excluded from cost-based models.").format(
        priced_pct, pct_map["measured"], pct_map["zero-fuel"], fuel_avg_pct,
        pct_map["published-nuclear"], pct_map["unpriced"])
    fig.text(0.5, -0.06, note, ha="center", va="top", fontsize=8.5, color="#444444", wrap=True)
    saved_paths.append(save(fig, "cost_source_breakdown.png"))

print("STEP 3  done -- 5 PNGs written at 150 DPI\n")


# ==========================================================================
# STEP 4 -- Final confirmation
# ==========================================================================
print("STEP 4  Final confirmation")
for path in saved_paths:
    size_kb = os.path.getsize(path) / 1024.0
    print("   {:<45} {:>8.1f} KB".format(os.path.basename(path), size_kb))

if caught_warnings:
    print("   matplotlib/numpy warnings raised ({:,}):".format(len(caught_warnings)))
    for w in caught_warnings:
        print("      {}: {}".format(w.category.__name__, w.message))
else:
    print("   No matplotlib/numpy warnings were raised during chart generation.")

print("STEP 4  done")
