# Texas Electric Fleet: Emission-Constrained Power Dispatch & Spatial Transmission Allocation

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/PuLP_COIN--OR-0A66C2?style=for-the-badge&logo=codepen&logoColor=white" alt="PuLP" />
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=plotly&logoColor=white" alt="Matplotlib" />
  <img src="https://img.shields.io/badge/EPA_eGRID-005EA2?style=for-the-badge&logo=usps&logoColor=white" alt="EPA" />
  <img src="https://img.shields.io/badge/U.S._EIA-003366?style=for-the-badge&logo=databricks&logoColor=white" alt="EIA" />
</p>

---

## 📌 Executive Summary & Ideation

Public energy dashboards publish extensive registries of power plants and annual generation totals, but they describe **what exists** rather than prescribe **how the grid should be optimally operated** under environmental constraints. Furthermore:
1. **The economic cost of carbon limits is rarely quantified**: Emission ceilings are often treated as rigid policy targets without extracting the **implicit carbon price** they impose on the power system.
2. **Generation dispatch and transmission delivery are solved in isolation**: Renewable resources (wind and solar) are concentrated in West Texas, while major electricity demand centers (Houston, Dallas-Fort Worth, Austin, San Antonio) are hundreds of kilometers away.
3. **Rigid environmental constraints risk grid infeasibility**: When strict decarbonization mandates conflict with baseload capacity requirements, traditional optimization fails without a multi-criteria compromise mechanism.

This project delivers an end-to-end **Operations Research framework** applied to the entire **Texas power generation fleet (2,169 generators, 178,542 MW capacity)**. It ingests federal energy databases (**U.S. EIA Form 860 & 923** and **EPA eGRID**) to co-optimize economic generation dispatch, spatial power transmission allocation, and multi-objective goal programming.

---

## 🏗️ System Architecture & Data Flow

```mermaid
flowchart TD
    subgraph Data Integration Layer
        E860[U.S. EIA-860<br/>Plant Coordinates & Unit Capacities] --> DL[backend/data_loader.py]
        E923[U.S. EIA-923<br/>Heat Rates & Fuel Receipts] --> DL
        EGRID[EPA eGRID<br/>CO2 Emission Intensities] --> DL
        DL --> CSV[(Datasets/processed_tx_fleet.csv<br/>2,169 Texas Units)]
    end

    subgraph Operations Research Engine
        CSV --> M1[Model 1: Economic Dispatch<br/>Least-cost LP with Emission Cap & Renewable Floor]
        CSV --> M2[Model 2: Spatial Transmission<br/>Transportation LP & Haversine Distance Matrix]
        CSV --> M3[Model 3: Goal Programming<br/>Multi-Objective Compromise & Trade-Offs]
    end

    subgraph Analytics & Interactive Dashboard
        M1 --> EXP[Batch Experiment Pipeline<br/>run_experiments.py]
        M2 --> EXP
        M3 --> EXP
        EXP --> RES[results/<br/>5 Analytical Subdirectories]
        M1 --> APP[Interactive Web Application<br/>frontend/app.py]
        M2 --> APP
        M3 --> APP
    end
```

---

## 🎯 Optimization Framework Overview

### 1. Emission-Constrained Economic Dispatch (LP)
- Schedules generation across all 2,169 units to minimize total statewide variable production cost.
- Guarantees satisfaction of **505.4 TWh annual demand**, respects generator capacity factors, enforces a minimum renewable quota ($\rho \ge 20\%$), and caps statewide carbon emissions.
- **Duality & Sensitivity**: Extracts dual shadow prices to determine:
  - **Implicit Carbon Tax ($-\pi_E$)**: The marginal system cost per tonne of CO₂ reduction.
  - **System Marginal Cost of Load ($\pi_D$)**: The marginal electricity production price per MWh.
  - **Cost-Coefficient Ranging**: Calculates allowable cost perturbations before the optimal dispatch basis changes.

### 2. Spatial Power Transmission & Locational Allocation (Transportation LP)
- Allocates bulk power flow from generator coordinates to the 7 primary Texas metropolitan load centers: **Houston Metro**, **Dallas-Fort Worth**, **San Antonio**, **Austin Metro**, **El Paso / West TX**, **Corpus Christi**, and **Lubbock / Panhandle**.
- Computes pairwise Great-Circle Haversine distances to optimize transmission wheeling costs.
- Calculates **Locational Marginal Prices (LMPs)** at each demand center, quantifying transmission congestion rents and spatial price dispersion between generation hubs and load centers.

### 3. Multi-Objective Goal Programming
- Provides a mathematical compromise framework when policymakers impose ambitious targets (e.g. 20% cost cut, 30% emissions reduction, 35% renewable penetration) that exceed physical feasibility in a standard LP.
- Minimizes weighted, normalized deviational penalties to find the optimal Pareto compromise across conflicting financial and environmental goals.

---

## 📈 Key Empirical Results & Policy Findings

### Comparative Policy Synthesis (Texas Fleet)

| Policy Regime | Total System Cost | Cost Impact | Fleet Emissions | Emission Cut | Renewable Penetration | Implicit Carbon Price | System Marginal Cost |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Uncapped Least-Cost Baseline** | **$5.70 Billion** | Baseline | **157.27 Mt $\text{CO}_2$** | 0.0% | 32.25% | $0.00 / t $\text{CO}_2$ | ≈ $25–32 / MWh (degenerate LP) |
| **2. Moderate Cap (90% Ceiling)** | **$5.92 Billion** | +$224.6 M (+3.9%) | **141.54 Mt $\text{CO}_2$** | -10.0% | 32.25% | **$17.78 / t $\text{CO}_2$** | **$43.15 / MWh** |
| **3. Aggressive Cap (80% Ceiling)** | **$6.41 Billion** | +$708.7 M (+12.4%) | **125.81 Mt $\text{CO}_2$** | -20.0% | 32.25% | **$286.13 / t $\text{CO}_2$** | **$314.18 / MWh** |
| **4. Spatial Transmission Co-Optimization** | **$6.71 Billion** | +$991.8 M (Wheeling) | 141.54 Mt $\text{CO}_2$ | -10.0% | 32.25% | — | Avg distance: **163.5 km** |
| **5. Multi-Objective Goal Compromise** | **$6.08 Billion** | +$383.8 M (+6.7%) | **133.68 Mt $\text{CO}_2$** | -15.0% | **32.25%** | Penalty: **0.0673** | Emission goal met, cost goal missed, 35% renewable goal unreachable (fleet max 32.25%) |

### Strategic Insights
- **Carbon Abatement Cost Curve**: Achieving a 10% emission reduction requires an implicit carbon price of **$17.78 / t CO₂**, which steepens to **$286.13 / t CO₂** at a 20% cap, which is almost the fleet's feasibility limit (about 125.8 Mt), as inefficient peaking units are pushed offline.
- **Renewable Baseline Floor**: Existing Texas wind and solar assets supply **32.25%** of statewide demand at near-zero variable cost, naturally exceeding the 20% renewable floor.
- **Locational Marginal Price (LMP) Dispersion**: Transmission distance adds an average **163.5 km** wheeling penalty, creating distinct regional power costs between West Texas renewable clusters and coastal consumption hubs.

---

## 📁 Repository Structure

```
.
├── backend/
│   ├── data_loader.py                  # 4-way merge & caching pipeline
│   ├── model1_dispatch.py              # LP Economic Dispatch & sensitivity solver
│   ├── model2_transmission.py          # Transportation Problem & Haversine matrix
│   ├── model3_goal_programming.py      # Multi-Objective Goal Programming
│   ├── analytics.py                    # Fleet profiling & Matplotlib charts
│   └── run_experiments.py              # Batch solver for all models
├── frontend/
│   ├── app.py                          # Streamlit multi-tab web dashboard
│   ├── components.py                   # Reusable UI widgets & cards
│   └── styles.css                      # Executive dashboard styling tokens
├── Datasets/
│   ├── processed_tx_fleet.csv          # Cached master dataset (2,169 generators)
│   ├── eia8602024/                     # Raw U.S. EIA-860 workbooks
│   ├── egrid2023_data_rev2.xlsx        # Raw EPA eGRID workbook
│   └── EIA923_..._Final.xlsx           # Raw U.S. EIA-923 workbook
├── results/
│   ├── dataset_analysis/               # Fleet profiling charts & KPI summaries (PNG/CSV)
│   ├── model1_dispatch/                # Model 1 solution, fuel mix, ranging CSVs
│   ├── model2_transmission/            # Model 2 deliveries, LMPs, flow matrix CSVs
│   ├── model3_goal_programming/        # Model 3 goal achievement & penalties CSVs
│   └── policy_comparison/              # Emission frontier & policy matrix CSVs
├── app.py                              # Main application entry point
├── run_experiments.py                  # Master batch solver runner
├── test_models.py                      # Automated test suite
└── .gitignore                          # Clean repository tracking rules
```

---

## 🚀 Quick Start & Execution

### 1. Installation
```bash
pip install -r requirements.txt
# or: pip install pandas numpy matplotlib openpyxl "pulp<3" streamlit scipy
```

### 2. Launch the Interactive Web Dashboard
```bash
streamlit run app.py
```
*Opens the web dashboard locally at `http://localhost:8501`. (`streamlit run frontend/app.py` is equivalent.)*

### 3. Run All Batch Models & Save Results
```bash
python run_experiments.py
```
*Solves all optimization models, computes the sensitivity frontiers, and saves all CSV tables and PNG charts into `results/`.*

### 4. Run Automated Test Suite
```bash
python test_models.py
```
*8 tests (~20 s): data integrity, all 3 solvers, analytics, the CSV-upload standardiser and the statistics helpers.*

---

## 🖥️ Using the Dashboard

| Step | Where | What you do |
| :--- | :--- | :--- |
| **Load data** | Sidebar → *Dataset Source* | Use the built-in Texas fleet, or upload your own generator CSV. A template can be downloaded from the sidebar. |
| **Generate statistics** | Tab 1 | Tick the analyses you want (fuel summary, descriptive statistics, data-quality report, five charts) and press **Generate statistics**. |
| **Optimisation 1** | Tab 2 | Set demand, emission cap (% of uncapped baseline) and renewable floor, then **Solve**. Returns cost, emissions, carbon price, system marginal cost and cost-coefficient ranging. |
| **Optimisation 2** | Tab 3 | Set the wheeling rate and mode, then **Solve** (uses Model 1's demand, renewable floor and emission cap, so run Model 1 first). Returns deliveries, corridors and locational marginal prices. |
| **Optimisation 3** | Tab 4 | Set aspiration targets and priority weights, then **Solve** the goal program. |
| **Compare / export** | Tab 5 | Emission-cap frontier, side-by-side comparison of the models solved this session, CSV downloads. |

Uploading a different dataset clears all previously solved results.

### Input data format (CSV upload)

Either the full processed schema (`Datasets/processed_tx_fleet.csv`) **or** this simple schema:

| Column | Meaning |
| :--- | :--- |
| `Plant Code`, `Generator ID` | Identifiers |
| `Nameplate Capacity (MW)` | Rated capacity |
| `Energy Source 1` | EIA fuel code (`NG`, `SUB`, `LIG`, `NUC`, `WND`, `SUN`, `WAT`, ...) |
| `Latitude`, `Longitude` | Plant location (used by Model 2) |
| `cost_per_mwh` | Variable cost, $/MWh (blank = unpriced, excluded from optimisation) |
| `emission_rate_t_per_mwh` | t CO2 per MWh (blank = 0) |
| `capacity_factor` | 0-1 (values outside are clipped) |

Derived automatically when absent: `cost_per_mwh_filled`, `cost_source`, `capacity_factor_clipped`, `is_renewable`, `max_energy_mwh`, `Prime Mover`.
Demand, emission cap and renewable floor are chosen in the UI; the demand default is Texas 2024 retail sales (505.4 TWh), so an uploaded fleet that cannot supply the chosen demand returns a clear *Infeasible* message.
