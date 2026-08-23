# Emission-Constrained Power Dispatch and Transmission Allocation Using Linear and Goal Programming

> **23MNG336 — Operations Research | Mid-Project Review**  
> **Academic Year:** 2025–2026 | **Batch:** AIE-C | **Group Number:** 13  
> **Presentation Date:** 20-08-2026

---

## 👥 Project Team

| Name | Roll Number | Role / Contribution |
| :--- | :--- | :--- |
| **K S Venkatram** | `CB.SC.U4AIE23236` | LP Formulation, PuLP Solver Pipeline & Dual Extraction |
| **Sanggit Saaran K C S** | `CB.SC.U4AIE23247` | Data Harmonization Pipeline (EIA-860, EIA-923, eGRID) & Audit |
| **Vishal Seshadri B** | `CB.SC.U4AIE23260` | Transportation Matrix Formulation & Haversine Distance Pipeline |
| **Surya HA** | `CB.SC.U4AIE23267` | Goal Programming Multi-Criteria Formulation & Streamlit Dashboard |

---

## 📌 Executive Summary & Motivation

The state of Texas operates the largest independent electrical grid in the United States, balancing massive industrial and residential demand against ambitious decarbonization mandates and volatile renewable availability. While federal agencies regularly publish extensive registries of power generating assets, there remains a fundamental disconnect between **descriptive reporting** and **prescriptive optimization**.

This project establishes an end-to-end Operations Research framework applied to the **entire operable generator fleet of Texas (2,169 generators; 178,542 MW capacity)**. We integrate survey datasets from the **U.S. Energy Information Administration (EIA)** and **Environmental Protection Agency (EPA)** to formulate and solve:

1. **Model 1: Emission-Constrained Economic Dispatch** (*Linear Programming*) — Minimizing annual fleet-wide generation cost while strictly enforcing regional electricity demand, plant capacity limits, renewable generation quotas, and direct combustion carbon ceilings. Dual variables are extracted to quantify the **implicit carbon price** ($\$/\text{tonne }\text{CO}_2$).
2. **Model 2: Plant-to-Demand-Centre Allocation** (*Transportation Problem*) — Minimizing power transmission losses and wheeling tariffs across the Texas grid using Great-Circle Haversine distance matrices connecting generator coordinates $(\phi_i, \lambda_i)$ to major metropolitan demand centers.
3. **Model 3: Multi-Objective Goal Programming** (*Preemptive / Weighted Deviations*) — Reconciling conflicting goals across economic cost, environmental emissions, and renewable penetration when rigid linear programming boundaries risk infeasibility.

---

## 🔍 Key Gaps Addressed

```
┌───────────────────────────────────────────────┐      ┌───────────────────────────────────────────────┐
│              Current Industry State           │      │              Our Proposed OR Pipeline         │
├───────────────────────────────────────────────┤      ├───────────────────────────────────────────────┤
│ 1. Inventories published, optimization not    │ ───► │ Prescriptive mathematical models (LP / TP / GP│
│ 2. Descriptive dashboards without solvers     │ ───► │ Integrated PuLP + CBC optimization engine     │
│ 3. Cost of emission caps unquantified         │ ───► │ Dual shadow price extraction for carbon tax   │
│ 4. Generation and transmission decoupled      │ ───► │ Coupled dispatch and Haversine transportation │
│ 5. Rigid constraints causing infeasibility    │ ───► │ Weighted Goal Programming trade-off analysis  │
└───────────────────────────────────────────────┘      └───────────────────────────────────────────────┘
```

---

## 🗄️ Dataset Architecture & Data Provenance Pipeline

The optimization pipeline integrates four federal datasets across plant- and generator-level identifiers (`Plant Code` / `ORISPL` / `Generator ID`):

```
                        ┌──────────────────────────────────────────┐
                        │   U.S. EIA Form 860 (2024 Schedule 2)    │
                        │   Plant Coordinates (Latitude/Longitude) │
                        └────────────────────┬─────────────────────┘
                                             │ [Plant Code]
                        ┌────────────────────▼─────────────────────┐
                        │  U.S. EIA Form 860 (2024 Schedule 3.1)   │
                        │  Operable Fleet, Capacity, Prime Mover   │
                        └────────────────────┬─────────────────────┘
                                             │ [Plant Code + Gen ID]
                        ┌────────────────────▼─────────────────────┐
                        │     U.S. EPA eGRID2023 (PLNT23 File)     │
                        │     CO2 Emission Rate (PLCO2RTA), CF     │
                        └────────────────────┬─────────────────────┘
                                             │ [Plant Code + Fuel Code]
                        ┌────────────────────▼─────────────────────┐
                        │    U.S. EIA Form 923 (2024 Pages 1 & 5)  │
                        │    Net Gen, Fuel Heat Rate & Unit Cost   │
                        └──────────────────────────────────────────┘
```

### 1. Primary Sources
* **U.S. EIA Form 860 (2024)**: Schedule 2 (`Plant`) provides geolocations; Schedule 3.1 (`Operable`) defines generator index set $i \in I$, nameplate capacity $\text{Cap}_i$, prime mover, and primary energy source.
* **U.S. EIA Form 923 (2024)**: Page 1 supplies annual net generation and total fuel consumption (MMBtu) to derive unit heat rate. Page 5 supplies delivered fuel receipts and cost ($\text{cents}/\text{MMBtu}$).
* **U.S. EPA eGRID (2023 Rev 2)**: `PLNT23` sheet supplies direct combustion emission rate $e_i$ in $\text{lb}/\text{MWh}$ (converted to metric tonnes/MWh: $\div 2204.62$) and historical capacity factor $\text{CF}_i$.

### 2. Variable Cost Derivation & Imputation Taxonomy
Variable operating cost $c_i$ ($\$/\text{MWh}$) is rigorously derived from empirical physical parameters:
$$\text{Heat Rate}_i = \frac{\text{Total Fuel Consumption}_i \text{ [MMBtu]}}{\text{Net Generation}_i \text{ [MWh]}}$$
$$c_i = \left(\text{Weighted Delivered Fuel Cost}_i \left[\frac{\$}{\text{MMBtu}}\right]\right) \times \text{Heat Rate}_i \left[\frac{\text{MMBtu}}{\text{MWh}}\right]$$

To eliminate arbitrary synthetic assumptions where EIA-923 costs are redacted or exempt, an audited hierarchical provenance pipeline was implemented:

| Cost Provenance Category | Criteria / Applied Rules | Texas Fleet Capacity Share |
| :--- | :--- | :--- |
| **`measured`** | Directly matched with EIA-923 delivered purchase receipts | **16.2%** (183 units / 29,004 MW) |
| **`zero-fuel`** | Wind (`WND`), Solar (`SUN`), Hydro (`WAT`), Battery Storage (`MWH`) — exact zero marginal cost | **41.1%** (601 units / 73,462 MW) |
| **`published-nuclear`** | Standard benchmark operating cost applied to nuclear fleet ($7.00/MWh) | **2.9%** (4 units / 5,139 MW) |
| **`ng-primemover-avg`** | Natural Gas generator priced via average of $\ge 5$ peer plants sharing identical Prime Mover | **31.2%** (451 units / 55,668 MW) |
| **`ng-overall-avg`** | Natural Gas generator priced via statewide natural gas fleet average | **1.8%** (592 units / 3,203 MW) |
| **`coal-avg`** | Coal generators (`SUB`, `LIG`, `BIT`) priced via statewide coal receipts | **6.0%** (15 units / 10,741 MW) |
| **`unpriced`** | Unmatched / decommissioned units excluded from cost-based dispatch | **0.7%** (323 units / 1,326 MW) |
| **TOTAL PRICED** | **Audited and eligible for optimization** | **99.3% of Texas Nameplate Capacity** |

---

## 📊 Dataset Analysis & Fleet Profiling

All statistical charts are automatically generated from the harmonized data pipeline and stored in [`results/dataset_analysis/`](./results/dataset_analysis/).

### 1. Installed Capacity by Energy Source
Natural gas comprises the foundational thermal backbone of the Texas grid (~88 GW across combined cycle, gas turbine, and steam units). Wind (~46 GW) and Solar (~27 GW) form the zero-marginal-cost renewable base.

![Installed Capacity by Source](./results/dataset_analysis/installed_capacity_by_source.png)

---

### 2. Unit Size Distribution (Long-Tail Structure)
The generator size distribution reveals extreme skewness: nearly half of all operating units (1,051 out of 2,169) are under 10 MW, while a concentrated core of large thermal, nuclear, and utility-scale renewable plants delivers the vast majority of capacity.

![Unit Size Distribution](./results/dataset_analysis/unit_size_distribution.png)

---

### 3. Texas Fleet Merit Order Curve
The merit order curve ranks generators in ascending order of variable operating cost $c_i$. The curve remains relatively flat across the first 150 GW (renewables at $\$0/\text{MWh}$, nuclear at $\$7/\text{MWh}$, and efficient combined-cycle gas at $\$15\text{--}\$30/\text{MWh}$), before escalating sharply beyond 170 GW due to low-efficiency gas peakers and older thermal units.

![Merit Order Curve](./results/dataset_analysis/merit_order_curve.png)

---

### 4. Cost vs. Direct-Combustion Emission Rate Frontier
The cost-emission frontier illustrates the structural trade-off: zero-emission technologies (wind, solar) cluster at the origin, while high-efficiency gas assets occupy the mid-cost/moderate-emission quadrant, and legacy coal/lignite assets exhibit both higher emissions and higher operating costs.

![Cost vs Emission Scatter](./results/dataset_analysis/cost_vs_emission_scatter.png)

---

### 5. Fuel Cost Data Provenance Breakdown
A complete breakdown of data provenance confirming that over 99% of total fleet megawatts are priced through measured receipts, physical zero-fuel properties, or statistically robust peer-group averages.

![Cost Source Breakdown](./results/dataset_analysis/cost_source_breakdown.png)

---

## 📐 Mathematical Optimization Formulations

### Model 1: Emission-Constrained Economic Dispatch (Linear Programming)

#### Indices and Sets
* $i \in I$: Set of operable generating units with verified cost data ($|I| = 1,838$).
* $R \subseteq I$: Subset of zero-emission renewable generating units ($R = \{i \in I \mid \text{Fuel}_i \in \{\text{WND}, \text{SUN}, \text{WAT}, \text{GEO}\}\}$).

#### Parameters
* $c_i$: Variable operating and fuel cost of generator $i$ ($\$/\text{MWh}$).
* $\text{Cap}_i$: Nameplate generation capacity of unit $i$ ($\text{MW}$).
* $\text{CF}_i$: Annual capacity factor of unit $i$ (dimensionless, $\in [0, 1]$).
* $e_i$: Direct combustion carbon dioxide emission intensity of unit $i$ ($\text{tonnes }\text{CO}_2/\text{MWh}$).
* $D$: Annual state electrical energy demand ($D = 505,431,317\text{ MWh}$, derived from EIA Texas retail sales).
* $E$: Statewide fleet annual carbon emission ceiling ($\text{tonnes }\text{CO}_2$).
* $\rho$: Minimum mandatory renewable generation share ($\rho \in [0, 1]$, default $20\%$).

#### Decision Variables
* $x_i \ge 0$: Dispatched annual electrical generation from unit $i$ ($\text{MWh}$).

#### Formulation
$$\min_{x} \quad Z = \sum_{i \in I} c_i x_i$$

$$\text{Subject to:}$$

$$\sum_{i \in I} x_i \ge D \quad [\text{System Demand Constraint, dual: } \pi_D \ge 0]$$

$$x_i \le \text{Cap}_i \cdot \text{CF}_i \cdot 8760 \quad \forall i \in I \quad [\text{Unit Generation Upper Bound}]$$

$$\sum_{i \in I} e_i x_i \le E \quad [\text{Fleet Carbon Emission Cap, dual: } \pi_E \le 0]$$

$$\sum_{i \in R} x_i \ge \rho \sum_{i \in I} x_i \quad [\text{Renewable Floor Constraint, dual: } \pi_R \ge 0]$$

$$x_i \ge 0 \quad \forall i \in I \quad [\text{Non-negativity}]$$

#### Economic Interpretation of Duals (Shadow Prices)
* **Implicit Carbon Price ($-\pi_E$):** For a $\le$ emission cap in cost minimization, CBC solver reports $\pi_E \le 0$. The marginal cost to the system of tightening the carbon ceiling by 1 tonne is:
  $$\text{Implicit Carbon Price} = -\pi_E = -\frac{\partial Z^*}{\partial E} \quad \left[\frac{\$}{\text{tonne }\text{CO}_2}\right]$$
* **System Marginal Energy Cost ($\pi_D$):** Marginal cost of serving an additional megawatt-hour of system demand:
  $$\text{System Marginal Cost} = \pi_D = \frac{\partial Z^*}{\partial D} \quad \left[\frac{\$}{\text{MWh}}\right]$$

---

### Model 2: Plant-to-Demand-Centre Allocation (Transportation Problem)

#### Sets and Parameters
* $i \in I$: Generating plants with coordinates $(\phi_i, \lambda_i)$ and available generation supply $S_i = x_i^*$.
* $j \in J$: Metropolitan load centers (Houston, Dallas-Fort Worth, San Antonio, Austin, El Paso, Lubbock, Corpus Christi, Midland-Odessa) with load demands $D_j$.
* $d_{ij}$: Great-Circle Haversine distance between plant $i$ and city $j$:
  $$d_{ij} = 2 R_{\text{earth}} \arcsin \left( \sqrt{\sin^2\left(\frac{\Delta \phi}{2}\right) + \cos \phi_i \cos \phi_j \sin^2\left(\frac{\Delta \lambda}{2}\right)} \right)$$
* $\tau$: Transmission loss and wheeling tariff per megawatt-hour per kilometer ($\$/\text{MWh}\cdot\text{km}$).

#### Decision Variables
* $x_{ij} \ge 0$: Electricity transferred from plant $i$ to demand center $j$ ($\text{MWh}$).

#### Formulation
$$\min_{x} \quad W = \sum_{i \in I} \sum_{j \in J} \tau \cdot d_{ij} \cdot x_{ij}$$

$$\text{Subject to:}$$

$$\sum_{j \in J} x_{ij} \le S_i \quad \forall i \in I \quad [\text{Plant Supply Limit}]$$

$$\sum_{i \in I} x_{ij} \ge D_j \quad \forall j \in J \quad [\text{Regional Demand Satisfaction}]$$

$$x_{ij} \ge 0 \quad \forall i \in I, \; j \in J$$

---

### Model 3: Multi-Objective Goal Programming (Trade-off Reconciliation)

When policy parameters (e.g., aggressive emission caps and high renewable penetration targets) render the standard linear program infeasible, Goal Programming determines the optimal compromise under assigned policy priority weights $w_1, w_2, w_3$.

#### Formulation
$$\min_{x, d^+, d^-} \quad P = w_1 d_1^+ + w_2 d_2^+ + w_3 d_3^-$$

$$\text{Subject to:}$$

$$\sum_{i \in I} c_i x_i - d_1^+ + d_1^- = T_C \quad [\text{Cost Target } T_C]$$

$$\sum_{i \in I} e_i x_i - d_2^+ + d_2^- = T_E \quad [\text{Emission Ceiling Target } T_E]$$

$$\sum_{i \in R} x_i - d_3^+ + d_3^- = T_R \quad [\text{Renewable Target } T_R]$$

$$\sum_{i \in I} x_i \ge D \quad [\text{Demand Satisfaction}]$$

$$x_i \le \text{Cap}_i \cdot \text{CF}_i \cdot 8760 \quad \forall i \in I$$

$$d_1^+, d_1^-, d_2^+, d_2^-, d_3^+, d_3^- \ge 0, \quad x_i \ge 0$$

---

## 📈 Optimization Results & Empirical Findings (Model 1)

Solving the Texas fleet Linear Program with CBC yielded the following optimal equilibrium:

| Metric | Uncapped Baseline | Emission-Constrained (90% Cap) | Delta / Impact |
| :--- | :--- | :--- | :--- |
| **System Demand ($D$)** | $505,431,317\text{ MWh}$ | $505,431,317\text{ MWh}$ | $100\%$ Met |
| **Total System Cost ($Z^*$)** | **$\$5,699,322,156$** | **$\$5,918,235,614$** | $+3.84\%$ ($+\$218.9\text{M}$) |
| **Fleet Carbon Emissions** | $157,621,803\text{ t }\text{CO}_2$ | **$141,859,623\text{ t }\text{CO}_2$** | **$-10.00\%$ ($-15.76\text{M t}$) |
| **Renewable Penetration** | $32.25\%$ | $32.25\%$ | Above $20\%$ floor |
| **Implicit Carbon Tax ($-\pi_E$)** | $\$0.00/\text{t }\text{CO}_2$ | **$\$17.7807/\text{t }\text{CO}_2$** | Dual shadow price |
| **System Marginal Cost ($\pi_D$)** | $\$25.11/\text{MWh}$ | **$\$43.1494/\text{MWh}$** | Marginal cost of demand |
| **Binding Generating Units** | $1,024$ units | $1,016$ units at max capacity | High asset utilization |

### Cost-Coefficient Sensitivity & Allowable Ranges
For key baseload and nuclear units (Comanche Peak and South Texas Project), sensitivity analysis indicates that operating costs could rise from $\$7.00/\text{MWh}$ up to $\$43.15/\text{MWh}$ before altering the optimal dispatch schedule.

---

## 📁 Repository Structure

```
.
├── .gitignore                     # Git exclusion rules for environments and temporary files
├── README.md                      # Comprehensive project documentation
├── Operations Research (1).pptx   # Mid-Project presentation slide deck
├── audit_data.py                  # Complete data integrity, health & provenance auditing script
├── build_charts.py                # Visual profiling engine generating publication-grade figures
├── model1_dispatch.py             # Linear Program dispatch model with PuLP solver & sensitivity analysis
├── Datasets/                      # Primary federal energy data workbooks
│   ├── EIA923_Schedules_2_3_4_5_M_12_2024_Final.xlsx
│   ├── egrid2023_data_rev2.xlsx
│   └── eia8602024/
│       ├── 2___Plant_Y2024.xlsx
│       └── 3_1_Generator_Y2024.xlsx
└── results/
    └── dataset_analysis/          # Output directory for dataset profiling figures
        ├── cost_source_breakdown.png
        ├── cost_vs_emission_scatter.png
        ├── installed_capacity_by_source.png
        ├── merit_order_curve.png
        └── unit_size_distribution.png
```

---

## 🚀 Installation & Reproduction Guide

### 1. Prerequisites
Ensure you have Python 3.10+ installed.

### 2. Environment Setup & Dependencies
```bash
# Clone the repository (replace with your repository link)
git clone <YOUR_REPO_URL>
cd <REPO_FOLDER>

# Create and activate a virtual environment
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

# Install required packages
pip install pandas numpy matplotlib openpyxl pulp
```

### 3. Running Data Audit
To verify dataset merges, schema health, key dtypes, and cost-coverage:
```bash
python audit_data.py
```

### 4. Generating Dataset Profiling Charts
To regenerate all 5 visual charts into `results/dataset_analysis/`:
```bash
python build_charts.py
```

### 5. Solving Economic Dispatch (Model 1)
To execute the Linear Program, compute dual shadow prices, and run sensitivity analysis:
```bash
python model1_dispatch.py
```

---

## 📚 References & Official Sources

1. **U.S. Energy Information Administration (EIA):** Form EIA-860 *Annual Electric Generator Report* (2024). [https://www.eia.gov/electricity/data/eia860/](https://www.eia.gov/electricity/data/eia860/)
2. **U.S. Energy Information Administration (EIA):** Form EIA-923 *Power Plant Operations Report* (2024). [https://www.eia.gov/electricity/data/eia923/](https://www.eia.gov/electricity/data/eia923/)
3. **U.S. Environmental Protection Agency (EPA):** Emissions & Generation Resource Integrated Database (*eGRID2023 Rev 2*). [https://www.epa.gov/egrid](https://www.epa.gov/egrid)
4. **Electric Reliability Council of Texas (ERCOT):** Long-Term System Assessment & Operational Statistics.
5. **PuLP Documentation:** Optimization with PuLP and the COIN-OR Branch and Cut (CBC) Solver.
