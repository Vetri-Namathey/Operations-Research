# Emission-Constrained Power Dispatch & Transmission Allocation

> **Operations Research Project (23MNG336)**  
> **Team:** Batch AIE-C, Group 13

---

## 👥 Team Members

| Name | Roll Number |
| :--- | :--- |
| **K S Venkatram** | `CB.SC.U4AIE23236` |
| **Sanggit Saaran K C S** | `CB.SC.U4AIE23247` |
| **Vishal Seshadri B** | `CB.SC.U4AIE23260` |
| **Surya HA** | `CB.SC.U4AIE23267` |

---

## 📌 Project Overview

An Operations Research framework applied to the Texas power generation fleet (2,169 generators, 178,542 MW capacity). The system merges federal energy data from **U.S. EIA (Form 860 & 923)** and **EPA (eGRID)** to model optimal economic dispatch, power transmission allocation, and multi-objective trade-offs under carbon emission constraints.

### Core Models
1. **Model 1 — Emission-Constrained Economic Dispatch (LP):** Minimizes total generation cost subject to statewide demand, generator capacity, renewable generation quotas, and carbon emission ceilings. Solved using PuLP and the CBC solver to extract shadow prices (implicit carbon price).
2. **Model 2 — Transmission Allocation (Transportation Problem):** Minimizes power wheeling and transmission costs from generators to major Texas demand centers based on Great-Circle Haversine distances.
3. **Model 3 — Multi-Objective Goal Programming:** Resolves trade-offs across conflicting cost, emissions, and renewable targets when strict constraints cause infeasibility.

---

## 📈 Key Findings (Model 1 Dispatch)

| Metric | Baseline (Uncapped) | Emission-Constrained (90% Cap) | Change |
| :--- | :--- | :--- | :--- |
| **Total System Cost** | $5.70 B | **$5.92 B** | +$218.9 M (+3.8%) |
| **Fleet Carbon Emissions** | 157.62 Mt $\text{CO}_2$ | **141.86 Mt $\text{CO}_2$** | -15.76 Mt (-10.0%) |
| **Renewable Penetration** | 32.25% | **32.25%** | Exceeds 20% floor |
| **Implicit Carbon Tax ($-\pi_E$)** | $0.00 / t | **$17.78 / t $\text{CO}_2$** | Dual shadow price |
| **System Marginal Cost ($\pi_D$)** | $25.11 / MWh | **$43.15 / MWh** | Marginal cost of load |

---

## 📁 Repository Structure

```
.
├── .gitignore                     # Git ignore rules
├── README.md                      # Project documentation
├── audit_data.py                  # Data audit and integrity check script
├── build_charts.py                # Generates dataset profiling charts into results/
├── model1_dispatch.py             # Linear programming economic dispatch solver
├── Datasets/                      # Raw EIA-860, EIA-923, and eGRID Excel workbooks
└── results/
    └── dataset_analysis/          # Output profiling charts (PNG)
```

---

## 🚀 Quick Start

### Installation
```bash
pip install pandas numpy matplotlib openpyxl pulp
```

### Execution
```bash
# 1. Audit dataset merges and cost coverage
python audit_data.py

# 2. Generate exploratory analysis charts
python build_charts.py

# 3. Run economic dispatch optimization (Model 1)
python model1_dispatch.py
```
