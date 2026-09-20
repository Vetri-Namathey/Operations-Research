"""
test_models.py

Comprehensive test suite verifying backend models, dataset loading, and analytics.
Run: python test_models.py
"""

import sys
import os
import unittest
import pandas as pd
import numpy as np

# Ensure root in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.data_loader import (
    load_tx_fleet,
    get_optimization_set,
    DEMAND_D_MWH,
    RENEWABLE_CODES
)
from backend.model1_dispatch import (
    solve_model1,
    compute_emission_frontier
)
from backend.model2_transmission import (
    solve_model2_transmission,
    haversine_distance_matrix,
    TEXAS_DEMAND_CENTERS
)
from backend.model3_goal_programming import (
    solve_model3_goal_programming
)
from backend.analytics import (
    get_fleet_kpis,
    save_all_analytical_charts,
    fleet_summary_by_fuel,
    data_quality_report
)
from backend.data_loader import standardize_fleet_frame


class TestOperationsResearchSuite(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        cls.df = load_tx_fleet()
        cls.eligible = get_optimization_set(cls.df)
        
    def test_01_dataset_loader(self):
        """Test dataset loading, column presence, and fleet capacity."""
        self.assertGreaterEqual(len(self.df), 2000, "Should load over 2,000 Texas generators")
        self.assertGreaterEqual(len(self.eligible), 1800, "Should have over 1,800 eligible units")
        
        required_cols = [
            "Plant Code", "Generator ID", "Energy Source 1", "Nameplate Capacity (MW)",
            "cost_per_mwh_filled", "emission_rate_t_per_mwh", "capacity_factor_clipped",
            "max_energy_mwh", "Latitude", "Longitude"
        ]
        for col in required_cols:
            self.assertIn(col, self.df.columns, f"Missing required column {col}")
            
        total_mw = self.df["Nameplate Capacity (MW)"].sum()
        self.assertGreater(total_mw, 170_000, f"Fleet capacity should exceed 170 GW, got {total_mw} MW")
        print(f"\n[PASS] Dataset Loader: {len(self.df):,} units, {total_mw:,.1f} MW total capacity")

    def test_02_model1_dispatch(self):
        """Test Model 1 Linear Programming Economic Dispatch."""
        res = solve_model1(
            df=self.eligible,
            demand_mwh=DEMAND_D_MWH,
            emission_cap_fraction=0.90,
            rho_floor=0.20,
            compute_ranging=True,
            n_ranging_units=3
        )
        self.assertEqual(res["status"], "Optimal", "Model 1 should solve to optimality")
        self.assertGreater(res["total_cost"], 5e9, "Total cost should exceed $5 Billion")
        self.assertGreater(res["implicit_carbon_price"], 0.0, "Shadow price of 90% emission cap should be positive")
        self.assertGreaterEqual(res["renewable_share"], 0.20, "Renewable share should satisfy 20% floor")
        self.assertEqual(len(res["ranging"]), 3, "Should compute ranging for 3 units")
        print(f"[PASS] Model 1 Dispatch: Cost=${res['total_cost']/1e9:.2f}B, CO2={res['total_emissions_tonnes']/1e6:.2f}Mt, Carbon Tax=${res['implicit_carbon_price']:.2f}/t")

    def test_03_model2_transmission(self):
        """Test Model 2 Transportation Problem & Spatial Allocation."""
        res = solve_model2_transmission(
            df=self.eligible,
            total_demand_mwh=DEMAND_D_MWH,
            tau_wheeling_rate=0.012,
            co_optimize=True
        )
        self.assertEqual(res["status"], "Optimal", "Model 2 should solve to optimality")
        self.assertGreater(res["total_flow_mwh"], 5e8, "Delivered energy should meet demand")
        self.assertEqual(len(res["city_summary"]), len(TEXAS_DEMAND_CENTERS), "Should allocate to all 7 load centers")
        self.assertGreater(res["weighted_avg_distance_km"], 50.0, "Average delivery distance should be realistic")
        print(f"[PASS] Model 2 Transmission: Flow={res['total_flow_mwh']/1e6:.1f}TWh, Wheeling=${res['total_transmission_cost']/1e6:.1f}M, Avg Dist={res['weighted_avg_distance_km']:.1f}km")

    def test_04_model3_goal_programming(self):
        """Test Model 3 Multi-Objective Goal Programming."""
        res = solve_model3_goal_programming(
            df=self.eligible,
            demand_mwh=DEMAND_D_MWH,
            cost_target_pct_of_baseline=0.95,
            emissions_target_pct_of_baseline=0.85,
            renewable_target_share=0.35,
            weight_cost=1.0,
            weight_emissions=1.0,
            weight_renewable=1.0
        )
        self.assertEqual(res["status"], "Optimal", "Model 3 should solve to optimality")
        self.assertGreaterEqual(res["penalty_objective"], 0.0, "Penalty objective should be non-negative")
        self.assertEqual(len(res["goals_summary"]), 3, "Should summarize all 3 goals")
        print(f"[PASS] Model 3 Goal Programming: Penalty={res['penalty_objective']:.6f}, Actual Cost=${res['actual_cost']/1e9:.2f}B, Actual CO2={res['actual_emissions']/1e6:.2f}Mt")

    def test_05_analytics_and_charts(self):
        """Test statistical chart generation."""
        kpis = get_fleet_kpis(self.df)
        self.assertIn("total_units", kpis)
        save_all_analytical_charts()
        
        expected_charts = [
            "installed_capacity_by_source.png",
            "unit_size_distribution.png",
            "merit_order_curve.png",
            "cost_vs_emission_scatter.png",
            "cost_source_breakdown.png"
        ]
        out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "dataset_analysis")
        for chart in expected_charts:
            chart_path = os.path.join(out_dir, chart)
            self.assertTrue(os.path.exists(chart_path), f"Chart {chart} should exist at {chart_path}")
        print(f"[PASS] Analytics & Profiling: Generated and verified all 5 publication charts")


    def test_06_simple_schema_upload_round_trip(self):
        """A simple-schema CSV (derived columns removed) must standardise back to an equivalent fleet."""
        simple = self.df[["Plant Code", "Generator ID", "Nameplate Capacity (MW)", "Energy Source 1",
                          "Latitude", "Longitude", "cost_per_mwh_filled", "emission_rate_t_per_mwh",
                          "capacity_factor_clipped"]].rename(columns={
            "cost_per_mwh_filled": "cost_per_mwh",
            "capacity_factor_clipped": "capacity_factor",
        })
        rebuilt = standardize_fleet_frame(simple)
        elig2 = get_optimization_set(rebuilt)
        self.assertEqual(len(elig2), len(self.eligible), "Same units must be eligible after round trip")
        self.assertAlmostEqual(elig2["max_energy_mwh"].sum(), self.eligible["max_energy_mwh"].sum(), places=3)
        res = solve_model1(df=elig2, demand_mwh=DEMAND_D_MWH, emission_cap_fraction=0.90, rho_floor=0.20)
        ref = solve_model1(df=self.eligible, demand_mwh=DEMAND_D_MWH, emission_cap_fraction=0.90, rho_floor=0.20)
        self.assertEqual(res["status"], "Optimal")
        self.assertAlmostEqual(res["total_cost"] / ref["total_cost"], 1.0, places=6,
                               msg="Uploaded copy of the fleet must give the same optimum")
        print(f"[PASS] Upload round trip: {len(elig2):,} eligible units, cost matches reference")

    def test_07_upload_validation(self):
        """Bad uploads must fail with a clear message instead of crashing later."""
        with self.assertRaises(ValueError) as ctx:
            standardize_fleet_frame(self.df[["Plant Code", "Generator ID"]])
        self.assertIn("Nameplate Capacity (MW)", str(ctx.exception))
        no_cost = self.df[["Plant Code", "Generator ID", "Nameplate Capacity (MW)", "Energy Source 1",
                           "Latitude", "Longitude", "emission_rate_t_per_mwh", "capacity_factor_clipped"]]
        with self.assertRaises(ValueError) as ctx2:
            standardize_fleet_frame(no_cost)
        self.assertIn("cost_per_mwh", str(ctx2.exception))
        print("[PASS] Upload validation: missing columns are reported by name")

    def test_08_statistics_helpers(self):
        """On-demand statistics tables."""
        summary = fleet_summary_by_fuel(self.df)
        self.assertAlmostEqual(summary["Capacity share (%)"].sum(), 100.0, delta=0.5)
        self.assertEqual(int(summary["Units"].sum()), len(self.df))
        quality = data_quality_report(self.df)
        unpriced_row = quality[quality["Column"].str.contains("unpriced")].iloc[0]
        self.assertEqual(int(unpriced_row["Missing"]), int((self.df["cost_source"] == "unpriced").sum()))
        print(f"[PASS] Statistics helpers: {len(summary)} fuel types summarised")


if __name__ == "__main__":
    unittest.main(verbosity=2)
