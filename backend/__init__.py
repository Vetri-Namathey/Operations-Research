"""
backend package initialization
"""

from backend.data_loader import (
    load_tx_fleet,
    get_optimization_set,
    DEMAND_D_MWH,
    RENEWABLE_CODES,
    LB_PER_TONNE,
    HOURS_PER_YEAR
)

from backend.model1_dispatch import (
    solve_model1,
    compute_emission_frontier
)

from backend.model2_transmission import (
    solve_model2_transmission,
    TEXAS_DEMAND_CENTERS,
    haversine_distance_matrix
)

from backend.model3_goal_programming import (
    solve_model3_goal_programming
)

from backend.analytics import (
    get_fleet_kpis,
    plot_installed_capacity_by_source,
    plot_unit_size_distribution,
    plot_merit_order_curve,
    plot_cost_vs_emissions,
    plot_cost_source_breakdown,
    save_all_analytical_charts
)
