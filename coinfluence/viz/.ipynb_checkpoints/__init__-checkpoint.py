"""Figures de diagnostic et de résultats.

Trois familles :

``truth``
    vérité terrain et mécanisme de biais — à regarder avant d'estimer ;
``diagnostics``
    ce qu'une méthode fait sur un tirage unique ;
``results``
    courbes agrégées, une par question de recherche ;
``session``
    :func:`run_diagnostics`, qui produit tout en un appel.

Matplotlib n'est pas nécessaire pour faire tourner une campagne : ce
sous-paquet ne s'importe qu'à la demande.
"""

from .truth import (
    CO_TREATMENT_COLORS, plot_truth, plot_densities, plot_population,
    plot_zone_counts, plot_response_rate,
)
from .diagnostics import (
    plot_strip, plot_local_estimators_vs_truth, plot_comodl_structure,
    plot_partition_diagnostic, plot_discretization_diagnostic,
    plot_grouping_diagnostic, plot_dr_weights, plot_true_sign_structure,
)
from .results import (
    plot_rmse, plot_detection, plot_local_sign_error, plot_local_rmse,
    plot_coverage, plot_bias_distribution, plot_local_error_distribution,
    plot_vs_sample_size, plot_recovery, plot_recovery_sweep,

)
from .session import run_diagnostics

__all__ = [
    "CO_TREATMENT_COLORS", "plot_truth", "plot_densities", "plot_population",
    "plot_zone_counts", "plot_response_rate",
    "plot_strip", "plot_local_estimators_vs_truth", "plot_comodl_structure",
    "plot_partition_diagnostic", "plot_discretization_diagnostic",
    "plot_grouping_diagnostic", "plot_dr_weights", "plot_true_sign_structure",
    "plot_rmse", "plot_detection", "plot_local_sign_error", "plot_local_rmse",
    "plot_coverage", "plot_bias_distribution", "plot_local_error_distribution",
    "plot_vs_sample_size", "plot_recovery", "plot_recovery_sweep",
    "run_diagnostics",
]