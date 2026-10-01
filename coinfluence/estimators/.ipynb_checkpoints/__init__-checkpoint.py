"""Estimateurs de l'interaction additive sous décalage de covariable.

Tous visent le même estimande — l'interaction moyenne sur une population de
référence explicite — et diffèrent par la façon dont ils corrigent le décalage :
aucune correction, repondération par rééchantillonnage, repondération par
modèle, ou partition de l'espace.
"""

from .naive import (
    compute_delta_add, estimate_naive, weighted_mean_by_ref, ref_count,
)
from .homogenization import estimate_homo, imbalance_diagnostic
from .doubly_robust import (
    compute_dr_weights_and_mu, compute_dr_individual, estimate_dr,
    dr_delta_by_region,
)
from .discretization import (
    modl_target, modl_cuts, iter_regions, labels_from_cuts,
    estimate_simple_comodl, true_zone_cuts, counts_from_subframe,
)
from .comodl import (
    agglomerate, agglomerate_variant, agglomerate_multistart,
    fit_grouping_comodl, estimate_grouping_comodl, project_grouping_comodl,
    prior_mode_for,
)

__all__ = [
    "compute_delta_add", "estimate_naive", "weighted_mean_by_ref", "ref_count",
    "estimate_homo", "imbalance_diagnostic",
    "compute_dr_weights_and_mu", "compute_dr_individual", "estimate_dr",
    "dr_delta_by_region",
    "modl_target", "modl_cuts", "iter_regions", "labels_from_cuts",
    "estimate_simple_comodl", "true_zone_cuts", "counts_from_subframe",
    "agglomerate", "agglomerate_variant", "agglomerate_multistart",
    "fit_grouping_comodl", "estimate_grouping_comodl",
    "project_grouping_comodl", "prior_mode_for",
]