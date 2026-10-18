"""Processus générateur de données synthétiques.

Le dispositif construit les quatre co-traitements directement, en quatre
étapes : surfaces de réponse, densités par co-traitement, composition par zone,
tirage des individus. L'interaction vraie est ensuite calibrée exactement sur la
population de référence.
"""

from .surfaces import (
    shifted_legendre, legendre_function, make_truth_table,
    recalibrate_truth_to_rho_ref, eval_func, true_delta_zone_means,
    true_sign_segments, true_global_delta, get_p_ab_vec,
)
from .densities import (
    make_q_ref, make_q_cells, make_pi_cells, make_rho_ref,
)
from .sampling import simulate_population, make_scenario, draw_truth
from .shapes import (
    SHAPES, make_shaped_truth, n_boundaries,
    square, staircase, step, sine, ramp, spike, blocks, random_blocks,
)
__all__ = [
    "shifted_legendre", "legendre_function", "make_truth_table",
    "recalibrate_truth_to_rho_ref", "eval_func", "true_delta_zone_means",
    "true_sign_segments", "true_global_delta", "get_p_ab_vec",
    "make_q_ref", "make_q_cells", "make_pi_cells", "make_rho_ref",
    "simulate_population", "make_scenario", "draw_truth",
    "SHAPES", "make_shaped_truth", "n_boundaries",
    "square", "staircase", "step", "sine", "ramp", "spike", "blocks",
    "random_blocks",
]