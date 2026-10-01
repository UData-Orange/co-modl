"""Point d'entrée unique pour l'inspection d'un scénario.

:func:`run_diagnostics` génère un scénario, applique tous les estimateurs, puis
produit l'ensemble des figures de diagnostic en un seul appel. C'est l'outil à
utiliser pour comprendre ce qui se passe sur une configuration donnée, avant de
lancer une campagne.

Une réplication unique ne mesure rien : les classements s'inversent d'un tirage à
l'autre. Ces figures servent à voir *comment* les méthodes se comportent, pas à
décider laquelle est meilleure — pour cela, voir
:func:`coinfluence.pipeline.run_experiment`.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .. import config
from ..dgp import make_scenario, true_global_delta
from ..estimators import (
    compute_dr_weights_and_mu, modl_cuts, modl_target, true_zone_cuts,
)
from ..pipeline import estimate_all
from .diagnostics import (
    plot_comodl_structure,
    plot_discretization_diagnostic,
    plot_dr_weights,
    plot_grouping_diagnostic,
    plot_local_estimators_vs_truth,
    plot_partition_diagnostic,
    plot_true_sign_structure,
)
from .truth import (
    plot_densities, plot_population, plot_response_rate, plot_truth,
    plot_zone_counts,
)

__all__ = ["run_diagnostics"]


def run_diagnostics(
    delta_cible=0.0,
    lambdas=None,
    n=None,
    I=None,
    seed=None,
    use_khiops=True,
    both_priors=True,
    show=True,
):
    """Génère un scénario et produit toutes les figures de diagnostic.

    Parameters
    ----------
    delta_cible : float, optional
        Interaction globale visée. À zéro, toute détection est un faux positif —
        c'est le scénario le plus révélateur pour juger d'un estimateur.
    lambdas : dict, float or None, optional
        Intensité de biais. Un scalaire l'applique aux quatre co-traitements ;
        ``None`` prend le biais maximal.
    n : int, optional
        Taille de population. Par défaut :data:`coinfluence.config.N`.
    I : int, optional
        Nombre de zones. Par défaut :data:`coinfluence.config.I`.
    seed : int, optional
        Graine, pour reproduire exactement un tirage.
    use_khiops : bool, optional
        Si faux, la grille des vraies zones remplace la discrétisation apprise.
        Utile pour isoler l'erreur d'estimation de celle du découpage.
    both_priors : bool, optional
        Produire les figures structurelles sous les deux priors, ce qui rend le
        contraste entre eux immédiatement visible.
    show : bool, optional
        Afficher les figures au fil de l'eau.

    Returns
    -------
    dict
        Clés ``truth``, ``pi_cells``, ``rho_ref``, ``df``, ``cuts``, ``dr``,
        ``estimates``, ``delta_true``, ``figures``. Les objets sont retournés
        pour permettre de poursuivre l'analyse sans tout régénérer.

    Examples
    --------
    >>> out = run_diagnostics(delta_cible=0.0, lambdas=1.0,
    ...                       n=20_000, I=10, show=False)  # doctest: +SKIP
    >>> out["delta_true"]  # doctest: +SKIP
    0.0
    """
    if lambdas is None:
        lambdas = {ab: 1.0 for ab in config.CO_TREATMENTS}
    elif np.isscalar(lambdas):
        lambdas = {ab: float(lambdas) for ab in config.CO_TREATMENTS}

    n = config.N if n is None else n
    I = config.I if I is None else I
    rng = np.random.default_rng(seed)

    print(
        f"Diagnostics | delta cible = {delta_cible} | lambda = {lambdas}\n"
        f"{config.DEFAULT_CONFIG.describe()}\n"
    )

    truth, pi_cells, rho_ref, df = make_scenario(
        delta_cible, lambdas, rng, n=n, I=I
    )
    delta_true = true_global_delta(truth, rho_ref, I)

    print(f"décalage appliqué : {truth['shift']:+.4f}")
    print(f"delta vrai        : {delta_true:.5f}  (cible {delta_cible})")
    print(f"population        : {len(df):,}")
    print(
        df["cell"].value_counts().reindex(config.CO_TREATMENTS).to_string()
    )

    shared: dict = {}
    if use_khiops:
        estimates, cuts, dr = estimate_all(
            df, rng, return_cuts=True, return_dr=True, shared=shared
        )
    else:
        cuts = true_zone_cuts(I)
        estimates, dr = estimate_all(
            df, rng, cuts=cuts, return_dr=True, shared=shared
        )

    print("\nEstimations ponctuelles :")
    for method in config.METHODS:
        value = estimates.get(method, np.nan)
        print(
            f"  {config.METHOD_LABELS.get(method, method):<34} "
            f"{value:+.4f}   (écart {value - delta_true:+.4f})"
        )

    figures: dict = {}

    def add(name, figure):
        figures[name] = figure
        if show:
            plt.show()
        else:
            plt.close(figure)

    # --- le scénario ------------------------------------------------------
    add("truth", plot_truth(truth, I))
    add("densities", plot_densities(
        {ab: pi_cells[ab] for ab in config.CO_TREATMENTS},
        pi_cells, rho_ref, lambdas, I,
    ))
    add("population", plot_population(df, lambdas))
    add("zone_counts", plot_zone_counts(df))
    add("response_rate", plot_response_rate(df))

    # --- les estimateurs --------------------------------------------------
    if dr is not None:
        add("dr_weights", plot_dr_weights(df))

    if cuts is not None:
        fig, _ = plot_local_estimators_vs_truth(
            df, cuts, truth, I=I, shared=shared, dr=dr, rng=rng
        )
        add("local_estimators", fig)

        add("discretization", plot_discretization_diagnostic(df, cuts, truth))
        add("partitions", plot_partition_diagnostic(df, cuts))

        priors = ["interval", "stirling"] if both_priors else [
            config.METHOD_PRIORS["grouping_comodl"]
        ]
        for prior in priors:
            add(
                f"grouping_{prior}",
                plot_grouping_diagnostic(df, cuts, truth, prior_mode=prior),
            )
            fig, _, _ = plot_comodl_structure(df, cuts, prior_mode=prior)
            add(f"structure_{prior}", fig)

        add("sign_structure", plot_true_sign_structure(
            df, cuts, truth, prior_mode=priors[0]
        ))

    print(f"\n{len(figures)} figures produites.")

    return {
        "truth": truth,
        "pi_cells": pi_cells,
        "rho_ref": rho_ref,
        "df": df,
        "cuts": cuts,
        "dr": dr,
        "shared": shared,
        "estimates": estimates,
        "delta_true": delta_true,
        "figures": figures,
    }