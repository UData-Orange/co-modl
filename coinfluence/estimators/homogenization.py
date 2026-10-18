"""Homogénéisation par bootstrap stratifié séquentiel.

La méthode rééquilibre les distributions de covariable entre co-traitements
avant de les contraster. À chaque étape, la covariable la plus déséquilibrée est
identifiée puis rééchantillonnée strate par strate, jusqu'à ce qu'aucun
déséquilibre ne subsiste.

Le diagnostic combine deux statistiques sur les six paires de co-traitements :
l'écart standardisé, sensible aux différences de moyenne, et la statistique de
Kolmogorov--Smirnov, sensible aux différences de forme. Une covariable est
déclarée déséquilibrée si l'une des deux dépasse 0,10 — seuil d'usage courant en
appariement.

La correction est portée entièrement par le rééchantillonnage : le contraste
final est appliqué sans pondération supplémentaire.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from .. import config
from .naive import compute_delta_add, deltas_with_imputation, ref_count

__all__ = ["estimate_homo", "imbalance_diagnostic"]

_PAIRS = [
    ("00", "10"), ("00", "01"), ("00", "11"),
    ("10", "01"), ("10", "11"), ("01", "11"),
]


def _smd(a, b) -> float:
    """Écart standardisé entre deux échantillons."""
    s = np.sqrt((a.std() ** 2 + b.std() ** 2) / 2)
    return abs(a.mean() - b.mean()) / s if s > 0 else 0.0


def imbalance_diagnostic(df, covariate="X"):
    """Déséquilibre maximal entre co-traitements sur une covariable.

    Ces deux chiffres sont ceux à rapporter sur données réelles : ils
    établissent que le décalage n'est pas une hypothèse de travail mais un fait
    mesuré.

    Parameters
    ----------
    df : pandas.DataFrame
        Colonnes ``cell`` et la covariable.
    covariate : str, optional
        Nom de la colonne à examiner.

    Returns
    -------
    smd_max : float
        Écart standardisé maximal sur les six paires.
    ks_max : float
        Statistique de Kolmogorov--Smirnov maximale.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({
    ...     "cell": np.repeat(["00", "10", "01", "11"], 200),
    ...     "X": rng.uniform(size=800)})
    >>> smd, ks = imbalance_diagnostic(df)
    >>> bool(smd < 0.3)   # groupes tirés de la même loi
    True
    """
    from scipy.stats import ks_2samp

    groups = {
        ab: df.loc[df["cell"] == ab, covariate].values
        for ab in config.CO_TREATMENTS
    }
    if any(len(groups[ab]) < 2 for ab in config.CO_TREATMENTS):
        return np.nan, np.nan
    smd_max = max(_smd(groups[a], groups[b]) for a, b in _PAIRS)
    ks_max = max(
        ks_2samp(groups[a], groups[b], method="asymp").statistic
        for a, b in _PAIRS
    )
    return float(smd_max), float(ks_max)


def estimate_homo(
    df, rng, K=10, smd_threshold=0.1, ks_threshold=0.1, tmax=10,
    covariates=("X",),
):
    """Estimateur par homogénéisation.

    Parameters
    ----------
    df : pandas.DataFrame
        La population.
    rng : numpy.random.Generator
        Générateur aléatoire, utilisé pour le rééchantillonnage.
    K : int, optional
        Nombre de strates par covariable.
    smd_threshold, ks_threshold : float, optional
        Seuils de déclenchement du rééquilibrage.
    tmax : int, optional
        Nombre maximal d'étapes séquentielles.
    covariates : tuple of str, optional
        Covariables à équilibrer, dans l'ordre de priorité.

    Returns
    -------
    float
        L'interaction estimée, ou ``nan``.

    Notes
    -----
    Les strates où un co-traitement est absent sont ignorées, ce qui restreint
    implicitement la population à la zone de recouvrement commun. C'est une
    forme de mise en œuvre de l'hypothèse de positivité : là où un
    co-traitement n'existe pas, rien n'est estimable, et la méthode l'admet
    plutôt que d'extrapoler.

    Sous la référence ``uniform_x``, c'est l'exception : la moyenne de ``Y`` d'un
    co-traitement absent d'une zone est imputée par sa moyenne sur les zones où
    il est présent.
    """

    cells = config.CO_TREATMENTS
    pop = df.copy()

    if config.ESTIMAND_REFERENCE == "uniform_x":
        # The generator zones have equal mass under uniform X. Balance all
        # treatment arms within each zone and average valid zone contrasts
        # equally, rather than using C11 counts as target weights.
        # Cellule vide dans une zone : sa moyenne est imputée par celle du même
        # co-traitement sur les zones où il est présent.
        if "zi" in pop.columns:
            zone_index = pop["zi"].to_numpy(dtype=int)
        else:
            zone_index = np.clip(
                (pop["X"].to_numpy() * config.I).astype(int),
                0, config.I - 1,
            )
        means = []
        for zone in range(config.I):
            stratum = pop.iloc[np.flatnonzero(zone_index == zone)]
            groups = {ab: stratum[stratum["cell"] == ab] for ab in cells}
            sizes = [len(g) for g in groups.values() if len(g) > 0]
            n_balanced = min(sizes) if sizes else 0
            means.append([
                groups[ab].sample(
                    n=n_balanced, replace=False,
                    random_state=int(rng.integers(1e9)),
                )["Y"].mean() if len(groups[ab]) > 0 else np.nan
                for ab in cells
            ])
        deltas = deltas_with_imputation(means, np.ones(config.I))
        return float(deltas.mean()) if np.all(np.isfinite(deltas)) else np.nan

    def _groupes(population, cov):
        """Renvoie None si un co-traitement est trop peu peuplé.

        Un co-traitement vide ou singleton rend SMD et KS indéfinis — scipy
        divise alors par zéro. Le cas se produit quand le rééchantillonnage a
        écarté assez de strates pour vider un co-traitement.
        """
        g = {ab: population.loc[population["cell"] == ab, cov].values
             for ab in cells}
        return None if any(len(g[ab]) < 2 for ab in cells) else g

    def smd_max(population, cov):
        g = _groupes(population, cov)
        if g is None:
            return 0.0
        return max(_smd(g[a], g[b]) for a, b in _PAIRS)

    def ks_max(population, cov):
        g = _groupes(population, cov)
        if g is None:
            return 0.0
        return max(
            ks_2samp(g[a], g[b], method="asymp").statistic for a, b in _PAIRS
        )
    def homogenize_on(population, cov, generator):
        quantiles = np.unique(
            np.quantile(population[cov], np.linspace(0, 1, K + 1))
        )
        parts = []
        for k in range(len(quantiles) - 1):
            lo, hi = quantiles[k], quantiles[k + 1]
            last = k == len(quantiles) - 2
            mask = (population[cov] >= lo) & (
                (population[cov] <= hi) if last else (population[cov] < hi)
            )
            stratum = population[mask]
            n_ref = ref_count(stratum)
            if n_ref == 0:
                continue
            drawn, valid = [], True
            for ab in cells:
                group = stratum[stratum["cell"] == ab]
                if len(group) == 0:
                    valid = False
                    break
                drawn.append(group.sample(
                    n=n_ref, replace=True,
                    random_state=int(generator.integers(1e9)),
                ))
            if valid:
                parts.extend(drawn)
        return pd.concat(parts, ignore_index=True) if parts else population

    for _ in range(tmax):
        scores = {}
        for cov in covariates:
            value = smd_max(pop, cov)
            if value > smd_threshold or ks_max(pop, cov) > ks_threshold:
                scores[cov] = value
        if not scores:
            break
        pop = homogenize_on(pop, max(scores, key=scores.get), rng)

    result = compute_delta_add(pop)
    return result if result is not None else np.nan