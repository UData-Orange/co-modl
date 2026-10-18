"""CO-MODL : partition de X et partition des co-traitements, conjointement.

Le modèle a deux niveaux. Au premier, on regroupe les parties élémentaires
issues de la discrétisation en un plus petit nombre de *parties* : deux parties
élémentaires au même comportement n'ont aucune raison d'être estimées
séparément, et les regrouper double l'effectif disponible. Au second, dans
chaque partie, on partitionne les quatre co-traitements en *blocs* : deux
co-traitements indistinguables voient leurs effectifs mis en commun.

Les deux niveaux ne sont pas indépendants. Modifier le découpage de X modifie
les effectifs par partie, donc la partition de co-traitements que les données
peuvent soutenir ; inversement, deux parties élémentaires ne se ressemblent que
si la partition qu'elles appellent est la même. C'est pourquoi le critère est
posé comme une hiérarchie unique et non comme deux étapes successives.

Deux priors de groupement
-------------------------
Le prior dépend d'une hypothèse sur la nature de X. Il ne s'agit pas de deux
méthodes concurrentes mais d'une seule méthode dont le prior suit la structure
de la covariable.

- ``prior_mode='interval'`` — les parties élémentaires sont ordonnées, un groupe
  doit être une suite contiguë, et le nombre de découpages est ``C(R-1, m-1)``.
- ``prior_mode='stirling'`` — toute partition est a priori aussi probable, et
  son nombre est le nombre de Stirling ``B(R, m)``.

Le prior d'intervalles est nettement moins pénalisant : à ``R = 20`` il y a
environ ``5.8e12`` partitions de Stirling en quatre groupes contre ``969``
compositions contiguës. Le critère peut donc conserver davantage de parties
distinctes à effectif égal.

Optimisation en trois étapes
----------------------------
L'espace des partitions est de cardinalité exponentielle : l'énumération est
impossible. La procédure suit donc trois étapes, relancées depuis plusieurs
départs aléatoires.

1. **Initialisation.** Chaque partie élémentaire forme sa propre partie. Le coût
   de chacune est obtenu en énumérant exhaustivement les quinze partitions de
   co-traitements — aucune approximation à ce niveau.
2. **Fusion gloutonne.** On évalue les paires candidates et l'on fusionne la
   plus avantageuse, tant qu'une fusion diminue le critère.
3. **Post-optimisation.** La fusion gloutonne ne peut défaire une fusion
   précoce sous-optimale ; une passe de raffinement teste des mouvements
   locaux et accepte ceux qui diminuent strictement le critère.

**Le raffinement dépend du prior**, et c'est le point délicat. Sous prior
d'intervalles, tout groupe doit rester une suite contiguë : les seuls mouvements
licites sont le déplacement de frontière entre groupes voisins et la coupure
d'un groupe en deux moitiés contiguës. Sous prior de Stirling, tout mouvement
est licite. Employer la passe libre avec un prior d'intervalles produirait des
groupes non contigus, pour lesquels ce prior n'est plus défini.
"""

from __future__ import annotations

import logging

import numpy as np

from .. import config
from ..criterion.cost import (
    best_partition,
    delta_pooled,
    log_interval_prior,
    log_stirling2_table,
    merge_counts,
    partition_cost,
)
from ..criterion.partitions import CELL_NAME
from .discretization import counts_from_subframe, iter_regions
from .naive import weighted_mean_by_ref

logger = logging.getLogger(__name__)

__all__ = [
    "agglomerate",
    "agglomerate_variant",
    "agglomerate_multistart",
    "fit_grouping_comodl",
    "estimate_grouping_comodl",
    "project_grouping_comodl",
    "prior_mode_for",
]


def prior_mode_for(continuous: bool | None = None) -> str:
    """Nom du prior de groupement correspondant à la nature de la covariable.

    Parameters
    ----------
    continuous : bool, optional
        ``True`` pour une covariable numérique ordonnée, ``False`` pour une
        covariable catégorielle. ``None`` utilise
        :data:`coinfluence.config.COVARIATE_CONTINUOUS`.

    Returns
    -------
    {'interval', 'stirling'}

    Examples
    --------
    >>> prior_mode_for(True)
    'interval'
    >>> prior_mode_for(False)
    'stirling'
    """
    if continuous is None:
        continuous = config.COVARIATE_CONTINUOUS
    return "interval" if continuous else "stirling"


def _prior_function(prior_mode: str, n_regions: int):
    """Fonction ``m -> log P(partition en m groupes)`` pour un prior donné."""
    if prior_mode == "interval":
        table = log_interval_prior(n_regions)
        return lambda m: table[m]
    if prior_mode == "stirling":
        table = log_stirling2_table(n_regions)
        return lambda m: table[n_regions][m]
    raise ValueError(
        f"prior_mode doit valoir 'interval' ou 'stirling', reçu {prior_mode!r}"
    )


def _copy_table(table: dict) -> dict:
    return {y: dict(table[y]) for y in (0, 1)}


def _total_criterion(prior, n_regions: int, costs) -> float:
    """Critère complet : terme de tête, prior de groupement, coûts des parties."""
    return float(np.log(n_regions) + prior(len(costs)) + sum(costs))


# ---------------------------------------------------------------------------
# Fusion gloutonne
# ---------------------------------------------------------------------------

def _greedy_merge(region_counts, prior, prior_mode, order):
    """Fusionne les parties tant qu'une fusion diminue le critère.

    Parameters
    ----------
    region_counts : list of dict
        Tables d'effectifs des parties élémentaires.
    prior : callable
        Fonction ``m -> log P(m groupes)``.
    prior_mode : {'interval', 'stirling'}
        Détermine les paires candidates : adjacentes seulement, ou toutes.
    order : sequence of int
        Ordre initial de parcours. Sous prior d'intervalles, l'ordre naturel est
        imposé ; sous prior de Stirling, il peut être permuté d'un départ à
        l'autre, ce qui diversifie les optima atteints.

    Returns
    -------
    state, members, costs
    """
    state = [_copy_table(region_counts[i]) for i in order]
    members = [[i] for i in order]
    costs = [partition_cost(s) for s in state]

    while len(members) > 1:
        m = len(members)
        delta_prior = prior(m - 1) - prior(m)
        if prior_mode == "interval":
            pairs = [(i, i + 1) for i in range(m - 1)]
        else:
            pairs = [(i, j) for i in range(m) for j in range(i + 1, m)]

        best = None
        for i, j in pairs:
            merged = merge_counts(state[i], state[j])
            merged_cost = partition_cost(merged)
            delta = delta_prior + merged_cost - costs[i] - costs[j]
            if best is None or delta < best[0]:
                best = (delta, i, j, merged, merged_cost)

        if best is None or best[0] >= -1e-9:
            break

        _, i, j, merged, merged_cost = best
        state[i] = merged
        costs[i] = merged_cost
        members[i] = members[i] + members[j]
        del state[j], costs[j], members[j]

    return state, members, costs


# ---------------------------------------------------------------------------
# Post-optimisation : prior d'intervalles
# ---------------------------------------------------------------------------

def _refine_ordered(region_counts, state, members, costs, prior, max_passes):
    """Raffinement préservant la contiguïté, pour le prior d'intervalles.

    Trois mouvements sont testés, tous compatibles avec des groupes contigus :

    - **déplacement de frontière** — la dernière partie élémentaire d'un groupe
      passe au groupe suivant, ou la première du suivant remonte ;
    - **coupure** — un groupe est scindé en deux moitiés contiguës, en chacun de
      ses points de coupure internes ;
    - **fusion** — deux groupes voisins sont réunis, ce qui permet de rattraper
      une coupure devenue inutile après un déplacement de frontière.

    C'est la post-optimisation classique des méthodes MODL sur attribut ordonné.
    Les groupes restent en ordre croissant de X à tout instant, invariant dont
    dépend la validité du prior.

    Parameters
    ----------
    region_counts : list of dict
        Tables des parties élémentaires, indexées globalement.
    state : list of dict
        Tables des groupes courants, dans l'ordre de X.
    members : list of list of int
        Composition de chaque groupe, en indices croissants.
    costs : list of float
        Coût de chaque groupe.
    prior : callable
        Fonction de prior.
    max_passes : int
        Nombre maximal de balayages complets.

    Returns
    -------
    state, members, costs
    """
    eps = 1e-9

    def rebuild(indices):
        table = _copy_table(region_counts[indices[0]])
        for k in indices[1:]:
            table = merge_counts(table, region_counts[k])
        return table

    for _ in range(max_passes):
        improved = False

        # --- déplacements de frontière -------------------------------------
        i = 0
        while i < len(members) - 1:
            moved = False
            for direction in ("right", "left"):
                left, right = members[i], members[i + 1]
                if direction == "right" and len(left) < 2:
                    continue
                if direction == "left" and len(right) < 2:
                    continue

                if direction == "right":
                    new_left, new_right = left[:-1], [left[-1]] + right
                else:
                    new_left, new_right = left + [right[0]], right[1:]

                table_left = rebuild(new_left)
                table_right = rebuild(new_right)
                cost_left = partition_cost(table_left)
                cost_right = partition_cost(table_right)
                delta = (cost_left + cost_right) - (costs[i] + costs[i + 1])

                if delta < -eps:
                    members[i], members[i + 1] = new_left, new_right
                    state[i], state[i + 1] = table_left, table_right
                    costs[i], costs[i + 1] = cost_left, cost_right
                    improved = moved = True
                    break
            if not moved:
                i += 1

        # --- coupures -------------------------------------------------------
        i = 0
        while i < len(members):
            group = members[i]
            if len(group) < 2:
                i += 1
                continue
            m = len(members)
            delta_prior = prior(m + 1) - prior(m)
            best = None
            for cut in range(1, len(group)):
                left_idx, right_idx = group[:cut], group[cut:]
                table_left = rebuild(left_idx)
                table_right = rebuild(right_idx)
                cost_left = partition_cost(table_left)
                cost_right = partition_cost(table_right)
                delta = delta_prior + cost_left + cost_right - costs[i]
                if delta < -eps and (best is None or delta < best[0]):
                    best = (
                        delta, left_idx, right_idx,
                        table_left, table_right, cost_left, cost_right,
                    )
            if best is None:
                i += 1
                continue
            _, left_idx, right_idx, tl, tr, cl, cr = best
            members[i:i + 1] = [left_idx, right_idx]
            state[i:i + 1] = [tl, tr]
            costs[i:i + 1] = [cl, cr]
            improved = True
            i += 2

        # --- fusions de rattrapage ------------------------------------------
        i = 0
        while i < len(members) - 1:
            m = len(members)
            delta_prior = prior(m - 1) - prior(m)
            merged = merge_counts(state[i], state[i + 1])
            merged_cost = partition_cost(merged)
            delta = delta_prior + merged_cost - costs[i] - costs[i + 1]
            if delta < -eps:
                members[i] = members[i] + members[i + 1]
                state[i] = merged
                costs[i] = merged_cost
                del members[i + 1], state[i + 1], costs[i + 1]
                improved = True
            else:
                i += 1

        if not improved:
            break

    return state, members, costs


# ---------------------------------------------------------------------------
# Post-optimisation : prior catégoriel
# ---------------------------------------------------------------------------

def _refine_free(region_counts, state, members, costs, prior, rng, max_passes):
    """Raffinement à mouvements libres, pour le prior catégoriel de Stirling.

    Les parties élémentaires sont parcourues en ordre aléatoire ; pour chacune,
    deux mouvements sont évalués — la sortir de son groupe pour former un
    singleton, ou la relocaliser dans un autre groupe. Tout mouvement diminuant
    strictement le critère est accepté immédiatement.

    Aucune contrainte d'ordre n'est imposée : le prior de Stirling traite les
    parties élémentaires comme une collection non ordonnée.

    Returns
    -------
    state, members, costs
    """
    n_regions = len(region_counts)
    if max_passes <= 0 or len(state) >= n_regions:
        return state, members, costs

    tables = {i: state[i] for i in range(len(state))}
    groups = {i: list(members[i]) for i in range(len(members))}
    group_costs = {i: costs[i] for i in range(len(costs))}
    group_of = {r: gid for gid, ms in groups.items() for r in ms}

    single_cost: dict[int, float] = {}

    def cost_single(r: int) -> float:
        if r not in single_cost:
            single_cost[r] = partition_cost(region_counts[r])
        return single_cost[r]

    def rebuild(indices):
        table = _copy_table(region_counts[indices[0]])
        for k in indices[1:]:
            table = merge_counts(table, region_counts[k])
        return table

    next_gid = max(tables) + 1
    eps = 1e-9

    for _ in range(max_passes):
        improved = False
        for r in (int(v) for v in rng.permutation(n_regions)):
            home = group_of[r]
            n_in_home = len(groups[home])
            m = len(tables)

            remainder_idx = [k for k in groups[home] if k != r]
            remainder_table = rebuild(remainder_idx) if remainder_idx else None
            remainder_cost = (
                partition_cost(remainder_table)
                if remainder_table is not None else None
            )

            best = None
            if n_in_home > 1:
                delta = (
                    (prior(m + 1) - prior(m))
                    + remainder_cost + cost_single(r) - group_costs[home]
                )
                if delta < -eps:
                    best = (delta, "split", None)

            for other in tables:
                if other == home:
                    continue
                merged = merge_counts(tables[other], region_counts[r])
                merged_cost = partition_cost(merged)
                if n_in_home > 1:
                    delta = (remainder_cost + merged_cost) - (
                        group_costs[home] + group_costs[other]
                    )
                else:
                    delta = (
                        (prior(m - 1) - prior(m))
                        + merged_cost
                        - (group_costs[home] + group_costs[other])
                    )
                if delta < -eps and (best is None or delta < best[0]):
                    best = (delta, "move", (other, merged, merged_cost))

            if best is None:
                continue
            improved = True

            if best[1] == "split":
                tables[home] = remainder_table
                groups[home] = remainder_idx
                group_costs[home] = remainder_cost
                tables[next_gid] = _copy_table(region_counts[r])
                groups[next_gid] = [r]
                group_costs[next_gid] = cost_single(r)
                group_of[r] = next_gid
                next_gid += 1
            else:
                other, merged, merged_cost = best[2]
                tables[other] = merged
                groups[other].append(r)
                group_costs[other] = merged_cost
                group_of[r] = other
                if n_in_home > 1:
                    tables[home] = remainder_table
                    groups[home] = remainder_idx
                    group_costs[home] = remainder_cost
                else:
                    del tables[home], groups[home], group_costs[home]

        if not improved:
            break

    ids = list(tables)
    return (
        [tables[i] for i in ids],
        [groups[i] for i in ids],
        [group_costs[i] for i in ids],
    )


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------

def agglomerate(
    region_counts, prior_mode, rng=None, n_starts=None, refine_passes=None,
):
    """Optimisation complète de la partition de X, en trois étapes.

    Initialisation en singletons, fusion gloutonne, puis post-optimisation
    adaptée au prior. L'ensemble est relancé depuis plusieurs départs, la
    solution de moindre critère étant conservée.

    Parameters
    ----------
    region_counts : list of dict
        Table d'effectifs de chaque partie élémentaire, dans l'ordre de X.
    prior_mode : {'interval', 'stirling'}
        Prior de groupement. En mode ``'interval'``, les fusions sont
        restreintes aux paires adjacentes et le raffinement préserve la
        contiguïté.
    rng : numpy.random.Generator, optional
        Générateur aléatoire.
    n_starts : int, optional
        Nombre de départs. Sous prior d'intervalles la fusion gloutonne est
        déterministe, donc un seul départ suffit et la valeur est ramenée à 1.
    refine_passes : int, optional
        Balayages de post-optimisation par départ. Mettre ``0`` reproduit le
        comportement antérieur, sans raffinement.

    Returns
    -------
    state : list of dict
        Table d'effectifs de chaque partie retenue.
    members : list of list of int
        Indices des parties élémentaires composant chaque partie. Sous prior
        d'intervalles, chaque liste est une suite d'entiers consécutifs et les
        parties sont ordonnées.

    Raises
    ------
    ValueError
        Si ``prior_mode`` est inconnu.

    Examples
    --------
    >>> counts = [{0: {"C00": 50, "C01": 50, "C10": 50, "C11": 50},
    ...            1: {"C00": 50, "C01": 50, "C10": 50, "C11": 50}}] * 4
    >>> state, members = agglomerate(counts, "interval")
    >>> len(state) <= 4
    True
    >>> sorted(i for m in members for i in m)
    [0, 1, 2, 3]
    """
    n_regions = len(region_counts)
    if rng is None:
        rng = np.random.default_rng()
    n_starts = config.AGGLO_N_STARTS if n_starts is None else n_starts
    refine_passes = (
        config.AGGLO_SPLIT_PASSES if refine_passes is None else refine_passes
    )

    if n_regions == 0:
        return [], []
    if n_regions == 1:
        return [_copy_table(region_counts[0])], [[0]]

    prior = _prior_function(prior_mode, n_regions)

    # Sous prior d'intervalles la fusion gloutonne est déterministe : seul
    # l'ordre naturel est licite, donc relancer n'apporterait rien.
    if prior_mode == "interval":
        n_starts = 1

    best = None
    for start in range(max(1, n_starts)):
        if prior_mode == "interval" or start == 0:
            order = list(range(n_regions))
        else:
            order = [int(v) for v in rng.permutation(n_regions)]

        state, members, costs = _greedy_merge(
            region_counts, prior, prior_mode, order
        )

        if refine_passes > 0:
            if prior_mode == "interval":
                state, members, costs = _refine_ordered(
                    region_counts, state, members, costs, prior, refine_passes
                )
            else:
                state, members, costs = _refine_free(
                    region_counts, state, members, costs, prior, rng,
                    refine_passes,
                )

        total = _total_criterion(prior, n_regions, costs)
        if best is None or total < best[2]:
            best = (state, members, total)

    return best[0], best[1]


def agglomerate_variant(region_counts, prior_mode, rng=None, **kwargs):
    """Alias historique de :func:`agglomerate`, conservé pour compatibilité.

    .. deprecated::
       Utiliser :func:`agglomerate`, dont le nom ne suggère plus qu'il s'agit
       d'une variante secondaire.
    """
    return agglomerate(region_counts, prior_mode, rng=rng, **kwargs)


def agglomerate_multistart(region_counts, rng=None, n_starts=None,
                           split_passes=None):
    """Alias historique : :func:`agglomerate` en mode Stirling.

    .. deprecated::
       Utiliser ``agglomerate(counts, 'stirling')``.
    """
    return agglomerate(
        region_counts, "stirling", rng=rng, n_starts=n_starts,
        refine_passes=split_passes,
    )


def fit_grouping_comodl(
    df, cuts, min_n=1, rng=None, continuous=None, prior_mode=None,
    n_starts=None, refine_passes=None,
):
    """Ajuste le modèle à deux niveaux sur une population.

    Parameters
    ----------
    df : pandas.DataFrame
        La population.
    cuts : dict
        Coupures de discrétisation.
    min_n : int, optional
        Effectif minimal pour qu'une partie élémentaire soit retenue.
    rng : numpy.random.Generator, optional
        Générateur aléatoire.
    continuous : bool, optional
        Nature de la covariable. Ignoré si ``prior_mode`` est fourni.
    prior_mode : {'interval', 'stirling'}, optional
        Prior de groupement, prioritaire sur ``continuous``. Le fournir
        explicitement lève toute ambiguïté sur la variante employée, ce qui
        importe pour l'étiquetage des résultats.
    n_starts, refine_passes : int, optional
        Paramètres d'optimisation transmis à :func:`agglomerate`.

    Returns
    -------
    dict or None
        Clés ``valid`` (indices des parties élémentaires retenues), ``groups``
        (tables d'effectifs par partie), ``members`` (composition, en indices
        locaux dans ``valid``), ``prior_mode``. ``None`` si aucune partie
        élémentaire n'atteint ``min_n``.

    Notes
    -----
    ``members`` indexe ``valid``, pas les parties élémentaires directement :
    ``valid[members[g][k]]`` donne l'indice réel de la ``k``-ième partie
    élémentaire du groupe ``g``.
    """
    if prior_mode is None:
        prior_mode = prior_mode_for(continuous)

    valid, counts_valid = [], []
    for index, region in enumerate(iter_regions(df, cuts)):
        if len(region) < min_n:
            continue
        valid.append(index)
        counts_valid.append(counts_from_subframe(region))

    if not valid:
        logger.debug("fit_grouping_comodl : aucune partie élémentaire valide")
        return None

    groups, members = agglomerate(
        counts_valid, prior_mode, rng=rng, n_starts=n_starts,
        refine_passes=refine_passes,
    )
    return {
        "valid": valid,
        "groups": groups,
        "members": members,
        "prior_mode": prior_mode,
    }


def estimate_grouping_comodl(
    df, cuts, min_n=1, fit=None, rng=None, continuous=None, prior_mode=None,
) -> float:
    """Estimateur CO-MODL global.

    Parameters
    ----------
    df : pandas.DataFrame
        La population.
    cuts : dict
        Coupures de discrétisation.
    min_n : int, optional
        Effectif minimal par partie élémentaire.
    fit : dict, optional
        Ajustement déjà calculé, pour éviter de le refaire.
    rng : numpy.random.Generator, optional
        Générateur aléatoire.
    continuous : bool, optional
        Nature de la covariable.
    prior_mode : {'interval', 'stirling'}, optional
        Prior de groupement, prioritaire sur ``continuous``.

    Returns
    -------
    float
        L'interaction estimée, ou ``nan``.
    """
    if fit is None:
        fit = fit_grouping_comodl(
            df, cuts, min_n=min_n, rng=rng, continuous=continuous,
            prior_mode=prior_mode,
        )
    if fit is None:
        return np.nan

    deltas, weights = [], []
    covered_mass = 0.0
    for group, group_members in zip(fit["groups"], fit["members"]):
        delta = delta_pooled(group, best_partition(group))
        if config.ESTIMAND_REFERENCE == "uniform_x":
            edges = np.asarray(cuts["X"], dtype=float)
            weight = sum(
                max(
                    0.0,
                    min(1.0, edges[fit["valid"][k] + 1])
                    - max(0.0, edges[fit["valid"][k]]),
                )
                for k in group_members
            )
        else:
            ref_name = CELL_NAME[config.REF_CELL]
            weight = group[0].get(ref_name, 0) + group[1].get(ref_name, 0)
        if delta is not None and not np.isnan(delta) and weight > 0:
            deltas.append(delta)
            weights.append(weight)
            if config.ESTIMAND_REFERENCE == "uniform_x":
                covered_mass += weight
    if config.ESTIMAND_REFERENCE == "uniform_x" and not np.isclose(covered_mass, 1.0):
        return np.nan
    return weighted_mean_by_ref(deltas, weights)


def project_grouping_comodl(
    df, cuts, I, min_n=1, rng=None, fit=None, continuous=None,
    prior_mode=None,
) -> np.ndarray:
    """Projette l'estimation CO-MODL sur la grille fixe des zones d'évaluation.

    Les parties retenues par le modèle ne coïncident pas avec les zones
    génératrices ; la projection ramène la carte estimée sur la grille de
    référence, en moyennant les contributions individuelles par zone.

    Parameters
    ----------
    df : pandas.DataFrame
        La population.
    cuts : dict
        Coupures de discrétisation.
    I : int
        Nombre de zones d'évaluation.
    min_n : int, optional
        Effectif minimal par partie élémentaire.
    rng : numpy.random.Generator, optional
        Générateur aléatoire.
    fit : dict, optional
        Ajustement déjà calculé.
    continuous : bool, optional
        Nature de la covariable.
    prior_mode : {'interval', 'stirling'}, optional
        Prior de groupement.

    Returns
    -------
    ndarray of shape (I,)
        Interaction estimée par zone, ``nan`` là où rien n'est estimable.
    """
    if rng is None:
        rng = np.random.default_rng()
    if fit is None:
        fit = fit_grouping_comodl(
            df, cuts, min_n=min_n, rng=rng, continuous=continuous,
            prior_mode=prior_mode,
        )
    if fit is None:
        return np.full(I, np.nan)

    valid, groups, members = fit["valid"], fit["groups"], fit["members"]
    delta_valid = np.full(len(valid), np.nan)
    for group, group_members in zip(groups, members):
        delta = delta_pooled(group, best_partition(group))
        if delta is None or np.isnan(delta):
            continue
        for local_index in group_members:
            delta_valid[local_index] = delta

    edges = np.asarray(cuts["X"], float)
    region_index = np.clip(
        np.searchsorted(edges, df["X"].values, side="right") - 1,
        0, len(edges) - 2,
    )
    position = {region: k for k, region in enumerate(valid)}
    delta_individual = np.array([
        delta_valid[position[r]] if r in position else np.nan
        for r in region_index
    ])

    zone = np.clip((df["X"].values * I).astype(int), 0, I - 1)
    out = np.full(I, np.nan)
    sums = np.bincount(
        zone, weights=np.nan_to_num(delta_individual), minlength=I
    )
    counts = np.bincount(
        zone, weights=(~np.isnan(delta_individual)).astype(float), minlength=I
    )
    nonzero = counts > 0
    out[nonzero] = sums[nonzero] / counts[nonzero]
    return out