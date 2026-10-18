"""Figures de diagnostic sur un tirage unique.

Ces tracés servent à comprendre ce qu'une méthode fait, et non à mesurer ses
performances : ils portent sur une seule réplication et n'ont pas valeur de
preuve. Les figures agrégées sont dans :mod:`coinfluence.viz.results`.
"""

from __future__ import annotations

from collections import defaultdict

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from .. import config
from ..criterion.cost import best_partition, delta_pooled
from ..criterion.partitions import (
    CELL_NAME, DELTA_NULL_KEYS, FULL_PARTITION, partition_key, partition_label,
)
from ..dgp.surfaces import eval_func, true_delta_zone_means, true_sign_segments
from ..estimators.comodl import fit_grouping_comodl, prior_mode_for
from ..estimators.discretization import counts_from_subframe, iter_regions
from ..estimators.naive import compute_delta_add
from ..evaluation.local import local_proj_all
from .truth import CO_TREATMENT_COLORS

__all__ = [
    "plot_strip",
    "plot_local_estimators_vs_truth",
    "plot_comodl_structure",
    "plot_partition_diagnostic",
    "plot_discretization_diagnostic",
    "plot_grouping_diagnostic",
    "plot_dr_weights",
    "plot_true_sign_structure",
]

#: Ordre d'empilement des co-traitements dans les diagrammes structurels.
_STACK_ORDER = ["00", "01", "10", "11"]


def plot_strip(ax, edges, values, title, cmap="RdBu_r", vmin=None, vmax=None,
               fmt="{:.3f}"):
    """Bande colorée annotée, une case par partie élémentaire.

    Format compact pour comparer plusieurs quantités le long de X sans empiler
    les axes.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axe de destination.
    edges : array_like
        Bornes des parties élémentaires.
    values : array_like
        Une valeur par partie.
    title : str
        Titre de la bande.
    cmap : str, optional
        Palette.
    vmin, vmax : float, optional
        Bornes de couleur. Par défaut symétriques autour de zéro.
    fmt : str, optional
        Format des annotations.
    """
    values = np.asarray(values, float)
    if vmin is None or vmax is None:
        finite = np.abs(values[np.isfinite(values)])
        bound = finite.max() if finite.size else 1.0
        vmin = -bound if vmin is None else vmin
        vmax = bound if vmax is None else vmax

    mesh = ax.pcolormesh(edges, [0, 1], values[None, :], cmap=cmap,
                         vmin=vmin, vmax=vmax)
    for i, value in enumerate(values):
        if np.isfinite(value):
            ax.text((edges[i] + edges[i + 1]) / 2, 0.5, fmt.format(value),
                    ha="center", va="center", fontsize=7)
    ax.set_yticks([])
    ax.set_xlim(edges[0], edges[-1])
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("X")
    plt.colorbar(mesh, ax=ax, fraction=0.046, pad=0.04)


def plot_local_estimators_vs_truth(df, cuts, truth, I=None, shared=None,
                                   methods=None, dr=None, rng=None):
    """Cartes d'interaction de tous les estimateurs, contre la vérité.

    C'est la figure centrale de l'évaluation locale : elle montre lesquels
    suivent les changements de signe et lesquels lissent.

    Parameters
    ----------
    df : pandas.DataFrame
        La population.
    cuts : dict
        Coupures de discrétisation.
    truth : dict
        Table de vérité.
    I : int, optional
        Nombre de zones d'évaluation.
    shared : dict, optional
        Cache d'ajustements.
    methods : list of str, optional
        Méthodes à tracer.
    dr : tuple, optional
        ``(e_mat, mu_hat)``.
    rng : numpy.random.Generator, optional
        Générateur aléatoire.

    Returns
    -------
    fig : matplotlib.figure.Figure
    projections : dict of str to ndarray
    """
    if I is None:
        I = truth["I"]
    if methods is None:
        methods = list(config.LOCAL_METHODS)
    if rng is None:
        rng = np.random.default_rng()

    projections = local_proj_all(df, cuts, I, rng=rng, shared=shared, dr=dr)

    x = np.linspace(0, 1, 501)
    edges = np.linspace(0, 1, I + 1)
    centers = (edges[:-1] + edges[1:]) / 2

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(x, eval_func(truth, "delta", x), color="#d62728", lw=2.5,
            zorder=10, label=r"$\delta(X)$ (vérité)")
    ax.bar(centers, true_delta_zone_means(truth, I), width=0.9 / I,
           alpha=0.12, color="#d62728", zorder=1,
           label="moyenne vraie par zone")

    dashed = {"naif"}
    for method in methods:
        if method not in projections:
            continue
        vector = np.asarray(projections[method], float)
        if not np.isfinite(vector).any():
            continue
        ax.stairs(
            vector, edges, lw=1.8, baseline=None, zorder=5,
            color=config.COLORS.get(method, "#333333"),
            linestyle="--" if method in dashed else "-",
            label=config.METHOD_LABELS.get(method, method),
        )

    ax.axhline(0, color="k", lw=1, ls=":")
    perm = truth.get("zone_perm")
    mask = np.asarray(truth.get("mask", np.ones(I)))
    mask_effective = mask[np.asarray(perm)] if perm is not None else mask
    for zi in range(I):
        if mask_effective[zi] == 0:
            ax.axvspan(zi / I, (zi + 1) / I, color="grey", alpha=0.10)

    ax.set_xlabel("X")
    ax.set_ylabel(r"$\delta$")
    ax.set_title("Interaction locale : vérité et estimations")
    ax.legend(fontsize=8, ncol=3, loc="best")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    return fig, projections


def plot_comodl_structure(df, cuts, prior_mode=None, continuous=None, fit=None,
                          figsize=(14, 6)):
    """Diagramme structurel : partition de X et partition des co-traitements.

    Chaque barre est une partie élémentaire, découpée en quatre segments
    empilés selon le taux de réponse de chaque co-traitement. La **couleur de
    bordure** identifie la partie de la partition de X, une accolade réunissant
    les parties élémentaires fusionnées. La **couleur de remplissage** identifie
    le bloc de co-traitements : deux segments de même couleur dans une barre
    partagent le même taux poolé.

    C'est la figure qui rend le modèle à deux niveaux lisible d'un seul coup
    d'œil.

    Parameters
    ----------
    df : pandas.DataFrame
        La population.
    cuts : dict
        Coupures de discrétisation.
    prior_mode : {'interval', 'stirling'}, optional
        Prior de groupement, prioritaire sur ``continuous``.
    continuous : bool, optional
        Nature de la covariable.
    fit : dict, optional
        Ajustement déjà calculé.
    figsize : tuple, optional
        Taille de la figure.

    Returns
    -------
    fig : matplotlib.figure.Figure
    group_of : ndarray of int
        Partie d'appartenance de chaque partie élémentaire.
    partitions : dict of int to list
        Partition des co-traitements retenue par partie.
    """
    if prior_mode is None:
        prior_mode = prior_mode_for(continuous)

    regions = list(iter_regions(df, cuts))
    n_regions = len(regions)

    rates = {ab: np.full(n_regions, np.nan) for ab in _STACK_ORDER}
    for z, region in enumerate(regions):
        for ab in _STACK_ORDER:
            group = region[region["cell"] == ab]
            rates[ab][z] = group["Y"].mean() if len(group) else np.nan

    if fit is None:
        fit = fit_grouping_comodl(
            df, cuts, rng=np.random.default_rng(), prior_mode=prior_mode
        )

    group_of = np.full(n_regions, -1, dtype=int)
    for gi, members in enumerate(fit["members"]):
        for local_index in members:
            group_of[fit["valid"][local_index]] = gi
    n_groups = len(fit["members"])

    partitions = {
        g: best_partition(fit["groups"][g]) for g in range(n_groups)
    }

    def block_index(ab, group):
        if group < 0:
            return 0
        name = CELL_NAME[ab]
        for i, block in enumerate(partitions[group]):
            if name in block:
                return i
        return 0

    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(1, n_regions + 1)
    block_cmap = plt.get_cmap("Set2", 4)
    group_cmap = plt.get_cmap("tab20", max(n_groups, 1))

    bottom = np.zeros(n_regions)
    for ab in _STACK_ORDER:
        values = np.nan_to_num(rates[ab])
        colors = [block_cmap(block_index(ab, group_of[i]))
                  for i in range(n_regions)]
        ax.bar(x, values, bottom=bottom, width=0.6, color=colors,
               edgecolor="black", linewidth=0.4)
        for xi, base, height, raw in zip(x, bottom, values, rates[ab]):
            if np.isfinite(raw):
                ax.text(xi, base + height / 2, ab, ha="center", va="center",
                        fontsize=8)
        bottom = bottom + values

    for xi, group, height in zip(x, group_of, bottom):
        if group < 0:
            continue
        ax.add_patch(mpatches.Rectangle(
            (xi - 0.32, 0), 0.64, height, fill=False,
            edgecolor=group_cmap(group), linewidth=3, zorder=5,
        ))

    positions = defaultdict(list)
    for xi, group in zip(x, group_of):
        if group >= 0:
            positions[group].append(xi)

    y_max = np.nanmax(bottom) if np.isfinite(np.nanmax(bottom)) else 1.0
    for group, xs in positions.items():
        label = partition_label(partitions[group])
        y = y_max * 1.10
        if len(xs) > 1:
            ax.plot([min(xs) - 0.32, max(xs) + 0.32], [y, y],
                    color=group_cmap(group), lw=2.5)
        ax.text((min(xs) + max(xs)) / 2, y * 1.05, label, ha="center",
                fontsize=8, color=group_cmap(group), fontweight="bold")

    n_merged = sum(1 for xs in positions.values() if len(xs) > 1)
    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in range(1, n_regions + 1)])
    ax.set_xlabel("partie élémentaire")
    ax.set_ylabel("taux de réponse empilés (C00 en bas)")
    ax.set_ylim(0, y_max * 1.35)
    ax.set_title(
        f"CO-MODL, prior {prior_mode} — {n_regions} parties élémentaires "
        f"vers {n_groups} parties ({n_merged} fusionnées)\n"
        f"bordure = partie de X, remplissage = bloc de co-traitements"
    )

    plt.tight_layout()
    return fig, group_of, partitions


def plot_partition_diagnostic(df, cuts, truth=None):
    """Partition retenue partie par partie, sans regroupement.

    Trois bandes : le nombre de blocs, le contraste poolé, et le type de
    partition — celles qui annulent l'interaction par construction contre les
    autres. Diagnostic du seul second niveau, utile pour voir où le critère
    conclut à l'absence d'effet.

    Parameters
    ----------
    df : pandas.DataFrame
        La population.
    cuts : dict
        Coupures de discrétisation.
    truth : dict, optional
        Table de vérité, pour ajouter le biais local.

    Returns
    -------
    matplotlib.figure.Figure
    """
    edges = cuts["X"]
    n_regions = len(edges) - 1

    n_blocks = np.full(n_regions, np.nan)
    deltas = np.full(n_regions, np.nan)
    kinds = np.full(n_regions, np.nan)

    for i, region in enumerate(iter_regions(df, cuts)):
        if len(region) == 0:
            continue
        counts = counts_from_subframe(region)
        partition = best_partition(counts)
        n_blocks[i] = len(partition)
        delta = delta_pooled(counts, partition)
        if delta is not None:
            deltas[i] = delta
        kinds[i] = 0 if partition_key(partition) in DELTA_NULL_KEYS else 1

    fig, axes = plt.subplots(3, 1, figsize=(14, 8))
    fig.suptitle(
        "Partition des co-traitements, partie par partie "
        "(sans regroupement de X)",
        fontsize=12,
    )
    plot_strip(axes[0], edges, n_blocks,
               "Nombre de blocs (1 = tout poolé, 4 = tout séparé)",
               cmap="viridis", vmin=1, vmax=4, fmt="{:.0f}")
    plot_strip(axes[1], edges, deltas, "Interaction poolée par partie")
    plot_strip(axes[2], edges, kinds,
               "Type de partition : 0 = delta nul imposé, 1 = delta libre",
               cmap="coolwarm", vmin=0, vmax=1, fmt="{:.0f}")

    plt.tight_layout()
    return fig


def plot_discretization_diagnostic(df, cuts, truth=None):
    """Diagnostic de la discrétisation seule, partie élémentaire par partie.

    Trois bandes : le taux de réponse de chaque co-traitement, le contraste brut
    qui en résulte, et — si la vérité est fournie — l'écart à l'interaction
    vraie.

    C'est la figure qui montre *où* la discrétisation seule décroche : elle suit
    correctement le signe là où les parties sont bien peuplées, et devient
    bruitée dans les parties étroites, typiquement aux bords du domaine. C'est
    exactement ce que le regroupement corrige.

    Parameters
    ----------
    df : pandas.DataFrame
        La population.
    cuts : dict
        Coupures de discrétisation.
    truth : dict, optional
        Table de vérité, pour la bande de biais.

    Returns
    -------
    matplotlib.figure.Figure
    """
    edges = np.asarray(cuts["X"], float)
    n_regions = len(edges) - 1

    rates = {ab: np.full(n_regions, np.nan) for ab in config.CO_TREATMENTS}
    deltas = np.full(n_regions, np.nan)
    truths = np.full(n_regions, np.nan)

    for i, region in enumerate(iter_regions(df, cuts)):
        if len(region) == 0:
            continue
        for ab in config.CO_TREATMENTS:
            group = region[region["cell"] == ab]
            rates[ab][i] = group["Y"].mean() if len(group) else np.nan
        delta = compute_delta_add(region)
        if delta is not None:
            deltas[i] = delta
        if truth is not None:
            truths[i] = eval_func(truth, "delta", region["X"].values).mean()

    n_panels = 3 if truth is not None else 2
    fig, axes = plt.subplots(n_panels, 1, figsize=(14, 3 * n_panels))
    fig.suptitle(
        "Discrétisation seule : taux, contraste et écart à la vérité",
        fontsize=12,
    )

    ax = axes[0]
    for ab in config.CO_TREATMENTS:
        ax.stairs(rates[ab], edges, lw=2, baseline=None,
                  color=CO_TREATMENT_COLORS[ab], label=f"C{ab}")
    for bound in edges[1:-1]:
        ax.axvline(bound, color="k", lw=0.5, alpha=0.3)
    ax.set_title(r"$\mathbb{E}[Y]$ par co-traitement et partie élémentaire",
                 fontsize=10)
    ax.set_xlim(edges[0], edges[-1])
    ax.set_xlabel("X")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    finite = np.abs(deltas[np.isfinite(deltas)])
    bound = finite.max() if finite.size else 0.1
    plot_strip(axes[1], edges, deltas,
               "Contraste brut par partie (quatre co-traitements séparés)",
               vmin=-bound, vmax=bound)

    if truth is not None:
        bias = deltas - truths
        finite = np.abs(bias[np.isfinite(bias)])
        bound = finite.max() if finite.size else 0.1
        plot_strip(axes[2], edges, bias, "Écart à l'interaction vraie locale",
                   vmin=-bound, vmax=bound)

    plt.tight_layout()
    return fig


def plot_grouping_diagnostic(df, cuts, truth=None, prior_mode=None,
                             continuous=None, fit=None):
    """Diagnostic du regroupement : quelles parties ont fusionné, et à quel prix.

    Trois bandes : le numéro de partie — deux parties élémentaires de même
    numéro ont été fusionnées —, le contraste que chacune reçoit, et l'écart à
    la vérité locale.

    À comparer directement avec :func:`plot_discretization_diagnostic` sur le
    même tirage : le regroupement lisse les oscillations de la bande centrale,
    ce qui réduit le bruit mais peut aussi effacer un vrai changement de signe.
    C'est le compromis global/local, visible en une figure.

    Parameters
    ----------
    df : pandas.DataFrame
        La population.
    cuts : dict
        Coupures de discrétisation.
    truth : dict, optional
        Table de vérité, pour la bande d'écart.
    prior_mode : {'interval', 'stirling'}, optional
        Prior de groupement, prioritaire sur ``continuous``.
    continuous : bool, optional
        Nature de la covariable.
    fit : dict, optional
        Ajustement déjà calculé.

    Returns
    -------
    matplotlib.figure.Figure
    """
    if prior_mode is None:
        prior_mode = prior_mode_for(continuous)

    edges = np.asarray(cuts["X"], float)
    n_regions = len(edges) - 1

    truths = np.full(n_regions, np.nan)
    if truth is not None:
        for i, region in enumerate(iter_regions(df, cuts)):
            if len(region):
                truths[i] = eval_func(
                    truth, "delta", region["X"].values
                ).mean()

    if fit is None:
        fit = fit_grouping_comodl(df, cuts, prior_mode=prior_mode)

    group_id = np.full(n_regions, np.nan)
    deltas = np.full(n_regions, np.nan)
    sizes = np.full(n_regions, np.nan)

    for gi, (table, members) in enumerate(zip(fit["groups"], fit["members"])):
        delta = delta_pooled(table, best_partition(table))
        for local_index in members:
            real = fit["valid"][local_index]
            group_id[real] = gi
            sizes[real] = len(members)
            if delta is not None and not np.isnan(delta):
                deltas[real] = delta

    n_groups = len(fit["groups"])
    n_alone = sum(1 for m in fit["members"] if len(m) == 1)

    n_panels = 3
    fig, axes = plt.subplots(n_panels, 1, figsize=(14, 3 * n_panels))
    fig.suptitle(
        f"Regroupement, prior {prior_mode} — {len(fit['valid'])} parties "
        f"élémentaires vers {n_groups} parties "
        f"({n_alone} restées seules)",
        fontsize=12,
    )

    plot_strip(axes[0], edges, group_id,
               "Numéro de partie (même numéro = fusionnées)",
               cmap="tab20", vmin=0, vmax=max(n_groups - 1, 1), fmt="{:.0f}")

    finite = np.abs(deltas[np.isfinite(deltas)])
    bound = finite.max() if finite.size else 0.1
    plot_strip(axes[1], edges, deltas,
               "Contraste attribué à chaque partie élémentaire",
               vmin=-bound, vmax=bound)

    if truth is not None:
        bias = deltas - truths
        finite = np.abs(bias[np.isfinite(bias)])
        bound = finite.max() if finite.size else 0.1
        plot_strip(axes[2], edges, bias, "Écart à l'interaction vraie locale",
                   vmin=-bound, vmax=bound)
    else:
        finite = sizes[np.isfinite(sizes)]
        plot_strip(axes[2], edges, sizes,
                   "Taille de la partie (1 = restée seule)",
                   cmap="viridis", vmin=1,
                   vmax=max(finite.max() if finite.size else 1, 1),
                   fmt="{:.0f}")

    plt.tight_layout()
    return fig


def plot_dr_weights(df, lambda_switch=None):
    """Distribution des poids du doublement robuste.

    Des poids très étalés signalent un recouvrement faible entre
    co-traitements : la correction devient instable et le terme de commutation
    la désactive pour les individus concernés. La part désactivée est le
    diagnostic à surveiller — au-delà de quelques pourcents, l'estimateur
    retombe largement sur son seul modèle de réponse.

    Parameters
    ----------
    df : pandas.DataFrame
        La population.
    lambda_switch : float, optional
        Seuil de commutation.

    Returns
    -------
    matplotlib.figure.Figure
    """
    from xgboost import XGBClassifier

    if lambda_switch is None:
        lambda_switch = config.LAMBDA_SWITCH

    index = {"00": 0, "10": 1, "01": 2, "11": 3}
    c = df["cell"].map(index).values
    x = df[["X"]].values

    model = XGBClassifier(
        n_estimators=100, max_depth=4, learning_rate=0.1,
        objective="multi:softprob", num_class=4, eval_metric="mlogloss",
        verbosity=0, n_jobs=1,
    )
    model.fit(x, c)
    proba = np.clip(model.predict_proba(x), 1e-8, 1.0)
    e_obs = proba[np.arange(len(c)), c]
    weights = (
        1.0 / e_obs
        if config.ESTIMAND_REFERENCE == "uniform_x"
        else proba[:, index[config.REF_CELL]] / e_obs
    )
    switched_off = e_obs <= lambda_switch

    fig, axes = plt.subplots(2, 4, figsize=(20, 8))
    fig.suptitle(
        f"Poids DR (cible={'uniforme sur X' if config.ESTIMAND_REFERENCE == 'uniform_x' else 'C' + config.REF_CELL}) | part désactivée : "
        f"{switched_off.mean():.1%}",
        fontsize=12,
    )

    axes[0, 0].hist(weights, bins=80, color="#2980b9", alpha=0.85)
    axes[0, 0].set_title("Distribution globale")

    axes[0, 1].boxplot(
        [weights[df["cell"].values == ab] for ab in config.CO_TREATMENTS],
        labels=[f"C{ab}" for ab in config.CO_TREATMENTS], showfliers=False,
    )
    axes[0, 1].set_title("Par co-traitement")

    fractions = [
        switched_off[df["cell"].values == ab].mean()
        for ab in config.CO_TREATMENTS
    ]
    axes[0, 2].bar([f"C{ab}" for ab in config.CO_TREATMENTS], fractions,
                   color="#e74c3c", alpha=0.85)
    axes[0, 2].set_title("Part désactivée par co-traitement")
    axes[0, 2].set_ylim(0, 1)
    axes[0, 3].axis("off")

    upper = np.percentile(weights, 99.5)
    for k, ab in enumerate(config.CO_TREATMENTS):
        selected = weights[df["cell"].values == ab]
        axes[1, k].hist(selected, bins=50, range=(0, upper), alpha=0.85,
                        color=CO_TREATMENT_COLORS[ab])
        axes[1, k].set_title(f"C{ab} | n = {len(selected):,}")

    plt.tight_layout()
    return fig


def plot_true_sign_structure(df, cuts, truth, prior_mode=None):
    """Vraies frontières de signe contre la partition retrouvée.

    Le panneau du haut colore les segments de signe constant de l'interaction
    vraie ; celui du bas montre la partition de X retenue par le modèle. Leur
    coïncidence — ou son absence — dit si le regroupement a récupéré la
    structure sous-jacente.

    Parameters
    ----------
    df : pandas.DataFrame
        La population.
    cuts : dict
        Coupures de discrétisation.
    truth : dict
        Table de vérité.
    prior_mode : str, optional
        Prior de groupement.

    Returns
    -------
    matplotlib.figure.Figure
    """
    if prior_mode is None:
        prior_mode = prior_mode_for(None)

    segments = true_sign_segments(truth)
    edges = cuts["X"]
    n_regions = len(edges) - 1

    fit = fit_grouping_comodl(df, cuts, prior_mode=prior_mode)
    group_of = np.full(n_regions, np.nan)
    if fit is not None:
        for gi, members in enumerate(fit["members"]):
            for local_index in members:
                group_of[fit["valid"][local_index]] = gi

    fig, axes = plt.subplots(2, 1, figsize=(14, 5.5))
    fig.suptitle(
        "Frontières de signe vraies et partition de X retrouvée", fontsize=12
    )

    colors = {1: "#c0392b", -1: "#2980b9", 0: "#bdc3c7"}
    ax = axes[0]
    for lo, hi, sign in segments:
        ax.axvspan(lo, hi, color=colors[sign], alpha=0.6)
    for _, hi, _ in segments[:-1]:
        ax.axvline(hi, color="k", lw=1)
    ax.set_xlim(0, 1)
    ax.set_yticks([])
    ax.set_title("Vérité : rouge = positif, bleu = négatif, gris = nul")

    finite = group_of[np.isfinite(group_of)]
    upper = finite.max() if finite.size else 1
    plot_strip(axes[1], edges, group_of,
               "Partition retrouvée (même numéro = même partie)",
               cmap="tab20", vmin=0, vmax=max(upper, 1), fmt="{:.0f}")

    plt.tight_layout()
    return fig