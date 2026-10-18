"""Figures décrivant la vérité terrain et le mécanisme de biais.

Ces tracés servent à vérifier qu'un scénario est bien formé avant d'y appliquer
quoi que ce soit : les surfaces restent dans [0, 1], l'interaction change de
signe là où on l'attend, et les densités par co-traitement se recouvrent
suffisamment pour que l'estimation soit possible.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .. import config
from ..dgp.surfaces import eval_func, true_delta_zone_means

__all__ = [
    "CO_TREATMENT_COLORS",
    "plot_truth",
    "plot_densities",
    "plot_population",
    "plot_zone_counts",
    "plot_response_rate",
]

#: Couleurs des quatre co-traitements, distinctes de celles des méthodes.
CO_TREATMENT_COLORS: dict[str, str] = {
    "00": "#95a5a6",
    "10": "#e67e22",
    "01": "#2ecc71",
    "11": "#9b59b6",
}


def plot_truth(truth, I=None, ax=None):
    """Surfaces de réponse et interaction locale d'un scénario.

    Le panneau de gauche montre les quatre surfaces ; celui de droite
    l'interaction qui en résulte, avec sa moyenne par zone. Les zones grisées
    sont celles où l'interaction a été forcée à zéro par le masque : elles sont
    purement additives par construction, et c'est ce qui rend le problème de
    localisation non trivial.

    Parameters
    ----------
    truth : dict
        Table de vérité.
    I : int, optional
        Nombre de zones. Par défaut celui de la table.
    ax : ignored
        Présent pour l'homogénéité des signatures ; la fonction crée sa figure.

    Returns
    -------
    matplotlib.figure.Figure
    """
    if I is None:
        I = truth["I"]

    x = np.linspace(0, 1, 501)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    perm = truth.get("zone_perm")
    suffix = " | zones permutées" if perm is not None else ""
    fig.suptitle(
        f"Vérité terrain | delta cible = {truth['delta_cible']:.3f} | "
        f"décalage = {truth['shift']:+.4f}{suffix}",
        fontsize=12,
    )

    ax = axes[0]
    for name, code in [("p00", "00"), ("p10", "10"),
                       ("p01", "01"), ("p11", "11")]:
        ax.plot(x, eval_func(truth, name, x), lw=2,
                color=CO_TREATMENT_COLORS[code], label=f"$p_{{{code}}}$")
    ax.set_title("Surfaces de réponse par co-traitement")
    ax.set_xlabel("X")
    ax.set_ylabel("probabilité de réponse")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(x, eval_func(truth, "delta", x), color="#d62728", lw=2,
            label=r"$\delta(X)$")
    zone_means = true_delta_zone_means(truth, I)
    centers = (np.arange(I) + 0.5) / I
    ax.bar(centers, zone_means, width=0.9 / I, alpha=0.3, color="#d62728",
           label="moyenne par zone")

    mask = np.asarray(truth.get("mask", np.ones(I)))
    mask_effective = mask[np.asarray(perm)] if perm is not None else mask
    for zi in range(I):
        if mask_effective[zi] == 0:
            ax.axvspan(zi / I, (zi + 1) / I, color="grey", alpha=0.15)
    ax.axhline(0, color="k", lw=1, ls="--")
    for zi in range(1, I):
        ax.axvline(zi / I, color="k", lw=0.5, alpha=0.2)

    ax.set_title("Interaction locale (zones grisées : delta forcé à zéro)")
    ax.set_xlabel("X")
    ax.set_ylabel(r"$\delta$")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    return fig


def plot_densities(q_cells, pi_cells, rho_ref, lambdas, I=None):
    """Densités par co-traitement, composition par zone, et référence.

    Le panneau de gauche montre le biais tel qu'il est tiré, celui du milieu ce
    qu'il devient une fois converti en probabilités d'appartenance, et celui de
    droite la distribution qui définit l'estimande.

    Parameters
    ----------
    q_cells, pi_cells : dict of str to ndarray
        Densités et compositions.
    rho_ref : ndarray
        Distribution de référence.
    lambdas : dict of str to float
        Intensités de biais, pour le titre.
    I : int, optional
        Nombre de zones.

    Returns
    -------
    matplotlib.figure.Figure
    """
    if I is None:
        I = len(rho_ref)
    centers = (np.arange(I) + 0.5) / I

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(
        f"Mécanisme de biais | lambda = {lambdas} | "
        f"référence = {'uniforme sur X' if config.ESTIMAND_REFERENCE == 'uniform_x' else 'C' + config.REF_CELL}",
        fontsize=12,
    )

    for ab in config.CO_TREATMENTS:
        axes[0].plot(centers, q_cells[ab], "o-", ms=4, lw=2,
                     color=CO_TREATMENT_COLORS[ab], label=f"$q_{{{ab}}}$")
        axes[1].plot(centers, pi_cells[ab], "o-", ms=4, lw=2,
                     color=CO_TREATMENT_COLORS[ab], label=r"$\pi_{%s}$" % ab)

    axes[0].set_title("Densité spatiale par co-traitement")
    axes[1].set_title("Composition en co-traitements par zone")
    axes[2].bar(centers, rho_ref, width=0.9 / I, color="#c0392b", alpha=0.8)
    axes[2].set_title(
        "Distribution de référence (uniforme sur X)"
        if config.ESTIMAND_REFERENCE == "uniform_x"
        else f"Distribution de référence (C{config.REF_CELL})"
    )

    for ax in axes:
        ax.set_xlabel("X (centre de zone)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    return fig


def plot_population(df, lambdas=None, bins=40):
    """Distribution empirique de X dans chaque co-traitement.

    C'est la figure qui rend le décalage visible : chaque co-traitement se
    concentre sur une région différente de X, et la ligne pointillée marque la
    densité uniforme qu'aurait une affectation aléatoire.

    Parameters
    ----------
    df : pandas.DataFrame
        La population.
    lambdas : dict, optional
        Intensités de biais, pour le titre.
    bins : int, optional
        Nombre de classes de l'histogramme.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5), sharey=True)
    title = "Distribution de X par co-traitement"
    if lambdas is not None:
        title += f" | lambda = {lambdas}"
    fig.suptitle(title, fontsize=12)

    edges = np.linspace(0, 1, bins + 1)
    for ax, ab in zip(axes, config.CO_TREATMENTS):
        group = df[df["cell"] == ab]
        ax.hist(group["X"], bins=edges, density=True, alpha=0.85,
                color=CO_TREATMENT_COLORS[ab])
        ax.axhline(1.0, color="k", lw=1, ls="--")
        ax.set_title(f"C{ab} | n = {len(group):,}", fontsize=10)
        ax.set_xlim(0, 1)
        ax.set_xlabel("X")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("densité")

    plt.tight_layout()
    return fig


def plot_zone_counts(df):
    """Effectif de chaque co-traitement dans chaque zone.

    Diagnostic de positivité : là où une courbe touche zéro, la double
    différence n'a plus ses quatre termes et l'interaction n'est pas estimable.

    Parameters
    ----------
    df : pandas.DataFrame
        La population, avec une colonne ``zi``.

    Returns
    -------
    matplotlib.figure.Figure
    """
    I = int(df["zi"].max()) + 1
    centers = (np.arange(I) + 0.5) / I

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle("Effectifs par zone et co-traitement", fontsize=12)
    for ab in config.CO_TREATMENTS:
        counts = df[df["cell"] == ab].groupby("zi").size()
        values = np.array([counts.get(z, 0) for z in range(I)])
        ax.plot(centers, values, "o-", ms=4, lw=2,
                color=CO_TREATMENT_COLORS[ab], label=f"C{ab}")
    ax.axhline(0, color="k", lw=1, ls=":")
    ax.set_xlabel("X (centre de zone)")
    ax.set_ylabel("effectif")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    return fig


def plot_response_rate(df):
    """Taux de réponse observé par zone et co-traitement.

    L'écart vertical entre les courbes est ce que les estimateurs cherchent à
    interpréter — et qui mélange effet du traitement et composition tant que les
    profils diffèrent.

    Parameters
    ----------
    df : pandas.DataFrame
        La population.

    Returns
    -------
    matplotlib.figure.Figure
    """
    I = int(df["zi"].max()) + 1
    centers = (np.arange(I) + 0.5) / I

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle("Taux de réponse par zone et co-traitement", fontsize=12)
    for ab in config.CO_TREATMENTS:
        means = df[df["cell"] == ab].groupby("zi")["Y"].mean()
        values = np.array([means.get(z, np.nan) for z in range(I)])
        ax.plot(centers, values, "o-", ms=4, lw=2,
                color=CO_TREATMENT_COLORS[ab], label=f"C{ab}")
    ax.set_xlabel("X (centre de zone)")
    ax.set_ylabel(r"$\mathbb{E}[Y]$")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    return fig