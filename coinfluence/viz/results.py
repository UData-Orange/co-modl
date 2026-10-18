"""Figures agrégées : les courbes de résultats du rapport.

Une figure par question de recherche. Toutes sont tracées en fonction de
l'intensité **moyenne** de biais, qui agrège des configurations en nombre très
inégal — ``1, 4, 10, 16, 19, 16, 10, 4, 1`` de gauche à droite. Le bruit
d'échantillonnage est donc nettement plus élevé aux deux extrémités, et les
comparaisons point à point près des bords sont à prendre avec précaution.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .. import config

__all__ = [
    "plot_rmse",
    "plot_detection",
    "plot_local_sign_error",
    "plot_local_rmse",
    "plot_coverage",
    "plot_bias_distribution",
    "plot_local_error_distribution",
    "plot_vs_sample_size",
    "plot_recovery",
    "plot_recovery_sweep",
]


def _label(method: str) -> str:
    return config.METHOD_LABELS.get(method, method)


def _aggregate(metrics, column, methods=None):
    """Moyenne d'une colonne par cible, intensité moyenne et méthode."""
    frame = metrics
    if methods is not None:
        frame = frame[frame["methode"].isin(methods)]
    return (
        frame.groupby(["delta_cible", "lambda_global", "methode"])
        .agg(**{column: (column, "mean")})
        .reset_index()
    )


def _panels(metrics, title, width=7, height=5):
    deltas = sorted(metrics["delta_cible"].unique())
    fig, axes = plt.subplots(
        1, len(deltas), figsize=(width * len(deltas), height), squeeze=False
    )
    fig.suptitle(title, fontsize=13)
    return fig, axes[0], deltas


def plot_rmse(metrics):
    """RMSE globale en fonction de l'intensité de biais — répond à Q1.

    Le point d'ancrage est l'origine : à intensité nulle, les cinq estimateurs
    doivent être confondus. C'est le contrôle qui garantit que les méthodes
    correctrices ne coûtent rien quand il n'y a rien à corriger, et donc que
    toute séparation observée ensuite est bien imputable au biais.

    Parameters
    ----------
    metrics : pandas.DataFrame
        Sortie de :func:`~coinfluence.evaluation.compute_metrics`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    aggregated = _aggregate(metrics, "rmse", config.METHODS)
    fig, axes, deltas = _panels(
        metrics,
        "RMSE globale (référence = uniforme sur X)"
        if config.ESTIMAND_REFERENCE == "uniform_x"
        else f"RMSE globale (référence = C{config.REF_CELL})",
    )
    for ax, delta in zip(axes, deltas):
        subset = aggregated[np.isclose(aggregated["delta_cible"], delta)]
        for method in config.METHODS:
            series = subset[subset["methode"] == method].sort_values(
                "lambda_global"
            )
            if series.empty:
                continue
            ax.plot(series["lambda_global"], series["rmse"], "o-", lw=2, ms=4,
                    color=config.COLORS.get(method), label=_label(method))
        ax.set_title(rf"$\Delta_{{cible}}$ = {delta}")
        ax.set_xlabel(r"$\lambda_{global}$")
        ax.set_ylabel("RMSE")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    return fig


def plot_detection(metrics):
    """Taux de détection en fonction de l'intensité de biais — répond à Q2.

    Les deux panneaux se lisent **ensemble**. À interaction nulle, toute
    détection est un faux positif et le taux devrait rester au niveau nominal de
    5 %, marqué en pointillés. À interaction non nulle, la détection est
    correcte.

    Un estimateur qui détecte quasiment toujours a raison chaque fois que la
    vérité est non nulle, ce qui n'est pas un mérite : son taux ne porte aucune
    information sur les données. C'est pourquoi le panneau de droite ne
    s'interprète jamais seul.

    Parameters
    ----------
    metrics : pandas.DataFrame
        Métriques agrégées.

    Returns
    -------
    matplotlib.figure.Figure
    """
    aggregated = _aggregate(metrics, "taux_detection", config.METHODS)
    fig, axes, deltas = _panels(
        metrics, "Taux de détection au seuil de 95 %"
    )
    for ax, delta in zip(axes, deltas):
        subset = aggregated[np.isclose(aggregated["delta_cible"], delta)]
        for method in config.METHODS:
            series = subset[subset["methode"] == method].sort_values(
                "lambda_global"
            )
            if series.empty:
                continue
            ax.plot(series["lambda_global"], series["taux_detection"], "o-",
                    lw=2, ms=4, color=config.COLORS.get(method),
                    label=_label(method))
        # Le vocabulaire est délibéré : « taux de détection » et non
        # « puissance », qui présupposerait un niveau de test contrôlé — ce que
        # le panneau de gauche montre justement en défaut.
        role = (
            "toute détection est un faux positif"
            if np.isclose(delta, 0.0)
            else "la détection est correcte"
        )
        ax.set_title(rf"$\Delta_{{cible}}$ = {delta} — {role}")
        ax.set_xlabel(r"$\lambda_{global}$")
        ax.set_ylabel("taux de détection")
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
        if np.isclose(delta, 0.0):
            ax.axhline(0.05, color="k", lw=1, ls=":")
    plt.tight_layout()
    return fig


def plot_local_sign_error(metrics):
    """Taux d'erreur de signe local — répond à Q3.

    La référence sans partition est plate par construction : elle ne se dégrade
    pas avec le biais parce qu'elle n'a jamais rien localisé. Elle fixe le
    niveau au-dessus duquel un estimateur ne peut être dit localiser.

    Parameters
    ----------
    metrics : pandas.DataFrame
        Métriques agrégées.

    Returns
    -------
    matplotlib.figure.Figure
    """
    available = [
        m for m in metrics["methode"].unique()
        if "locsignerr_moy" in metrics.columns
        and metrics.loc[metrics["methode"] == m, "locsignerr_moy"].notna().any()
    ]
    if not available:
        raise ValueError(
            "aucune erreur de signe locale disponible — relancer avec B >= 2"
        )
    aggregated = _aggregate(metrics, "locsignerr_moy", available)
    fig, axes, deltas = _panels(
        metrics, "Taux d'erreur de signe local (pondération uniforme)"
    )
    for ax, delta in zip(axes, deltas):
        subset = aggregated[np.isclose(aggregated["delta_cible"], delta)]
        for method in available:
            series = subset[subset["methode"] == method].sort_values(
                "lambda_global"
            )
            if series.empty:
                continue
            ax.plot(series["lambda_global"], series["locsignerr_moy"], "o-",
                    lw=2, ms=4, color=config.COLORS.get(method),
                    label=_label(method))
        ax.set_title(rf"$\Delta_{{cible}}$ = {delta}")
        ax.set_xlabel(r"$\lambda_{global}$")
        ax.set_ylabel("taux d'erreur de signe")
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    return fig


def plot_local_rmse(metrics):
    """RMSE locale moyenne par méthode.

    Complète le taux d'erreur de signe : deux estimateurs peuvent se tromper de
    signe aussi souvent tout en différant nettement par l'amplitude de leurs
    écarts.

    Parameters
    ----------
    metrics : pandas.DataFrame
        Métriques agrégées.

    Returns
    -------
    matplotlib.figure.Figure
    """
    available = [
        m for m in config.LOCAL_METHODS
        if metrics.loc[metrics["methode"] == m, "localrmse_moy"].notna().any()
    ]
    aggregated = _aggregate(metrics, "localrmse_moy", available)
    fig, axes, deltas = _panels(metrics, "RMSE locale moyenne")
    for ax, delta in zip(axes, deltas):
        subset = aggregated[np.isclose(aggregated["delta_cible"], delta)]
        for method in available:
            series = subset[subset["methode"] == method].sort_values(
                "lambda_global"
            )
            if series.empty:
                continue
            ax.plot(series["lambda_global"], series["localrmse_moy"], "o-",
                    lw=2, ms=4, color=config.COLORS.get(method),
                    label=_label(method))
        ax.set_title(rf"$\Delta_{{cible}}$ = {delta}")
        ax.set_xlabel(r"$\lambda_{global}$")
        ax.set_ylabel("RMSE locale")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    return fig


def plot_coverage(metrics):
    """Couverture empirique des intervalles de confiance bootstrap.

    Diagnostic direct de calibration : la couverture devrait valoir 0,95. Un
    décrochage signale que les intervalles sont trop étroits, ce qui explique
    les taux de faux positifs élevés observés sur la figure de détection.

    Parameters
    ----------
    metrics : pandas.DataFrame
        Métriques agrégées.

    Returns
    -------
    matplotlib.figure.Figure
    """
    aggregated = _aggregate(metrics, "coverage", config.METHODS)
    fig, axes, deltas = _panels(
        metrics, "Couverture empirique de l'intervalle bootstrap à 95 %"
    )
    for ax, delta in zip(axes, deltas):
        subset = aggregated[np.isclose(aggregated["delta_cible"], delta)]
        for method in config.METHODS:
            series = subset[subset["methode"] == method].sort_values(
                "lambda_global"
            )
            if series.empty:
                continue
            ax.plot(series["lambda_global"], series["coverage"], "o-", lw=2,
                    ms=4, color=config.COLORS.get(method), label=_label(method))
        ax.axhline(0.95, color="k", lw=1, ls=":")
        ax.set_title(rf"$\Delta_{{cible}}$ = {delta}")
        ax.set_xlabel(r"$\lambda_{global}$")
        ax.set_ylabel("couverture")
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    return fig


def plot_bias_distribution(results, lambda_global=1.0):
    """Distribution des biais globaux, en violons.

    La RMSE agrège biais systématique et dispersion en un seul chiffre ; les
    violons les séparent. Un estimateur centré mais dispersé et un estimateur
    étroit mais décalé peuvent avoir la même RMSE sans avoir le même défaut.

    Parameters
    ----------
    results : pandas.DataFrame
        Résultats bruts, une ligne par réplication.
    lambda_global : float, optional
        Intensité moyenne à laquelle se placer.

    Returns
    -------
    matplotlib.figure.Figure
    """
    subset = results[np.isclose(results["lambda_global"], lambda_global)]
    fig, axes, deltas = _panels(
        results, f"Distribution des biais | lambda moyen = {lambda_global}"
    )
    for ax, delta in zip(axes, deltas):
        frame = subset[np.isclose(subset["delta_cible"], delta)]
        data, kept = [], []
        for method in config.METHODS:
            column = f"bias_{method}"
            if column not in frame.columns:
                continue
            values = frame[column].dropna().values
            if values.size:
                data.append(values)
                kept.append(method)
        if not data:
            ax.set_title(rf"$\Delta_{{cible}}$ = {delta} (aucune donnée)")
            continue
        parts = ax.violinplot(data, positions=range(len(kept)),
                              showmedians=True, showextrema=False)
        for body, method in zip(parts["bodies"], kept):
            body.set_facecolor(config.COLORS.get(method, "#7f7f7f"))
            body.set_alpha(0.7)
        parts["cmedians"].set_color("black")
        ax.axhline(0, color="k", lw=1, ls="--")
        ax.set_xticks(range(len(kept)))
        ax.set_xticklabels([_label(m) for m in kept], rotation=30,
                           ha="right", fontsize=8)
        ax.set_title(rf"$\Delta_{{cible}}$ = {delta}")
        ax.set_ylabel("biais")
        ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    return fig


def plot_local_error_distribution(results, lambda_global=1.0):
    """Distribution des erreurs locales, toutes zones et réplications confondues.

    Révèle si les erreurs locales sont systématiquement signées — un vrai biais
    — ou simplement dispersées autour de zéro, ce que le taux d'erreur de signe
    ne distingue pas.

    Parameters
    ----------
    results : pandas.DataFrame
        Résultats bruts.
    lambda_global : float, optional
        Intensité moyenne à laquelle se placer.

    Returns
    -------
    matplotlib.figure.Figure
    """
    subset = results[np.isclose(results["lambda_global"], lambda_global)]
    fig, axes, deltas = _panels(
        results,
        f"Erreurs locales estimées moins vraies | lambda moyen = {lambda_global}",
    )
    for ax, delta in zip(axes, deltas):
        frame = subset[np.isclose(subset["delta_cible"], delta)]
        data, kept = [], []
        for method in config.LOCAL_METHODS:
            column = f"locerr_{method}"
            if column not in frame.columns or frame.empty:
                continue
            pooled = np.concatenate(frame[column].values) if len(frame) else np.array([])
            pooled = pooled[np.isfinite(pooled)] if pooled.size else pooled
            if pooled.size:
                data.append(pooled)
                kept.append(method)
        if not data:
            ax.set_title(rf"$\Delta_{{cible}}$ = {delta} (aucune donnée)")
            continue
        parts = ax.violinplot(data, positions=range(len(kept)),
                              showmedians=True, showextrema=False)
        for body, method in zip(parts["bodies"], kept):
            body.set_facecolor(config.COLORS.get(method, "#7f7f7f"))
            body.set_alpha(0.7)
        parts["cmedians"].set_color("black")
        ax.axhline(0, color="k", lw=1, ls="--")
        ax.set_xticks(range(len(kept)))
        ax.set_xticklabels([_label(m) for m in kept], rotation=30,
                           ha="right", fontsize=8)
        ax.set_title(rf"$\Delta_{{cible}}$ = {delta}")
        ax.set_ylabel(r"$\hat\delta - \delta$")
        ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    return fig


def plot_vs_sample_size(metrics, lambda_global=1.0):
    """Comportement des métriques en fonction de la taille d'échantillon.

    Sert à distinguer ce qui relève du bruit d'estimation, qui s'efface quand N
    croît, de ce qui relève d'un biais structurel, qui persiste.

    Parameters
    ----------
    metrics : pandas.DataFrame
        Métriques issues de
        :func:`~coinfluence.pipeline.run_experiment_vs_n`.
    lambda_global : float, optional
        Intensité moyenne à laquelle se placer.

    Returns
    -------
    matplotlib.figure.Figure

    Raises
    ------
    ValueError
        Si la colonne ``N_used`` est absente.
    """
    if "N_used" not in metrics.columns:
        raise ValueError(
            "colonne N_used absente : utiliser run_experiment_vs_n"
        )

    subset = metrics[np.isclose(metrics["lambda_global"], lambda_global)]
    deltas = sorted(subset["delta_cible"].unique())
    fig, axes = plt.subplots(
        3, len(deltas), figsize=(7 * len(deltas), 13), squeeze=False
    )
    fig.suptitle(
        f"Comportement en fonction de N | lambda moyen = {lambda_global}",
        fontsize=13,
    )

    rows = [
        ("rmse", config.METHODS, "RMSE globale"),
        ("localrmse_moy", config.LOCAL_METHODS, "RMSE locale"),
        ("locsignerr_moy", config.LOCAL_METHODS, "erreur de signe locale"),
    ]

    for col, delta in enumerate(deltas):
        frame = subset[np.isclose(subset["delta_cible"], delta)]
        for row, (column, methods, ylabel) in enumerate(rows):
            ax = axes[row, col]
            for method in methods:
                series = frame[frame["methode"] == method].sort_values("N_used")
                if series.empty or series[column].isna().all():
                    continue
                ax.plot(series["N_used"], series[column], "o-", lw=2, ms=4,
                        color=config.COLORS.get(method), label=_label(method))
            ax.set_xscale("log")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
            if col == 0:
                ax.set_ylabel(ylabel)
            if row == 0:
                ax.set_title(rf"$\Delta_{{cible}}$ = {delta}")
            if row == len(rows) - 1:
                ax.set_xlabel("N")
    plt.tight_layout()
    return fig

def plot_recovery(results):
    """Nombre de parties élémentaires trouvées en fonction de N."""
    agg = (results.groupby("N")
           .agg(R_moy=("R", "mean"), R_std=("R", "std"), n=("R", "count"))
           .reset_index())

    I = int(results["I"].iloc[0])
    forme = results["shape"].iloc[0]
    amplitude = results["amplitude"].iloc[0]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(agg["N"], agg["R_moy"], yerr=agg["R_std"].fillna(0),
                fmt="o-", lw=2, ms=6, capsize=3, color="#1f77b4")
    ax.axhline(I, color="#d62728", ls="--", lw=1.5, label=f"I vrai = {I}")
    ax.set_xscale("log")
    ax.set_xlabel("N (échelle logarithmique)")
    ax.set_ylabel("nombre d'intervalles trouvés")
    ax.set_title(f"Intervalles retrouvés vs N — forme « {forme} », "
                 f"amplitude {amplitude}")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    return fig, agg


def plot_recovery_sweep(results, parametre, mesures=("R")):
    """Compare plusieurs valeurs d'un paramètre sur le même graphique.

    Sert à lire l'effet de l'amplitude, de la forme ou du biais sur le seuil de
    détection : une courbe par valeur, toutes superposées.

    Parameters
    ----------
    results : pandas.DataFrame
        Sortie de :func:`~coinfluence.experiments.sweep`.
    parametre : str
        Nom de la colonne balayée.
    mesures : tuple of str, optional
        Mesures à tracer, une par panneau.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    valeurs = list(dict.fromkeys(results[parametre]))
    I = int(results["I"].iloc[0])

    cibles = {"R": I, "ari": 1.0, "rappel": 1.0}
    etiquettes = {
        "R": "parties élémentaires trouvées",
        "ari": "indice de Rand ajusté",
        "rappel": "frontières retrouvées",
    }

    fig, axes = plt.subplots(1, len(mesures), figsize=(7 * len(mesures), 5),
                             squeeze=False)
    axes = axes[0]
    couleurs = plt.get_cmap("viridis", max(len(valeurs), 2))

    for k, valeur in enumerate(valeurs):
        sub = results[results[parametre] == valeur]
        agg = sub.groupby("N")[list(mesures)].mean().reset_index()
        for ax, mesure in zip(axes, mesures):
            ax.plot(agg["N"], agg[mesure], "o-", lw=2, ms=5,
                    color=couleurs(k), label=f"{parametre} = {valeur}")

    for ax, mesure in zip(axes, mesures):
        ax.axhline(cibles[mesure], color="#d62728", ls="--", lw=1.5,
                   label=f"vérité = {cibles[mesure]:g}")
        ax.set_xscale("log")
        ax.set_xlabel("N (échelle logarithmique)")
        ax.set_ylabel(etiquettes[mesure])
        if mesure in ("ari", "rappel"):
            ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    fig.suptitle(f"Effet de « {parametre} » sur le recouvrement", fontsize=13)
    plt.tight_layout()
    return fig