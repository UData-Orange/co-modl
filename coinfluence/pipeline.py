"""Orchestration : d'un scénario unique à la campagne complète.

Ce module enchaîne génération, estimation, bootstrap et évaluation. Il contient
les points d'entrée que l'on appelle depuis un notebook ou une ligne de
commande.

Deux niveaux d'usage :

- :func:`run_one_scenario` traite une configuration et une réplication. C'est la
  brique unitaire, exécutée en parallèle par la campagne.
- :func:`run_experiment` balaie la grille factorielle complète.

Grille expérimentale
--------------------
L'intensité de biais de chaque co-traitement prend indépendamment ses valeurs
dans ``{0, 0.5, 1}``, ce qui donne ``3**4 = 81`` configurations. Les figures sont
indexées par l'intensité **moyenne**, qui prend neuf valeurs équiréparties sur
[0, 1].

Chaque abscisse agrège donc toutes les configurations de même moyenne, en nombre
très inégal — ``1, 4, 10, 16, 19, 16, 10, 4, 1`` de gauche à droite, coefficients
de ``(1+x+x²)⁴``. Les deux extrémités reposent sur une configuration unique
contre dix-neuf au centre : le bruit d'échantillonnage est nettement plus élevé
aux bords, ce dont il faut tenir compte à la lecture.

Exemples
--------
>>> from coinfluence.pipeline import build_lambda_scenarios
>>> len(build_lambda_scenarios())
81
"""

from __future__ import annotations

import logging
import os
from itertools import product

import numpy as np
import pandas as pd

from . import config
from .dgp import (
    draw_truth, make_scenario, true_delta_zone_means, true_global_delta, eval_func,
)
from .estimators import (
    compute_dr_weights_and_mu, estimate_dr, estimate_grouping_comodl,
    estimate_homo, estimate_naive, estimate_simple_comodl,
    fit_grouping_comodl, modl_cuts, modl_target,
)
from .estimators.discretization import labels_from_cuts
from .evaluation import evaluate_on_true_zones, local_proj_all, local_rmse_all

logger = logging.getLogger(__name__)


def empty_cell_stats(df, cuts, I) -> dict:
    """Cellules (co-traitement, partie) vides, par zone génératrice et par région MODL."""
    cell_idx = df["cell"].map({ab: k for k, ab in enumerate(config.CO_TREATMENTS)})
    cell_idx = cell_idx.to_numpy(dtype=int)

    def table(part, n_parts):
        counts = np.zeros((len(config.CO_TREATMENTS), n_parts), dtype=int)
        ok = part >= 0
        np.add.at(counts, (cell_idx[ok], part[ok]), 1)
        return counts

    zone = table(df["zi"].to_numpy(dtype=int), I)
    out = {
        "n_cells_zone": int(zone.size),
        "n_empty_zone": int((zone == 0).sum()),
        "min_count_zone": int(zone.min()),
        "n_cells_region": np.nan, "n_empty_region": np.nan,
    }
    if cuts is not None:
        region = table(labels_from_cuts(df, cuts), len(cuts["X"]) - 1)
        out["n_cells_region"] = int(region.size)
        out["n_empty_region"] = int((region == 0).sum())
    return out

__all__ = [
    "estimate_all",
    "bootstrap_ci",
    "run_one_scenario",
    "run_experiment",
    "run_experiment_vs_n",
    "build_lambda_scenarios",
]


def estimate_all(
    df, rng, return_cuts=False, cuts=None, dr=None, return_dr=False,
    shared=None,
):
    """Applique tous les estimateurs globaux à une même population.

    Les objets coûteux — coupures de discrétisation, modèles du doublement
    robuste, ajustement CO-MODL — sont partagés plutôt que recalculés. C'est ce
    qui rend le bootstrap praticable : sans réutilisation des coupures, chaque
    rééchantillonnage relancerait Khiops.

    Parameters
    ----------
    df : pandas.DataFrame
        La population.
    rng : numpy.random.Generator
        Générateur aléatoire.
    return_cuts, return_dr : bool, optional
        Retourner aussi les coupures et les modèles ajustés.
    cuts : dict, optional
        Coupures déjà calculées.
    dr : tuple, optional
        ``(e_mat, mu_hat)`` déjà ajustés.
    shared : dict, optional
        Cache d'ajustements CO-MODL.

    Returns
    -------
    dict, et selon les drapeaux, les coupures et les modèles.
    """
    out = {m: np.nan for m in config.METHODS}

    if "naive" in config.METHODS:
        out["naive"] = estimate_naive(df)
    if "homo" in config.METHODS:
        out["homo"] = estimate_homo(df, rng)

    if dr is None and "dr" in config.METHODS:
        try:
            dr = compute_dr_weights_and_mu(df)
        except Exception as exc:
            logger.warning("ajustement du doublement robuste échoué : %s", exc)
            dr = None
    if "dr" in config.METHODS and dr is not None:
        e_mat, mu_hat = dr
        out["dr"] = estimate_dr(
            df, e_mat, mu_hat, lambda_switch=config.LAMBDA_SWITCH
        )

    comodl_methods = [m for m in config.METHOD_PRIORS if m in config.METHODS]
    needs_cuts = comodl_methods or "simple_comodl" in config.METHODS

    if needs_cuts:
        if cuts is None:
            try:
                cuts = modl_cuts(df, modl_target(df))
            except Exception as exc:
                logger.warning("discrétisation Khiops échouée : %s", exc)
                cuts = None

        if cuts is not None:
            if "simple_comodl" in config.METHODS:
                out["simple_comodl"] = estimate_simple_comodl(df, cuts)

            # Chaque variante de CO-MODL est ajustée sous son propre prior, et
            # mise en cache sous une clé qui le nomme. Sans cette distinction,
            # deux variantes partageraient le même ajustement et produiraient
            # silencieusement le même résultat.
            for method in comodl_methods:
                prior_mode = config.METHOD_PRIORS[method]
                cache_key = f"fit_{prior_mode}"
                fit = None if shared is None else shared.get(cache_key)
                if fit is None:
                    fit = fit_grouping_comodl(
                        df, cuts, rng=rng, prior_mode=prior_mode
                    )
                    if shared is not None:
                        shared[cache_key] = fit
                        # alias historique, pour l'évaluation locale
                        if method == "grouping_comodl":
                            shared["grouping_comodl"] = fit
                out[method] = estimate_grouping_comodl(df, cuts, fit=fit)

    if return_cuts and return_dr:
        return out, cuts, dr
    if return_cuts:
        return out, cuts
    if return_dr:
        return out, dr
    return out


def bootstrap_ci(df, point, rng, n_boot=None, ci_mode=None, cuts=None, I=None):
    """Intervalles de confiance bootstrap, globaux et locaux.

    Les coupures de discrétisation sont **réutilisées** d'un rééchantillonnage à
    l'autre. C'est un choix délibéré : relancer la discrétisation à chaque
    réplique ferait varier la partition elle-même, mélangeant l'incertitude
    d'estimation et celle de sélection de modèle, pour un coût de calcul
    prohibitif.

    Parameters
    ----------
    df : pandas.DataFrame
        La population.
    point : dict
        Estimations ponctuelles, servant de centre en mode ``'normal'``.
    rng : numpy.random.Generator
        Générateur aléatoire.
    n_boot : int, optional
        Nombre de rééchantillonnages.
    ci_mode : {'normal', 'percentile'}, optional
        Construction de l'intervalle.
    cuts : dict, optional
        Coupures partagées.
    I : int, optional
        Nombre de zones, pour les cartes locales.

    Returns
    -------
    dict
        Bornes, écarts-types et valeurs bootstrap par méthode, plus la clé
        ``_local_boot`` contenant les cartes locales rééchantillonnées.
    """
    n_boot = config.B if n_boot is None else n_boot
    ci_mode = config.CI_MODE if ci_mode is None else ci_mode
    I = config.I if I is None else I

    values = {m: [] for m in config.METHODS}
    local_values: dict[str, list] = {}
    n = len(df)

    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        df_boot = df.iloc[idx].reset_index(drop=True)
        shared_boot: dict = {}
        estimates, dr_boot = estimate_all(
            df_boot, rng, cuts=cuts, return_dr=True, shared=shared_boot
        )
        for m in config.METHODS:
            values[m].append(estimates[m])
        projections = local_proj_all(
            df_boot, cuts, I, rng=rng, shared=shared_boot, dr=dr_boot
        )
        for method, vector in projections.items():
            local_values.setdefault(method, []).append(vector)

    out = {}
    for m in config.METHODS:
        arr = np.array(values[m], dtype=float)
        arr = arr[~np.isnan(arr)]
        out[f"{m}_vals"] = arr.tolist()
        if len(arr) == 0 or not np.isfinite(point[m]):
            out[f"{m}_ci_lo"] = np.nan
            out[f"{m}_ci_hi"] = np.nan
            out[f"{m}_sd"] = np.nan
            continue
        sd = float(arr.std(ddof=1)) if len(arr) > 1 else np.nan
        out[f"{m}_sd"] = sd
        if ci_mode == "percentile":
            out[f"{m}_ci_lo"] = float(np.percentile(arr, 2.5))
            out[f"{m}_ci_hi"] = float(np.percentile(arr, 97.5))
        else:
            out[f"{m}_ci_lo"] = point[m] - 1.96 * sd
            out[f"{m}_ci_hi"] = point[m] + 1.96 * sd

    if local_values:
        out["_local_boot"] = {
            m: np.array(v, float) for m, v in local_values.items()
        }
    return out


def _empty_boot() -> dict:
    """Structure de bootstrap vide, quand ``n_boot < 2``."""
    out = {}
    for m in config.METHODS:
        out[f"{m}_vals"] = []
        out[f"{m}_sd"] = np.nan
        out[f"{m}_ci_lo"] = np.nan
        out[f"{m}_ci_hi"] = np.nan
    return out


def _ref_count_by_zone(df, I, ref=None) -> np.ndarray:
    """Effectif du co-traitement de référence dans chaque zone."""
    ref = config.REF_CELL if ref is None else ref
    counts = df[df["cell"] == ref].groupby("zi").size().to_dict()
    return np.array([counts.get(z, 0) for z in range(I)], dtype=float)


def _configure_khiops() -> None:
    """Impose le répertoire temporaire de Khiops, si configuré.

    Nécessaire en exécution parallèle : sans cela, les processus se disputent le
    répertoire temporaire par défaut, ce qui provoque des collisions de fichiers
    et des blocages difficiles à diagnostiquer.
    """
    tmp_dir = config.KHIOPS_TMP_DIR
    if not tmp_dir:
        return
    os.environ["TMPDIR"] = tmp_dir
    try:
        import khiops.core as kh
        kh.get_runner().khiops_temp_dir = tmp_dir
    except Exception as exc:
        logger.warning("configuration de Khiops échouée : %s", exc)


def run_one_scenario(args) -> dict:
    """Exécute une réplication complète : génération, estimation, évaluation.

    Parameters
    ----------
    args : tuple
        ``(delta_cible, lambdas)``, ``(delta_cible, lambdas, n)`` ou
        ``(delta_cible, lambdas, n, seed)`` ou ``(..., seed, truth_seed)``.
        Sans graine, le tirage est non reproductible. Avec ``truth_seed``, la
        table de vérité vient de :func:`~coinfluence.dgp.draw_truth` et est donc
        identique pour tous les vecteurs de lambdas partageant cette graine.

    Returns
    -------
    dict
        Un enregistrement par réplication, prêt à être empilé dans un
        ``DataFrame``.
    """
    _configure_khiops()

    delta_cible, lambdas = args[0], args[1]
    n_override = args[2] if len(args) > 2 else None
    n_used = config.N if n_override is None else n_override
    I = config.I
    seed = args[3] if len(args) > 3 else None
    truth_seed = args[4] if len(args) > 4 else None
    rng = np.random.default_rng(seed)
    if seed is not None:
        np.random.seed(seed % 2**32)  # KFold du doublement robuste (random_state=None)

    truth0 = (
        None if truth_seed is None
        else draw_truth(delta_cible, truth_seed, I)
    )
    truth, pi_cells, rho_ref, df = make_scenario(
        delta_cible, lambdas, rng, n=n_override, I=I, truth0=truth0
    )
    d_true = true_global_delta(truth, rho_ref, I)

    shared: dict = {}
    point, cuts, dr = estimate_all(
        df, rng, return_cuts=True, return_dr=True, shared=shared
    )
    boot = (
        bootstrap_ci(df, point, rng, n_boot=config.B, cuts=cuts, I=I)
        if config.B >= 2 else _empty_boot()
    )

    local_rmse = {m: np.nan for m in config.LOCAL_METHODS}
    if cuts is not None:
        local_rmse = local_rmse_all(df, cuts, truth, shared=shared, dr=dr)

    local_rmse_true = {m: np.nan for m in config.LOCAL_METHODS}
    try:
        local_rmse_true, _, _ = evaluate_on_true_zones(df, truth, I, dr=dr)
    except Exception as exc:
        logger.debug("évaluation sur vraies zones échouée : %s", exc)

    local_errors = {m: [] for m in config.LOCAL_METHODS}
    d_true_zones = true_delta_zone_means(truth, I)
    if cuts is not None:
        try:
            projections = local_proj_all(
                df, cuts, I, rng=rng, shared=shared, dr=dr
            )
            ref_per_zone = (
                _ref_count_by_zone(df, I)
                if config.ESTIMAND_REFERENCE == "cell"
                else np.ones(I, dtype=float)
            )
            for method, vector in projections.items():
                error = np.asarray(vector, float) - d_true_zones
                mask = (ref_per_zone > 0) & np.isfinite(error)
                local_errors[method] = error[mask].tolist()
        except Exception as exc:
            logger.debug("projection locale échouée : %s", exc)

    def detected(lo, hi) -> int:
        if not (np.isfinite(lo) and np.isfinite(hi)):
            return 0
        return int(lo > 0 or hi < 0)

    zone_perm = truth.get("zone_perm")
    record = {
        "reference_target": (
            config.REF_CELL if config.ESTIMAND_REFERENCE == "cell" else "uniform_x"
        ),
        "delta_cible": delta_cible,
        "N_used": n_used,
        "lambda_00": lambdas["00"], "lambda_10": lambdas["10"],
        "lambda_01": lambdas["01"], "lambda_11": lambdas["11"],
        "lambda_global": float(np.mean(list(lambdas.values()))),
        "delta_true_global": d_true,
        "prior_mode": config.METHOD_PRIORS.get("grouping_comodl"),
        "zone_perm": zone_perm.tolist() if zone_perm is not None else None,
        "dtrue_zones": d_true_zones.tolist(),
        **empty_cell_stats(df, cuts, I),
    }

    for m in config.METHODS:
        lo, hi = boot[f"{m}_ci_lo"], boot[f"{m}_ci_hi"]
        record[m] = point[m]
        record[f"{m}_vals"] = boot[f"{m}_vals"]
        record[f"{m}_sd"] = boot[f"{m}_sd"]
        record[f"{m}_ci_lo"] = lo
        record[f"{m}_ci_hi"] = hi
        record[f"bias_{m}"] = point[m] - d_true
        record[f"detected_{m}"] = detected(lo, hi)
        record[f"cover_{m}"] = (
            int(lo <= d_true <= hi)
            if np.isfinite(lo) and np.isfinite(hi) else np.nan
        )

    for m in config.LOCAL_METHODS:
        record[f"localrmse_{m}"] = local_rmse.get(m, np.nan)
        record[f"locerr_{m}"] = local_errors.get(m, [])
        record[f"localrmse_true_{m}"] = local_rmse_true.get(m, np.nan)

    if "_local_boot" in boot:
        for method, boot_curves in boot["_local_boot"].items():
            error_rate = np.nan
            if boot_curves is not None and boot_curves.shape[0] >= 2:
                n_error = n_total = 0
                for z in range(I):
                    column = boot_curves[:, z]
                    column = column[np.isfinite(column)]
                    if len(column) < 2:
                        continue
                    sd, mean = column.std(ddof=1), column.mean()
                    lo, hi = mean - 1.96 * sd, mean + 1.96 * sd
                    estimated = 1 if lo > 0 else (-1 if hi < 0 else 0)
                    value = d_true_zones[z]
                    true_sign = (
                        1 if value > 1e-12 else (-1 if value < -1e-12 else 0)
                    )
                    n_total += 1
                    if estimated != true_sign:
                        n_error += 1
                error_rate = n_error / n_total if n_total > 0 else np.nan
            record[f"locsignerr_{method}"] = error_rate

    return record


def build_lambda_scenarios() -> list[dict[str, float]]:
    """Grille factorielle complète des intensités de biais.

    Returns
    -------
    list of dict
        Les 81 configurations, une par combinaison.

    Examples
    --------
    >>> scenarios = build_lambda_scenarios()
    >>> len(scenarios)
    81
    >>> scenarios[0]
    {'00': 0, '10': 0, '01': 0, '11': 0}
    """
    return [
        {"00": l00, "10": l10, "01": l01, "11": l11}
        for l00, l10, l01, l11 in product(
            config.LAMBDA_00_LIST, config.LAMBDA_10_LIST,
            config.LAMBDA_01_LIST, config.LAMBDA_11_LIST,
        )
    ]


def run_experiment(deltas=None, n_replications=None, n_workers=None):
    """Campagne complète sur la grille factorielle.

    Parameters
    ----------
    deltas : list of float, optional
        Valeurs cibles de l'interaction.
    n_replications : int, optional
        Réplications par configuration.
    n_workers : int, optional
        Processus parallèles.

    Returns
    -------
    pandas.DataFrame
        Une ligne par réplication, à passer à
        :func:`~coinfluence.evaluation.compute_metrics`.
    """
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from tqdm import tqdm

    deltas = config.DELTAS if deltas is None else deltas
    n_replications = (
        config.S if n_replications is None else n_replications
    )
    n_workers = config.N_WORKERS if n_workers is None else n_workers

    scenarios = build_lambda_scenarios()
    tasks = [
        (delta, lambdas)
        for delta in deltas
        for lambdas in scenarios
        for _ in range(n_replications)
    ]

    print(
        f"Lancement : {len(tasks)} tâches | {len(scenarios)} configurations | "
        f"{n_replications} réplications | I={config.I} zones | "
        f"N={config.N:,} | S={config.S} | B={config.B} | eta={config.ETA} | "
        f"ref={'C' + config.REF_CELL if config.ESTIMAND_REFERENCE == 'cell' else 'uniform_x'}"
        )

    records, errors = [], []
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = {executor.submit(run_one_scenario, t): t for t in tasks}
        for future in tqdm(as_completed(futures), total=len(futures)):
            task = futures[future]
            try:
                records.append(future.result())
            except Exception as exc:
                errors.append((task, str(exc)))
                logger.error(
                    "échec (delta=%s, lambda=%s) : %s", task[0], task[1], exc
                )

    print(f"\n{len(records)}/{len(tasks)} tâches réussies.")
    if errors:
        print(f"{len(errors)} échecs — voir les journaux.")

    return (
        pd.DataFrame(records)
        .sort_values(["delta_cible", "lambda_global"])
        .reset_index(drop=True)
    )


def run_experiment_vs_n(
    n_list=None, lambda_levels=None, n_replications=None, deltas=None,
    n_workers=None,
):
    """Étude du comportement en fonction de la taille d'échantillon.

    Parameters
    ----------
    n_list : list of int, optional
        Tailles à balayer.
    lambda_levels : list of float, optional
        Intensités de biais, appliquées uniformément aux quatre co-traitements.
    n_replications : int, optional
        Réplications par point.
    deltas : list of float, optional
        Valeurs cibles.
    n_workers : int, optional
        Processus parallèles.

    Returns
    -------
    pandas.DataFrame
        Résultats bruts, avec une colonne ``N_used``.
    """
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from tqdm import tqdm

    n_list = [20000, 50000, 100000, 200000, 400000] if n_list is None else n_list
    lambda_levels = [0.0, 0.5, 1.0] if lambda_levels is None else lambda_levels
    n_replications = 20 if n_replications is None else n_replications
    deltas = config.DELTAS if deltas is None else deltas
    n_workers = config.N_WORKERS if n_workers is None else n_workers

    tasks = [
        (delta, {ab: level for ab in config.CO_TREATMENTS}, n)
        for delta in deltas
        for level in lambda_levels
        for n in n_list
        for _ in range(n_replications)
    ]

    print(f"Étude vs N : {len(tasks)} tâches | N ∈ {n_list}")

    records = []
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = {executor.submit(run_one_scenario, t): t for t in tasks}
        for future in tqdm(as_completed(futures), total=len(futures)):
            try:
                records.append(future.result())
            except Exception as exc:
                logger.error("échec : %s", exc)

    return (
        pd.DataFrame(records)
        .sort_values(["delta_cible", "lambda_global", "N_used"])
        .reset_index(drop=True)
    )