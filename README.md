# coinfluence

Ce document décrit **le code** : structures de données, signatures, flux
d'appel, paramètres, points d'extension. Pour une prise en main guidée,
`tutoriel.ipynb`.

---

## Sommaire

1. [Dépendance](#1-installation)
2. [Points d'entrée](#2-points-dentrée)
3. [Structures de données](#3-structures-de-données)
4. [Arborescence](#4-arborescence)
5. [Référence par module](#5-référence-par-module)
6. [Flux d'appel](#6-flux-dappel)
7. [Paramètres de configuration](#7-paramètres-de-configuration)
8. [Colonnes des résultats](#8-colonnes-des-résultats)
9. [Étendre le code](#9-étendre-le-code)

---

## 1. Dépendance


| Dépendance | Utilisée par |
|---|---|
| numpy, pandas | partout |
| scipy | `estimators.homogenization` (Kolmogorov–Smirnov) |
| scikit-learn | `estimators.doubly_robust` (validation croisée) |
| xgboost | `estimators.doubly_robust` (propension, réponse) |
| khiops | `estimators.discretization` (discrétisation supervisée) |
| matplotlib | `viz` |
| tqdm | `pipeline` (barre de progression) |


---

## 2. Points d'entrée

Quatre niveaux d'usage, du plus fin au plus large.

### Un estimateur isolé

```python
from coinfluence.estimators import estimate_grouping_comodl, modl_cuts

cuts = modl_cuts(df)
delta = estimate_grouping_comodl(df, cuts)
```

### Tous les estimateurs sur une population

```python
from coinfluence.pipeline import estimate_all

estimates, cuts, dr = estimate_all(df, rng, return_cuts=True, return_dr=True)
# estimates : {'naive': ..., 'dr': ..., 'homo': ..., 'simple_comodl': ..., ...}
```

### Une réplication complète, avec bootstrap et évaluation locale

```python
from coinfluence.pipeline import run_one_scenario

record = run_one_scenario((0.1, {c: 0.5 for c in config.CO_TREATMENTS}, 50_000))
# -> dict d'une centaine de clés, voir §8
```

### Une campagne

```python
from coinfluence.pipeline import run_experiment
from coinfluence.evaluation import compute_metrics

resultats = run_experiment()          # DataFrame, une ligne par réplication
metriques = compute_metrics(resultats) # DataFrame, une ligne par (config, méthode)
```

### Inspection visuelle

```python
from coinfluence import viz

sortie = viz.run_diagnostics(delta_cible=0.0, lambdas=1.0, n=60_000, I=10)
# 13 figures + les objets intermédiaires
```

---

## 3. Structures de données

Cinq structures circulent dans tout le code. Les connaître suffit à lire
n'importe quelle fonction.

### `df` — la population

`pandas.DataFrame`, une ligne par individu.

| Colonne | Type | Sens |
|---|---|---|
| `X` | float dans [0, 1] | covariable |
| `zi` | int | indice de zone génératrice (synthétique uniquement) |
| `cell` | str parmi `'00' '10' '01' '11'` | co-traitement |
| `TA`, `TB` | int 0/1 | traitements reçus, redondants avec `cell` |
| `Y` | int 0/1 | issue observée |
| `p_true` | float | probabilité vraie du tirage (synthétique uniquement) |

Sur données réelles, seules `X`, `cell` et `Y` sont requises. Les attributs
`df.attrs` peuvent porter `z_min`, `z_max`, `z_nom` pour dénormaliser l'axe à
l'affichage.


### `cuts` — les coupures de discrétisation

```python
{"X": [0.0, 0.13, 0.27, ..., 1.0]}
```

Liste triée de `R + 1` bornes délimitant `R` parties élémentaires. Produite par
`modl_cuts(df)`, ou par `true_zone_cuts(I)` pour une grille régulière.

### `counts` — une table d'effectifs

C'est le seul format que le sous-paquet `criterion` manipule.

```python
{
    0: {"C00": 4512, "C01": 3980, "C10": 4103, "C11": 3877},   # Y = 0
    1: {"C00":  488, "C01":  620, "C10":  597, "C11":  823},   # Y = 1
}
```

Clé externe = valeur de `Y`, clé interne = nom du co-traitement **préfixé `C`**.
Produite par `counts_from_subframe(df_sub)`.

Attention : `criterion.partitions.CO_TREATMENTS_INTERNAL` vaut
`['00', '01', '10', '11']`, ordre **différent** de `config.CO_TREATMENTS`
(`['00', '10', '01', '11']`). Le premier est l'ordre des tables, le second
l'ordre d'affichage.

### `partition` — une partition des co-traitements

```python
[{"C00", "C10"}, {"C01"}, {"C11"}]
```

Liste de blocs, chaque bloc un `set` de noms. Les quinze possibles sont dans
`criterion.partitions.PARTITIONS`, sous forme `(nombre_de_blocs, partition)`.

### `fit` — un modèle CO-MODL ajusté

Retourné par `fit_grouping_comodl`.

```python
{
    "valid":      [0, 1, 2, 3, 5, 6],        # indices des parties élémentaires retenues
    "groups":     [counts, counts, counts],  # table d'effectifs de chaque partie
    "members":    [[0, 1], [2, 3], [4, 5]],  # composition, en indices LOCAUX
    "prior_mode": "interval",
}
```

**Point d'attention** : `members` indexe `valid`, pas les parties élémentaires
directement. L'indice réel de la k-ième partie élémentaire du groupe `g` est
`valid[members[g][k]]`.

---

## 4. Arborescence

```
coinfluence/
├── config.py            paramètres, vocabulaire, priors, couleurs, libellés
│
├── criterion/           critère seul — n'importe que math et typing
│   ├── partitions.py      PARTITIONS, FULL_PARTITION, DELTA_NULL_KEYS
│   └── cost.py            criterion_partition, best_partition, priors
│
├── dgp/                 génération synthétique — n'importe que numpy, pandas
│   ├── surfaces.py        make_truth_table, eval_func, calibration
│   ├── densities.py       make_q_cells, make_pi_cells, make_rho_ref
│   ├── sampling.py        simulate_population, make_scenario
│   └── shapes.py          profils constants par zone : créneau, marche, pic…
│
├── estimators/          les cinq estimateurs
│   ├── naive.py           compute_delta_add, estimate_naive, ref_count
│   ├── homogenization.py  estimate_homo, imbalance_diagnostic
│   ├── doubly_robust.py   compute_dr_weights_and_mu, estimate_dr
│   ├── discretization.py  modl_cuts, iter_regions, estimate_simple_comodl
│   └── comodl.py          agglomerate, fit/estimate/project_grouping_comodl
│
├── evaluation/
│   ├── local.py           local_rmse_all, local_proj_all
│   └── metrics.py         compute_metrics
│
├── pipeline.py          estimate_all, bootstrap_ci, run_one_scenario, run_experiment
├── experiments.py       recouvrement du nombre d'intervalles par la discrétisation
│
└── viz/
    ├── truth.py           figures du scénario
    ├── diagnostics.py     figures d'un tirage unique
    ├── results.py         courbes agrégées
    └── session.py         run_diagnostics
```

Dépendances entre sous-paquets, sans cycle :

```
config  <-  criterion  <-  estimators  <-  evaluation  <-  pipeline  <-  viz
            dgp        <-------------------^                    ^
```

---

## 5. Référence par module

### `config`

| Objet | Type | Contenu |
|---|---|---|
| `CO_TREATMENTS` | `list[str]` | `['00', '10', '01', '11']` |
| `CELLS` | `list[str]` | alias de `CO_TREATMENTS` |
| `REF_CELL` | `str` | co-traitement de référence, `'11'` |
| `ESTIMAND_REFERENCE` | `str` | `'cell'` (historique, `REF_CELL`) ou `'uniform_x'` (loi uniforme sur [0, 1]) |
| `METHODS` | `list[str]` | estimateurs de la comparaison globale |
| `LOCAL_METHODS` | `list[str]` | estimateurs de l'évaluation locale |
| `METHOD_PRIORS` | `dict[str, str]` | prior de chaque variante CO-MODL |
| `METHOD_LABELS` | `dict[str, str]` | libellés lisibles pour les figures |
| `COLORS` | `dict[str, str]` | couleur par méthode |
| `SimConfig` | dataclass | configuration explicite, alternative aux globales |

`SimConfig` valide ses entrées à la construction et expose `describe()` pour un
résumé en une ligne.

### `criterion.partitions`

| Fonction | Signature | Retour |
|---|---|---|
| `partition_key` | `(partition)` | `frozenset` canonique, insensible à l'ordre |
| `partition_label` | `(partition)` | `'{00,10} \| {01} \| {11}'` |
| `is_delta_null` | `(partition)` | `bool` — la partition force-t-elle δ = 0 |
| `enumerate_set_partitions` | `(collection)` | générateur, utilisé par les tests |

Constantes : `PARTITIONS` (les 15), `FULL_PARTITION` (les 4 séparés),
`DELTA_NULL_KEYS` (les 3 qui annulent δ), `STIRLING_4`, `CELL_NAME`.

> `PARTITIONS` a un **ordre significatif** : la sélection se fait par `min()`,
> qui retourne le premier minimum. Modifier l'ordre changerait l'arbitrage entre
> partitions de coût égal.

### `criterion.cost`

| Fonction | Signature | Retour |
|---|---|---|
| `criterion_partition` | `(counts, partition)` | `float` — coût  |
| `best_partition` | `(counts)` | partition de coût minimal parmi les 15 |
| `partition_cost` | `(counts)` | coût de la meilleure, noté `cm(h)` |
| `delta_pooled` | `(counts, partition)` | `float \| None` — δ sur les taux poolés |
| `is_partition_supported` | `(counts, partition)` | `bool` — aucun bloc vide |
| `merge_counts` | `(a, b)` | somme terme à terme |
| `subtract_counts` | `(total, part)` | différence terme à terme |
| `empty_counts` | `()` | table neutre |
| `log_stirling2_table` | `(R)` | `logS[n][k]`, prior catégoriel |
| `log_interval_prior` | `(R)` | liste indexée par `m`, prior ordonné |
| `log_factorial`, `log_binom` | `(n)`, `(n, k)` | via `lgamma`, stables |

`delta_pooled` retourne `None` si un bloc est vide : la vérification est à la
charge de l'appelant.

### `dgp.surfaces`

| Fonction | Signature | Retour |
|---|---|---|
| `make_truth_table` | `(delta_cible, rho_ref, I, rng, ..., pi_zero, zone_scramble)` | dict `truth` |
| `recalibrate_truth_to_rho_ref` | `(truth, delta_cible, rho_ref, I)` | nouveau dict, l'original intact |
| `eval_func` | `(truth, fname, X)` | `ndarray` — `'p00'..'p11'` ou `'delta'` |
| `true_delta_zone_means` | `(truth, I)` | `ndarray(I)` — cible de l'évaluation locale |
| `true_global_delta` | `(truth, rho_ref, I)` | `float` — cible de la RMSE |
| `true_sign_segments` | `(truth, n_grid, tol)` | `[(lo, hi, signe), ...]` |
| `get_p_ab_vec` | `(truth, cell_arr, X)` | probabilité individuelle |

`make_truth_table` lève `ValueError` si les surfaces sortent de [0, 1] après
calage ; `make_scenario` intercepte et réessaie.

### `dgp.densities`

| Fonction | Signature | Retour |
|---|---|---|
| `make_q_ref` | `(I)` | densité uniforme |
| `make_q_cells` | `(alpha, lambdas, I, rng, truth, eta)` | dict de densités |
| `make_pi_cells` | `(q_cells, I, margins)` | composition par zone |
| `make_rho_ref` | `(pi_cells, I, ref)` | distribution de référence |

### `dgp.sampling`

| Fonction | Signature | Retour |
|---|---|---|
| `simulate_population` | `(N, truth, pi_cells, I, rng, x_categorical)` | `DataFrame` |
| `make_scenario` | `(delta_cible, lambdas, rng, tries, n, I)` | `(truth, pi_cells, rho_ref, df)` |

`make_scenario` lève `RuntimeError` après `tries` tentatives infructueuses.

### `estimators.naive`

| Fonction | Signature | Retour |
|---|---|---|
| `compute_delta_add` | `(df, weight_col=None)` | `float \| None` |
| `estimate_naive` | `(df)` | `float`, `nan` si co-traitement absent |
| `ref_count` | `(df_sub, ref)` | `int` — poids d'agrégation |
| `weighted_mean_by_ref` | `(deltas, weights)` | moyenne pondérée, `nan` ignorés |

### `estimators.homogenization`

| Fonction | Signature | Retour |
|---|---|---|
| `estimate_homo` | `(df, rng, K, smd_threshold, ks_threshold, tmax, covariates)` | `float` |
| `imbalance_diagnostic` | `(df, covariate='X')` | `(smd_max, ks_max)` |

### `estimators.doubly_robust`

| Fonction | Signature | Retour |
|---|---|---|
| `compute_dr_weights_and_mu` | `(df, n_splits=2)` | `(e_mat, mu_hat)` |
| `compute_dr_individual` | `(df, e_mat, mu_hat, lambda_switch, ref)` | `(p_dr, p_dr_ind)` |
| `estimate_dr` | `(df, e_mat, mu_hat, lambda_switch)` | `float` |
| `dr_delta_by_region` | `(df, labels, e_mat, mu_hat, ...)` | `dict[int, float]` |

`e_mat` est `ndarray(n, 4)` de propensions, colonnes dans l'ordre
`00, 10, 01, 11`. `mu_hat` est `dict[str, ndarray(n)]`.


### `estimators.discretization`

| Fonction | Signature | Retour |
|---|---|---|
| `modl_target` | `(df)` | `ndarray[str]` — cible à 8 classes `'ab_y'` |
| `modl_cuts` | `(df, target=None)` | dict `cuts` |
| `true_zone_cuts` | `(I)` | dict `cuts` régulier |
| `iter_regions` | `(df, cuts)` | générateur de sous-`DataFrame` |
| `labels_from_cuts` | `(df, cuts)` | `ndarray[int]`, `-1` hors bornes |
| `counts_from_subframe` | `(df_sub)` | dict `counts` |
| `estimate_simple_comodl` | `(df, cuts)` | `float` |

### `estimators.comodl`

| Fonction | Signature | Retour |
|---|---|---|
| `prior_mode_for` | `(continuous)` | `'interval'` ou `'stirling'` |
| `agglomerate` | `(region_counts, prior_mode, rng, n_starts, refine_passes)` | `(state, members)` |
| `fit_grouping_comodl` | `(df, cuts, min_n, rng, continuous, prior_mode, ...)` | dict `fit` \| `None` |
| `estimate_grouping_comodl` | `(df, cuts, min_n, fit, rng, continuous, prior_mode)` | `float` |
| `project_grouping_comodl` | `(df, cuts, I, min_n, rng, fit, continuous, prior_mode)` | `ndarray(I)` |

`agglomerate_variant` et `agglomerate_multistart` sont des alias historiques.

`prior_mode` prime sur `continuous` quand les deux sont fournis. Le fournir
explicitement lève toute ambiguïté sur la variante employée.

### `dgp.shapes`

Profils d'interaction **constants par zone**, pour la question du recouvrement de
structure. Avec un signal lisse la question « retrouve-t-on le bon nombre
d'intervalles » est mal posée : il n'existe pas de nombre vrai.

| Fonction | Signature | Retour |
|---|---|---|
| `make_shaped_truth` | `(shape, I, amplitude, delta_cible, rng, **kwargs)` | dict `truth` |
| `n_boundaries` | `(profil, tol)` | nombre de changements de valeur |
| `square` | `(I, amplitude, period)` | créneau alterné |
| `staircase` | `(I, amplitude, n_steps)` | escalier monotone |
| `step` | `(I, amplitude, at)` | une seule marche |
| `sine` | `(I, amplitude, n_periods)` | sinusoïde échantillonnée |
| `ramp` | `(I, amplitude)` | rampe linéaire |
| `spike` | `(I, amplitude, zones)` | nul sauf sur quelques zones |
| `blocks` | `(I, amplitude, pattern)` | motif explicite |
| `random_blocks` | `(I, amplitude, n_blocks, rng)` | blocs tirés au hasard |

`SHAPES` est le registre des formes. En ajouter une demande une fonction
retournant un vecteur de longueur `I` et une entrée dans ce dictionnaire ;
`make_shaped_truth` accepte aussi directement une fonction.

**Aucune modification du paquet n'est nécessaire pour cela.** `eval_func` calcule
`p11 = additif + masque × (p11_brut − additif)` sans imposer que le masque vaille
0 ou 1 : c'est un multiplicateur par zone quelconque. Avec des surfaces
constantes, l'interaction vaut exactement `masque × échelle`, donc tout profil est
réalisable en posant `masque = profil / échelle`.

La table produite s'utilise partout où une vérité est attendue — `eval_func`,
`simulate_population`, les fonctions de tracé — et porte en plus les clés
`profil`, `n_frontieres` et `shape`.

`n_boundaries` compte les changements de **valeur** entre zones voisines, et non
les changements de signe : un escalier monotone n'a aucun changement de signe
alors qu'il a `I − 1` frontières bien réelles.

### `experiments`

Mesure la **discrétisation** et non un estimateur : à nombre de zones fixé,
combien de parties élémentaires trouve-t-on selon la taille d'échantillon ?

| Fonction | Signature | Retour |
|---|---|---|
| `run_recovery` | `(shape, n_list, n_replications, I, amplitude, delta_cible, lambdas, seed, verbose, **shape_kwargs)` | `DataFrame` |
| `sweep` | `(parametre, valeurs, shape, n_list, n_replications, I, **fixes)` | `DataFrame` |

Colonnes retournées : `shape`, `N`, `rep`, `R`, `I`, `amplitude`,
`n_frontieres`. La seule mesure est `R`, le nombre de parties élémentaires
produites par la discrétisation.

Le biais est **nul par défaut** : l'expérience isole la discrétisation, sans y
mêler la correction du décalage.

```python
from coinfluence.experiments import run_recovery, sweep
from coinfluence import viz

res = run_recovery(shape="square", n_list=[1_000, 10_000, 100_000], I=10)
fig, agg = viz.plot_recovery(res)
```

`sweep` balaie n'importe quel paramètre sans réécrire la boucle. Trois noms sont
traités spécialement — `'shape'` change la forme, `'lambda'` applique un même
niveau de biais aux quatre co-traitements, `'amplitude'` change l'échelle — et
tout autre nom est transmis à la forme.

```python
sweep("amplitude", [0.05, 0.10, 0.15], shape="square")
sweep("shape", ["square", "step", "staircase"])
sweep("lambda", [0.0, 0.5, 1.0], shape="square")
sweep("period", [1, 2, 5], shape="square")
```

Pour un biais **asymétrique** — le cas le plus dommageable selon l'exemple à deux
profils —, appeler `run_recovery` directement : `sweep("lambda", ...)` applique
le même niveau partout.

```python
run_recovery(shape="square",
             lambdas={"00": 1.0, "10": 0.0, "01": 0.0, "11": 0.0})
```

La table de vérité est construite **une seule fois**, hors de la boucle : seules
les densités et la population sont retirées à chaque réplication. Le profil vrai
reste donc identique d'un point à l'autre, et la variation observée ne tient qu'à
l'échantillonnage.

### `evaluation.local`

| Fonction | Signature | Retour |
|---|---|---|
| `local_rmse_all` | `(df, cuts, truth, min_n, shared, dr)` | `dict[str, float]` |
| `local_proj_all` | `(df, cuts, I, rng, shared, dr)` | `dict[str, ndarray(I)]` |
| `evaluate_on_true_zones` | `(df, truth, I, dr, shared)` | `(rmse, projections, cuts)` |
| `project_to_fixed_grid` | `(labels, zone_index, delta_by_region, I)` | `ndarray(I)` |

`shared` est un cache d'ajustements partagé entre appels, sous la clé
`'grouping_comodl'`. Passer le même dict à plusieurs fonctions évite de refaire
l'agglomération.

### `evaluation.metrics`

| Fonction | Signature | Retour |
|---|---|---|
| `compute_metrics` | `(df)` | `DataFrame` agrégé |
| `global_rmse` | `(estimates, truths)` | `float` |
| `sign_error_rate` | `(estimated_signs, true_signs)` | `float` |

### `pipeline`

| Fonction | Signature | Retour |
|---|---|---|
| `estimate_all` | `(df, rng, return_cuts, cuts, dr, return_dr, shared)` | dict, + cuts/dr selon drapeaux |
| `bootstrap_ci` | `(df, point, rng, n_boot, ci_mode, cuts, I)` | dict de bornes et valeurs |
| `run_one_scenario` | `(args)` | dict — `args = (delta, lambdas[, n])` |
| `run_experiment` | `(deltas, n_replications, n_workers)` | `DataFrame` |
| `run_experiment_vs_n` | `(n_list, lambda_levels, n_replications, deltas, n_workers)` | `DataFrame` |
| `build_lambda_scenarios` | `()` | liste des 81 configurations |

### `viz`

| Groupe | Fonctions |
|---|---|
| scénario | `plot_truth`, `plot_densities`, `plot_population`, `plot_zone_counts`, `plot_response_rate` |
| diagnostic | `plot_local_estimators_vs_truth`, `plot_comodl_structure`, `plot_partition_diagnostic`, `plot_discretization_diagnostic`, `plot_grouping_diagnostic`, `plot_dr_weights`, `plot_true_sign_structure`, `plot_strip` |
| résultats | `plot_rmse`, `plot_detection`, `plot_local_sign_error`, `plot_local_rmse`, `plot_coverage`, `plot_bias_distribution`, `plot_local_error_distribution`, `plot_vs_sample_size` |
| recouvrement | `plot_recovery`, `plot_recovery_sweep` |
| session | `run_diagnostics` |

Les fonctions du groupe diagnostic prennent `(df, cuts, ...)` et retournent la
figure. Celles du groupe résultats prennent le `DataFrame` de métriques, sauf
`plot_bias_distribution` et `plot_local_error_distribution` qui prennent les
résultats bruts — elles ont besoin des colonnes de listes.

---

## 6. Flux d'appel

### Génération

```
make_scenario
├── make_truth_table            (calage sur l'uniforme)
│   └── _calibrate_to  ->  _apply_shift, _rescale_if_needed
├── make_q_cells                (biais orienté par les surfaces)
├── make_pi_cells
├── make_rho_ref
├── recalibrate_truth_to_rho_ref (calage sur la référence)
└── simulate_population
```

Les deux calages ne sont pas redondants : les densités sont orientées par les
surfaces, donc la vérité doit exister avant ; mais la référence n'est connue
qu'après leur tirage.

### Estimation

```
estimate_all
├── estimate_naive
├── estimate_homo
├── compute_dr_weights_and_mu  ->  estimate_dr
├── modl_cuts                          (mis en cache dans `cuts`)
├── estimate_simple_comodl
└── pour chaque variante de METHOD_PRIORS :
    fit_grouping_comodl               (mis en cache dans `shared`)
    └── agglomerate
        ├── _greedy_merge
        └── _refine_ordered  ou  _refine_free
    -> estimate_grouping_comodl
```

### Réplication complète

```
run_one_scenario
├── _configure_khiops                 (répertoire temporaire)
├── make_scenario
├── estimate_all                      (-> point, cuts, dr, shared)
├── bootstrap_ci                      (réutilise cuts ; B rééchantillonnages)
│   └── estimate_all + local_proj_all  sur chaque réplique
├── local_rmse_all                    (réutilise shared et dr)
├── evaluate_on_true_zones            (mêmes fonctions, cuts = vraies zones)
└── local_proj_all                    (-> erreurs locales par zone)
```

### Objets coûteux et leur réutilisation

| Objet | Coût | Réutilisé par |
|---|---|---|
| `cuts` | appel Khiops | toutes les répliques bootstrap |
| `dr` | 2 × 5 modèles xgboost | `estimate_dr`, `dr_delta_by_region` |
| `shared['grouping_comodl']` | agglomération | `estimate_`, `local_rmse_`, `local_proj_` |

Les coupures sont **volontairement figées** pendant le bootstrap : les relancer
ferait varier la partition elle-même, mélangeant incertitude d'estimation et de
sélection de modèle.

---

## 7. Paramètres de configuration

Modifiables par `config.NOM = valeur` avant tout appel.

### Dispositif

| Paramètre | Défaut | Effet |
|---|---|---|
| `I` | 10 | nombre de zones génératrices |
| `N` | 100 000 | individus par réplication |
| `S` | 20 | réplications **par configuration** |
| `B` | 10 | rééchantillonnages bootstrap ; `< 2` désactive IC et signe local |
| `CI_MODE` | `'normal'` | `'normal'` ou `'percentile'` |
| `DELTAS` | `[0.0, 0.1]` | cibles d'interaction balayées |
| `LAMBDA_*_LIST` | `[0, 0.5, 1]` | intensités par co-traitement |

### Génération

| Paramètre | Défaut | Effet |
|---|---|---|
| `ALPHA` | 0.2 | concentration Dirichlet ; faible = densités irrégulières |
| `ETA` | 3 | orientation du biais ; `0` = biais aléatoire non dirigé |
| `MU_00`, `MU_10`, `MU_01` | 0.3 | niveaux initiaux ; `MU_11` en découle |
| `POLY_DEGREE` | 4 | degré maximal des polynômes |
| `PI_ZERO` | 0.33 | proportion de zones à interaction forcée nulle |
| `MARGINS` | 0.25 chacun | tailles relatives des co-traitements |
| `X_CATEGORICAL` | `False` | X au centre de zone au lieu d'uniforme |
| `ZONE_SCRAMBLE` | `False` | mode diagnostic à zones permutées |

### Estimateurs

| Paramètre | Défaut | Effet |
|---|---|---|
| `REF_CELL` | `'11'` | co-traitement de référence — **change l'estimande** |
| `ESTIMAND_REFERENCE` | `'cell'` | cible de l'estimande ; `'uniform_x'` adapte le générateur et les estimateurs à X uniforme |
| `LAMBDA_SWITCH` | 0.2 | seuil de commutation du doublement robuste |
| `COVARIATE_CONTINUOUS` | `True` | prior par défaut si `prior_mode` absent |
| `AGGLO_N_STARTS` | 5 | départs de l'agglomération ; ramené à 1 en mode intervalles |
| `AGGLO_SPLIT_PASSES` | 3 | passes de post-optimisation ; `0` les désactive |

### Exécution

| Paramètre | Défaut | Effet |
|---|---|---|
| `N_WORKERS` | 22 | processus parallèles |
| `KHIOPS_TMP_DIR` | `None` | répertoire temporaire imposé à Khiops |

`KHIOPS_TMP_DIR` **doit** être renseigné avant toute campagne parallèle : sans
cela les processus se disputent le répertoire par défaut, ce qui provoque des
collisions de fichiers et des blocages.

---

## 8. Colonnes des résultats

### Sortie de `run_experiment`

Une ligne par réplication.

| Colonne | Type | Contenu |
|---|---|---|
| `delta_cible` | float | cible demandée |
| `delta_true_global` | float | vérité **de ce tirage** |
| `N_used` | int | taille de population |
| `lambda_00`, `lambda_10`, `lambda_01`, `lambda_11` | float | intensités |
| `lambda_global` | float | moyenne des quatre |
| `prior_mode` | str | prior de `grouping_comodl` |
| `dtrue_zones` | list[float] | vérité par zone, longueur `I` |
| `zone_perm` | list[int] \| None | permutation si `ZONE_SCRAMBLE` |

Pour chaque méthode de `METHODS`, suffixée par son nom :

| Motif | Contenu |
|---|---|
| `{m}` | estimation ponctuelle |
| `{m}_vals` | liste des valeurs bootstrap |
| `{m}_sd` | écart-type bootstrap |
| `{m}_ci_lo`, `{m}_ci_hi` | bornes de l'intervalle |
| `bias_{m}` | estimation moins vérité |
| `detected_{m}` | 0/1 — l'intervalle exclut zéro |
| `cover_{m}` | 0/1 — l'intervalle contient la vérité |

Pour chaque méthode de `LOCAL_METHODS` :

| Motif | Contenu |
|---|---|
| `localrmse_{m}` | RMSE locale sur les parties apprises |
| `localrmse_true_{m}` | idem sur les vraies zones |
| `locerr_{m}` | liste des erreurs par zone |
| `locsignerr_{m}` | taux d'erreur de signe |

> Sauvegarder en **parquet**, pas en CSV : `{m}_vals`, `locerr_{m}` et
> `dtrue_zones` sont des colonnes de listes, que le CSV aplatirait en chaînes.

### Sortie de `compute_metrics`

Une ligne par `(configuration, méthode)`.

| Colonne | Contenu |
|---|---|
| `methode` | nom de la méthode |
| `lambda_global` | intensité moyenne, clé des abscisses |
| `biais_moy`, `biais_med` | biais moyen et médian |
| `rmse` | RMSE globale |
| `taux_detection` | fréquence d'exclusion de zéro |
| `coverage` | fréquence de couverture de la vérité |
| `localrmse_moy`, `locsignerr_moy` | métriques locales moyennées |
| `n` | réplications valides |

---

## 9. Étendre le code

### Ajouter un estimateur global

1. Créer `estimators/mon_estimateur.py` avec une fonction retournant un `float`
   ou `nan`.
2. L'exporter dans `estimators/__init__.py`.
3. Ajouter son nom à `config.METHODS`, sa couleur à `config.COLORS`, son libellé
   à `config.METHOD_LABELS`.
4. L'appeler dans `pipeline.estimate_all`.

`compute_metrics`, `bootstrap_ci` et les figures de résultats itèrent sur
`config.METHODS` : rien d'autre à modifier.

### Ajouter un estimateur local

M�me chose, plus une entrée dans `config.LOCAL_METHODS`, et une branche dans
`evaluation.local.local_proj_all` retournant un `ndarray(I)`.

### Ajouter une variante de prior CO-MODL

1. Ajouter le mode dans `criterion.cost` — une fonction `m -> log P(m)`.
2. Le brancher dans `comodl._prior_function`.
3. Écrire la passe de raffinement correspondante si la contrainte structurelle
   diffère. **Ne pas réutiliser une passe existante sans vérifier qu'elle
   préserve l'invariant du prior.**
4. Déclarer la variante dans `config.METHOD_PRIORS`.

### Passer à plus de deux traitements

`criterion.partitions.enumerate_set_partitions` accepte une collection
quelconque : avec `K` traitements il y a `2**K` co-traitements et
`Bell(2**K)` partitions. `PARTITIONS` étant une liste figée, il faudrait la
générer. Au-delà de `K = 3` (Bell(8) = 4140) l'énumération exhaustive du second
niveau devient coûteuse.

### Changer la population de référence

`config.ESTIMAND_REFERENCE = "uniform_x"` cible une loi uniforme sur X et
adapte la calibration de vérité, DR, homogénéisation et pondération des
estimateurs par partition. Le mode par défaut `"cell"` conserve le comportement
historique ; `config.REF_CELL` choisit alors la cellule cible. Les résultats
obtenus sous des cibles différentes ne sont pas directement comparables. La
configuration explicite accepte également `SimConfig(estimand_reference="uniform_x")`.

### Ajouter une forme de profil

1. Écrire une fonction `(I, amplitude, **kwargs) -> ndarray(I)` dans
   `dgp/shapes.py`.
2. L'ajouter au dictionnaire `SHAPES` et à `__all__`.

Rien d'autre : `make_shaped_truth`, `run_recovery` et `sweep` la reconnaîtront.
Une fonction peut aussi être passée directement, sans être enregistrée :

```python
def creneau_large(I, amplitude, **_):
    return np.where(np.arange(I) < I // 2, -amplitude, amplitude)

run_recovery(shape=creneau_large, I=10, amplitude=0.1)
```
---

