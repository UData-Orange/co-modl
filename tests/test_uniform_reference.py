import numpy as np
import pandas as pd

from coinfluence import SimConfig, config
from coinfluence.dgp.densities import make_rho_ref
from coinfluence.dgp.sampling import make_scenario
from coinfluence.dgp.surfaces import true_global_delta
from coinfluence.estimators.comodl import estimate_grouping_comodl
from coinfluence.estimators.discretization import estimate_simple_comodl
from coinfluence.estimators.doubly_robust import compute_dr_individual
from coinfluence.estimators.homogenization import estimate_homo
from coinfluence.criterion.cost import best_partition, delta_pooled
from coinfluence.evaluation.metrics import compute_metrics


def test_simconfig_accepts_and_validates_uniform_target():
    assert SimConfig(estimand_reference="uniform_x").estimand_reference == "uniform_x"
    try:
        SimConfig(estimand_reference="uniform")
    except ValueError:
        pass
    else:
        raise AssertionError("Un mode de référence inconnu doit être refusé.")


def test_metrics_keep_reference_targets_separate():
    rows = []
    for target in ("11", "uniform_x"):
        row = {
            "reference_target": target,
            "delta_cible": 0.1,
            "lambda_00": 0.0, "lambda_10": 0.0,
            "lambda_01": 0.0, "lambda_11": 0.0,
            "delta_true_global": 0.1,
        }
        for method in config.METHODS:
            row[method] = 0.1
            row[f"detected_{method}"] = 0
            row[f"cover_{method}"] = 1
        rows.append(row)
    metrics = compute_metrics(pd.DataFrame(rows))
    assert set(metrics["reference_target"]) == {"11", "uniform_x"}


def test_uniform_reference_and_legacy_c11_reference():
    previous = config.ESTIMAND_REFERENCE
    pi_cells = {
        "00": np.array([0.25, 0.25, 0.25, 0.25]),
        "10": np.array([0.25, 0.25, 0.25, 0.25]),
        "01": np.array([0.25, 0.25, 0.25, 0.25]),
        "11": np.array([0.1, 0.2, 0.3, 0.4]),
    }
    try:
        config.ESTIMAND_REFERENCE = "cell"
        assert np.allclose(make_rho_ref(pi_cells, 4), [0.1, 0.2, 0.3, 0.4])
        config.ESTIMAND_REFERENCE = "uniform_x"
        assert np.allclose(make_rho_ref(pi_cells, 4), np.full(4, 0.25))
    finally:
        config.ESTIMAND_REFERENCE = previous


def test_dr_outcome_term_averages_over_uniform_x_not_c11():
    previous = config.ESTIMAND_REFERENCE
    df = pd.DataFrame({
        "X": np.arange(8, dtype=float) / 8,
        "cell": ["00", "10", "01", "11"] * 2,
        "Y": [0, 0, 0, 0] * 2,
    })
    e_mat = np.full((len(df), 4), 0.25)
    mu_hat = {
        cell: np.arange(len(df), dtype=float) / 10 + offset
        for cell, offset in zip(config.CO_TREATMENTS, [0.0, 0.1, 0.2, 0.3])
    }
    try:
        config.ESTIMAND_REFERENCE = "uniform_x"
        p_uniform, _ = compute_dr_individual(
            df, e_mat, mu_hat, lambda_switch=1.0
        )
        config.ESTIMAND_REFERENCE = "cell"
        p_c11, _ = compute_dr_individual(
            df, e_mat, mu_hat, lambda_switch=1.0
        )
        assert np.isclose(p_uniform["00"], mu_hat["00"].mean())
        assert np.isclose(p_c11["00"], mu_hat["00"][df["cell"] == "11"].mean())
        assert not np.isclose(p_uniform["00"], p_c11["00"])
    finally:
        config.ESTIMAND_REFERENCE = previous


def test_dr_uniform_residual_correction_uses_inverse_arm_propensity():
    previous = config.ESTIMAND_REFERENCE
    cells = config.CO_TREATMENTS
    df = pd.DataFrame({
        "X": [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9],
        "cell": ["00", "10", "01", "11"] * 2,
        "Y": [1, 0, 1, 0, 0, 1, 0, 1],
    })
    e_mat = np.array([
        [0.1, 0.2, 0.3, 0.4], [0.4, 0.1, 0.2, 0.3],
        [0.3, 0.4, 0.1, 0.2], [0.2, 0.3, 0.4, 0.1],
    ] * 2)
    mu_hat = {cell: np.zeros(len(df)) for cell in cells}
    cidx = df["cell"].map({cell: i for i, cell in enumerate(cells)}).to_numpy()
    e_obs = e_mat[np.arange(len(df)), cidx]
    expected = {}
    for cell in cells:
        mask = df["cell"].to_numpy() == cell
        weights = 1.0 / e_obs[mask]
        expected[cell] = np.dot(weights, df.loc[mask, "Y"]) / weights.sum()
    try:
        config.ESTIMAND_REFERENCE = "uniform_x"
        estimates, _ = compute_dr_individual(
            df, e_mat, mu_hat, lambda_switch=0.0
        )
        for cell in cells:
            assert np.isclose(estimates[cell], expected[cell])
    finally:
        config.ESTIMAND_REFERENCE = previous


def test_simple_comodl_uses_uniform_interval_lengths():
    previous = config.ESTIMAND_REFERENCE
    rows = []
    for cell in config.CO_TREATMENTS:
        # First bin: contrast +1, with many C11 observations.
        for _ in range(10 if cell == "11" else 2):
            rows.append({"X": 0.1, "cell": cell, "Y": int(cell == "11")})
        # Second bin: contrast -1, with few C11 observations.
        for _ in range(2 if cell == "11" else 10):
            rows.append({"X": 0.6, "cell": cell, "Y": int(cell == "10")})
    df = pd.DataFrame(rows)
    cuts = {"X": [0.0, 0.2, 1.0]}
    try:
        config.ESTIMAND_REFERENCE = "uniform_x"
        estimate = estimate_simple_comodl(df, cuts)
        assert np.isclose(estimate, 0.2 * 1.0 + 0.8 * -1.0)
    finally:
        config.ESTIMAND_REFERENCE = previous


def test_dgp_calibrates_truth_to_uniform_x():
    previous = config.ESTIMAND_REFERENCE
    try:
        config.ESTIMAND_REFERENCE = "uniform_x"
        truth, _, rho_ref, _ = make_scenario(
            0.05,
            {cell: 0.0 for cell in config.CO_TREATMENTS},
            np.random.default_rng(31),
            tries=30,
            n=400,
            I=4,
        )
        assert np.allclose(rho_ref, np.full(4, 0.25))
        assert np.isclose(true_global_delta(truth, rho_ref, 4), 0.05)
    finally:
        config.ESTIMAND_REFERENCE = previous


def test_homogenization_averages_generator_zones_equally():
    previous_target, previous_i = config.ESTIMAND_REFERENCE, config.I
    config.ESTIMAND_REFERENCE = "uniform_x"
    config.I = 2
    rows = []
    for zone, n_per_cell, positive_cell in [(0, 8, "11"), (1, 3, "10")]:
        for cell in config.CO_TREATMENTS:
            for _ in range(n_per_cell):
                rows.append({
                    "X": (zone + 0.5) / 2,
                    "zi": zone,
                    "cell": cell,
                    "Y": int(cell == positive_cell),
                })
    try:
        estimate = estimate_homo(
            pd.DataFrame(rows), np.random.default_rng(12)
        )
        assert np.isclose(estimate, 0.0)
    finally:
        config.ESTIMAND_REFERENCE, config.I = previous_target, previous_i


def test_grouping_comodl_aggregates_using_uniform_group_mass():
    previous = config.ESTIMAND_REFERENCE
    cuts = {"X": [0.0, 0.2, 1.0]}
    groups = [
        {0: {"C00": 1, "C10": 2, "C01": 2, "C11": 1},
         1: {"C00": 1, "C10": 0, "C01": 0, "C11": 9}},
        {0: {"C00": 9, "C10": 0, "C01": 0, "C11": 1},
         1: {"C00": 1, "C10": 2, "C01": 2, "C11": 1}},
    ]
    fit = {
        "valid": [0, 1], "groups": groups,
        "members": [[0], [1]], "prior_mode": "interval",
    }
    deltas = [delta_pooled(group, best_partition(group)) for group in groups]
    assert deltas[0] is not None and deltas[1] is not None
    expected = 0.2 * float(deltas[0]) + 0.8 * float(deltas[1])
    try:
        config.ESTIMAND_REFERENCE = "uniform_x"
        estimate = estimate_grouping_comodl(None, cuts, fit=fit)
        assert np.isclose(estimate, expected)
    finally:
        config.ESTIMAND_REFERENCE = previous
