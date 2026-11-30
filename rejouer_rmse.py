#!/usr/bin/env python
"""Rejoue RMSE globale et taux de détection (delta_cible 0.0 et 0.1).

Exemples
--------
    python rejouer_rmse.py                       # campagne réduite (N=50 000, S=2, B=2)
    python rejouer_rmse.py --n 100000 --s 20 --b 10
    python rejouer_rmse.py --from-pickle sortie_rmse/resultats.pkl   # refaire la figure seule
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Avant l'import de numpy : évite la sur-souscription de threads entre workers.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("KHIOPS_PROC_NUMBER", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from coinfluence import config, viz  # noqa: E402
from coinfluence.evaluation import compute_metrics  # noqa: E402
from coinfluence.pipeline import run_experiment  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=50_000, help="taille de population")
    ap.add_argument("--s", type=int, default=2, help="réplications par scénario")
    ap.add_argument("--b", type=int, default=2, help="bootstrap interne")
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.0, 0.1],
                    help="cibles delta_cible")
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--tmp-dir", default="/data/userstorage/nvoisine/tmp_khiops",
                    help="répertoire temporaire Khiops (obligatoire en parallèle)")
    ap.add_argument("--out", default=str(ROOT / "sortie_rmse"))
    ap.add_argument("--from-pickle", default=None,
                    help="recharge des résultats bruts au lieu de relancer")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.from_pickle:
        resultats = pd.read_pickle(args.from_pickle)
    else:
        config.N, config.S, config.B = args.n, args.s, args.b
        config.N_WORKERS = args.workers
        config.KHIOPS_TMP_DIR = args.tmp_dir
        resultats = run_experiment(deltas=args.deltas)
        resultats.to_pickle(out / "resultats.pkl")

    metriques = compute_metrics(resultats)
    metriques.to_csv(out / "metriques.csv", index=False)
    print(f"{len(resultats)} réplications, {len(metriques)} lignes de métriques")

    for nom, tracer in [("rmse_globale", viz.plot_rmse),
                        ("taux_detection", viz.plot_detection)]:
        fig = tracer(metriques)
        fig.savefig(out / f"{nom}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Figure : {out / f'{nom}.png'}")


if __name__ == "__main__":
    main()
