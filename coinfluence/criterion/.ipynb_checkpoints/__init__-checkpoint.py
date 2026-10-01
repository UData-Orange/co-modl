"""Critère bayésien de longueur de description de CO-MODL.

Ce sous-package contient la partie purement mathématique de la méthode, sans
aucune dépendance à pandas ni au format des données : les quinze partitions de
co-traitements, le coût d'un modèle, et les deux priors de groupement.

Il est testable isolément et n'a besoin que de tables d'effectifs.
"""

from .partitions import (
    PARTITIONS,
    FULL_PARTITION,
    DELTA_NULL_KEYS,
    CELL_NAME,
    STIRLING_4,
    partition_label,
    partition_key,
    is_delta_null,
    enumerate_set_partitions,
)
from .cost import (
    log_factorial,
    log_binom,
    criterion_partition,
    is_partition_supported,
    best_partition,
    partition_cost,
    delta_pooled,
    merge_counts,
    subtract_counts,
    empty_counts,
    log_stirling2_table,
    log_interval_prior,
)

__all__ = [
    "PARTITIONS", "FULL_PARTITION", "DELTA_NULL_KEYS", "CELL_NAME",
    "STIRLING_4", "partition_label", "partition_key", "is_delta_null",
    "enumerate_set_partitions",
    "log_factorial", "log_binom", "criterion_partition",
    "is_partition_supported", "best_partition", "partition_cost",
    "delta_pooled", "merge_counts", "subtract_counts", "empty_counts",
    "log_stirling2_table", "log_interval_prior",
]