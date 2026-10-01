"""Les quinze partitions de l'ensemble des co-traitements.

Une *partition des co-traitements* regroupe les quatre modalités ``C00``,
``C01``, ``C10``, ``C11`` en *blocs*. Deux co-traitements placés dans le même
bloc sont déclarés statistiquement indistinguables : leurs effectifs sont mis en
commun et ils reçoivent le même taux de réponse estimé.

Avec quatre co-traitements il existe ``Bell(4) = 15`` partitions. CO-MODL les
énumère toutes exhaustivement : il n'y a donc aucune approximation à ce niveau
du modèle, contrairement au niveau supérieur (partition de X) où une heuristique
gloutonne est nécessaire.

.. note::

   L'ordre de :data:`PARTITIONS` est celui du script d'origine et doit être
   préservé. La sélection se fait par ``min(...)``, qui retourne le premier
   minimum rencontré : modifier l'ordre changerait l'arbitrage entre partitions
   de coût exactement égal, et donc potentiellement les résultats. Le test
   ``tests/test_partitions.py`` vérifie que cette liste coïncide bien avec
   l'énumération exhaustive.

Exemples
--------
>>> from coinfluence.criterion.partitions import PARTITIONS, partition_label
>>> len(PARTITIONS)
15
>>> partition_label(PARTITIONS[0][1])
'{00,01,10,11}'
>>> PARTITIONS[0][0]   # nombre de blocs
1
"""

from __future__ import annotations

from typing import Iterator, Sequence

__all__ = [
    "CO_TREATMENTS_INTERNAL",
    "CELL_NAME",
    "STIRLING_4",
    "PARTITIONS",
    "FULL_PARTITION",
    "DELTA_NULL_KEYS",
    "partition_label",
    "partition_key",
    "is_delta_null",
    "enumerate_set_partitions",
]

#: Ordre interne des co-traitements dans les tables d'effectifs de CO-MODL.
#: Attention : cet ordre (00, 01, 10, 11) diffère de l'ordre d'affichage
#: (00, 10, 01, 11) utilisé ailleurs dans le package.
CO_TREATMENTS_INTERNAL: list[str] = ["00", "01", "10", "11"]

#: Correspondance entre le code d'un co-traitement et son nom dans les tables.
CELL_NAME: dict[str, str] = {
    "00": "C00", "01": "C01", "10": "C10", "11": "C11",
}

#: Nombres de Stirling de seconde espèce pour quatre éléments :
#: ``STIRLING_4[k]`` est le nombre de partitions en exactement ``k`` blocs.
#: Leur somme vaut ``Bell(4) = 15``.
STIRLING_4: dict[int, int] = {1: 1, 2: 7, 3: 6, 4: 1}

#: Les quinze partitions, sous forme ``(nombre de blocs, liste de blocs)``.
#: L'ordre est significatif — voir la note en tête de module.
PARTITIONS: list[tuple[int, list[set[str]]]] = [
    (1, [{"C00", "C01", "C10", "C11"}]),
    (2, [{"C00"}, {"C01", "C10", "C11"}]),
    (2, [{"C01"}, {"C00", "C10", "C11"}]),
    (2, [{"C10"}, {"C00", "C01", "C11"}]),
    (2, [{"C11"}, {"C00", "C01", "C10"}]),
    (2, [{"C00", "C01"}, {"C10", "C11"}]),
    (2, [{"C00", "C10"}, {"C01", "C11"}]),
    (2, [{"C00", "C11"}, {"C01", "C10"}]),
    (3, [{"C00"}, {"C01"}, {"C10", "C11"}]),
    (3, [{"C00"}, {"C10"}, {"C01", "C11"}]),
    (3, [{"C00"}, {"C11"}, {"C01", "C10"}]),
    (3, [{"C01"}, {"C10"}, {"C00", "C11"}]),
    (3, [{"C01"}, {"C11"}, {"C00", "C10"}]),
    (3, [{"C10"}, {"C11"}, {"C00", "C01"}]),
    (4, [{"C00"}, {"C01"}, {"C10"}, {"C11"}]),
]

#: La partition la plus fine : les quatre co-traitements séparés. C'est celle
#: qu'emploie l'estimateur par discrétisation seule (``simple_comodl``), qui ne
#: regroupe jamais rien.
FULL_PARTITION: list[set[str]] = [{name} for name in CELL_NAME.values()]

#: Les trois partitions qui annulent le contraste additif *par construction*,
#: indépendamment des données.
#:
#: C'est un point d'interprétation important : une partition n'est pas un test
#: d'additivité, elle contraint les probabilités. Regrouper ``C00`` et ``C10``
#: impose ``p00 = p10``, ce qui réduit delta à ``p11 - p01`` sans l'annuler.
#: Seules les trois partitions listées ici forcent delta à zéro.
DELTA_NULL_KEYS: set[frozenset[frozenset[str]]] = {
    frozenset([frozenset(["C00", "C01", "C10", "C11"])]),
    frozenset([frozenset(["C00", "C01"]), frozenset(["C10", "C11"])]),
    frozenset([frozenset(["C00", "C10"]), frozenset(["C01", "C11"])]),
}


def partition_key(partition: Sequence[set[str]]) -> frozenset[frozenset[str]]:
    """Clé canonique d'une partition, insensible à l'ordre des blocs.

    Parameters
    ----------
    partition : sequence of set of str
        La partition à normaliser.

    Returns
    -------
    frozenset of frozenset of str
        Une clé hachable, égale pour deux écritures de la même partition.

    Examples
    --------
    >>> a = partition_key([{"C00", "C10"}, {"C01", "C11"}])
    >>> b = partition_key([{"C11", "C01"}, {"C10", "C00"}])
    >>> a == b
    True
    """
    return frozenset(frozenset(block) for block in partition)


def is_delta_null(partition: Sequence[set[str]]) -> bool:
    """Indique si la partition force l'interaction additive à zéro.

    Parameters
    ----------
    partition : sequence of set of str
        La partition à examiner.

    Returns
    -------
    bool
        ``True`` si le contraste est nul par construction.

    Examples
    --------
    >>> is_delta_null([{"C00", "C01", "C10", "C11"}])
    True
    >>> is_delta_null([{"C00", "C01"}, {"C10", "C11"}])
    True
    >>> is_delta_null([{"C00"}, {"C01"}, {"C10"}, {"C11"}])
    False
    """
    return partition_key(partition) in DELTA_NULL_KEYS


def partition_label(partition: Sequence[set[str]]) -> str:
    """Représentation lisible d'une partition, telle qu'affichée sur les figures.

    Les préfixes ``C`` sont retirés et les blocs triés, de sorte que deux
    écritures équivalentes produisent la même étiquette.

    Parameters
    ----------
    partition : sequence of set of str
        La partition à formater.

    Returns
    -------
    str
        Une chaîne de la forme ``'{00,10} | {01} | {11}'``.

    Examples
    --------
    >>> partition_label([{"C00", "C10"}, {"C01"}, {"C11"}])
    '{00,10} | {01} | {11}'
    """
    blocks = sorted(
        tuple(sorted(name[1:] for name in block)) for block in partition
    )
    return " | ".join("{" + ",".join(block) + "}" for block in blocks)


def enumerate_set_partitions(
    collection: Sequence[str],
) -> Iterator[list[list[str]]]:
    """Énumère toutes les partitions d'ensemble d'une collection.

    Fonction de vérification : elle n'est pas utilisée par les estimateurs, qui
    lisent :data:`PARTITIONS`. Elle sert au test de non-régression et
    documente comment la liste a été obtenue. Elle permet aussi de préparer
    l'extension à plus de deux traitements, où le nombre de co-traitements
    devient ``2**K`` et le nombre de partitions ``Bell(2**K)``.

    Parameters
    ----------
    collection : sequence of str
        Les éléments à partitionner.

    Yields
    ------
    list of list of str
        Une partition, sous forme de liste de blocs.

    Examples
    --------
    >>> sorted(len(p) for p in enumerate_set_partitions(["a", "b", "c"]))
    [1, 2, 2, 2, 3]
    """
    if len(collection) == 0:
        return
    if len(collection) == 1:
        yield [list(collection)]
        return

    first, rest = collection[0], collection[1:]
    for smaller in enumerate_set_partitions(rest):
        for i, block in enumerate(smaller):
            yield smaller[:i] + [[first] + block] + smaller[i + 1:]
        yield [[first]] + smaller