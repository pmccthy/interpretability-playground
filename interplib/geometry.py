"""Balanced dichotomies of the conditions in a binary factorial design,
used for the abstraction analysis of Bernardi et al. (2020), "The Geometry
of Abstraction in the Hippocampus and Prefrontal Cortex".

A "condition" is one combination of task-feature levels (one cell of a
factorial design). Conditions are identified by small integers 0..C-1. A
"dichotomy" is a balanced binary partition of the C conditions into two
equal-sized groups -- e.g. the truth dichotomy groups all true conditions
against all false ones, regardless of the other features.

Condition ids use the convention condition_id = sum(bit_i * 2**(n_bits-1-i)),
so bit 0 is the most-significant feature.
"""

from __future__ import annotations

from itertools import combinations

Dichotomy = tuple[frozenset[int], frozenset[int]]


def enumerate_balanced_dichotomies(n_conditions: int) -> list[Dichotomy]:
    """All balanced (equal-size) binary partitions of range(n_conditions).

    Canonicalised so condition 0 is always in the first group, so each
    partition {A, B} appears once (not once as (A, B) and once as (B, A)).
    For n_conditions=8 this returns C(8,4)/2 = 35 dichotomies, matching
    Bernardi et al.'s count for a 3-binary-feature design.
    """
    if n_conditions % 2 != 0:
        raise ValueError("n_conditions must be even for a balanced dichotomy")
    k = n_conditions // 2
    rest = list(range(1, n_conditions))
    out = []
    for combo in combinations(rest, k - 1):
        group0 = frozenset((0,) + combo)
        group1 = frozenset(set(range(n_conditions)) - group0)
        out.append((group0, group1))
    return out


def bit(condition_id: int, bit_index: int, n_bits: int) -> int:
    """Value of feature `bit_index` for one condition id, under the
    convention condition_id = sum(bit_i * 2**(n_bits-1-i)) -- bit 0 is the
    most-significant feature."""
    shift = n_bits - 1 - bit_index
    return (condition_id >> shift) & 1


def class_conditions(bit_index: int, n_bits: int) -> tuple[list[int], list[int]]:
    """Conditions with feature `bit_index` = 0 vs. = 1."""
    n_conditions = 2**n_bits
    class0 = [c for c in range(n_conditions) if not bit(c, bit_index, n_bits)]
    class1 = [c for c in range(n_conditions) if bit(c, bit_index, n_bits)]
    return class0, class1
