"""Exact BMES decoding with optional, explicitly selected language rules.

Without morpheme_rules, only BMES structure and allowed_morpheme_types apply.
"""

import json
from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral
from pathlib import Path
from typing import Collection, Mapping

import numpy as np


MIN_EMISSION_PROBABILITY = 1e-45
BMES_LABELS = frozenset({"B", "M", "E", "S"})


def _type_set(values: Collection[str], name: str) -> frozenset[str]:
    if isinstance(values, str):
        raise ValueError(f"{name} must be a collection of type names, not a string.")
    result = frozenset(values)
    if any(not isinstance(x, str) or not x or x.strip() != x for x in result):
        raise ValueError(f"{name} contains an empty or invalid type name.")
    return result


@dataclass(frozen=True)
class MorphemeRules:
    """Word-level type constraints; transitions join COMPLETE morphemes.

    BMES transitions within a morpheme are generated independently.
    """

    morpheme_types: frozenset[str]
    initial_types: frozenset[str]
    final_types: frozenset[str]
    transitions: frozenset[tuple[str, str]]

    def __post_init__(self):
        for name in ("morpheme_types", "initial_types", "final_types"):
            object.__setattr__(self, name, _type_set(getattr(self, name), name))
        pairs = set()
        for pair in self.transitions:
            if isinstance(pair, str) or len(pair) != 2:
                raise ValueError("Each transition must be a pair of type names.")
            pairs.add(tuple(pair))
        object.__setattr__(self, "transitions", frozenset(pairs))
        if not self.morpheme_types or not self.initial_types or not self.final_types:
            raise ValueError("Types, initial types and final types must be nonempty.")
        referenced = self.initial_types | self.final_types | {
            t for pair in self.transitions for t in pair
        }
        if not referenced <= self.morpheme_types:
            raise ValueError("Rules refer to types absent from morpheme_types.")

    @classmethod
    def from_dict(cls, data: Mapping) -> "MorphemeRules":
        required = {"morpheme_types", "initial_types", "final_types", "transitions"}
        missing = required - data.keys()
        if missing:
            raise ValueError(f"Missing rule fields: {sorted(missing)}")
        transitions = data["transitions"]
        if not isinstance(transitions, dict):
            raise ValueError("transitions must map each source type to a list of types.")
        types = _type_set(data["morpheme_types"], "morpheme_types")
        if not set(transitions) <= types:
            raise ValueError("Unknown source type in transitions.")
        pairs = {
            (source, target)
            for source, targets in transitions.items()
            for target in _type_set(targets, f"transitions[{source!r}]")
        }
        return cls(types, data["initial_types"], data["final_types"], pairs)

    def to_dict(self) -> dict:
        return {
            "morpheme_types": sorted(self.morpheme_types),
            "initial_types": sorted(self.initial_types),
            "final_types": sorted(self.final_types),
            "transitions": {
                source: sorted(target for prev, target in self.transitions if prev == source)
                for source in sorted(self.morpheme_types)
            },
        }


def load_morpheme_rules(path: str | Path) -> dict[str, MorphemeRules]:
    """Load the JSON produced by build_morpheme_rules.py, once before inference."""
    with Path(path).open(encoding="utf-8") as stream:
        data = json.load(stream)
    if data.get("schema_version") != 1:
        raise ValueError("Unsupported morpheme rules schema_version (expected 1).")
    languages = data.get("languages")
    if not isinstance(languages, dict) or not languages:
        raise ValueError("Rules file must contain a nonempty languages object.")
    result = {}
    for language, rule_data in languages.items():
        if not isinstance(language, str) or not language or language.strip() != language:
            raise ValueError("Invalid language identifier in rules file.")
        try:
            result[language] = MorphemeRules.from_dict(rule_data)
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError(f"Invalid rules for {language!r}: {exc}") from exc
    return result


def emission_log_probs(probs: np.ndarray) -> np.ndarray:
    """Original probabilities, float64 clipping, no language renormalization."""
    probs = np.asarray(probs, dtype=np.float64)
    return np.log(np.clip(probs, MIN_EMISSION_PROBABILITY, 1.0))


def _split_label(label: str) -> tuple[str, str] | None:
    if not isinstance(label, str) or "-" not in label:
        return None
    position, mtype = label.split("-", 1)
    if position not in BMES_LABELS or not mtype or mtype.strip() != mtype:
        return None
    return position, mtype


def get_next_morpheme_types(
    morpheme_type: str,
    morpheme_types: Collection[str] | None = None,
    *,
    morpheme_rules: MorphemeRules | None = None,
) -> list[str]:
    """Enumerate successors using an explicit inventory or language rules.

    Unlike the old helper, there is no hard-coded universal type inventory.
    The decoders infer that inventory from label_list automatically.
    """
    if morpheme_types is None:
        if morpheme_rules is None:
            raise ValueError("Pass morpheme_types or morpheme_rules to enumerate types.")
        morpheme_types = morpheme_rules.morpheme_types
    types = _type_set(morpheme_types, "morpheme_types")
    if morpheme_rules is not None:
        types &= morpheme_rules.morpheme_types
    if morpheme_type not in types:
        return []
    return sorted(
        t for t in types
        if morpheme_rules is None or (morpheme_type, t) in morpheme_rules.transitions
    )


def get_next_morpheme(
    morpheme: str,
    morpheme_types: Collection[str] | None = None,
    *,
    morpheme_rules: MorphemeRules | None = None,
) -> list[str]:
    parsed = _split_label(morpheme)
    if parsed is None:
        return []
    position, mtype = parsed
    if morpheme_rules is not None and mtype not in morpheme_rules.morpheme_types:
        return []
    if morpheme_types is not None and mtype not in morpheme_types:
        return []
    if position in {"B", "M"}:
        return [f"M-{mtype}", f"E-{mtype}"]
    next_types = get_next_morpheme_types(
        mtype, morpheme_types, morpheme_rules=morpheme_rules
    )
    return [f"{pos}-{typ}" for pos in ("B", "S") for typ in next_types]


def is_correct_morpheme_sequence(
    morphemes: list[str],
    *,
    allowed_morpheme_types: Collection[str] | None = None,
    morpheme_rules: MorphemeRules | None = None,
) -> bool:
    labels = [_split_label(label) for label in morphemes]
    if not labels or any(label is None for label in labels):
        return False
    allowed = (
        None if allowed_morpheme_types is None
        else _type_set(allowed_morpheme_types, "allowed_morpheme_types")
    )
    if allowed is not None and any(t not in allowed for _, t in labels):
        return False
    if labels[0][0] not in {"B", "S"} or labels[-1][0] not in {"E", "S"}:
        return False
    if morpheme_rules is not None:
        if any(t not in morpheme_rules.morpheme_types for _, t in labels):
            return False
        if labels[0][1] not in morpheme_rules.initial_types:
            return False
        if labels[-1][1] not in morpheme_rules.final_types:
            return False
    for (position, mtype), (next_position, next_type) in zip(labels, labels[1:]):
        if position in {"B", "M"}:
            if next_position not in {"M", "E"} or next_type != mtype:
                return False
        elif next_position not in {"B", "S"}:
            return False
        elif morpheme_rules is not None and (mtype, next_type) not in morpheme_rules.transitions:
            return False
    return True


@lru_cache(maxsize=128)
def _graph(
    labels: tuple[str, ...],
    allowed: frozenset[str] | None,
    rules: MorphemeRules | None,
) -> tuple:
    parsed = [_split_label(label) for label in labels]
    active = {
        i: value for i, value in enumerate(parsed)
        if value is not None
        and (allowed is None or value[1] in allowed)
        and (rules is None or value[1] in rules.morpheme_types)
    }
    initial = tuple(
        i for i, (pos, typ) in active.items()
        if pos in {"B", "S"} and (rules is None or typ in rules.initial_types)
    )
    final = tuple(
        i for i, (pos, typ) in active.items()
        if pos in {"E", "S"} and (rules is None or typ in rules.final_types)
    )
    successors = [[] for _ in labels]
    predecessors = [[] for _ in labels]
    for prev, (pos, typ) in active.items():
        for nxt, (next_pos, next_type) in active.items():
            if pos in {"B", "M"}:
                valid = next_pos in {"M", "E"} and typ == next_type
            else:
                valid = next_pos in {"B", "S"} and (
                    rules is None or (typ, next_type) in rules.transitions
                )
            if valid:
                successors[prev].append(nxt)
                predecessors[nxt].append(prev)
    return initial, final, tuple(map(tuple, successors)), tuple(map(tuple, predecessors))


def _get_graph(label_list, allowed_morpheme_types=None, morpheme_rules=None):
    labels = tuple(label_list)
    if any(not isinstance(label, str) for label in labels) or len(set(labels)) != len(labels):
        raise ValueError("label_list must contain unique strings.")
    if morpheme_rules is not None and not isinstance(morpheme_rules, MorphemeRules):
        raise TypeError("Pass one MorphemeRules object, e.g. rules_by_language[language].")
    allowed = (
        None if allowed_morpheme_types is None
        else _type_set(allowed_morpheme_types, "allowed_morpheme_types")
    )
    return _graph(labels, allowed, morpheme_rules)


def get_initial_label_ids(label_list, *, allowed_morpheme_types=None, morpheme_rules=None):
    return list(_get_graph(label_list, allowed_morpheme_types, morpheme_rules)[0])


def get_final_label_ids(label_list, *, allowed_morpheme_types=None, morpheme_rules=None):
    return list(_get_graph(label_list, allowed_morpheme_types, morpheme_rules)[1])


def get_next_label_ids(
    label_id, label_list, label_to_id, *, allowed_morpheme_types=None, morpheme_rules=None
):
    if label_to_id != {label: i for i, label in enumerate(label_list)}:
        raise ValueError("label_to_id must match the order of label_list.")
    return list(_get_graph(label_list, allowed_morpheme_types, morpheme_rules)[2][label_id])


def decode_valid_bmes(
    probs: np.ndarray,
    label_list: list[str],
    length: int | None = None,
    label_to_id: dict[str, int] | None = None,
    *,
    allowed_morpheme_types: set[str] | frozenset[str] | None = None,
    morpheme_rules: MorphemeRules | None = None,
) -> list[str]:
    """Best valid path, or [] if impossible. Uses the same rules as top-k.

    Default: BMES only. Pass morpheme_rules to enforce one language's grammar.
    allowed_morpheme_types further restricts types; it never enables transitions.
    Unlike the old version, there is NO fallback to an invalid greedy path.
    """
    paths = decode_valid_bmes_topk(
        probs, label_list, 1, length, label_to_id,
        allowed_morpheme_types=allowed_morpheme_types,
        morpheme_rules=morpheme_rules,
    )
    return paths[0] if paths else []


def decode_valid_bmes_topk(
    probs: np.ndarray,
    label_list: list[str],
    k: int,
    length: int | None = None,
    label_to_id: dict[str, int] | None = None,
    *,
    log_scores: list[float] | None = None,
    allowed_morpheme_types: set[str] | frozenset[str] | None = None,
    morpheme_rules: MorphemeRules | None = None,
) -> list[list[str]]:
    """Exact k-best Viterbi, ordered by decreasing sum of character log-probs.

    probs contains probabilities for word characters, not logits/log-probs.
    Special labels without a valid B-/M-/E-/S- prefix are excluded from paths.
    No renormalization, transition penalties, or frequency weights are applied.
    log_scores is appended to, as in the original API. Impossible paths => [].
    """
    if isinstance(k, bool) or not isinstance(k, Integral) or k < 1:
        raise ValueError("k must be a positive integer.")
    k = int(k)
    labels = tuple(label_list)
    array = np.asarray(probs, dtype=np.float64)
    if array.ndim == 1 and array.size == 0:
        array = np.empty((0, len(labels)), dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != len(labels):
        raise ValueError("probs must have shape [n_chars, len(label_list)].")
    if length is None:
        length = len(array)
    if isinstance(length, bool) or not isinstance(length, Integral) or not 0 <= length <= len(array):
        raise ValueError("length must be an integer between 0 and len(probs).")
    length = int(length)
    array = array[:length]
    if not np.all(np.isfinite(array)) or np.any(array < 0) or np.any(array > 1):
        raise ValueError("probs must contain finite probabilities between 0 and 1.")
    expected_ids = {label: i for i, label in enumerate(labels)}
    if label_to_id is not None and label_to_id != expected_ids:
        raise ValueError("label_to_id must match the order of label_list.")
    initial_ids, final_ids, successors, predecessors = _get_graph(
        labels, allowed_morpheme_types, morpheme_rules
    )
    if length == 0 or not initial_ids or not final_ids:
        return []
    emission_costs = -emission_log_probs(array)
    # A structurally valid greedy path is a global optimum; keep the fast path.
    if k == 1:
        greedy = np.argmax(array, axis=1)
        unique_maxima = np.all(
            (emission_costs == emission_costs.min(axis=1, keepdims=True)).sum(axis=1) == 1
        )
        if unique_maxima and greedy[0] in initial_ids and greedy[-1] in final_ids and all(
            nxt in successors[prev] for prev, nxt in zip(greedy, greedy[1:])
        ):
            if log_scores is not None:
                log_scores.append(-float(emission_costs[np.arange(length), greedy].sum()))
            return [[labels[i] for i in greedy]]

    n_labels = len(labels)
    costs = np.full((n_labels, k), np.inf, dtype=np.float64)
    back_states = np.full((length, n_labels, k), -1, dtype=np.int64)
    back_ranks = np.full_like(back_states, -1)
    for label_id in initial_ids:
        costs[label_id, 0] = emission_costs[0, label_id]

    for pos in range(1, length):
        next_costs = np.full_like(costs, np.inf)
        for next_id, prev_tuple in enumerate(predecessors):
            if not prev_tuple:
                continue
            prev_ids = list(prev_tuple)
            candidate_costs = costs[prev_ids].reshape(-1) + emission_costs[pos, next_id]
            # Stable ties: predecessor label ID, then predecessor path rank.
            best_indices = np.argsort(candidate_costs, kind="stable")[:k]
            for rank, index in enumerate(best_indices):
                if not np.isfinite(candidate_costs[index]):
                    break
                next_costs[next_id, rank] = candidate_costs[index]
                back_states[pos, next_id, rank] = prev_ids[index // k]
                back_ranks[pos, next_id, rank] = index % k
        costs = next_costs

    final_costs = costs[list(final_ids)].reshape(-1)
    paths = []
    for index in np.argsort(final_costs, kind="stable")[:k]:
        if not np.isfinite(final_costs[index]):
            break
        state, rank = final_ids[index // k], index % k
        path = [state]
        for pos in range(length - 1, 0, -1):
            state, rank = back_states[pos, state, rank], back_ranks[pos, state, rank]
            path.append(state)
        paths.append([labels[i] for i in reversed(path)])
        if log_scores is not None:
            log_scores.append(-float(final_costs[index]))
    return paths
