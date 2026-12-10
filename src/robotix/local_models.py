"""Contracts for controlled offline M1/M2 experiments.

Adapters return suggestions over supplied evidence. Neither protocol can submit
a verdict or executable calculation. The production audit does not load models.
"""
from dataclasses import dataclass
from itertools import islice
from typing import Iterable, Protocol

from .contracts import Evidence


@dataclass(frozen=True)
class Candidate:
    identifier: str
    evidence: Evidence
    description: str


class LocalReranker(Protocol):
    model_id: str

    def rank(self, query: str, candidates: tuple[Candidate, ...]) -> Iterable[str]:
        """Yield ranked candidate identifiers."""


@dataclass(frozen=True)
class MethodSuggestion:
    operation_id: str
    candidate_ids: tuple[str, ...]


class LocalMethodProposer(Protocol):
    model_id: str

    def suggest(self, claim: str, candidates: tuple[Candidate, ...]) -> Iterable[MethodSuggestion]:
        """Yield typed suggestions requiring deterministic scientific validation."""


def checked_ranking(
    provider: LocalReranker, query: str, candidates: tuple[Candidate, ...],
) -> tuple[str, ...]:
    known = {item.identifier for item in candidates}
    if len(known) != len(candidates) or len(known) > 64:
        raise ValueError("candidate identifiers must be unique and bounded")
    identifiers = tuple(islice(provider.rank(query[:512], candidates), 65))
    if len(identifiers) > 64 or len(set(identifiers)) != len(identifiers) or not set(identifiers) <= known:
        raise ValueError("reranker returned unsupported candidate identifiers")
    return identifiers


def checked_suggestions(
    provider: LocalMethodProposer, claim: str, candidates: tuple[Candidate, ...],
    allowed_operations: frozenset[str],
) -> tuple[MethodSuggestion, ...]:
    known = {item.identifier for item in candidates}
    if len(known) != len(candidates) or len(known) > 64:
        raise ValueError("candidate identifiers must be unique and bounded")
    proposals = tuple(islice(provider.suggest(claim[:512], candidates), 17))
    if len(proposals) > 16 or any(
        not isinstance(item, MethodSuggestion)
        or item.operation_id not in allowed_operations
        or not 1 <= len(item.candidate_ids) <= 16
        or len(set(item.candidate_ids)) != len(item.candidate_ids)
        or not set(item.candidate_ids) <= known
        for item in proposals
    ):
        raise ValueError("model proposed unsupported evidence or method identifiers")
    return proposals
