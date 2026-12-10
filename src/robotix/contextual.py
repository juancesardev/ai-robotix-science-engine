"""Versioned local vocabulary, BM25, and reranking for candidate evidence."""
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files

from .observations import Table
from .retrieval import key, rank, words

_STOP = frozenset("a an and for from in is of on or the to with per by after".split())
_ACRONYMS = re.compile(r"\b([A-Za-z][A-Za-z0-9 /-]{3,90}?)\s+\(([A-Z][A-Z0-9]{1,9})\)")
_AMBIGUOUS_ABBREVIATIONS = {"OR", "RR", "HR", "CI", "SD", "PPV", "NPV", "BMI"}


@lru_cache(maxsize=1)
def vocabulary() -> dict:
    return json.loads(files("robotix").joinpath("schemas/scientific_terms_v1.json").read_text())


def _concepts(text: str) -> set[str]:
    normalized = " " + key(text) + " "
    abbreviations = set(re.findall(r"\b[A-Z][A-Z0-9]+\b", text))
    return {
        name for name, aliases in vocabulary()["concepts"].items()
        if any(
            (" " + key(alias) + " ") in normalized
            and (alias not in _AMBIGUOUS_ABBREVIATIONS or alias in abbreviations)
            for alias in aliases
        )
    }


def _features(text: str) -> list[str]:
    terms = [token for token in words(text) if token not in _STOP]
    terms += [f"@{concept}" for concept in sorted(_concepts(text))]
    normalized = " " + key(text) + " "
    terms += [
        f"~{ordinal}" for ordinal, aliases in enumerate(vocabulary()["context_terms"])
        if any((" " + key(alias) + " ") in normalized for alias in aliases)
    ]
    return terms


def _definitions(text: str) -> str:
    additions = []
    for match in _ACRONYMS.finditer(text[:2000]):
        abbreviation = match[2]
        phrase = words(match[1])
        size = sum(ch.isalpha() for ch in abbreviation)
        chosen = phrase[-size:] if size else []
        if chosen and "".join(word[0] for word in chosen) == abbreviation.casefold():
            additions.extend((" ".join(chosen), abbreviation))
    return " ".join(additions[:12])


def _bm25(query: list[str], documents: list[list[str]]) -> list[float]:
    if not documents:
        return []
    terms = set(query)
    vectors = [Counter(document) for document in documents]
    df = Counter(term for vector in vectors for term in terms & vector.keys())
    average = sum(map(len, documents)) / len(documents) or 1.0
    scores = []
    for document, frequencies in zip(documents, vectors, strict=True):
        norm = 1.2 * (0.25 + 0.75 * len(document) / average)
        scores.append(sum(
            math.log1p((len(documents) - df[term] + 0.5) / (df[term] + 0.5))
            * frequencies[term] * 2.2 / (frequencies[term] + norm)
            for term in sorted(terms & frequencies.keys())
        ))
    return scores


@dataclass(frozen=True)
class ResearchContext:
    text: str
    variable: str = ""
    population: str = ""
    method: str = ""
    unit: str = ""


@dataclass(frozen=True)
class ContextHit:
    table: Table
    score: float
    row_locator: str | None
    lexical_score: float
    bm25_score: float
    shared_concepts: tuple[str, ...]
    context_matches: tuple[str, ...]
    ambiguous: bool = False


def rank_context(
    context: ResearchContext, tables: list[Table], provenance: dict[str, str] | None = None,
    *, profile: str = "contextual",
) -> list[ContextHit]:
    if profile not in {"contextual", "bm25", "expanded_bm25", "m06"}:
        raise ValueError("unsupported retrieval profile")
    provenance = provenance or {}
    query = context.text[:1000]
    qconcepts = _concepts(query)
    lexical = {id(hit.table): hit for hit in rank(query, tables)}
    descriptions = []
    for table in tables:
        hit = lexical[id(table)]
        row = next((item for item in table.rows[:256] if item.locator == hit.row_locator), None)
        titles = " ".join(table.headers)[:1200]
        detail = " ".join(row.values)[:260] if row else ""
        descriptions.append(f"{titles} {detail} {_definitions(titles + ' ' + detail)}")
    feature_map = words if profile == "bm25" else _features
    scores = _bm25(feature_map(query), [feature_map(text) for text in descriptions])
    largest = max(scores, default=1) or 1
    hits = []
    for table, text, bm in zip(tables, descriptions, scores, strict=True):
        raw = lexical[id(table)]
        shared = qconcepts & _concepts(text)
        document = " " + key(text) + " "
        terms = tuple(name for name in ("variable", "population", "method", "unit")
                      if (value := getattr(context, name)) and (" " + key(value) + " ") in document)
        prior = provenance.get(table.path, "")
        supported = raw.score or bm or shared
        score = bm if profile in {"bm25", "expanded_bm25"} else (
            0.50 * bm / largest + 0.20 * raw.score + 0.75 * len(shared) / max(1, len(qconcepts))
            + 0.08 * len(terms)
            + (0.08 if supported and prior == "declared_primary_observations" else 0)
            - (0.10 if supported and prior in {"transcription", "declared_transcription", "conflicting_declarations"} else 0)
        )
        if profile == "m06":
            score += 0.35 * ("variable" in terms) + 0.18 * ("unit" in terms) + 0.22 * ("population" in terms)
            score += 0.08 * bool(set(_concepts(context.variable)) & shared)
        hits.append(ContextHit(table, round(max(0.0, score), 8), raw.row_locator, raw.score,
                               round(bm, 8), tuple(sorted(shared)), terms))
    hits.sort(key=lambda hit: (-hit.score, hit.table.path, hit.table.sheet or ""))
    if len(hits) > 1 and hits[0].score and hits[0].score - hits[1].score <= 0.035:
        from dataclasses import replace
        hits[:2] = [replace(hit, ambiguous=True) for hit in hits[:2]]
    return hits

def matches_variable(context: ResearchContext, table: Table, aliases: bool = True) -> bool:
    """Screen lexical candidates for a specific variable before provenance checks."""
    variable = key(context.variable)
    if not variable:
        return False
    headers = [re.sub(r"\s*[\[(][^\])]*[\])]\s*$", "", title) for title in table.headers]
    if any(variable == key(title) for title in headers):
        return True
    labeled_columns = [i for i, title in enumerate(headers)
                       if key(title) in {"description", "metric", "variable", "outcome", "measure"}]
    if any(i < len(row.values) and key(row.values[i]) == variable and i not in row.invalid
           for row in table.rows[:256] for i in labeled_columns):
        return True
    if not aliases:
        return False
    concepts = _concepts(context.variable)
    return bool(concepts and any(concepts & _concepts(title) for title in headers))
