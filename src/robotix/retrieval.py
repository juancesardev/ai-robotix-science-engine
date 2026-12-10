"""Deterministic local word and character TF-IDF for candidate discovery."""
import math
import re
from collections import Counter
from dataclasses import dataclass

from .observations import Table


def words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.casefold(), re.UNICODE)


def key(text: str) -> str:
    return " ".join(words(text))


def _terms(text: str, character: bool) -> Counter:
    tokens = words(text)
    if character:
        text = " ".join(tokens)
        return Counter(text[i:i + size] for size in (3, 4, 5) for i in range(len(text) - size + 1))
    return Counter(tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])])


@dataclass(frozen=True)
class Hit:
    table: Table
    score: float
    row_locator: str | None


def rank(query: str, tables: list[Table]) -> list[Hit]:
    texts = []
    for table in tables:
        # Header retrieval remains available for every table. Bounded descriptive
        # row text helps find aggregate tables whose metric is stored as a value.
        header = " ".join(part[:100] for part in table.headers)[:512]
        best_row, overlap = None, 0
        query_tokens = set(words(query))
        for row in table.rows[:256]:
            description = " ".join(value[:64] for value in row.values[:16])
            score = len(query_tokens.intersection(words(description)))
            if score > overlap:
                best_row, overlap = (description, row.locator), score
        texts.append((f"{header} {best_row[0][:256]}" if best_row else header, best_row[1] if best_row else None))
    scores = [0.0] * len(tables)
    for character, weight in ((False, 0.6), (True, 0.4)):
        vectors = [_terms(text, character) for text, _ in texts]
        frequencies = Counter(term for vector in vectors for term in vector)
        factors = {term: 1 + math.log((1 + len(vectors)) / (1 + n)) for term, n in frequencies.items()}
        q = {term: count * factors[term] for term, count in _terms(query, character).items() if term in factors}
        norm = math.hypot(*q.values())
        if not norm:
            continue
        for i, vector in enumerate(vectors):
            v = {term: count * factors[term] for term, count in vector.items()}
            divisor = norm * math.hypot(*v.values())
            if divisor:
                scores[i] += weight * sum(value * v.get(term, 0) for term, value in q.items()) / divisor
    hits = [Hit(table, round(score, 8), location) for table, score, (_, location) in zip(tables, scores, texts, strict=True)]
    return sorted(hits, key=lambda hit: (-hit.score, hit.table.path, hit.table.sheet or ""))
