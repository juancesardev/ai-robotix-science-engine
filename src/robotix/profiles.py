"""Bounded column features and an optional experimental character classifier."""
from dataclasses import asdict, dataclass
from decimal import Decimal
from functools import lru_cache
import re

from .prose import NUMBER
from .retrieval import key

TRAINING = {
    "EVENT": ("positive cases", "number of failures", "detected infections", "successful attempts", "confirmed deaths",
              "patients recovered", "observed incidents", "rejected products", "casos confirmados", "eventos registrados"),
    "POPULATION": ("total participants", "sample size", "patients enrolled", "total observations", "units tested",
                   "population at risk", "subjects examined", "eligible individuals", "total evaluados", "cantidad de participantes"),
    "MEASUREMENT": ("body temperature", "blood pressure", "average age", "gene expression", "annual income",
                    "response time", "mean weight", "mutation rate", "altura promedio", "velocidad media"),
    "OTHER": ("patient identifier", "group name", "record number", "study date", "hospital location",
              "gene symbol", "treatment category", "sample identifier", "codigo de registro", "nombre del grupo"),
}
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
HEADER = re.compile(r"^(.*?)\s*[\[(]([^\])]{1,30})[\])]\s*$")
MISSING = {"", "na", "n a", "nan", "missing", "null", "not available", "not recorded", "nd"}
GROUPED_NUMBER = re.compile(r"[+-]?[0-9]{1,3}(?:,[0-9]{3}){2,5}|[+-]?[0-9]{1,3}(?:,[0-9]{3}){1,5}\.[0-9]{1,12}")
IDENTIFIER = re.compile(r"\b(?:id|identifier|accession)\b|^(?:subject|patient|sample|specimen|record) (?:number|code|key)$")


@dataclass(frozen=True)
class ColumnProfile:
    column: str
    detected_type: str
    sampled_rows: int
    missing: int
    distinct: int
    finite_numeric: bool
    integer: bool
    nonnegative: bool
    minimum: str | None
    maximum: str | None
    unit: str
    possible_key: bool
    preview_normalizations: tuple[str, ...]


def header_parts(header):
    match = HEADER.fullmatch(header)
    return (key(match[1]), match[2].casefold().strip()) if match else (key(header), "")


def preview_number(value):
    if GROUPED_NUMBER.fullmatch(value):
        value = value.replace(",", "")
    return Decimal(value) if re.fullmatch(NUMBER, value) else None


def profile_table(table, row_budget=256, *, definitions=None):
    rows = table.rows[:row_budget]
    profiles = []
    for i, header in enumerate(table.headers[:64]):
        label, unit = header_parts(header)
        definition = (definitions or {}).get(i + 1)
        values = [row.values[i].strip() for row in rows if i not in row.invalid and key(row.values[i]) not in MISSING]
        numbers = [number for item in values if (number := preview_number(item)) is not None]
        normalized = ("unambiguous_thousands_separator_preview",) if any(GROUPED_NUMBER.fullmatch(item) for item in values) else ()
        if definition and not unit:
            unit = definition.unit.casefold().strip()
        unique = set(values)
        numeric = bool(values) and len(numbers) == len(values)
        integer = numeric and all(number == number.to_integral_value() for number in numbers)
        nonnegative = numeric and min(numbers) >= 0
        stated = key(definition.data_type) + " " + key(definition.text) if definition else ""
        identifier = bool(IDENTIFIER.search(label)) or bool(re.search(
            r"\b(?:unique|coded|pseudonymous|deidentified|de identified|anonymized) (?:[a-z]+ )?identifier\b", stated))
        if identifier:
            normalized = ()
        possible_key = identifier and len(unique) == len(values) == len(rows) and bool(rows)
        if identifier:
            kind = "identifier"
        elif label in {"censored", "censoring", "censoring flag", "event observed"} and unique <= {"0", "1", "yes", "no"} and values:
            kind = "possible_censoring"
        elif values and all(DATE.fullmatch(item) for item in values):
            kind = "date_format"
        elif numeric and unit in {"%", "percent", "percentage"}:
            kind = "percentage"
        elif numeric and unit in {"fraction", "proportion"}:
            kind = "proportion"
        elif numeric and unit in {"s", "ms", "h", "min", "days", "years"}:
            kind = "duration"
        elif values and len(unique) == 2:
            kind = "binary"
        elif nonnegative and integer:
            kind = "possible_count"
        elif numeric:
            kind = "numeric_measurement"
        else:
            kind = "categorical" if values else "unknown"
        profiles.append(ColumnProfile(header, kind, len(rows), len(rows)-len(values), len(unique), numeric,
                                      integer, nonnegative, str(min(numbers)) if numeric else None,
                                      str(max(numbers)) if numeric else None, unit, possible_key, normalized))
    return profiles


@lru_cache(maxsize=1)
def _classifier():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    examples = [(phrase, label) for label, phrases in TRAINING.items() for phrase in phrases]
    x, y = zip(*examples, strict=True)
    return make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)),
                         LogisticRegression(max_iter=2000, random_state=42)).fit(x, y)


def role_predictions(headers, context=""):
    engine = _classifier()
    inputs = [" ".join(filter(None, (key(header), key(context)[:80]))) for header in headers]
    if not inputs:
        return []
    result = []
    for scores in engine.predict_proba(inputs):
        top, runner = sorted(zip(scores, engine.classes_, strict=True), reverse=True)[:2]
        accepted = top[0] >= 0.36 and top[0] - runner[0] >= 0.04
        result.append({"role": str(top[1]) if accepted else "UNKNOWN", "raw_role": str(top[1]),
                       "score": round(float(top[0]), 6), "margin": round(float(top[0]-runner[0]), 6)})
    return result


def count_pair_candidates(table, features):
    """Screen combinations within a small row and column preview."""
    rows = table.rows[:256]
    eligible = [i for i, profile in enumerate(features) if profile.integer and profile.nonnegative
                and not profile.missing and profile.detected_type in {"binary", "possible_count"} and not profile.unit and not profile.preview_normalizations][:8]
    values = {i: [Decimal(row.values[i].strip()) for row in rows] for i in eligible}
    pairs = []
    for first, counts in values.items():
        for second, sizes in values.items():
            if first != second and all(size > 0 and count <= size for count, size in zip(counts, sizes, strict=True)):
                pairs.append({"numerator_column": first + 1, "denominator_column": second + 1,
                              "sampled_rows": len(rows), "status": "structural_candidate"})
    return pairs


def profile_index(tables, with_classifier=False, *, links=()):
    result = []
    by_table = {}
    for item in links:
        by_table.setdefault((item.path, item.region), {})[item.column] = item.definition
    for table in tables[:64]:
        definitions = by_table.get((table.path, table.sheet), {})
        features = profile_table(table, definitions=definitions)
        if not features:
            continue
        headings = [item.column + (" " + definitions[i].text[:100] if i in definitions else "") for i, item in enumerate(features, 1)]
        predictions = role_predictions(headings) if with_classifier else [None] * len(features)
        result.append({
            "path": table.path, "sheet": table.sheet, "complete": table.complete,
            "structural_count_pairs": count_pair_candidates(table, features),
            "columns": [dict(asdict(item), supervised=prediction, preview_normalizations=list(item.preview_normalizations))
                        for item, prediction in zip(features, predictions, strict=True)],
        })
    return result
