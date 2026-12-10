"""Rank candidates, resolve compatible observations and adjudicate typed plans."""
import csv
import re
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
from fractions import Fraction
from functools import partial
from pathlib import Path
from typing import Callable

from .contracts import Evidence, Verdict
from .ingestion import LocalCorpus
from .extended_statistics import diagnostic, kaplan_meier, regression, risk_effect, wilson
from .observations import TABULAR_SUFFIXES, Row, Table, read_tables
from .prose import NUMBER, ProseClaim, Sentence, extract, sentences, source_declarations
from .contextual import ContextHit, ResearchContext, matches_variable, rank_context
from .retrieval import key
from .science import (
    Statistic, change_of_aggregates, contingency, count_or_rate, exact_binomial,
    mean_confidence_interval, one_sample, paired_numeric, summarize, welch,
)

GROUP_COLUMNS = {"group", "cohort", "arm", "stratum", "condition", "treatment"}
PERIOD_COLUMNS = {"period", "phase", "visit", "study period", "timepoint", "time point"}
UNIT_ALIASES = {
    "milliseconds": "ms", "millisecond": "ms", "microseconds": "us", "microsecond": "us",
    "hours": "h", "hour": "h", "%": "%", "percent": "%", "percentage": "%", "millimeters": "mm", "millimeter": "mm",
    "meters": "m", "meter": "m", "kilowatts": "kw", "kilowatt": "kw",
    "kilograms": "kg", "kilogram": "kg", "grams": "g", "gram": "g",
    "seconds": "s", "second": "s", "minutes": "min", "minute": "min",
    "liters per second": "l/s", "litres per second": "l/s",
}
UNIT_SCALES = {
    "us": ("time", "0.000001"), "ms": ("time", "0.001"), "s": ("time", "1"),
    "min": ("time", "60"), "h": ("time", "3600"),
    "mm": ("length", "0.001"), "cm": ("length", "0.01"), "m": ("length", "1"),
    "mg": ("mass", "0.001"), "g": ("mass", "1"), "kg": ("mass", "1000"),
}
COUNTS = {"count", "percentage", "proportion", "ratio"}
SINGLE_BINOMIAL = {"observations were independent bernoulli trials", "the observations were independent bernoulli trials"}
WELCH = {"welch_t", "welch_p_two_sided"}
CONTINGENCY = {"fisher_p", "chi2", "chi2_p", "odds_ratio", "risk_ratio"}
PAIRED = {"pearson_r", "spearman_r", "ols_slope", "ols_r2", "paired_t", "paired_t_p"}
ONE_SAMPLE = {"one_sample_t", "one_sample_t_p", "z", "z_p", "confidence_interval"}
PAIRED_DESIGNS = {"each row contains paired measurements for the same observation"}
SINGLE_DESIGNS = {
    "the observations were independent and normally distributed",
    "the sample was drawn independently from a normal population",
}
DIAGNOSTIC = {"sensitivity", "specificity", "ppv", "npv"}
EXTENDED = DIAGNOSTIC | {"wilson_ci", "risk_difference", "katz_rr_ci", "multiple_ols", "adjusted_logistic", "kaplan_meier"}
P_OPERATIONS = {"binomial_p", "fisher_p", "chi2_p", "welch_p_two_sided", "paired_t_p", "one_sample_t_p", "z_p"}
INDEPENDENT_GROUPS = {
    "the samples in the two groups were independent",
    "the observations in the two groups were independent",
}
INDEPENDENCE = re.compile(
    r"(?:the )?(?:(?:two|both) )?(?:groups|samples|cohorts) (?:were|are) independent(?: of (?:each other|one another))?"
    r"|(?:the )?observations in each group were (?:sampled|drawn) independently"
)
DESIGN_CONFLICT = re.compile(
    r"\b(?:not independent|non[ -]?independent|not normally distributed|paired samples|paired observations|"
    r"paired design|matched pairs|clustered sampling|weighted observations)\b", re.I
)
READ_ERRORS = (OSError, ValueError, csv.Error)


@dataclass(frozen=True)
class Plan:
    table: Table
    rows: tuple[Row, ...]
    columns: tuple[int, ...]
    execute: Callable[[], Statistic | tuple[Statistic, Decimal | None]]
    unit: str
    declaration: Sentence
    design: Sentence | None = None
    operand_scale: Decimal = Decimal(1)


def _unit(text: str) -> str:
    clean = " ".join(text.casefold().split())
    return UNIT_ALIASES.get(clean, clean)


def _fields(table: Table) -> list[tuple[int, str, str]]:
    fields = []
    for index, header in enumerate(table.headers):
        match = re.fullmatch(r"(.*?)\s*(?:\(([^()]*)\)|\[([^\[\]]*)\])", header)
        name, unit = (match[1], match[2] or match[3]) if match else (header, "")
        fields.append((index, key(name), _unit(unit or "")))
    return fields


def _unique(options: list[int], reason: str) -> int:
    if len(options) != 1:
        raise ValueError(reason)
    return options[0]


def _scope(table: Table, claim: ProseClaim, fields: list[tuple[int, str, str]]) -> tuple[tuple[Row, ...], int | None]:
    group_columns = [index for index, name, _ in fields if name in GROUP_COLUMNS]
    group_index = None
    if claim.group is not None:
        group_index = _unique(group_columns, "population column is missing or ambiguous")
        if any(group_index in row.invalid or not key(row.values[group_index]) for row in table.rows):
            raise ValueError("population membership is missing or invalid")
        rows = tuple(row for row in table.rows if key(row.values[group_index]) == key(claim.group))
    else:
        if group_columns:
            raise ValueError("claim does not identify the recorded population")
        rows = table.rows
    if not 0 < len(rows) <= 3_000:
        raise ValueError("selected observation count is empty or exceeds audit budget")
    return rows, group_index


def _identity(fields: list[tuple[int, str, str]], rows: tuple[Row, ...], entity: str | None) -> int | None:
    ids = [(index, name) for index, name, _ in fields if name == "id" or name.endswith(" id")]
    if not ids and entity is None:
        return None
    identity = _unique([index for index, _ in ids], "observation identifier is missing or ambiguous")
    if entity is not None:
        label = next(name.removesuffix(" id") for index, name in ids if index == identity)
        if key(entity).rstrip("s") != label.rstrip("s"):
            raise ValueError("observation identifiers do not establish the claimed entity")
    values = [row.values[identity].strip() for row in rows]
    if any(not value or identity in row.invalid for value, row in zip(values, rows, strict=True)) or len(set(values)) != len(values):
        raise ValueError("observation identifiers are incomplete or duplicated")
    return identity


def _values(rows: tuple[Row, ...], column: int) -> tuple[str, ...]:
    result = tuple(row.values[column].strip() for row in rows)
    if any(column in row.invalid or not value for row, value in zip(rows, result, strict=True)):
        raise ValueError("operands contain missing, error or formula values")
    return result


def _count_plan(claim: ProseClaim, rows: tuple[Row, ...], fields: list[tuple[int, str, str]]) -> tuple[Callable, str, int | None]:
    if claim.operation == "count" and claim.category is None:
        if claim.unit and key(claim.unit).rstrip("s") != key(claim.entity or "").rstrip("s"):
            raise ValueError("count unit does not match the counted entity")
        return partial(count_or_rate, "count", len(rows), len(rows)), claim.unit, None
    metric = _unique([index for index, name, unit in fields if name == key(claim.metric) and not unit], "categorical variable is missing or ambiguous")
    values = tuple(map(key, _values(rows, metric)))
    if not all(values):
        raise ValueError("category labels are incomplete")
    numerator = key(claim.category or "")
    if not numerator:
        raise ValueError("numerator category missing")
    denominator = len(values)
    unit = _unit(claim.unit)
    if claim.operation == "ratio":
        label = key(claim.denominator or "")
        if not label or numerator == label or unit not in {"", "ratio"}:
            raise ValueError("ratio categories or unit not established")
        denominator = values.count(label)
    elif claim.operation == "proportion" and unit not in {"", "proportion"}:
        raise ValueError("proportion has an incompatible unit")
    elif claim.operation == "percentage" and unit != "%":
        raise ValueError("percentage unit missing or incompatible")
    elif claim.operation == "count" and unit and key(unit).rstrip("s") != key(claim.entity or "").rstrip("s"):
        raise ValueError("count unit does not match the counted entity")
    return partial(count_or_rate, claim.operation, values.count(numerator), denominator), unit, metric


def _numeric(rows: tuple[Row, ...], metric: int) -> tuple[Decimal, ...]:
    values = _values(rows, metric)
    if any(not re.fullmatch(NUMBER, value) for value in values):
        raise ValueError("operands must be finite decimal literals")
    return tuple(map(Decimal, values))


def _welch_plan(
    claim: ProseClaim, table: Table, declaration: Sentence, document: list[Sentence],
    fields: list[tuple[int, str, str]], first: tuple[Row, ...], group: int | None,
) -> Plan:
    design = _design(document, INDEPENDENT_GROUPS)
    if not claim.second_group or key(claim.second_group) == key(claim.group or ""):
        raise ValueError("comparison does not identify different groups")
    if claim.unit.strip().casefold() not in {"", "dimensionless"}:
        raise ValueError("Welch statistic and probability must be dimensionless")
    if claim.operation == "welch_p_two_sided" and not 0 <= Decimal(claim.reported) <= 1:
        raise ValueError("published probability is outside [0, 1]")
    second, _ = _scope(table, replace(claim, group=claim.second_group), fields)
    identity = _identity(fields, first + second, None)
    if identity is None or group is None:
        raise ValueError("Welch requires an observation identifier and group membership")
    metric = _unique(
        [index for index, name, u in fields if name == key(claim.metric) and u == _unit(claim.metric_unit or "")],
        "metric or physical unit is missing or ambiguous",
    )
    execute = partial(welch, claim.operation, _numeric(first, metric), _numeric(second, metric))
    return Plan(table, first + second, (metric, group, identity), execute, "", declaration, design)


def _period_plan(
    claim: ProseClaim, table: Table, declaration: Sentence,
    fields: list[tuple[int, str, str]], rows: tuple[Row, ...], group: int | None,
) -> Plan:
    period_index = _unique(
        [index for index, name, _ in fields if name in PERIOD_COLUMNS],
        "a unique period column is required",
    )
    periods = [key(value) for value in _values(rows, period_index)]
    labels = tuple(key(label or "") for label in (claim.baseline, claim.follow_up))
    if not all(labels) or labels[0] == labels[1]:
        raise ValueError("different baseline and follow-up periods are required")
    before, after = (tuple(row for row, period in zip(rows, periods, strict=True) if period == label) for label in labels)
    if not before or not after:
        raise ValueError("observations are missing for a named period")
    first_id, second_id = (_identity(fields, group_rows, None) for group_rows in (before, after))
    if first_id is None or second_id != first_id:
        raise ValueError("both periods require identifiable observations")
    index = _unique([
        index for index, name, unit in fields
        if name == key(claim.metric) and (claim.metric_unit is None or _unit(claim.metric_unit) == unit)
    ], "a unique measurement with a compatible unit is required")
    source_unit = fields[index][2]
    output_unit = _unit(claim.unit)
    if output_unit != "%" and (
        not source_unit or (output_unit != source_unit and not (output_unit == "percentage points" and source_unit == "%"))
    ):
        raise ValueError("change is reported in an incompatible unit")
    measurements = tuple(_numeric(group_rows, index) for group_rows in (before, after))

    def execute():
        base, follow_up = (summarize(claim.aggregation or "", values) for values in measurements)
        return change_of_aggregates(output_unit, base, follow_up)

    columns = tuple(dict.fromkeys(column for column in (index, group, period_index, first_id) if column is not None))
    return Plan(table, before + after, columns, execute, output_unit, declaration)


def _design(document: list[Sentence], allowed: set[str]) -> Sentence:
    matches = [sentence for sentence in document if (statement := key(sentence.text)) in allowed or
               allowed is INDEPENDENT_GROUPS and sentence.section in {None, "methods", "materials and methods"}
               and INDEPENDENCE.fullmatch(statement)]
    if len(matches) != 1 or any(DESIGN_CONFLICT.search(sentence.text) for sentence in document):
        reason = "independence of the two samples" if allowed is INDEPENDENT_GROUPS else "required design"
        raise ValueError(f"{reason} is not documented unambiguously")
    return matches[0]


def _advanced_plan(
    claim: ProseClaim, table: Table, declaration: Sentence, document: list[Sentence],
    fields: list[tuple[int, str, str]], rows: tuple[Row, ...], group: int | None,
) -> Plan:
    operation = claim.operation
    unit = _unit(claim.unit)
    if operation in P_OPERATIONS and not 0 <= Decimal(claim.reported) <= 1:
        raise ValueError("published probability is outside [0, 1]")
    if operation in CONTINGENCY:
        design = _design(document, INDEPENDENT_GROUPS)
        if any(re.search(r"\b(?:paired samples|matched pairs|case-control sampling)\b", sentence.text, re.I) for sentence in document):
            raise ValueError("paired or case-control sampling is outside this calculation profile")
        if group is None or not claim.second_group or key(claim.second_group) == key(claim.group or ""):
            raise ValueError("different named groups with known membership are required")
        if unit not in {"", "dimensionless"}:
            raise ValueError("contingency statistic must be dimensionless")
        second, _ = _scope(table, replace(claim, group=claim.second_group), fields)
        outcome = _unique([i for i, name, u in fields if name == key(claim.metric) and not u], "unique categorical outcome column required")
        first_values, second_values = [tuple(map(key, _values(sample, outcome))) for sample in (rows, second)]
        event = key(claim.category or "")
        labels = set(first_values + second_values)
        if len(labels) != 2 or event not in labels or not all(labels):
            raise ValueError("contingency requires an explicit event and two nonempty outcome labels")
        a, c = first_values.count(event), second_values.count(event)
        execute = partial(contingency, operation, a, len(rows) - a, c, len(second) - c)
        rows += second
        chosen = (outcome,)
    elif operation in PAIRED:
        design = _design(document, PAIRED_DESIGNS)
        output = _unique([i for i, name, _ in fields if name == key(claim.metric)], "unique response required")
        predictor = _unique([i for i, name, _ in fields if name == key(claim.predictor or "")], "unique predictor required")
        if predictor == output:
            raise ValueError("pair must refer to two distinct variables")
        units = (fields[output][2], fields[predictor][2])
        if operation == "ols_slope":
            expected = f"{units[0]}/{units[1]}" if all(units) else ""
            if unit != expected or bool(units[0]) != bool(units[1]):
                raise ValueError("slope requires compatible declared response/predictor units")
        elif unit not in {"", "dimensionless"}:
            raise ValueError("reported paired statistic must be dimensionless")
        if operation.startswith("paired_t") and units[0] != units[1]:
            raise ValueError("paired difference requires compatible measurement units")
        execute = partial(paired_numeric, operation, _numeric(rows, predictor), _numeric(rows, output))
        chosen = (output, predictor)
    else:
        design = _design(document, SINGLE_DESIGNS)
        metric_unit = unit if operation == "confidence_interval" else _unit(claim.metric_unit or "")
        metric = _unique([i for i, name, u in fields if name == key(claim.metric) and u == metric_unit], "unique measurement with the specified unit required")
        values = _numeric(rows, metric)
        if operation == "confidence_interval":
            if claim.upper is None or Decimal(claim.upper) < Decimal(claim.reported):
                raise ValueError("reported confidence interval has reversed endpoints")
            execute = partial(mean_confidence_interval, values, Decimal(claim.confidence or "0"))
        else:
            if unit not in {"", "dimensionless"} or claim.null_value is None:
                raise ValueError("dimensionless statistic and declared null mean required")
            if operation.startswith("one_sample_t") and claim.known_sigma is not None:
                raise ValueError("known population SD does not match the one-sample t specification")
            execute = partial(one_sample, operation, values, Decimal(claim.null_value),
                              Decimal(claim.known_sigma) if claim.known_sigma is not None else None)
        chosen = (metric,)
    identity = _identity(fields, rows, None)
    if identity is None:
        raise ValueError("individual observation identifiers are required for this design")
    return Plan(table, rows, tuple(dict.fromkeys((*chosen, identity, *(() if group is None else (group,))))),
                execute, unit, declaration, design)


def _scale(source: str, output: str) -> Decimal | None:
    if source == output:
        return Decimal(1)
    a, b = UNIT_SCALES.get(source), UNIT_SCALES.get(output)
    if a and b and a[0] == b[0]:
        return Decimal(a[1]) / Decimal(b[1])
    return None


def _extended_plan(
    claim: ProseClaim, table: Table, declaration: Sentence, document: list[Sentence],
    fields: list[tuple[int, str, str]], rows: tuple[Row, ...], group: int | None,
) -> Plan:
    def column(label: str | None, unit: str = "") -> int:
        return _unique([i for i, name, u in fields if name == key(label or "") and u == unit],
                       "a unique named variable with compatible units is required")

    def binary(selected: tuple[Row, ...], index: int) -> tuple[int, ...]:
        values = _values(selected, index)
        if any(value not in {"0", "1"} for value in values):
            raise ValueError("binary values must be coded 0 and 1")
        return tuple(map(int, values))

    operation = claim.operation
    metric = column(claim.metric, _unit(claim.metric_unit or "") if operation == "kaplan_meier" else "")
    level = Decimal(claim.confidence or "0")
    selection = (metric,)
    if _unit(claim.unit) not in {"", "dimensionless"}:
        raise ValueError("the extended operation requires a dimensionless reported value")
    if operation in DIAGNOSTIC:
        design = _design(document, {"test and reference status were measured on the same subjects"})
        reference = column(claim.predictor)
        if metric == reference:
            raise ValueError("diagnostic test and reference must be distinct")
        conf = [(test, truth) for test, truth in zip(binary(rows, metric), binary(rows, reference), strict=True)]
        execute = partial(diagnostic, operation, conf.count((1, 1)), conf.count((1, 0)), conf.count((0, 0)), conf.count((0, 1)))
        selection += (reference,)
    elif operation in {"wilson_ci", "risk_difference", "katz_rr_ci"}:
        design = _design(document, SINGLE_BINOMIAL if operation == "wilson_ci" else INDEPENDENT_GROUPS)
        first = tuple(map(key, _values(rows, metric)))
        event = key(claim.category or "")
        if not event or any(not value for value in first):
            raise ValueError("explicit and complete binomial outcomes are required")
        if operation == "wilson_ci":
            if len(set(first) | {event}) > 2:
                raise ValueError("Wilson interval needs a binary outcome")
            execute = partial(wilson, first.count(event), len(first), level)
        else:
            if group is None or not claim.second_group or key(claim.second_group) == key(claim.group or ""):
                raise ValueError("two distinct risk groups are required")
            if any(re.search(r"\b(?:matched pairs|case-control|paired samples)\b", section.text, re.I) for section in document):
                raise ValueError("paired or case-control design is incompatible with the risk profile")
            second, _ = _scope(table, replace(claim, group=claim.second_group), fields)
            other = tuple(map(key, _values(second, metric)))
            combined = set(first + other)
            if len(combined) != 2 or event not in combined or "" in combined:
                raise ValueError("risk comparison needs explicit binary outcomes")
            execute = partial(risk_effect, operation, first.count(event), len(first), other.count(event), len(other), level)
            rows += second
    elif operation in {"multiple_ols", "adjusted_logistic"}:
        design = _design(document, {"the model used unweighted complete observations and an intercept"})
        predictor, control = column(claim.predictor), column(claim.control)
        if len({metric, predictor, control}) != 3:
            raise ValueError("the outcome, target predictor and control must differ")
        selection += (predictor, control)
        execute = partial(regression, operation, (_numeric(rows, predictor), _numeric(rows, control)), _numeric(rows, metric))
    else:
        design = _design(document, {"censoring was independent of the event"})
        status = column(claim.predictor)
        if status == metric or claim.at_time is None:
            raise ValueError("distinct time, event and evaluation horizon are required")
        selection += (status,)
        execute = partial(kaplan_meier, _numeric(rows, metric), binary(rows, status), Decimal(claim.at_time))
    identity = _identity(fields, rows, None)
    if identity is None:
        raise ValueError("individual observation identifiers are required for this design")
    if operation in {"wilson_ci", "katz_rr_ci"} and (claim.upper is None or Decimal(claim.upper) < Decimal(claim.reported)):
        raise ValueError("reported confidence interval has reversed endpoints")
    selection += (identity,) + (() if group is None else (group,))
    return Plan(table, rows, tuple(dict.fromkeys(selection)), execute, "", declaration, design)


def _plan(claim: ProseClaim, table: Table, declaration: Sentence, document: list[Sentence]) -> Plan:
    if not table.complete:
        raise ValueError("Table coverage is partial or its schema is ambiguous.")
    if table.format == "xls":
        raise ValueError("XLS cached values cannot establish formula-free primary operands")
    fields = _fields(table)
    rows, group = _scope(table, claim, fields)
    if claim.operation == "binomial_p":
        design = _design(document, SINGLE_BINOMIAL)
        if claim.unit or claim.category is None or claim.null_value is None:
            raise ValueError("binomial parameters are incomplete or have incompatible units")
        metric = _unique([index for index, name, unit in fields if name == key(claim.metric) and not unit],
                         "binary metric is missing or ambiguous")
        raw = tuple(key(value) for value in _values(rows, metric))
        category = key(claim.category)
        if len(set(raw)) != 2 or category not in raw:
            raise ValueError("observed binomial outcome needs two distinct, labeled categories")
        identity = _identity(fields, rows, None)
        if identity is None:
            raise ValueError("binomial observation identifiers are required")
        execute = partial(exact_binomial, raw.count(category), len(raw), Decimal(claim.null_value), claim.alternative or "")
        return Plan(table, rows, tuple(dict.fromkeys(i for i in (metric, identity, group) if i is not None)),
                    execute, "", declaration, design)
    if claim.operation in EXTENDED:
        return _extended_plan(claim, table, declaration, document, fields, rows, group)
    if claim.operation in CONTINGENCY | PAIRED | ONE_SAMPLE:
        return _advanced_plan(claim, table, declaration, document, fields, rows, group)
    if claim.operation == "period_change":
        return _period_plan(claim, table, declaration, fields, rows, group)
    if claim.operation in WELCH:
        return _welch_plan(claim, table, declaration, document, fields, rows, group)
    identity = _identity(fields, rows, claim.entity if claim.operation in COUNTS else None)
    scale = Decimal(1)
    if claim.operation in COUNTS:
        execute, unit, metric = _count_plan(claim, rows, fields)
    else:
        unit = _unit(claim.unit)
        metric_unit = unit
        if claim.operation.endswith("_variance"):
            if not claim.metric_unit or _unit(claim.unit.removesuffix(" squared")) != _unit(claim.metric_unit) or not claim.unit.endswith(" squared"):
                raise ValueError("variance requires the measurement unit and its squared result unit")
            metric_unit = _unit(claim.metric_unit)
        scalable = not claim.operation.endswith("_variance")
        options = [
            (index, _scale(u, metric_unit)) for index, name, u in fields
            if name == key(claim.metric) and (u == metric_unit or (scalable and _scale(u, metric_unit) is not None))
        ]
        metric = _unique([index for index, _ in options], "metric or physical unit is missing or ambiguous")
        scale = options[0][1]
        execute = partial(summarize, claim.operation, tuple(value * scale for value in _numeric(rows, metric)))
    columns = tuple(dict.fromkeys(index for index in (metric, group, identity) if index is not None))
    if not columns:
        raise ValueError("calculation lacks traceable operands")
    return Plan(table, rows, columns, execute, unit, declaration, operand_scale=scale)


def find_tables(
    corpus: LocalCorpus, inventory: list[str],
) -> tuple[list[Table], list[dict]]:
    tables, errors = [], []
    total_rows = total_characters = 0
    for path in inventory:
        if Path(path).suffix.casefold() not in TABULAR_SUFFIXES:
            continue
        try:
            received = read_tables(corpus, path)
            if not received:
                errors.append({"source": path, "error": "No supported table objects recovered."})
            for table in received:
                rows = len(table.rows)
                characters = sum(map(len, table.headers)) + sum(sum(map(len, row.values)) for row in table.rows)
                if len(tables) >= 128:
                    errors.append({"source": path, "error": "Table count budget exceeded."})
                    break
                if total_rows + rows > 100_000 or total_characters + characters > 12_000_000:
                    table = replace(table, rows=(), complete=False, diagnostic="article_table_index_budget")
                    rows, characters = 0, sum(map(len, table.headers))
                total_rows += rows
                total_characters += characters
                tables.append(table)
        except READ_ERRORS as error:
            errors.append({"source": path, "error": f"Table could not be indexed ({error})." if type(error) is ValueError
                           else f"Table could not be indexed ({type(error).__name__})."})
    return tables, errors


def _candidate(hit: ContextHit, provenance: str) -> dict:
    table = hit.table
    header_lines = ", ".join(map(str, table.header_rows))
    header = (
        ("R object " if table.format in {"rda", "rdata", "rds"} else f"{table.format.upper()} sheet ")
        + repr(table.sheet) + (f", header rows {header_lines}" if header_lines else ", column names")
        if table.sheet is not None else "CSV header, physical row 1"
    )
    return {
        **asdict(Evidence(table.path, hit.row_locator or header, table.sha256)),
        "lexical_score": hit.lexical_score, "retrieval_score": hit.score, "bm25_score": hit.bm25_score,
        "shared_concepts": list(hit.shared_concepts), "context_matches": list(hit.context_matches),
        "ambiguous_rank": hit.ambiguous, "provenance": provenance, "sheet": table.sheet,
    }


def _provenance(entries: list[tuple[str, Sentence]]) -> str:
    types = {kind for kind, _ in entries}
    if not types:
        return "unknown"
    return next(iter(types)) if len(types) == 1 else "conflicting_declarations"


def _base(claim: ProseClaim, candidates: list[dict]) -> dict:
    return {
        "claim": asdict(claim), "verdict": Verdict.UNKNOWN.value, "level": None,
        "reason": "No source establishes admissible primary observations for the specified method and population.",
        "calculation": None, "operands": [], "candidates": candidates,
    }


def adjudicate_prose(
    corpus: LocalCorpus, claim: ProseClaim, document: list[Sentence],
    tables: list[Table], errors: list[dict], *, literal_verifier=None, operand_budget=16_000,
    related_documents=(), method_evidence: Sentence | None = None,
) -> dict:
    declarations = source_declarations(document)
    for related in related_documents:
        for source, entries in source_declarations(related).items():
            declarations.setdefault(source, []).extend(item for item in entries if item not in declarations.get(source, ()))
    design_context = [sentence for scope in (document, *related_documents) for sentence in scope]
    query = ResearchContext(
        " ".join(filter(None, (claim.metric, claim.group, claim.entity, claim.unit, claim.predictor, claim.operation))),
        variable=claim.metric, population=claim.group or "", method=claim.operation, unit=claim.unit,
    )
    hits = rank_context(query, tables, {path: _provenance(items) for path, items in declarations.items()}, profile="m06")
    ranked = [hit for hit in hits if hit.score > 0 and hit.table.headers]
    compatible = []
    for hit in ranked:
        labels = {name for _, name, _ in _fields(hit.table)}
        entity = key(claim.entity or "").rstrip("s")
        has_entity = bool(entity) and any(label.removesuffix(" id").rstrip("s") == entity for label in labels)
        if claim.operation != "reported_p" and (
            matches_variable(query, hit.table)
            or (claim.operation == "count" and has_entity)
        ):
            compatible.append(hit)
    result = _base(claim, [
        _candidate(hit, _provenance(declarations.get(hit.table.path, []))) for hit in compatible[:8]
    ])
    trace = {
        "sources_found": len({table.path for table in tables}),
        "ranked_candidates": len(ranked), "relevant": len(compatible), "admissible": 0,
        "selected": None, "used": False, "method": claim.declared_method,
        "population": claim.group, "variables": [item for item in (claim.metric, claim.predictor, claim.control) if item],
        "table_references": list(claim.references), "plan_attempts": 0, "authorized": False, "executed": False,
    }
    result["binding"] = trace
    unresolved = {"reported_p", "reported_diagnostic", "reported_effect", "reported_correlation"}
    if claim.operation in {"change", "unspecified_sd"} | unresolved:
        if claim.operation in unresolved:
            return dict(result, reason="Reported result located. The design, scope or parameters needed for recalculation are incomplete.")
        return dict(result, reason="The text does not establish a supported, comparable calculation for this method.")
    relation = (claim.comparison_operator or "=").replace("≤", "<=").replace("≥", ">=")
    if relation != "=" and claim.operation not in P_OPERATIONS:
        return dict(result, reason="This comparison operator needs a supported probability operation.")
    media = {hit.table.path for hit in hits}
    failed = {error["source"] for error in errors}
    if any(path not in media or path in failed for path in declarations):
        return dict(result, reason="A declared source is missing, unreadable or outside the index budget.")
    plans, reasons = [], []
    for hit in compatible:
        sources = declarations.get(hit.table.path, [])
        if _provenance(sources) != "declared_primary_observations":
            continue
        trace["plan_attempts"] += 1
        try:
            plans.append(_plan(claim, hit.table, sources[0][1], design_context))
        except ValueError as error:
            reasons.append(str(error))
    trace["admissible"] = len(plans)
    admissible = {(plan.table.path, plan.table.sheet) for plan in plans}
    for candidate in result["candidates"]:
        candidate["scientifically_admissible"] = (candidate["path"], candidate["sheet"]) in admissible
    if len(plans) != 1:
        if plans:
            return dict(result, reason="Multiple comparable primary tables. Evidence is ambiguous.")
        if reasons:
            return dict(result, reason=reasons[0])
        if compatible:
            classes = {candidate["provenance"] for candidate in result["candidates"]}
            reason = ("Relevant sources have circular or derived provenance." if classes <= {"transcription", "declared_derived"}
                      else "Relevant sources lack confirmed primary provenance.")
        else:
            reason = ("No tabular data were indexed." if not tables else
                      "No indexed table establishes the claimed scientific variable or entity.")
        return dict(result, reason=reason)
    plan = plans[0]
    # A second declared primary source may define a different analysis scope.
    primary = {path for path, entries in declarations.items() if _provenance(entries) == "declared_primary_observations"}
    if primary - {plan.table.path} or any(_provenance(entries) == "conflicting_declarations" for entries in declarations.values()):
        return dict(result, reason="The documentary source scope is ambiguous.")
    if any(not hit.table.complete and hit.table.path == plan.table.path and hit.table is not plan.table for hit in compatible):
        return dict(result, reason="A second relevant table was only partially indexed.")
    trace["selected"] = {"path": plan.table.path, "sheet": plan.table.sheet}
    try:
        pages, digest = corpus.pages(claim.evidence.path)
        checked = sentences(claim.evidence.path, pages, digest)
        reopened = {claim.evidence.path: checked}

        def still_located(item):
            if item is None:
                return True
            if item.evidence.path not in reopened:
                current, checksum = corpus.pages(item.evidence.path)
                reopened[item.evidence.path] = sentences(item.evidence.path, current, checksum)
            return item in reopened[item.evidence.path]

        if (
            digest != claim.evidence.sha256
            or (claim not in extract(checked) and not (literal_verifier and literal_verifier(claim, checked)))
            or not all(still_located(item) for item in (plan.declaration, plan.design, method_evidence))
            or plan.table not in read_tables(corpus, plan.table.path)
        ):
            raise ValueError("source changed")
    except READ_ERRORS:
        return dict(result, reason="Document, table or location changed during operand verification.")

    published = Decimal(claim.reported)
    tolerance = Decimal(0) if claim.operation == "count" or relation != "=" else Decimal(5).scaleb(published.as_tuple().exponent - 1)
    if claim.operation == "count" and published != published.to_integral_value():
        return dict(result, reason="A fractional published count has no supported interpretation.")
    if len(plan.rows) * len(plan.columns) > operand_budget:
        return dict(result, reason="Article evidence budget exceeded. The calculation was not authorized.")
    trace["authorized"] = True
    try:
        computed = plan.execute()
    except (ValueError, ArithmeticError) as error:
        return dict(result, reason=str(error) or "The authorized operation could not compute a valid result.",
                    calculation_error=type(error).__name__)
    statistic, upper = computed if isinstance(computed, tuple) else (computed, None)
    trace["executed"] = True
    if relation != "=":
        delta = statistic.value - published
        if abs(delta) <= Decimal("0.000000000001"):
            return dict(result, reason="Numerical uncertainty at the reported probability threshold.")
        agrees = delta < 0 if relation in {"<", "<="} else delta > 0
    elif statistic.exact is not None:
        observed = statistic.exact
        if claim.operation == "period_change":
            if (claim.direction or "").casefold() in {"decreased", "fell"}:
                observed = -observed
            if published <= 0:
                return dict(result, reason="A directional change requires a positive reported magnitude.")
        agrees = abs(observed - Fraction(published)) <= Fraction(tolerance)
        if claim.operation == "period_change" and observed <= 0:
            agrees = False
    else:
        distance = abs(Fraction(statistic.value) - Fraction(published))
        error_margin = Fraction(1, 10**12 if claim.operation in P_OPERATIONS | CONTINGENCY | PAIRED | ONE_SAMPLE | EXTENDED else 10**18)
        if abs(distance - Fraction(tolerance)) < error_margin:
            return dict(result, reason="Numerical uncertainty at the printed rounding boundary.")
        agrees = distance <= Fraction(tolerance)

    if upper is not None:
        published_upper = Decimal(claim.upper)
        upper_tolerance = Decimal(5).scaleb(published_upper.as_tuple().exponent - 1)
        upper_difference = abs(upper - published_upper)
        if abs(upper_difference - upper_tolerance) < Decimal("0.000000000001"):
            return dict(result, reason="Numerical uncertainty at the upper interval rounding boundary.")
        agrees = agrees and upper_difference <= upper_tolerance
    fields = _fields(plan.table)
    trace["used"] = True
    return dict(
        result,
        verdict=(Verdict.VERIFIED if agrees else Verdict.CONTRADICTED).value,
        level="recalculo",
        evidence_level="primary_observation_recalculation",
        reason=(
            "The recalculated p-value satisfies the reported bound." if agrees
            else "The recalculated p-value violates the reported bound."
        ) if relation != "=" else (
            "Matches the printed precision for the declared scope." if agrees
            else "Differs from the reported value for the declared scope."
        ),
        source_declaration={**asdict(plan.declaration.evidence), "text": plan.declaration.original},
        **({"method_declaration": {**asdict(method_proof.evidence), "text": method_proof.original}}
           if (method_proof := method_evidence or plan.design) else {}),
        **({"design_declaration": {**asdict(plan.design.evidence), "text": plan.design.original}}
           if method_evidence and plan.design and plan.design != method_evidence else {}),
        calculation={
            "operation_id": claim.operation, "version": "1", "formula": statistic.formula,
            "signed_value": str(statistic.value), "exact_fraction": str(statistic.exact) if statistic.exact is not None else None,
            "unit": plan.unit, "absolute_tolerance": str(tolerance),
            "published_difference": str(statistic.value - published),
            "variables": {"metric": claim.metric, "group": claim.group, "second_group": claim.second_group, "category": claim.category, "denominator_category": claim.denominator},
            "observations": len(plan.rows),
            **({"null_probability": claim.null_value, "alternative": claim.alternative} if claim.alternative else {}),
            **({"control_variable": claim.control} if claim.control else {}),
            **({"evaluation_time": claim.at_time, "time_unit": claim.metric_unit} if claim.at_time else {}), "comparison_operator": relation,
            "operand_scale": str(plan.operand_scale),
            **({"upper": str(upper), "published_upper": claim.upper, "confidence_percent": claim.confidence,
                "upper_absolute_tolerance": str(upper_tolerance)} if upper is not None else {}),
            **({"aggregation": claim.aggregation, "baseline": claim.baseline, "follow_up": claim.follow_up}
               if claim.operation == "period_change" else {}),
        },
        operands=[
            {
                **asdict(Evidence(plan.table.path, plan.table.cell(row, column), plan.table.sha256)),
                "row": row.number, "sheet": plan.table.sheet, "value": row.values[column], "unit": fields[column][2],
                "provenance": "declared_primary_observations",
            }
            for row in plan.rows for column in plan.columns
        ],
    )
