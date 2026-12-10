"""Nominate scientific methods from table shape, retaining the source of each signal."""
from dataclasses import asdict, dataclass
from decimal import Decimal
import re

from openpyxl.utils import get_column_letter

from .catalog import AGGREGATES
from .contracts import Evidence
from .metadata import published_sources_ready
from .profiles import header_parts
from .prose import NUMBER
from .retrieval import key

COUNT = re.compile(r"[0-9]{1,18}")
DIMENSIONLESS = {"", "count", "counts", "number", "n"}
GROUP = {"group", "cohort", "arm", "stratum", "population", "condition"}
LITERAL_ROLES = {
    "event_count": {"events", "event count", "numerator"},
    "population_count": {"denominator", "population size", "eligible count", "sample size"},
}
EVENTS = (LITERAL_ROLES["event_count"] - {"numerator"}) | {
    "cases", "failures", "successes", "deaths", "positives", "defects", "rejections",
}
POPULATION = (LITERAL_ROLES["population_count"] - {"denominator"}) | {
    "participants", "eligible participants", "participants at risk", "population count", "population at risk",
    "all participants", "total participants", "eligible population",
}
EVENT_LABEL = re.compile(r"(?:positive|confirmed|incident|affected|infected|rejected|failed|passing|passed|successful) (.+)")
OUTCOME = re.compile(r"(?:incident|confirmed|new|observed) (?:.+ )?(?:cases|events|failures|defects|deaths)")
POPULATION_LABEL = re.compile(r"(?:total |eligible )?(.+?) (?:enrolled|examined|assessed|tested|inspected|observed|at risk)")
INTAKE_LABEL = re.compile(r"(?:enrolled|examined|assessed|tested|inspected|observed) (.+)")
SUBJECTS = {"participant", "participants", "person", "persons", "people", "patient", "patients",
            "individual", "individuals", "subject", "subjects", "adult", "adults", "child", "children"}
DIAGNOSTIC = {"true positives", "false negatives", "true negatives", "false positives"}
PERIOD = {"period", "reporting period", "observation period", "calendar year", "visit"}
AXIS_WORDS = {"age", "score", "dose", "concentration", "weight", "temperature", "duration",
              "time", "size", "depth", "mass", "distance", "speed", "volume", "length", "exposure"}
LOWER = "(?:min|minimum|lower(?: bound| limit)?)"
UPPER = "(?:max|maximum|upper(?: bound| limit)?)"
SURVIVAL_ESTIMATE = re.compile(r"median (?:(?:overall|progression free|event free|disease free) )?survival")
DISCRIMINATION = re.compile(r"(c statistic|auc|auroc|area under the roc curve)(?: (.*))?")
CI_BOUND = re.compile(r"(?:ci ?95|95 (?:ci|confidence interval)|confidence interval) (lower|upper)(?: (.*))?")
TOTALS = {"all", "total", "overall", "grand total", "subtotal", "pooled"}


class ShapeError(ValueError):
    pass


@dataclass(frozen=True)
class GroupAxis:
    name: str
    columns: tuple[int, ...]
    kind: str
    unit: str = ""


@dataclass(frozen=True)
class CountCandidate:
    event: int
    population: int
    signals: tuple[str, ...]


@dataclass(frozen=True)
class ScientificShape:
    table: tuple[str, str | None]
    kind: str
    methods: tuple[str, ...]
    axes: tuple[GroupAxis, ...]
    count_candidates: tuple[CountCandidate, ...]
    heading_roles: tuple[tuple[str, int, str], ...]
    estimates: tuple[tuple[str, int, int | None, int | None], ...]
    profile: dict


def header_evidence(table, index):
    rows = table.header_rows or (1,)
    if table.format in {"xlsx", "xls"} and len(rows) == 1:
        locator = f"sheet {table.sheet!r}, header cell {get_column_letter(index + 1)}{rows[0]}"
    elif table.format == "csv":
        last = table.header_rows[-1] if table.header_rows else 1
        location = str(last) if last == 1 else f"1-{last}"
        locator = f"CSV physical row {location}, column {index + 1} ({table.headers[index]})"
    else:
        locator = f"{table.format.upper()} {table.sheet!r}, header rows {rows}, column {index + 1}"
    return Evidence(table.path, locator, table.sha256)


def group_axes(headings):
    categories, bounds = [], {}
    for i, (name, unit) in enumerate(headings):
        if name in PERIOD or name.endswith(" period"):
            categories.append(GroupAxis(name, (i,), "period", unit))
        elif name in GROUP or name == "group id" or name.endswith((" group", " stratum", " cohort", " arm", " group id")):
            categories.append(GroupAxis(name, (i,), "category", unit))
        for side, marker in (("lower", LOWER), ("upper", UPPER)):
            match = re.fullmatch(rf"(.+) {marker}", name) or re.fullmatch(rf"{marker} (.+)", name)
            if match and AXIS_WORDS.intersection(match[1].split()):
                bounds.setdefault(match[1], {}).setdefault(side, []).append((i, unit))
    intervals = []
    for name, sides in bounds.items():
        lower, upper = sides.get("lower", []), sides.get("upper", [])
        if len(lower) != 1 or len(upper) != 1 or lower[0][1] != upper[0][1]:
            # Preserve the unresolved axis. Category labels can't hide it.
            intervals.append(GroupAxis(name, tuple(i for i, _ in lower + upper), "unresolved"))
        else:
            intervals.append(GroupAxis(name, (lower[0][0], upper[0][0]), "interval", lower[0][1]))
    return tuple(categories + intervals)


def groups_for(table, axes):
    """Check all labels and closed intervals. Return exact cells for each group."""
    if not axes or len(axes) > 3 or any(axis.kind == "unresolved" for axis in axes):
        raise ShapeError("AMBIGUOUS_GROUP_SCOPE")
    intervals = [axis for axis in axes if axis.kind == "interval"]
    if len(intervals) > 1:
        raise ShapeError("AMBIGUOUS_GROUP_SCOPE")
    ordered = {}
    groups, visited = [], set()
    for row in table.rows:
        labels, tokens, categories = [], [], []
        limits = None
        for axis in axes:
            values = [row.values[i].strip() for i in axis.columns]
            if any(i in row.invalid for i in axis.columns) or not all(values):
                raise ShapeError("AMBIGUOUS_GROUP_SCOPE")
            if axis.kind == "interval":
                if not all(re.fullmatch(NUMBER, value) for value in values):
                    raise ShapeError("INVALID_GROUP_INTERVAL")
                first, last = map(Decimal, values)
                if first > last:
                    raise ShapeError("INVALID_GROUP_INTERVAL")
                limits = first, last
                tokens.append(limits)
                labels.append(f"{axis.name} [{values[0]}, {values[1]}]" + (f" {axis.unit}" if axis.unit else ""))
            else:
                label = key(values[0])
                if not label or label in TOTALS:
                    raise ShapeError("AMBIGUOUS_GROUP_SCOPE")
                tokens.append(label)
                categories.append(label)
                labels.append(values[0])
        if tuple(tokens) in visited:
            raise ShapeError("AMBIGUOUS_GROUP_SCOPE")
        visited.add(tuple(tokens))
        if limits:
            ordered.setdefault(tuple(categories), []).append(limits)
        groups.append(" / ".join(labels))
    for segments in ordered.values():
        segments.sort()
        if any(left[1] >= right[0] for left, right in zip(segments, segments[1:])):
            raise ShapeError("OVERLAPPING_GROUP_INTERVALS")
    return groups


def _subject(text):
    return "people" if text in SUBJECTS else text


def heading_count_roles(headings):
    roles = []
    for i, (name, _) in enumerate(headings):
        if name in POPULATION:
            roles.append(("population_count", i, "people" if set(name.split()) & SUBJECTS else ""))
        elif match := POPULATION_LABEL.fullmatch(name) or INTAKE_LABEL.fullmatch(name):
            roles.append(("population_count", i, _subject(match[1])))
        if name in EVENTS:
            roles.append(("event_count", i, ""))
        elif OUTCOME.fullmatch(name):
            entity = "people" if name.endswith((" cases", " deaths")) else ""
            roles.append(("event_count", i, entity))
        elif match := EVENT_LABEL.fullmatch(name):
            roles.append(("event_count", i, _subject(match[1])))
    return tuple(roles)


def subjects_match(event, population):
    return not event or not population or event == population


def _pairs(columns, preview, roles, dictionary):
    events = {index for role, index, _ in roles if role == "event_count"}
    populations = {index for role, index, _ in roles if role == "population_count"}
    supervised = {}
    for i, column in enumerate(columns):
        role = (column.get("supervised") or {}).get("raw_role")
        if role in {"EVENT", "POPULATION"}:
            supervised[i] = role
    declared = {(note.role, header_parts(note.column)[0]) for note in dictionary}
    for i, column in enumerate(columns):
        label = header_parts(column["column"])[0]
        if ("event_count", label) in declared:
            events.add(i)
        if ("population_count", label) in declared:
            populations.add(i)
    structure = {(item["numerator_column"] - 1, item["denominator_column"] - 1) for item in preview}
    pairs = structure | {(event, pop) for event in events for pop in populations if event != pop}
    ml_events = {i for i, role in supervised.items() if role == "EVENT"}
    ml_populations = {i for i, role in supervised.items() if role == "POPULATION"}
    pairs |= {(event, pop) for event in events | ml_events for pop in populations | ml_populations if event != pop}
    candidates = []
    for event, pop in pairs:
        signals = []
        if (event, pop) in structure:
            signals.append("nested_count_preview")
        if event in ml_events and pop in ml_populations:
            signals.append("supervised_roles")
        elif event in ml_events or pop in ml_populations:
            signals.append("supervised_role_hint")
        if event in events and pop in populations:
            signals.append("heading_or_dictionary_roles")
        candidates.append(CountCandidate(event, pop, tuple(signals)))
    return tuple(sorted(candidates, key=lambda item: ("heading_or_dictionary_roles" not in item.signals,
                       -len(item.signals), item.event, item.population)))


def discrimination_fields(headings):
    slots, limits = {}, {}
    for index, (name, unit) in enumerate(headings):
        if unit not in {"", "fraction", "proportion"}:
            continue
        if estimate := DISCRIMINATION.fullmatch(name):
            slots.setdefault(estimate[2] or "", []).append(index)
        if bound := CI_BOUND.fullmatch(name):
            limits.setdefault((bound[2] or "", bound[1]), []).append(index)
    def unique(indices):
        return indices[0] if len(indices) == 1 else None
    return tuple((qualifier, fields[0], unique(limits.get((qualifier, "lower"), ())),
                  unique(limits.get((qualifier, "upper"), ())))
                 for qualifier, fields in slots.items() if len(fields) == 1)


def _kind(headings, columns, estimates, grouped):
    names = {name for name, _ in headings}
    if estimates or any(SURVIVAL_ESTIMATE.fullmatch(name) for name in names) or (names & {"point estimate", "effect size", "reported result"}
                     and names & {"p value", "confidence interval", "ci lower", "ci upper"}):
        return "published_estimates", ("documentary_consistency",)
    if len(names & DIAGNOSTIC) >= 2:
        return "diagnostic_results", ("published_sensitivity", "published_specificity")
    if any(col["detected_type"] == "possible_censoring" for col in columns) and any(
            col["detected_type"] == "duration" or "time" in key(col["column"]).split() for col in columns):
        return "survival_data", ("kaplan_meier",)
    identifiers = [col for col in columns if col["detected_type"] == "identifier"]
    if any(not col["possible_key"] and not col["missing"] for col in identifiers) and names & PERIOD:
        return "longitudinal_data", ("period_change", "paired_t")
    baseline = {name.removeprefix("baseline ") for name in names if name.startswith("baseline ")}
    followup = {name.removeprefix("follow up ") for name in names if name.startswith("follow up ")}
    if baseline & followup and any(col["possible_key"] for col in identifiers):
        return "paired_variables", ("paired_t", "pearson_r")
    if grouped:
        return "grouped_counts", ("published_count_fraction", *(
            name for name, method in AGGREGATES.items() if method.family != "diagnostic"))
    if any(col["possible_key"] for col in identifiers) and any(col["finite_numeric"] and col["unit"] for col in columns):
        return "individual_measurements", ("mean", "median", "sample_sd")
    return "unrecognized", ()


def recognize_tables(tables, profiles, metadata):
    indexed = {(item["path"], item["sheet"]): item for item in profiles}
    shapes = {}
    for table in tables[:64]:
        identity = table.path, table.sheet
        preview = indexed.get(identity, {})
        columns = preview.get("columns", [])
        notes = [note for note in metadata.sources if note.path == table.path]
        dictionary = [note for note in metadata.columns if note.path == table.path
                      and (not note.sheet or note.sheet == table.sheet)]
        headings = [header_parts(header) for header in table.headers]
        axes = group_axes(headings)
        roles = heading_count_roles(headings)
        candidates = _pairs(columns, preview.get("structural_count_pairs", ()), roles, dictionary)
        estimates = discrimination_fields(headings)
        grouped = bool(roles or dictionary or (axes and (candidates or notes)))
        kind, methods = _kind(headings, columns, estimates, grouped)
        context = metadata.context_for(table.path)
        declared = published_sources_ready(notes)
        requirements = {
            "complete_region": table.complete and bool(table.rows),
            "published_aggregate_scope": declared,
            "group_columns_nominated": bool(axes) and all(axis.kind != "unresolved" for axis in axes),
            "count_roles_nominated": bool(roles or dictionary or candidates),
        } if kind == "grouped_counts" else {"complete_region": table.complete and bool(table.rows)}
        headers = [header_evidence(table, i) for i in range(len(table.headers))]
        role_rows = [{"role": role, "column": index + 1, "entity": entity,
                      "evidence": asdict(headers[index])} for role, index, entity in roles]
        role_rows.extend({"role": note.role, "column": note.column, "population": note.population,
                          "metric": note.metric, "evidence": asdict(note.evidence)} for note in dictionary)
        profile = {
            "study_id": metadata.study_id, "source": table.path, "region": table.sheet, "sha256": table.sha256,
            "kind": kind, "status": "recognized_candidate" if methods else "unrecognized",
            "material": sorted({note.kind for note in notes}),
            "provenance": "published_aggregate_declared" if declared else "unconfirmed",
            "integrity": [{"status": note.integrity, "evidence": asdict(note.evidence)} for note in notes],
            "structure": {"format": table.format, "rows": table.source_rows, "columns": len(table.headers)},
            "coverage": {"complete": table.complete, "rows_read": len(table.rows), "diagnostic": table.diagnostic},
            "granularity": {"grouped_counts": "aggregate_rows", "published_estimates": "reported_parameters",
                            "individual_measurements": "individual_rows", "paired_variables": "candidate_pairs",
                            "longitudinal_data": "candidate_repeated_rows"}.get(kind, "unconfirmed"),
            "variables": [dict(column, evidence=asdict(headers[i])) for i, column in enumerate(columns)],
            "roles": role_rows,
            "groups": [dict(asdict(axis), columns=[i + 1 for i in axis.columns],
                            evidence=[asdict(headers[i]) for i in axis.columns]) for axis in axes],
            "populations": sorted({entity for _, _, entity in roles if entity} | {note.population for note in dictionary}),
            "metrics": sorted({qualifier or table.headers[index] for qualifier, index, _, _ in estimates}
                              | {note.metric for note in dictionary} | {table.headers[i] for role, i, _ in roles if role == "event_count"}),
            "relationships": [{"event_column": item.event + 1, "population_column": item.population + 1,
                               "signals": list(item.signals)} for item in candidates[:16]],
            "relationship_candidates_omitted": max(0, len(candidates) - 16),
            "candidate_methods": list(methods),
            "satisfied_requirements": [name for name, satisfied in requirements.items() if satisfied],
            "pending_requirements": [name for name, satisfied in requirements.items() if not satisfied]
                                    + (["independent_operand_validation"] if methods else []),
            "conflicts": (["incompatible_provenance_or_integrity"] if notes and not declared else []),
            "uncertainty": ["Candidate signals require independent validation."] if methods else ["Scientific shape undetermined."],
            "document_context": [asdict(note.evidence) for note in context],
        }
        shapes[identity] = ScientificShape(identity, kind, methods, axes, candidates, roles, estimates, profile)
    return shapes


def methodology_profiles(documents, metadata):
    output = []
    for document in documents:
        for sentence in document:
            if key(sentence.section or "") in {"methods", "materials and methods", "methodology", "statistical analysis"}:
                output.append({"study_id": metadata.study_id, "source": sentence.evidence.path,
                               "region": sentence.evidence.locator, "sha256": sentence.evidence.sha256,
                               "kind": "methodological_documentation", "granularity": "reported_method",
                               "status": "recognized_candidate", "provenance": "article",
                               "candidate_methods": [], "integrity": [{"evidence": asdict(sentence.evidence)}]})
                break
    for note in metadata.notes:
        if not re.search(r"\b(?:methods?|protocol|sampling|data dictionary)\b", key(note.text)):
            continue
        output.append({"study_id": metadata.study_id, "source": note.evidence.path, "region": note.evidence.locator,
                       "sha256": note.evidence.sha256, "kind": "methodological_documentation",
                       "granularity": "documentary_context", "status": "recognized_candidate",
                       "provenance": "documentation", "candidate_methods": [], "integrity": [{"evidence": asdict(note.evidence)}]})
        if len(output) >= 24:
            break
    return output
