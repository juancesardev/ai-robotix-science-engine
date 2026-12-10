"""Verify and execute descriptive arithmetic on nominated published count shapes."""
from dataclasses import asdict
import csv
from fractions import Fraction
from hashlib import sha256

from .contracts import Evidence
from .metadata import published_sources_ready
from .observations import read_tables
from .profiles import IDENTIFIER, header_parts
from .retrieval import key
from .router import route_count_shape
from .scientific_shape import COUNT, DIMENSIONLESS, ShapeError, groups_for, header_evidence, subjects_match


def _cell(table, row, index):
    return asdict(Evidence(table.path, table.cell(row, index), table.sha256))


def _header_offset(headings, label):
    slots = [i for i, (name, _) in enumerate(headings) if name == label]
    if len(slots) != 1:
        raise ShapeError("UNBOUND_COUNT_ROLES")
    return slots[0]


def _role_indices(headings, group, column_notes, shape):
    if column_notes:
        slots = {}
        for role in ("event_count", "population_count"):
            bound = [item for item in column_notes if item.role == role and key(item.population) == key(group)]
            if len(bound) != 1 or bound[0].unit.casefold() not in DIMENSIONLESS:
                raise ShapeError("UNBOUND_COUNT_ROLES")
            slots[role] = (_header_offset(headings, header_parts(bound[0].column)[0]), bound[0])
        if key(slots["event_count"][1].metric) != key(slots["population_count"][1].metric):
            raise ShapeError("MISMATCHED_OUTCOME")
        return slots["event_count"], slots["population_count"]
    events = {index: entity for role, index, entity in shape.heading_roles if role == "event_count"}
    populations = {index: entity for role, index, entity in shape.heading_roles if role == "population_count"}
    grounded = [pair for pair in shape.count_candidates if pair.event in events and pair.population in populations
                and subjects_match(events[pair.event], populations[pair.population])]
    if len(grounded) != 1:
        raise ShapeError("UNBOUND_COUNT_ROLES")
    pair, = grounded
    return (pair.event, None), (pair.population, None)


def _bind(table, headings, row, index, role, note):
    value = row.values[index].strip()
    if IDENTIFIER.search(headings[index][0]) or index in row.invalid or headings[index][1] not in DIMENSIONLESS:
        raise ShapeError("INCOMPATIBLE_UNIT_OR_CELL")
    if not COUNT.fullmatch(value):
        raise ShapeError("INVALID_LITERAL_COUNT")
    return dict(_cell(table, row, index), role=role, column=table.headers[index], value=value,
                declared_by=asdict(note.evidence if note else header_evidence(table, index)))


def _pooled(shape, plans):
    # Multiple axes or periods can count a subject more than once across strata.
    if len(shape.axes) != 1 or shape.axes[0].kind == "period" or len(plans) < 2:
        return None
    if len({columns for columns, _ in plans}) != 1:
        return None
    count = sum(int(row["operands"][0]["value"]) for _, row in plans)
    size = sum(int(row["operands"][1]["value"]) for _, row in plans)
    ratio = Fraction(count, size)
    return {"event_count": count, "population_count": size, "exact_fraction": str(ratio),
            "percentage_fraction": str(100 * ratio), "unit": "tabulated fraction",
            "groups": [row["group"] for _, row in plans],
            "limitation": "Sum of displayed strata; distinct individuals and statistical independence were not established."}


def discover_opportunities(corpus, tables, metadata, shapes):
    output = []
    remaining_rows = 96
    for table in tables[:64]:
        shape = shapes[(table.path, table.sheet)]
        route = route_count_shape(shape)
        if route is None:
            continue
        headings = [header_parts(header) for header in table.headers]
        notes = [note for note in metadata.sources if note.path == table.path]
        dictionary = [note for note in metadata.columns if note.path == table.path
                      and (not note.sheet or note.sheet == table.sheet)]
        identified = sha256(f"{table.path}:{table.sheet}:{table.sha256}".encode()).hexdigest()[:24]
        check = {"id": identified, "scope": "B", "method": route["method_id"], "method_version": 2,
                 "formula": "reported event count / reported population count",
                 "source": table.path, "region": table.sheet, "status": "CANDIDATE_DISCOVERED",
                 "route": route, "results": [], "rejections": [], "pooled_tabulated_totals": None,
                 "source_declarations": [asdict(note.evidence) for note in notes],
                 "limitations": ["The calculation describes published tabulated counts.",
                                 "Individual risk, sampling independence and adjusted models remain unevaluated."]}
        output.append(check)
        try:
            if not table.complete or not table.rows or table.format == "xls" or len(table.rows) > remaining_rows:
                raise ShapeError("INCOMPLETE_OR_OVERSIZE_TABLE")
            if not published_sources_ready(notes):
                raise ShapeError("PROVENANCE_NOT_PUBLISHED_AGGREGATE")
            groups = groups_for(table, shape.axes)
        except ShapeError as error:
            check.update(status="CANDIDATE_REJECTED", reason=str(error))
            route.update(status="BLOCKED", reason=str(error))
            continue
        remaining_rows -= len(table.rows)
        route["validated_requirements"] = ["complete_region", "published_scope", "unique_compatible_groups"]
        group_columns = [i for axis in shape.axes for i in axis.columns]
        proposed, origins = [], {note.evidence for note in notes}
        for row, group in zip(table.rows, groups, strict=True):
            locations = [_cell(table, row, i) for i in group_columns]
            try:
                (event, event_note), (population, population_note) = _role_indices(headings, group, dictionary, shape)
                if event == population or {event, population}.intersection(group_columns):
                    raise ShapeError("UNBOUND_COUNT_ROLES")
                operands = [_bind(table, headings, row, event, "event_count", event_note),
                            _bind(table, headings, row, population, "population_count", population_note)]
                count, size = (int(item["value"]) for item in operands)
                if size <= 0 or count > size:
                    raise ShapeError("INVALID_NON_NESTED_COUNTS")
                origins.update(note.evidence for note in (event_note, population_note) if note)
                proposed.append((event, population, group, locations, operands, count, size))
            except ShapeError as error:
                check["rejections"].append({"reason": str(error), "group_location": locations[0], "group_locations": locations})
        if not proposed:
            reason = check["rejections"][0]["reason"]
            check.update(status="CANDIDATE_REJECTED", reason=reason)
            route.update(status="BLOCKED", reason=reason)
            continue
        try:
            if not all(metadata.verify(corpus, evidence) for evidence in origins):
                raise ValueError("changed")
            if table not in read_tables(corpus, table.path):
                raise ValueError("changed")
        except (OSError, ValueError, csv.Error):
            check.update(status="EXECUTION_FAILED", reason="SOURCE_REVALIDATION_FAILED")
            route.update(status="BLOCKED", reason="SOURCE_REVALIDATION_FAILED")
            continue
        route["validated_requirements"] += ["role_scope_and_units", "literal_nested_counts", "source_revalidated"]
        route["admissible_operands"] = 2 * len(proposed)
        route["row_coverage"] = {"validated": len(proposed), "total": len(table.rows)}
        executed = []
        for event, population, group, locations, operands, count, size in proposed:
            ratio = Fraction(count, size)
            result = {"group": group, "group_location": locations[0], "group_locations": locations,
                      "operands": operands, "exact_fraction": str(ratio),
                      "percentage_fraction": str(100 * ratio), "unit": "tabulated fraction",
                      "arithmetic_precision": "exact rational"}
            executed.append(((event, population), result))
            check["results"].append(result)
        if len(executed) == len(table.rows) and not dictionary:
            check["pooled_tabulated_totals"] = _pooled(shape, executed)
        route.update(status="EXECUTED", permitted_operation=route["method_id"])
        check.update(status="EXECUTION_COMPLETED")
    return output
