"""Plan and verify arithmetic over published data, without upgrading scientific verdicts."""
from dataclasses import asdict, dataclass
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256

from .catalog import AGGREGATES, family_for
from .contracts import Evidence
from .extended_statistics import wilson
from .metadata import AGGREGATE_KINDS, CorpusEvidence, SourceNote, published_sources_ready
from .observations import Row, Table, read_tables
from .profiles import IDENTIFIER, header_parts
from .proposal_contract import OperandEvidence, PROPOSABLE, ProposalTask
from .prose import ProseClaim, extract, sentences, source_declarations
from .retrieval import key
from .scientific_shape import COUNT, DIMENSIONLESS, GROUP, LITERAL_ROLES, groups_for


METRIC = {"result", "outcome", "variable", "metric"}


@dataclass(frozen=True)
class Binding:
    role: str
    row: Row
    column: int
    value: int
    declaration: Evidence | None


@dataclass(frozen=True)
class AggregatePlan:
    table: Table
    scope: tuple[SourceNote, ...]
    operands: tuple[Binding, ...]
    group_locations: tuple[Evidence, ...]


def _cell(table, row, column):
    return Evidence(table.path, table.cell(row, column), table.sha256)


def bind_role(table, row, role, claim, group, dictionaries):
    headings = [header_parts(header) for header in table.headers]
    declarations = [note for note in dictionaries if note.path == table.path and key(note.metric) == key(claim.metric)
                    and key(note.population) == key(group) and (not note.sheet or note.sheet == table.sheet)
                    and note.role == role]
    metric_columns = [i for i, (name, _) in enumerate(headings) if name in METRIC and i not in row.invalid
                      and key(row.values[i]) == key(claim.metric)]
    if declarations:
        note = declarations[0]
        if len(declarations) != 1 or note.unit.casefold() not in DIMENSIONLESS:
            raise ValueError("conflicting role or incompatible dictionary unit")
        indices = [i for i, (name, _) in enumerate(headings) if name == header_parts(note.column)[0]]
    elif role in LITERAL_ROLES and len(metric_columns) == 1:
        indices = [i for i, (name, _) in enumerate(headings) if name in LITERAL_ROLES[role]]
        note = None
    else:
        return None, ""
    if not indices and not declarations:
        return None, ""
    if len(indices) != 1:
        raise ValueError("operand column missing or ambiguous")
    i, = indices
    if IDENTIFIER.search(headings[i][0]) or i in row.invalid or headings[i][1] not in DIMENSIONLESS or not COUNT.fullmatch(row.values[i].strip()):
        raise ValueError("operand is not a complete literal count with compatible units")
    declaration = note.evidence if note else _cell(table, row, metric_columns[0])
    return Binding(role, row, i, int(row.values[i]), declaration), key(note.standard) if note else ""


def _roles(table, row, method, claim, group, dictionaries):
    bindings, standards = [], []
    for role in method.roles:
        binding, standard = bind_role(table, row, role, claim, group, dictionaries)
        if binding is None:
            raise ValueError("documented operand roles are missing for this metric and population")
        bindings.append(binding)
        standards.append(standard)
    if len({item.column for item in bindings}) != len(bindings):
        raise ValueError("operand roles share the same column")
    if method.family == "diagnostic" and (len(set(standards)) != 1 or not standards[0]):
        raise ValueError("diagnostic operands require one declared reference standard")
    first, second = (item.value for item in bindings)
    if method.family != "diagnostic" and (second <= 0 or first > second):
        raise ValueError("event count exceeds the denominator or denominator is zero")
    return tuple(bindings)


def group_region(table, shape):
    if not table.complete or table.format == "xls":
        raise ValueError("complete data with literal operands are required")
    if shape and shape.axes:
        groups = groups_for(table, shape.axes)
        columns = [index for axis in shape.axes for index in axis.columns]
    else:
        columns = [i for i, header in enumerate(table.headers) if header_parts(header)[0] in GROUP]
        if len(columns) != 1:
            raise ValueError("one unambiguous group column is required")
        index, = columns
        groups = [row.values[index] if index not in row.invalid else "" for row in table.rows]
    return groups, columns


def group_row(table, groups, group):
    rows = [row for row, label in zip(table.rows, groups, strict=True) if key(label) == key(group)]
    if len(rows) != 1:
        raise ValueError("one complete aggregate row must match each explicit group")
    return rows[0]


def _plan(table, scope, claim, method, dictionaries, document, shape):
    if not claim.group or (claim.second_group and key(claim.group) == key(claim.second_group)):
        raise ValueError("distinct scope and reference population are required")
    groups, columns = group_region(table, shape)
    selected, anchors = [], []
    for group in filter(None, (claim.group, claim.second_group)):
        row = group_row(table, groups, group)
        selected.extend(_roles(table, row, method, claim, group, dictionaries))
        anchors.extend(_cell(table, row, index) for index in columns)
    if claim.second_group and [x.column for x in selected[:2]] != [x.column for x in selected[2:]]:
        raise ValueError("comparison groups require the same operand definitions")
    if method.identifier == "published_wilson" and not any(
        key(sentence.text) in {"the observations were independent bernoulli trials",
                               "observations were independent bernoulli trials"} for sentence in document
    ):
        raise ValueError("Wilson interval needs explicit independent Bernoulli sampling")
    return AggregatePlan(table, scope, tuple(selected), tuple(anchors))


def _execute(claim, plan):
    numbers = [operand.value for operand in plan.operands]
    first, denominator = numbers[:2]
    method = claim.operation
    unit = claim.unit.casefold()
    diagnostic = method in {"published_sensitivity", "published_specificity"}
    percentage = unit in {"%", "percent", "percentage"}
    if unit not in ({"%", "percent", "percentage"} if method == "published_percentage" else {"", "proportion", "ratio"}) and not (diagnostic and percentage):
        raise ValueError("reported unit incompatible with the registered operation")
    if diagnostic:
        if not first + denominator:
            raise ValueError("empty reference-defined diagnostic population")
        return Fraction((100 if percentage else 1) * first, first + denominator), None
    value = Fraction(first, denominator)
    if method == "published_percentage":
        return 100 * value, None
    if method == "published_wilson":
        if claim.confidence is None or claim.upper is None:
            raise ValueError("confidence and interval bounds are required")
        lower, upper = wilson(first, denominator, Decimal(claim.confidence))
        return Fraction(lower.value), Fraction(upper)
    if method == "published_proportion":
        return value, None
    other, size = numbers[2:]
    reference = Fraction(other, size)
    if method == "published_difference":
        return value-reference, None
    if method == "published_ratio" and reference:
        return value/reference, None
    if method == "published_odds_ratio" and 0 < first < denominator and 0 < other < size:
        return Fraction(first * (size-other), (denominator-first)*other), None
    raise ValueError("undefined ratio at the observed boundary")


def _recheck(corpus, claim, plan, metadata, literal_verifier=None):
    pages, digest = corpus.pages(claim.evidence.path)
    checked = sentences(claim.evidence.path, pages, digest)
    if digest != claim.evidence.sha256 or (claim not in extract(checked) and not (literal_verifier and literal_verifier(claim, checked))):
        raise ValueError("claim source changed")
    if plan.table not in read_tables(corpus, plan.table.path):
        raise ValueError("operand table changed")
    origins = {item.declaration for item in plan.operands if item.declaration}
    origins.update(note.evidence for note in plan.scope)
    for item in origins:
        if isinstance(item, CorpusEvidence) or item.path not in {plan.table.path, claim.evidence.path}:
            if not metadata.verify(corpus, item):
                raise ValueError("evidence declaration changed")


def _consistent(actual, reported):
    printed = Decimal(reported)
    tolerance = Decimal(5).scaleb(printed.as_tuple().exponent - 1)
    return abs(actual - Fraction(printed)) <= Fraction(tolerance)


def proposal_task(claim, tables, metadata, shapes, ordering):
    """Offer count operands with the same deterministic bindings used for level B."""
    methods = (claim.operation,) if claim.operation in PROPOSABLE else ()
    if not family_for(claim.operation) and claim.metric and claim.group:
        methods = ("published_proportion", "published_sensitivity", "published_specificity")
    evidence = []
    if methods and claim.group and not claim.second_group:
        priority = {region: i for i, region in enumerate(ordering)}
        for table in sorted(tables, key=lambda item: priority.get((item.path, item.sheet), len(priority)))[:24]:
            scope = tuple(note for note in metadata.sources if note.path == table.path)
            if not published_sources_ready(scope):
                continue
            for method_id in methods:
                method = AGGREGATES[method_id]
                try:
                    plan = _plan(table, scope, claim, method, metadata.columns, (), shapes.get((table.path, table.sheet)))
                except ValueError:
                    continue
                for item in plan.operands:
                    definitions = tuple(note for note in metadata.columns if note.evidence == item.declaration)
                    standard = definitions[0].standard if len(definitions) == 1 else ""
                    origins = (*[note.evidence for note in scope], item.declaration)
                    evidence.append(OperandEvidence(
                        metadata.study_id, item.role, _cell(table, item.row, item.column), str(item.value),
                        "count", claim.group, claim.metric, scope[0].kind, tuple(dict.fromkeys(origins)),
                        item.row.number, standard, table.sheet,
                    ))
            if len(evidence) >= 10:
                break
    return ProposalTask(metadata.study_id, claim.claim_id, claim.original, claim.metric or "", claim.group or "",
                        methods, tuple(evidence[:10]))



def route_count_shape(shape):
    method = "published_count_fraction"
    if method not in shape.methods:
        return None
    return {"shape": shape.kind, "method_id": method, "status": "METHOD_NOMINATED",
            "required_roles": ["event_count", "population_count"], "proposed_pairs": shape.profile["relationships"],
            "requirement_recovery": shape.profile.get("role_requirement_retrieval", []),
            "validated_requirements": [], "admissible_operands": 0, "permitted_operation": None}


def published_notes(metadata, document):
    source_notes = list(metadata.sources)
    for name, declarations in source_declarations(document).items():
        for kind, sentence in declarations:
            if kind in {"declared_derived", "transcription"}:
                source_notes.append(SourceNote(name, "published_result", sentence.evidence))
            elif kind == "declared_primary_observations":
                source_notes.append(SourceNote(name, "claimed_primary", sentence.evidence))
    return source_notes


def route_published(corpus, claim: ProseClaim, document, tables, metadata, ordering=(), proposal=None, *, shapes=None,
                    literal_verifier=None):
    method = AGGREGATES[claim.operation]
    source_notes = published_notes(metadata, document)
    priority = {item: i for i, item in enumerate(ordering)}
    candidates, plans = [], []
    for table in sorted(tables, key=lambda item: priority.get((item.path, item.sheet), len(priority))):
        scope = [note for note in source_notes if note.path == table.path]
        if not scope:
            continue
        allowed = [note for note in scope if note.kind in AGGREGATE_KINDS]
        if not allowed:
            continue
        shape = (shapes or {}).get((table.path, table.sheet))
        trace = {"path": table.path, "sheet": table.sheet, "scope": allowed[0].kind,
                 "scientific_shape": shape.kind if shape else None,
                 "status": "BLOCKED", "required_roles": list(method.roles), "resolved_roles": []}
        candidates.append(trace)
        try:
            if not published_sources_ready(scope):
                raise ValueError("provenance statements conflict or a declared digest could not be verified")
            plan = _plan(table, tuple(allowed), claim, method, metadata.columns, document, shape)
        except ValueError as error:
            trace["reason"] = str(error)
            continue
        trace.update(status="INPUT_VALIDATED", resolved_roles=sorted({item.role for item in plan.operands}))
        plans.append((trace, plan))
    route = {"method_id": method.identifier, "family": method.family, "formula": method.formula,
             "requirements": list(method.assumptions), "reference": method.reference,
             "status": "HUMAN_REVIEW_REQUIRED", "candidates": candidates, "model_proposal": proposal,
             "permitted_operation": None}
    claim_id = claim.claim_id
    result = {"claim_id": claim_id, "route": route, "scope": "B", "status": "blocked",
              "reason": "No unique complete source with declared compatible roles.",
              "operands": [], "calculation": None}
    if len(plans) != 1:
        if len(plans) > 1:
            result["reason"] = "Several complete sources match the scientific scope."
        elif candidates:
            result["reason"] = candidates[0].get("reason", result["reason"])
        return result
    trace, plan = plans[0]
    try:
        if claim.comparison_operator not in {None, "="}:
            raise ValueError("arithmetic profile requires an explicit point or interval")
        _recheck(corpus, claim, plan, metadata, literal_verifier)
        route["permitted_operation"] = method.identifier
        lower, upper = _execute(claim, plan)
    except (ValueError, OSError, ArithmeticError) as error:
        route["permitted_operation"] = None
        result["reason"] = str(error) if type(error) is ValueError else "operand source or arithmetic unavailable"
        return result
    trace["status"] = route["status"] = "EXECUTED"
    consistent = _consistent(lower, claim.reported) and (upper is None or _consistent(upper, claim.upper))
    return dict(result, status="consistent" if consistent else "inconsistent",
                reason="Compared with the printed precision of the published result.",
                calculation={"reported": claim.reported, "reported_upper": claim.upper, "signed_value": str(lower),
                             "upper": str(upper) if upper is not None else None,
                             "unit": "%" if claim.unit.casefold() in {"%", "percent", "percentage"} else method.scale,
                             "difference": str(lower - Fraction(Decimal(claim.reported)))},
                operands=[dict(asdict(_cell(plan.table, item.row, item.column)), role=item.role, value=str(item.value),
                               declaration=asdict(item.declaration) if item.declaration else None)
                          for item in plan.operands],
                group_locations=[asdict(item) for item in plan.group_locations],
                claim_location=asdict(claim.evidence), source_declarations=[asdict(note.evidence) for note in plan.scope])


def evidence_graph(findings, checks, opportunities=()):
    nodes, edges = {}, []

    def node(kind, identity, **data):
        identifier = sha256(f"{kind}:{identity}".encode()).hexdigest()[:24]
        nodes[identifier] = {"id": identifier, "kind": kind, **data}
        return identifier

    def link(start, finish, relation, status):
        edges.append({"from": start, "to": finish, "relation": relation, "status": status})

    def citation_node(item):
        return node("evidence", (item["sha256"], item["locator"], item["path"], item.get("scope")),
                    citation={field: item[field] for field in ("sha256", "locator", "path", "scope") if field in item})

    omitted = 0
    for entry in checks:
        claim = node("claim", entry["claim_id"], claim_id=entry["claim_id"])
        route = entry["route"]
        method = node("method", route["method_id"], name=route["method_id"])
        link(claim, method, "routes_to", "validated" if entry["calculation"] else "rejected")
        if entry["calculation"]:
            operation = node("operation", entry["claim_id"], result=entry["calculation"], scope=entry["scope"])
            link(claim, citation_node(entry["claim_location"]), "is_reported_in", "validated")
            link(claim, operation, "computed_as", "validated")
            for source in entry["source_declarations"]:
                link(operation, citation_node(source), "provenance_declared_by", "documentary")
            for operand in entry["operands"]:
                link(operation, citation_node(operand), "uses", "validated")
                if operand["declaration"]:
                    link(citation_node(operand), citation_node(operand["declaration"]), "role_declared_by", "documentary")
    for finding in findings:
        claim = finding["claim"]
        method_id = claim.get("operation")
        if not method_id or not family_for(method_id) or method_id in AGGREGATES:
            continue
        target = node("claim", claim["claim_id"], claim_id=claim["claim_id"])
        method = node("method", method_id, name=method_id)
        link(target, method, "routes_to", "validated" if finding["calculation"] else "rejected")
        if finding["calculation"]:
            execution = node("operation", claim["claim_id"], result=finding["calculation"],
                             scope=finding.get("evidence_level", finding["level"]))
            link(target, citation_node(claim["evidence"]), "is_reported_in", "validated")
            link(target, execution, "computed_as", "validated")
            for item in finding["operands"][:32]:
                link(execution, citation_node(item), "uses", "validated")
            omitted += max(0, len(finding["operands"]) - 32)
    for entry in opportunities:
        source = node("tabular_region", (entry["source"], entry["region"]), path=entry["source"], region=entry["region"])
        method = node("method", entry["method"], name=entry["method"])
        for declaration in entry["source_declarations"]:
            link(source, citation_node(declaration), "provenance_declared_by", "documentary")
        link(source, method, "scoped_for_arithmetic",
             "validated" if entry["status"] == "EXECUTION_COMPLETED" else "rejected")
        for result in entry["results"]:
            operation = node("operation", (entry["id"], result["group"]), result=result["exact_fraction"], scope="B")
            link(source, operation, "computed_as", "validated")
            for location in result["group_locations"]:
                link(operation, citation_node(location), "scoped_to", "validated")
            for operand in result["operands"]:
                item = citation_node(operand)
                link(operation, item, "uses", "validated")
                if operand["declared_by"]:
                    link(item, citation_node(operand["declared_by"]), "role_declared_by", "documentary")
        if total := entry.get("pooled_tabulated_totals"):
            aggregate = node("operation", (entry["id"], "pooled"), result=total["exact_fraction"], scope="B")
            for result in entry["results"]:
                operation = node("operation", (entry["id"], result["group"]), result=result["exact_fraction"], scope="B")
                link(aggregate, operation, "aggregates_tabulated_counts", "validated")
    return {"scope": "single_study", "nodes": list(nodes.values()), "edges": edges, "omitted_operand_edges": omitted}
