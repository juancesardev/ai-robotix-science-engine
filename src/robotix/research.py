"""Bounded discovery over the original study index and deterministic level-B rechecks."""
import csv
from dataclasses import asdict, dataclass, replace

from .contextual import ResearchContext
from .contracts import Evidence
from .documentary import VariableLink
from .hybrid import StudyRetrieval, fragment
from .metadata import ColumnNote, published_sources_ready
from .observations import read_tables
from .profiles import IDENTIFIER, header_parts, profile_index
from .proposal_contract import OperandEvidence, PROPOSABLE, ProposalTask, SearchLead
from .prose import ProseClaim, sentences
from .retrieval import key
from .router import bind_role, group_region, group_row, published_notes, route_published
from .scientific_shape import COUNT, DIMENSIONLESS, recognize_tables

DEFINITIONS = {
    "event_count": {"events", "event count", "observed events", "cases observed", "seeds germinated", "germinated seeds",
                    "observations with the outcome", "cases with the outcome", "eventos observados"},
    "population_count": {"population count", "eligible population", "participants at risk", "seeds planted", "seeds sown",
                         "eligible observations", "individuals at risk", "eligible participants", "población elegible"},
    "true_positives": {"true positives", "correctly detected positive cases", "correctly classified positives",
                       "verdaderos positivos"},
    "false_negatives": {"false negatives", "missed positive cases", "reference positive cases classified as negative",
                        "falsos negativos"},
    "true_negatives": {"true negatives", "correctly detected negative cases", "correctly classified negatives",
                       "verdaderos negativos"},
    "false_positives": {"false positives", "incorrectly detected positive cases",
                        "reference negative cases classified as positive", "falsos positivos"},
}
READ_ERRORS = (OSError, ValueError, csv.Error)
ROLE_QUERY = {
    "event_count": "observed events count of cases numerator",
    "population_count": "eligible observations population count denominator at risk",
    "true_positives": "true positives TP reference positive classified positive",
    "false_negatives": "false negatives FN reference positive classified negative",
    "true_negatives": "true negatives TN reference negative classified negative",
    "false_positives": "false positives FP reference negative classified positive",
}
STUDY_DOCUMENTARY_SEARCHES = 16


@dataclass(frozen=True)
class ResearchTask:
    proposal: ProposalTask
    claim: ProseClaim
    regions: tuple[tuple[str, str | None, str], ...]
    leads: tuple[tuple[VariableLink, str], ...]
    missing: tuple[str, ...]

    @property
    def actionable(self):
        return bool(self.missing and self.leads)

    def candidates(self):
        return tuple(SearchLead(self.proposal.study, link.definition.source, link.data_evidence,
                                link.definition.token, link.definition.text, link.definition.unit,
                                link.definition.population, link.definition.metric, link.definition.standard)
                     for link, _ in self.leads)


def plan_research(claim, document, tables, metadata, shapes, links, ordering):
    """Nominate a lookup only for a documented gap in an eligible local table."""
    roles = PROPOSABLE.get(claim.operation)
    if not roles:
        return None, "METHOD_UNAVAILABLE_FOR_COUNT_DISCOVERY"
    if not claim.group or claim.second_group or claim.comparison_operator not in {None, "="}:
        return None, "CLAIM_SCOPE_OR_COMPARISON_UNRESOLVED"
    ranks = {item: i for i, item in enumerate(ordering)}
    declarations = published_notes(metadata, document)
    by_region = {}
    for link in links:
        by_region.setdefault((link.path, link.region), []).append(link)
    regions, evidence, leads, missing = [], [], [], set()
    eligible_material = False
    for table in sorted(tables, key=lambda current: ranks.get((current.path, current.sheet), len(ranks))):
        source = tuple(note for note in declarations if note.path == table.path)
        if not published_sources_ready(source):
            continue
        eligible_material = True
        try:
            groups, columns = group_region(table, shapes.get((table.path, table.sheet)))
            row = group_row(table, groups, claim.group)
        except ValueError:
            continue
        regions.append((table.path, table.sheet, table.sha256))
        try:
            bindings = [bind_role(table, row, role, claim, claim.group, metadata.columns) for role in roles]
            bound = [(item, standard) for item, standard in bindings if item is not None]
        except ValueError:
            continue
        used = {item.column for item, _ in bound}
        # Existing complete but competing plans cannot be disambiguated by a model.
        needed = set(roles) - {item.role for item, _ in bound}
        if not needed or len(used) != len(bound):
            continue
        typed = {header_parts(note.column)[0] for note in metadata.columns if note.path == table.path
                 and (not note.sheet or note.sheet == table.sheet)}
        available = set(range(len(table.headers))) - used - set(columns)
        for link in by_region.get((table.path, table.sheet), ()):
            field = link.definition
            index = link.column - 1
            if index not in available or index in row.invalid:
                continue
            header, unit = header_parts(table.headers[index])
            if (field.role or header in typed or unit not in DIMENSIONLESS or not COUNT.fullmatch(row.values[index].strip())
                    or IDENTIFIER.search(header) or IDENTIFIER.search(key(field.text))
                    or "identifier" in key(field.data_type).split()
                    or (field.unit and field.unit.casefold() not in DIMENSIONLESS)
                    or (field.metric and key(field.metric) != key(claim.metric))
                    or (field.population and key(field.population) != key(claim.group))):
                continue
            explicit_scope = key(field.metric) == key(claim.metric) and key(field.population) == key(claim.group)
            if not (explicit_scope or bound):
                continue
            leads.append((link, table.headers[index]))
            missing.update(needed)
        for item, standard in bound:
            origin = tuple(dict.fromkeys([*(note.evidence for note in source), item.declaration]))
            evidence.append(OperandEvidence(
                metadata.study_id, item.role, Evidence(table.path, table.cell(row, item.column), table.sha256),
                str(item.value), "count", claim.group, claim.metric, source[0].kind, origin,
                row.number, standard, table.sheet,
            ))
    if not eligible_material:
        return None, "PROVENANCE_UNDOCUMENTED_OR_CONFLICTING"
    if not leads:
        return None, "NO_ACTIONABLE_LOCAL_CANDIDATE"
    if len({path for path, _, _ in regions}) > 8 or len(leads) > 32:
        return None, "RESEARCH_INDEX_BUDGET"
    proposal = ProposalTask(metadata.study_id, claim.claim_id, claim.original, claim.metric, claim.group,
                            (claim.operation,), tuple(evidence[:10]))
    return ResearchTask(proposal, claim, tuple(regions), tuple(leads),
                        tuple(role for role in roles if role in missing)), None


def _documented_role(text, role):
    label = key(text)
    if role in {"true_positives", "false_negatives", "true_negatives", "false_positives"}:
        abbreviation = {"true_positives": "tp", "false_negatives": "fn",
                        "true_negatives": "tn", "false_positives": "fp"}[role]
        label = label.removesuffix(" " + abbreviation)
    for prefix in ("number of ", "count of ", "total number of ", "total ", "número de ", "recuento de "):
        if label.startswith(prefix):
            label = label.removeprefix(prefix)
            break
    return label in DEFINITIONS[role]


class LocalResearch:
    """Reopen a bounded set of tables and keep only scoped, independently evidenced notes."""

    def __init__(self, corpus, metadata, encoder, *, ranker=None):
        self.corpus = corpus
        self.metadata = metadata
        self.ranker = ranker if ranker is not None else StudyRetrieval(encoder=encoder)

    def verify(self, evidence):
        try:
            return self.metadata.verify(self.corpus, evidence)
        except READ_ERRORS:
            return False

    def search(self, task, request, outcome, previous, *, anchors=(), origin="discovery_proposal", nomination=None):
        role = outcome["role"]
        fragments, sources = [], {}
        for link, heading in task.leads:
            item = fragment(link.definition.source, "variable_definition", f"{heading} {link.definition.text}",
                            (link.path, link.region), population=link.definition.population, unit=link.definition.unit)
            fragments.append(item)
            sources[item.id] = (link, heading)
        query = ResearchContext(outcome["query"], variable=task.claim.metric, population=task.claim.group,
                                method=task.claim.operation, unit="count")
        nominated = request.leads.get(outcome.get("candidate")) if request is not None else nomination
        if origin == "candidate_selection":
            # An alias chooses a lead already retrieved within this request. Only the local gate may use it.
            selected = [item for item in fragments if nominated and item.citation == nominated.source
                        and sources[item.id][0].data_evidence == nominated.column]
            ranking = {"rrf": [item.id for item in selected]}
        else:
            selected, ranking = self.ranker.recover(query, fragments)
        requested = {item.id for item in selected}
        if nominated:
            requested.update(item.id for item in fragments if item.citation == nominated.source
                             and sources[item.id][0].data_evidence == nominated.column)
        supported = set()
        for item in fragments:
            field = sources[item.id][0].definition
            if (_documented_role(field.text, role) and key(field.metric) == key(task.claim.metric)
                    and key(field.population) == key(task.claim.group) and field.unit.casefold() in DIMENSIONLESS - {""}
                    and (task.claim.operation not in {"published_sensitivity", "published_specificity"} or field.standard)):
                supported.add(item.id)
        if anchors:
            # An incomplete binding can only open a search that extends the checked table and reference.
            # When that search is grounded, keep competing definitions visible to the Router.
            requested &= {
                item_id for item_id in supported
                if any((sources[item_id][0].path, sources[item_id][0].region) == (anchor.citation.path, anchor.region)
                       and key(sources[item_id][0].definition.standard) == key(anchor.reference_standard)
                       for anchor in anchors)
            }
        checked = []
        # Validate every equivalent definition once the search anchors the role.
        # A ranking result cannot suppress a competing admissible definition.
        eligible = supported if supported & requested else set()
        changed = False
        snapshots = {}

        def matches(citation):
            identity = citation.path, citation.sha256
            if identity not in snapshots:
                snapshots[identity] = self.verify(citation)
            return snapshots[identity]

        for item in fragments:
            if item.id not in eligible:
                continue
            link, heading = sources[item.id]
            if not (matches(link.definition.source) and matches(link.data_evidence)):
                changed = True
                break
            checked.append(ColumnNote(link.path, link.region or "", heading, role,
                                      link.definition.metric, link.definition.population, link.definition.unit,
                                      link.definition.standard, link.definition.source))
        new = () if changed else tuple(item for item in dict.fromkeys(checked) if item not in previous)
        trace = {"role": role, "query": outcome["query"],
                 "origin": "checked_partial_binding" if anchors else origin,
                 "retrieved": [asdict(item.citation) for item in selected],
                 "candidate_pool": [asdict(sources[item][0].definition.source) for item in ranking.get("candidate_pool", ())],
                 "local_index": {item.id: asdict(item.citation) for item in fragments},
                 "new_verified_definitions": [asdict(note.evidence) for note in new], "rankings": ranking,
                 "reason": "SOURCE_REVALIDATION_FAILED" if changed else
                 "NEW_DOCUMENTED_ROLE" if new else "NO_NEW_ADMISSIBLE_EVIDENCE"}
        return new, trace

    def investigate(self, task, searches_left, *, literal_verifier=None):
        """Recover documented roles before considering optional assistance."""
        notes, searches = [], []
        for role in task.missing[:max(0, min(2, searches_left))]:
            new, trace = self.search(task, None, {"role": role, "query": ROLE_QUERY[role]}, notes,
                                     origin="deterministic_document_retrieval")
            searches.append(trace)
            if trace["reason"] == "SOURCE_REVALIDATION_FAILED":
                return None, {"searches": searches, "reason": trace["reason"], "new_bindings": 0}, ()
            notes.extend(new)
        if notes:
            result, reason = self.reevaluate(task, notes, literal_verifier=literal_verifier)
        else:
            result, reason = None, "NO_NEW_ADMISSIBLE_EVIDENCE" if searches else "STUDY_RESEARCH_BUDGET"
        details = {"searches": searches, "reason": reason, "new_bindings": len(notes)}
        return result, details, tuple(notes)

    def reevaluate(self, task, notes, *, literal_verifier=None):
        claim = task.claim
        try:
            pages, digest = self.corpus.pages(claim.evidence.path)
            if digest != claim.evidence.sha256:
                return None, "SOURCE_SNAPSHOT_CHANGED"
            origin = sentences(claim.evidence.path, pages, digest)
            expected = {(path, sheet): sha for path, sheet, sha in task.regions}
            tables = [table for path in dict.fromkeys(path for path, _, _ in task.regions)
                      for table in read_tables(self.corpus, path) if (table.path, table.sheet) in expected]
            if {(table.path, table.sheet): table.sha256 for table in tables} != expected:
                return None, "SOURCE_SNAPSHOT_CHANGED"
            metadata = replace(self.metadata, columns=(*self.metadata.columns, *notes))
            shapes = recognize_tables(tables, profile_index(tables), metadata)
            result = route_published(self.corpus, claim, origin, tables, metadata, shapes=shapes,
                                     literal_verifier=literal_verifier)
        except READ_ERRORS:
            return None, "SOURCE_REVALIDATION_FAILED"
        if result["calculation"] is None:
            return None, result["reason"]
        if not any(operand["declaration"] == asdict(note.evidence) for operand in result["operands"] for note in notes):
            return None, "NO_NEW_DOCUMENTARY_BINDING_USED"
        return result, "VALIDATED_BY_SCIENTIFIC_ROUTER"
