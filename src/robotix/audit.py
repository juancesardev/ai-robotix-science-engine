"""Offline audit of explicitly scoped claims about aggregate relative change."""
import csv
import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, fields, replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from time import perf_counter

from .contracts import Evidence, Verdict
from .adaptive import classify_domain
from .catalog import AGGREGATES, family_for
from .context_binding import bind_probability
from .evidence_policy import excluded_pdf, exclusion_label, inventory_exclusions
from .hybrid import HybridOptions, build_fragments, inspect_claim, rank_shape_requirements
from .metadata import AGGREGATE_KINDS, discover_metadata, note_rows
from .opportunities import discover_opportunities
from .profiles import profile_index
from .scientific_shape import methodology_profiles, recognize_tables
from .router import evidence_graph, proposal_task, route_published
from .research import LocalResearch, STUDY_DOCUMENTARY_SEARCHES, plan_research
from .semantic_catalog import semantic_catalog
from .dossier import build_dossier
from .documentary import link_documentation
from .forensics import describe_results
from .observations import read_tables
from .ingestion import LocalCorpus
from .inventory import CODE, describe_sources
from .prose import extract, sentences, source_declarations
from .prose_audit import adjudicate_prose, find_tables
from .science import OPERATIONS
from .release import runtime
from .scientific_context import (UNRESOLVED, discover_results, eligible_result, inspect_analysis_code, investigate_context, merge_claims,
                                 prose_forensics, published_diagnostic, verify_literal)

NUMBER = r"[0-9]{1,18}(?:\.[0-9]{1,12})?"
CONTEXT = r"[\w -]{1,100}?"
CLAIM = re.compile(
    rf"Aggregate result: (?P<metric>{CONTEXT}) for (?P<population>{CONTEXT}) "
    rf"\((?P<unit>{CONTEXT})\) (?P<direction>decreased|increased) by "
    rf"(?P<reported>{NUMBER})(?P<change_unit>%| {CONTEXT}) from (?P<comparison>{CONTEXT})\.",
    re.IGNORECASE,
)
READ_ERRORS = (OSError, ValueError, csv.Error)


@dataclass(frozen=True)
class Claim:
    text: str
    evidence: Evidence
    metric: str
    population: str
    unit: str
    comparison: str
    direction: str
    reported: str
    change_unit: str


def extract_claims(path: str, pages: list[str], digest: str) -> list[Claim]:
    claims = []
    for page_number, page in enumerate(pages, 1):
        for line_number, line in enumerate(page.splitlines(), 1):
            text = line.strip()
            if len(text) > 470:
                continue
            match = CLAIM.fullmatch(text)
            if match:
                locator = f"page {page_number}, extracted line {line_number}"
                claims.append(Claim(text, Evidence(path, locator, digest), **match.groupdict()))
    return claims


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def _matches(claim: Claim, row: dict[str, str]) -> bool:
    return all(
        _normalize(getattr(claim, field)) == _normalize(row[field])
        for field in ("metric", "population", "unit", "comparison")
    )


def _operation(claim: Claim) -> tuple[str, str]:
    unit = _normalize(claim.unit)
    change_unit = _normalize(claim.change_unit)
    if change_unit == "%":
        return "O02.relative_change", "%"
    if change_unit == "percentage points":
        if unit != "percent":
            raise ValueError("percentage points require percentage operands")
        return "O02.percentage_point_change", "percentage points"
    if change_unit == unit and unit != "percent":
        return "O02.absolute_change", claim.unit
    raise ValueError("reported and operand units are incompatible")


def adjudicate(corpus: LocalCorpus, claim: Claim, tables: dict, incomplete: bool) -> dict:
    finding = {
        "claim": asdict(claim),
        "verdict": Verdict.UNKNOWN.value,
        "level": None,
        "reason": "No matching independently supplied aggregate.",
        "calculation": None,
        "operands": [],
    }
    if incomplete:
        return dict(finding, reason="A designated source could not be audited.")
    candidates = [
        (path, digest, line, row)
        for path, (rows, digest) in tables.items()
        for line, row in rows
        if _matches(claim, row)
    ]
    if len(candidates) != 1:
        if candidates:
            finding["reason"] = "Multiple aggregates match the claim scope."
        return finding

    path, digest, line, row = candidates[0]
    try:
        pages, publication_digest = corpus.pages(claim.evidence.path)
        reopened, table_digest = corpus.table(path)
        if (
            publication_digest != claim.evidence.sha256
            or claim not in extract_claims(claim.evidence.path, pages, publication_digest)
            or table_digest != digest
            or (line, row) not in reopened
        ):
            raise ValueError("source changed during verification")
        values = [row[column].strip() for column in ("baseline", "follow_up")]
        if any(not re.fullmatch(NUMBER, value) for value in values):
            raise ValueError("operands must be finite unsigned decimal literals")
        operation, result_unit = _operation(claim)
        result = OPERATIONS[operation](*(Decimal(value) for value in values))
    except READ_ERRORS as error:
        return dict(finding, reason=f"Operand audit failed: {type(error).__name__}.")

    reported = Decimal(claim.reported)
    printed_tolerance = Decimal(5).scaleb(reported.as_tuple().exponent - 1)
    actual = result.value * (-1 if claim.direction.casefold() == "decreased" else 1)
    agrees = actual > 0 and abs(actual - Fraction(reported)) <= Fraction(printed_tolerance)
    return dict(
        finding,
        verdict=(Verdict.VERIFIED if agrees else Verdict.CONTRADICTED).value,
        level="aggregate recalculation",
        reason=(
            "Matches the printed precision."
            if agrees else "Direction or magnitude differs at the printed precision."
        ),
        calculation={
            "operation_id": result.operation_id,
            "version": result.version,
            "formula": result.formula,
            "signed_value": result.decimal_text(),
            "unit": result_unit,
            "exact_fraction": str(result.value),
            "absolute_tolerance": str(printed_tolerance),
        },
        operands=[
            {
                **asdict(Evidence(path, f"{line}, column {column}", digest)),
                "value": value,
                "unit": row["unit"],
                "provenance": "operator-designated independent exact aggregate",
            }
            for column, value in zip(("baseline", "follow_up"), values, strict=True)
        ],
    )


def run_audit(
    input_path: Path,
    independent_csv: tuple[str, ...] = (),
    *,
    independent_xlsx: tuple[str, ...] = (),
    excluded_subtrees: frozenset[str] = frozenset(),
    language: str = "es",
    max_source_entries: int = 128,
    telemetry: bool = False,
    hybrid: HybridOptions | None = None,
    collection_root: Path | None = None,
    assistance=None,
    investigator=None,
    progress=None,
) -> dict:
    """Audit one article folder. Source independence and exactness require operator attestation."""
    started = perf_counter()
    progress = progress or (lambda _stage: None)
    options = hybrid or HybridOptions(investigation=True, contextual_investigation=True)
    contextual = options.contextual_investigation or investigator is not None
    corpus = LocalCorpus(Path(input_path), max_files=max_source_entries, layout_recovery=contextual)
    investigate = options.investigation or (assistance is not None and assistance.protocol == "rc4")
    study = options.study()
    meters = {name: adapter for name, adapter in (("embedding", study.encoder), ("generator", study.generator))
              if hasattr(adapter, "metrics")}
    initial = {name: dict(adapter.metrics) for name, adapter in meters.items()}
    documents = []
    errors = []
    claims = []
    tables = {}
    progress("inventory_and_tables")
    inventory, omissions = corpus.discover(excluded_subtrees)
    indexed, table_errors = find_tables(corpus, inventory)
    metadata = discover_metadata(corpus, inventory, indexed, collection_root=collection_root)
    excluded = inventory_exclusions(inventory, metadata)
    excluded_regions = {(table.path, table.sheet) for table in indexed
                        if (table.sheet and exclusion_label(table.sheet)) or any(exclusion_label(title) for title in table.titles)}
    indexed = [table for table in indexed if table.path not in excluded and (table.path, table.sheet) not in excluded_regions]
    pdf_files = [name for name in inventory if corpus.is_pdf(name) and name not in excluded]
    indexing_end = perf_counter()
    prose_claims = []
    prose_documents = []
    progress("read_and_extract")
    for path in pdf_files:
        details = {"source": path, "role": "sole_pdf" if len(pdf_files) == 1 else "role_unconfirmed"}
        documents.append(details)
        try:
            pages, digest = corpus.pages(path)
            details.update({"sha256": digest, "pages_available": pages.available, "pages": pages.diagnostics,
                            "omitted_pages": pages.available - len(pages), "focused_recovery": pages.focused_recovery})
            if excluded_pdf(pages.title, pages):
                excluded[path] = {"path": path, "reason": "EXCLUDED_PDF_DOCUMENT_MARKER", "sha256": digest}
                details["status"] = "excluded"
                continue
            if pages.title:
                details["verified_title"] = pages.title
            claims.extend(extract_claims(path, pages, digest))
            document = sentences(path, pages, digest, details)
            prose_documents.append(document)
            if not contextual:
                prose_claims.extend((claim, document) for claim in extract(document, details))
            partial = details["omitted_pages"] or details.get("sentence_budget_reached") or any(
                page["state"] != "processed" for page in pages.diagnostics
            )
            details["status"] = "partial" if partial else "processed"
            if not any(page.strip() for page in pages):
                details["status"] = "no_text"
                errors.append({"source": path, "error": "No extractable PDF text."})
            elif partial:
                errors.append({"source": path, "error": "PDF coverage is partial. See page diagnostics."})
        except READ_ERRORS as error:
            details.update({"status": "failed", "code": str(error) if type(error) is ValueError else type(error).__name__})
            errors.append({"source": path, "error": details["code"]})
    documentary_end = perf_counter()
    pdf_files = [path for path in pdf_files if path not in excluded]
    metadata = replace(metadata, sources=tuple(note for note in metadata.sources if
                                               getattr(note.evidence, "scope", None) == "corpus" or note.evidence.path not in excluded),
                       columns=tuple(note for note in metadata.columns if note.path not in excluded and
                                               note.evidence.path not in excluded),
                       notes=tuple(note for note in metadata.notes if note.target not in excluded and
                                   (getattr(note.evidence, "scope", None) == "corpus" or note.evidence.path not in excluded)))
    links, typed_columns, dictionary_diagnostics, dictionaries = link_documentation(
        corpus, inventory, indexed, excluded, legacy_columns=metadata.columns if investigate else None)
    metadata = replace(metadata, columns=(*metadata.columns, *typed_columns))
    science_tables = [table for table in indexed if (table.path, table.sheet) not in dictionaries]
    if contextual:
        # The model sees authorized, located excerpts before deterministic result extraction.
        proposed = investigator.comprehend(prose_documents, corpus, metadata) if investigator else {}
        for document in prose_documents:
            if not document:
                continue
            location = document[0].evidence.path
            details = next(item for item in documents if item["source"] == location)
            permitted = {sentence.evidence for sentence in document if eligible_result(sentence)}
            extracted = [claim for claim in extract(document, details) if claim.evidence in permitted]
            combined = merge_claims(extracted, [*discover_results(document), *proposed.get(location, ())])
            prose_claims.extend((claim, document) for claim in combined)
    research = LocalResearch(corpus, metadata, study.encoder, ranker=study) if investigate else None
    if assistance is not None:
        extracts = [item.text[:320] for document in prose_documents for item in document[:45]][:50]
        headings = [" ".join(table.headers)[:300] for table in indexed[:12]]
        assistance.domain = classify_domain(" ".join((*extracts, *headings)))
        def verify(item):
            try:
                return metadata.verify(corpus, item)
            except READ_ERRORS:
                return False
        assistance.check_source = verify
        if assistance.documentary:
            assistance.research = research if research is not None else LocalResearch(corpus, metadata, study.encoder)
    if not pdf_files:
        errors.append({"source": ".", "error": "No PDF sources found."})
    for suffix, sources in ((".csv", independent_csv), (".xlsx", independent_xlsx)):
        for path in sorted(set(sources)):
            if path in excluded or any(source == path for source, _ in excluded_regions):
                continue
            try:
                if Path(path).suffix.lower() != suffix:
                    raise ValueError("designated input does not match its format")
                tables[path] = corpus.table(path)
            except READ_ERRORS as error:
                errors.append({"source": path, "error": type(error).__name__})
    extracted_count = len(claims) + len(prose_claims)
    if extracted_count > 64:
        errors.append({"source": ".", "error": f"Detected {extracted_count} claims; adjudication limited to 64."})
        claims = claims[:64]
        prose_claims = prose_claims[:64 - len(claims)]
    findings = [adjudicate(corpus, claim, tables, bool(errors)) for claim in claims]
    try:
        profiles = profile_index(science_tables, with_classifier=study.classifier, links=links)
        study.classifier_used = study.classifier and bool(profiles)
    except (ImportError, ValueError, RuntimeError):
        study.errors.add("classifier_unavailable")
        profiles = profile_index(science_tables, links=links)
    shapes = recognize_tables(science_tables, profiles, metadata)
    catalog = semantic_catalog(science_tables, profiles, links, shapes) if investigate else None
    rank_shape_requirements(study, science_tables, metadata, shapes)
    opportunities = discover_opportunities(corpus, science_tables, metadata, shapes)
    scientific_shapes = [shape.profile for shape in shapes.values()] + methodology_profiles(prose_documents, metadata)
    profiling_end = perf_counter()
    arithmetic, retrieval = [], []
    fragments = {}
    remaining_operands = 16_000
    research_traces = {}
    remaining_searches = STUDY_DOCUMENTARY_SEARCHES
    contextual_tasks = []
    research_seconds = 0.0
    progress("investigate_authorize_and_compare")
    published_sources = any(note.kind in AGGREGATE_KINDS for note in metadata.sources)
    code_diagnostics, code_fragments = inspect_analysis_code(corpus, [path for path in inventory if path not in excluded
            and Path(path).suffix.casefold() in CODE]) if contextual else ([], [])
    if assistance is not None and assistance.documentary:
        for finding in findings:
            anchor = finding["claim"]["evidence"]
            claim_key = hashlib.sha256(f"{anchor['sha256']}:{anchor['locator']}".encode()).hexdigest()[:24]
            assistance.skip(claim_key, "DETERMINISTIC_RESULT_AVAILABLE" if finding["calculation"] else "METHOD_UNAVAILABLE_FOR_COUNT_DISCOVERY")
    for claim, document in prose_claims:
        original_claim = claim
        literal_verifier = verify_literal if contextual else None
        related = ()
        method_evidence = None
        published = claim.operation in AGGREGATES
        suggested = ranked = []
        if published or (options.requested != "M0" and len(retrieval) < 16 and not
                         (contextual and claim.operation in UNRESOLVED)):
            if claim.evidence.path not in fragments:
                fragments[claim.evidence.path] = build_fragments(document, science_tables, metadata, shapes, links=links)
            suggested, rankings = inspect_claim(study, claim, fragments[claim.evidence.path])
            ranked = list(dict.fromkeys(item.table for item in suggested if item.table))
            retrieval.append({"claim_id": claim.claim_id, "rankings": rankings, "selected": [
                {"id": item.id, "kind": item.kind, "role": item.role, "citation": asdict(item.citation)}
                for item in suggested
            ]})
        trace = None
        if contextual and claim.operation in UNRESOLVED and len(contextual_tasks) < 16:
            if claim.evidence.path not in fragments:
                fragments[claim.evidence.path] = build_fragments(document, science_tables, metadata, shapes, links=links)
            related = tuple(items for items in prose_documents if items is not document)
            trace, leads = investigate_context(claim, document, [*fragments[claim.evidence.path], *code_fragments], study, related=related)
            ranked = list(dict.fromkeys(item.table for item in leads if item.table))
            contextual_tasks.append(trace)
            nominations = investigator.research(claim, trace, leads, corpus, metadata, document) if investigator else ()
            if claim.operation == "reported_p":
                typed, method_evidence, scope = bind_probability(claim, document, related, science_tables, leads, nominations)
                trace["scope_binding"] = scope
                if typed is not None:
                    claim = typed
                    trace.update(state="documented_method_and_operands", method=typed.operation)
            try:
                check_from_prose = published_diagnostic(corpus, original_claim, document)
            except READ_ERRORS:
                check_from_prose = None
                trace["state"] = "source_revalidation_failed"
            if check_from_prose:
                arithmetic.append(check_from_prose)
                operation = check_from_prose["route"]["permitted_operation"]
                trace.update(state="published_recalculation_completed", authorized_operation=operation,
                             executed_operation=operation, population_scope_verified=True)
            elif (claim.operation == "reported_diagnostic" and claim.group and f"published_{claim.metric}" in AGGREGATES
                  and (published_sources or any(kind in {"declared_derived", "transcription"}
                                                for declarations in source_declarations(document).values()
                                                for kind, _ in declarations))):
                claim = replace(claim, operation=f"published_{claim.metric}")
                trace["scope_binding"] = {"reason": "PUBLISHED_DIAGNOSTIC_OPERANDS_REQUIRED", "method": claim.operation}
                published = True
            if claim is not original_claim:
                def literal_verifier(_bound, checked):
                    return original_claim in extract(checked) or verify_literal(original_claim, checked)
        if published:
            check = route_published(corpus, claim, document, science_tables, metadata, ranked, shapes=shapes,
                                    literal_verifier=literal_verifier)
            if check["status"] == "blocked":
                if investigate:
                    start_research = perf_counter()
                    if not science_tables:
                        task, reason = None, "INDEXED_SOURCE_UNAVAILABLE" if table_errors else "NO_LOCAL_TABLE"
                    else:
                        task, reason = plan_research(claim, document, science_tables, metadata, shapes, links, ranked)
                    evidence = {"candidate_definitions": len(task.leads) if task else 0,
                                "missing_roles": list(task.missing) if task else [], "searches": [],
                                "new_bindings": 0, "reason": reason, "deterministic_recovery": False}
                    if task and task.actionable:
                        recovered, details, notes = research.investigate(task, remaining_searches, literal_verifier=literal_verifier)
                        remaining_searches -= len(details["searches"])
                        evidence.update(details)
                        if recovered:
                            check = recovered
                            evidence["deterministic_recovery"] = True
                        elif investigator and remaining_searches:
                            recovered, extra = investigator.resolve_aggregate(task, details, notes, research, corpus, metadata,
                                                                             literal_verifier=literal_verifier)
                            if extra:
                                remaining_searches -= 1
                                evidence["searches"].append(extra)
                                evidence["new_bindings"] += extra["new_bindings"]
                                evidence["reason"] = extra["reevaluation"]
                            if recovered:
                                check = recovered
                                evidence["deterministic_recovery"] = True
                        elif assistance is not None and assistance.protocol == "rc4":
                            assistance.consider_selection(task, evidence, notes)
                    elif assistance is not None:
                        assistance.skip(claim.claim_id, reason)
                    evidence["authorized_operation"] = check["route"]["permitted_operation"]
                    check["route"]["deterministic_investigation"] = evidence
                    research_traces[claim.claim_id] = evidence
                    research_seconds += perf_counter() - start_research
                elif assistance is not None:
                    if assistance.documentary:
                        task, reason = plan_research(claim, document, science_tables, metadata, shapes, links, ranked)
                        assistance.consider(task, claim_id=claim.claim_id, reason=reason)
                    else:
                        assistance.consider(proposal_task(claim, science_tables, metadata, shapes, ranked))
                elif options.requested == "M2":
                    check["route"]["model_proposal"] = study.propose(claim, suggested)
            elif assistance is not None and assistance.documentary:
                assistance.skip(claim.claim_id, "DETERMINISTIC_RESULT_AVAILABLE")
            arithmetic.append(check)
            finding = {
                "claim": asdict(claim), "verdict": Verdict.UNKNOWN.value, "level": None,
                "reason": "Evidence is restricted to published aggregates and arithmetic scope.",
                "operands": [], "calculation": None, "candidates": [],
            }
            if trace and check["calculation"]:
                trace.update(state="published_recalculation_completed", authorized_operation=claim.operation,
                             executed_operation=claim.operation, population_scope_verified=True)
        else:
            finding = adjudicate_prose(corpus, claim, document, science_tables, table_errors,
                                       literal_verifier=literal_verifier, operand_budget=remaining_operands,
                                       method_evidence=method_evidence, related_documents=related if method_evidence else ())
            if trace and method_evidence:
                binding = finding["binding"]
                trace.update(authorized_operation=claim.operation if binding["authorized"] else None,
                             executed_operation=claim.operation if binding["executed"] else None,
                             population_scope_verified=binding["authorized"], adjudication_reason=finding["reason"])
                if finding["calculation"]:
                    trace["state"] = "documented_primary_recalculation_completed"
            elif trace and trace["executed_operation"]:
                finding["reason"] = "The published counts can be recalculated. Primary observations were not established."
            if assistance is not None and assistance.documentary:
                reason = ("DETERMINISTIC_RESULT_AVAILABLE" if finding["calculation"]
                          else "METHOD_UNAVAILABLE_FOR_COUNT_DISCOVERY")
                assistance.skip(claim.claim_id, reason)
            elif finding["verdict"] == Verdict.UNKNOWN.value:
                if assistance is not None:
                    assistance.consider(proposal_task(claim, science_tables, metadata, shapes, ranked))
                elif options.requested == "M2":
                    finding["proposed_by_model"] = study.propose(claim, suggested)
        if trace:
            finding["contextual_task"] = trace
        if claim is not original_claim:
            finding["claim"]["original_operation"] = original_claim.operation
        if method_evidence and finding["calculation"]:
            finding["scientific_level"] = "A"
            finding["reproduction_scope"] = "independent_execution_of_documented_claim_procedure"
        if family := family_for(claim.operation):
            finding["method_family"] = family
        if investigate:
            finding["claim_type"] = _claim_type(claim, family)
        operand_count = len(finding["operands"])
        if operand_count > remaining_operands:
            finding = {
                "claim": finding["claim"], "verdict": Verdict.UNKNOWN.value, "level": None,
                "calculation": None, "operands": [], "candidates": finding["candidates"],
                "reason": "Article evidence budget exceeded. The result was withheld.",
                "binding": {**finding["binding"], "used": False},
            }
        else:
            remaining_operands -= operand_count
        findings.append(finding)
    executed_arithmetic = {entry["claim_id"]: entry for entry in arithmetic if entry["calculation"]}
    for finding in findings:
        claim = finding["claim"]
        if arithmetic_result := executed_arithmetic.get(claim.get("claim_id")):
            finding["scoped_assessment"] = {"level": "B", "method": arithmetic_result["route"]["permitted_operation"],
                "verdict": Verdict.VERIFIED.value if arithmetic_result["status"] == "consistent" else Verdict.CONTRADICTED.value}
        elif finding.get("scientific_level") == "A":
            finding["scoped_assessment"] = {"level": "A", "method": claim["operation"], "verdict": finding["verdict"]}
        if "claim_id" in claim:
            for key in ("references", "qualifiers", "original_span", "normalized_span"):
                if claim[key] is not None:
                    claim[key] = list(claim[key])
            claim["unknown_fields"] = [name for name in ("group", "unit", "population_size", "declared_method") if not claim[name]]
        if finding["verdict"] == Verdict.UNKNOWN.value:
            finding["abstention"] = _abstention(finding["reason"])
    arithmetic = _link_descriptive(arithmetic, opportunities)
    if assistance is not None and assistance.protocol == "rc4":
        assistance.search_credit = remaining_searches
    adjudication_end = perf_counter()
    progress("forensics_and_dossier")
    errors.extend(omissions + table_errors)
    reported_results, forensic = describe_results(science_tables, shapes, metadata, statistic_checks=investigate)
    result_paths = {item["cells"]["result"]["path"] for item in reported_results}
    changed = set()
    for path in sorted(result_paths):
        try:
            originals = [table for table in indexed if table.path == path]
            reopened = read_tables(corpus, path)
            if any(table not in reopened for table in originals) or not all(
                    metadata.verify(corpus, note.evidence) for note in metadata.sources if note.path == path):
                changed.add(path)
        except READ_ERRORS:
            changed.add(path)
    if changed:
        errors.extend({"source": path, "error": "result table changed or failed verification"} for path in sorted(changed))
        reported_results, forensic = describe_results(
            [table for table in science_tables if table.path not in changed], shapes, metadata,
            statistic_checks=investigate)
    if contextual:
        forensic.extend(prose_forensics(corpus, prose_documents))
    sources = describe_sources(inventory, indexed, pdf_files)
    sources["documentary_regions"] = [{"path": path, "region": region, "definitions": len(definitions)}
                                      for (path, region), definitions in dictionaries.items()]
    sources["excluded"] = [*excluded.values(), *(
        {"path": path, "region": region, "reason": "EXCLUDED_TABLE_REGION"}
        for path, region in sorted(excluded_regions, key=lambda item: (item[0], item[1] or "")) if path not in excluded
    )]
    for section in ("data", "documents"):
        for source in sources[section]:
            if source["path"] in excluded:
                source["status"] = "excluded"
    partial_tables = [table for table in indexed if not table.complete and table.diagnostic != "empty_sheet"]
    title = documents[0].get("verified_title") if len(documents) == 1 else None
    verdicts = Counter(finding["verdict"] for finding in findings)
    abstentions = Counter(finding["abstention"]["code"] for finding in findings if "abstention" in finding)
    aggregate_verdicts = Counter(assessment["verdict"] for finding in findings
                                if (assessment := finding.get("scoped_assessment", {})).get("level") == "B")
    stages = {
        "claims_detected": extracted_count,
        "files_found": len(inventory),
        "eligible_files": len(pdf_files) + len(sources["data"]),
        "pdf_opened": sum("sha256" in document for document in documents),
        "pages_available": sum(document.get("pages_available", 0) for document in documents),
        "pages_processed": sum(page["state"] == "processed" for doc in documents for page in doc.get("pages", [])),
        "pages_empty": sum(page["state"] == "no_text" for doc in documents for page in doc.get("pages", [])),
        "pages_failed": sum(page["state"] == "failed" for doc in documents for page in doc.get("pages", [])),
        "pages_omitted": sum(doc.get("omitted_pages", 0) + sum(page["state"] == "omitted" for page in doc.get("pages", []))
                             for doc in documents),
        "pages_layout_recovered": sum(page.get("strategy") == "layout" and page["state"] == "processed"
                                      for doc in documents for page in doc.get("pages", [])),
        "pages_focused_recovered": sum(item.get("state") == "processed" for doc in documents
                                       for item in doc.get("focused_recovery", [])),
        "table_files_opened": len({table.path for table in indexed}),
        "table_regions_indexed": sum(table.complete for table in indexed),
        "table_regions_partial_or_unindexed": sum(not table.complete for table in indexed),
        "duplicate_claims": sum(document.get("duplicate_claims", 0) for document in documents),
        "methods_identified": sum(bool(finding["claim"].get("declared_method")) for finding in findings),
        "evidence_relevant": sum(finding.get("binding", {}).get("relevant", 0) for finding in findings),
        "evidence_admissible": sum(finding.get("binding", {}).get("admissible", 0) for finding in findings),
        "operations_attempted": sum(finding.get("binding", {}).get("plan_attempts", 0) for finding in findings),
        "plans_authorized": sum(finding.get("binding", {}).get("authorized", False) for finding in findings)
                            + sum(entry["route"]["permitted_operation"] is not None for entry in arithmetic),
        "primary_kernels_executed": sum(finding.get("binding", {}).get("executed", False) for finding in findings),
        "operations_executed": sum(finding["calculation"] is not None for finding in findings),
        "arithmetic_executed": sum(entry["calculation"] is not None for entry in arithmetic),
        "arithmetic_blocked": sum(entry["calculation"] is None for entry in arithmetic),
        "opportunities_discovered": len(opportunities),
        "descriptive_arithmetic_executed": sum(len(entry["results"]) for entry in opportunities),
        "documentary_variable_links": len(links),
        "contextual_recoveries": sum(task.get("retrieval_attempted", False) for task in contextual_tasks),
        "contextual_sources_examined": len({path for task in contextual_tasks for path in task.get("examined_sources", ())}),
        "contextual_candidates_located": sum(len(task["evidence"]) for task in contextual_tasks),
        "contextual_methods_confirmed": sum(task.get("scope_binding", {}).get("reason") == "LITERAL_METHOD_AND_SCOPE_LINKED"
                                            for task in contextual_tasks),
        "contextual_method_candidates": sum(len(task.get("method_candidates", ())) for task in contextual_tasks),
        "contextual_operands_validated": sum(len(finding["operands"] or executed_arithmetic.get(
            finding["claim"].get("claim_id"), {}).get("operands", ())) for finding in findings if finding.get("contextual_task")),
        "level_A_claim_procedures": sum(finding.get("scientific_level") == "A" for finding in findings),
        "level_B_verified_claims": aggregate_verdicts[Verdict.VERIFIED.value],
        "level_B_contradicted_claims": aggregate_verdicts[Verdict.CONTRADICTED.value],
        "documentary_unresolved_definitions": len(dictionary_diagnostics),
        "arithmetic_links_to_claims": sum(entry.get("linked_descriptive_results") is not None for entry in arithmetic),
        "descriptive_admissible_operands": sum(entry["route"]["admissible_operands"] for entry in opportunities),
        "pooled_tabulated_totals_executed": sum(entry["pooled_tabulated_totals"] is not None for entry in opportunities),
        "scientific_shape_counts": dict(Counter(item["kind"] for item in scientific_shapes)),
        "scientific_shape_regions_omitted": max(0, len(science_tables) - len(shapes)),
        "opportunity_states": dict(Counter(entry["status"] for entry in opportunities)) or {"NO_CANDIDATE_DISCOVERED": 1},
        "variables_profiled": sum(len(item["columns"]) for item in profiles),
        "operations_blocked": verdicts[Verdict.UNKNOWN.value],
        "errors": len(errors), "verdicts": dict(verdicts), "abstentions": dict(abstentions),
    }
    variable_definitions = [asdict(link) for link in links]
    for item in variable_definitions:
        definition = item["definition"]
        definition["alternatives"] = list(definition["alternatives"])
    report = {
        "schema_version": "1.0",
        "execution_profile": options.describe(study),
        "declared_sources": note_rows(metadata.sources),
        "column_declarations": note_rows(metadata.columns),
        "metadata_scope": {"study_id": metadata.study_id, "diagnostics": list(metadata.diagnostics)},
        "scoped_document_context": note_rows(note for note in metadata.notes if note.target),
        "column_profiles": profiles,
        "variable_definitions": variable_definitions,
        "documentary_relationship_diagnostics": dictionary_diagnostics,
        "scientific_shapes": scientific_shapes,
        "retrieval_trace": retrieval,
        "proposal_policy": study.proposal_policy,
        "published_arithmetic": arithmetic,
        "descriptive_opportunities": opportunities,
        "evidence_graph": evidence_graph(findings, arithmetic, opportunities),
        "arithmetic_scope": "B: calculation from reported data. Scientific reproduction and replication remain unevaluated.",
        "release": runtime(),
        "configuration": {field.name: getattr(corpus, field.name) for field in fields(corpus) if field.name != "root"},
        "document_diagnostics": documents,
        "stages": stages,
        "dossier_language": language,
        "profile": "M0",
        "status": "partial" if errors or partial_tables or not findings or any(
            f["verdict"] == Verdict.UNKNOWN.value for f in findings
        ) else "complete_for_supported_claims",
        "findings": findings,
        "claim_coverage": {
            "detected": extracted_count, "included": len(findings),
            "outside_adjudication_budget": extracted_count - len(findings),
        },
        "inventory": sources,
        "reported_results": reported_results,
        "forensic_checks": forensic,
        "validation_by_level": {
            "A": {"documentary_checks": len(forensic)},
            "B": {"published_arithmetic_executed": stages["arithmetic_executed"],
                  "descriptive_arithmetic_executed": stages["descriptive_arithmetic_executed"]},
            "C": {"operator_attested_aggregate_recalculations": sum(
                finding["level"] == "aggregate recalculation" for finding in findings)},
            "D": {"status": "not_established", "partial_primary_recalculations": sum(
                finding.get("evidence_level") == "primary_observation_recalculation" for finding in findings)},
            "E": {"status": "not_assessed"},
        },
        "scientific_reproduction": {"status": "not_assessed", "reason": "No full study protocol and analysis execution was established.",
                                    "level_A_claim_procedures": stages["level_A_claim_procedures"]},
        "errors": errors,
        "scope": "Supported English quantitative prose and locally auditable descriptive calculations.",
        "code_execution": "not run",
        "code_inspection": code_diagnostics,
        "api_cost_usd": 0,
    }
    if investigate:
        report["semantic_data_catalog"] = catalog
        report["investigation"] = _investigation_summary(findings, arithmetic, research_traces, stages, forensic)
        stages["scientific_investigation"] = report["investigation"]["funnel"]
    if contextual:
        report["ai_first"] = {
            "contextual_tasks": contextual_tasks,
            "contextual_budget_omitted": max(0, sum(claim.operation in UNRESOLVED for claim, _ in prose_claims) - len(contextual_tasks)),
            "evidence_levels": {
                "A_independent_full_reproduction": 0,
                "A_independent_claim_procedures": stages["level_A_claim_procedures"],
                "B_published_recalculations": stages["arithmetic_executed"],
                "C_documentary_checks": len(forensic),
                "D_reported_contradictions": sum(finding["verdict"] == "Contradicted" for finding in findings)
                                             + sum(check["status"] == "inconsistent" for check in arithmetic),
                "E_abstentions": sum(finding["verdict"] == "Cannot be assessed" for finding in findings),
            },
            **(investigator.report() if investigator else {"mode": "deterministic_contextual", "calls": 0,
                                                          "used_capabilities": [], "candidate_claims_admitted": 0}),
        }
    digest = report_hash(report)
    dossier = build_dossier(findings, pdf_files, errors, digest, forensic, language, title=title, coverage=stages,
                            arithmetic=arithmetic, opportunities=opportunities, shapes=scientific_shapes,
                            execution_profile=report["execution_profile"])
    if investigator:
        investigator.review(dossier, corpus, metadata, language, findings)
        report["ai_first"].update(investigator.report())
        digest = report_hash(report)
        old_fingerprint = dossier["ejecucion_id"].rsplit("-", 1)[0]
        dossier["ejecucion_id"] = dossier["articulo"]["id"] = f"{old_fingerprint}-{digest[:16]}"
    if options.requested != "M0":
        telemetry = True
    result = dict(report, canonical_sha256=digest, dossier=dossier)
    if investigator:
        result["model_usage"] = investigator.usage()
    if telemetry and options.requested != "M0":
        result["hybrid_usage"] = {"retrieval_seconds": study.retrieval_seconds, "embedding_batches": study.encoder_batches,
                                  "llm_requests": study.llm_calls, "embedding_cache": study.cache_counts,
                                  "generation_wall_seconds": study.generation_seconds,
                                  "models": {name: {
                                      metric: value - initial[name].get(metric, 0) if isinstance(value, (int, float)) else value
                                      for metric, value in adapter.metrics.items()
                                  } for name, adapter in meters.items()}}
    if telemetry:
        result["stage_wall_seconds"] = {
            "document": documentary_end - indexing_end, "table_ingestion": indexing_end - started,
            "profile_and_planning": profiling_end - documentary_end,
            "adjudication": adjudication_end - profiling_end, "inventory_and_dossier": perf_counter() - adjudication_end,
        }
        if investigate:
            result["stage_wall_seconds"]["deterministic_document_research"] = research_seconds
        if investigator:
            for attempt in result["model_usage"]["attempts"]:
                phase = f"inference_{attempt['capability']}"
                timings = result["stage_wall_seconds"]
                timings[phase] = timings.get(phase, 0.0) + attempt["seconds"]
    return result


def _claim_type(claim, family):
    if re.search(r"\b(?:causal|caused by|causal effect)\b", claim.text, re.I):
        return "causal"
    return {"prediction": "predictive", "diagnostic": "diagnostic", "group_comparison": "comparative",
            "inference": "statistical", "association": "statistical", "survival": "statistical",
            "counts": "descriptive", "descriptive": "descriptive"}.get(family, "other")


def _investigation_summary(findings, arithmetic, traces, stages, forensic):
    checks = {entry["claim_id"]: entry for entry in arithmetic}
    causes = Counter()
    per_claim = []
    for finding in findings:
        claim = finding["claim"]
        identifier = claim.get("claim_id")
        entry = checks.get(identifier)
        trace = traces.get(identifier)
        reason = (entry or finding)["reason"]
        original_code = finding.get("abstention", {}).get("code")
        if finding["calculation"]:
            disposition = ("primary_recalculation" if finding.get("evidence_level") == "primary_observation_recalculation"
                           else "aggregate_recalculation")
            cause = None
        elif entry and entry["calculation"]:
            disposition, cause = "published_level_B", "independent_reproduction_not_established"
        else:
            disposition = "evidence_insufficient"
            context = finding.get("contextual_task")
            cause = (context["state"] if context else "method_unsupported" if claim.get("operation") == "reported_p"
                     else _investigation_cause(trace, reason, original_code))
        if cause:
            causes[cause] += 1
        per_claim.append({"claim_id": identifier, "citation": claim["evidence"], "claim_type": finding.get("claim_type", "descriptive"),
                          "method": claim.get("operation"), "disposition": disposition,
                          "cause": cause, "detail": reason, "document_research": trace})

    scans = [search for trace in traces.values() for search in trace["searches"]]
    return {"claims": per_claim, "abstention_causes": dict(causes),
            "scientific_scope": {"A": "primary data with a justified method, limited to the operation checked",
                                 "B": "recalculation of published results", "C": "documentary or descriptive consistency",
                                 "D": "potential anomaly requiring investigation", "E": "insufficient evidence"},
            "funnel": {"detected": stages["claims_detected"], "included": len(findings),
                       "table_regions_indexed": stages["table_regions_indexed"],
                       "partial_regions": stages["table_regions_partial_or_unindexed"],
                       "methods_supported": sum(bool(item.get("method_family")) for item in findings),
                       "claimed_aggregate_routes": len(arithmetic),
                       "actionable_documentary_routes": sum(entry["candidate_definitions"] > 0 for entry in traces.values()),
                       "document_searches": len(scans),
                       "deterministic_document_searches": sum(item.get("origin") == "deterministic_document_retrieval" for item in scans),
                       "document_searches_with_verified_evidence": sum(bool(item["new_verified_definitions"]) for item in scans),
                       "documented_bindings": sum(trace["new_bindings"] for trace in traces.values()),
                       "deterministic_recoveries": sum(trace["deterministic_recovery"] for trace in traces.values()),
                       "published_recalculations": sum(bool(entry["calculation"]) for entry in arithmetic),
                       "primary_recalculations": sum(item["disposition"] == "primary_recalculation" for item in per_claim),
                       "level_A_claim_procedures": stages.get("level_A_claim_procedures", 0),
                       "independent_full_reproductions": 0,
                       "documentary_anomalies": sum(row["state"] == "inconsistent" for row in forensic)}}


def _investigation_cause(trace, reason, legacy):
    text = reason.casefold()
    if trace and trace["reason"] == "NO_LOCAL_TABLE":
        return "evidence_absent_locally"
    if trace and trace["reason"] == "INDEXED_SOURCE_UNAVAILABLE":
        return "partial_or_unreadable_format"
    if legacy == "method_unsupported" or (trace and trace["reason"] == "METHOD_UNAVAILABLE_FOR_COUNT_DISCOVERY"):
        return "method_unsupported"
    if "several complete sources" in text:
        return "scientific_authorization_withheld"
    if "unit" in text:
        return "unit_incompatible"
    if "provenance" in text or (trace and trace["reason"] == "PROVENANCE_UNDOCUMENTED_OR_CONFLICTING"):
        return "provenance_insufficient"
    if ("population" in text and "operand roles are missing" not in text) or "group" in text:
        return "population_ambiguous_or_unmatched"
    if legacy in {"resource_or_index_coverage", "source_unavailable"} or "complete data" in text:
        return "partial_or_unreadable_format"
    if trace:
        outcome = trace["reason"]
        if outcome == "NO_NEW_ADMISSIBLE_EVIDENCE":
            return "documentary_evidence_not_recovered"
        if outcome == "NO_ACTIONABLE_LOCAL_CANDIDATE":
            return "role_unidentified"
        if outcome == "SOURCE_REVALIDATION_FAILED" or "changed" in text:
            return "scientific_authorization_withheld"
        if outcome == "STUDY_RESEARCH_BUDGET" or outcome == "RESEARCH_INDEX_BUDGET":
            return "investigation_budget"
        if trace["searches"]:
            return "router_requirements_unmet"
    return {"data_unavailable": "evidence_absent_locally", "irrelevant_evidence": "documentary_evidence_not_recovered",
            "unknown_provenance": "provenance_insufficient", "circular_source": "provenance_insufficient",
            "incompatible_or_unknown_unit": "unit_incompatible",
            "ambiguous_population_or_scope": "population_ambiguous_or_unmatched"}.get(legacy, "scientific_authorization_withheld")


def _link_descriptive(arithmetic, opportunities):
    def coordinates(items):
        return frozenset((item["path"], item["locator"], item["sha256"]) for item in items)

    results = {coordinates(row["operands"]): {"opportunity_id": entry["id"], "group": row["group"],
                                             "group_locations": row["group_locations"]}
               for entry in opportunities for row in entry["results"]}
    for check in arithmetic:
        if (check["calculation"] and check["route"]["method_id"] in {"published_proportion", "published_percentage"}
                and (result := results.get(coordinates(check["operands"])))):
            check["linked_descriptive_results"] = result
    return arithmetic


def report_hash(report):
    excluded = {"canonical_sha256", "dossier", "hybrid_usage", "stage_wall_seconds", "resource_usage", "model_usage"}
    canonical = json.dumps({key: value for key, value in report.items() if key not in excluded}, sort_keys=True,
                           ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()



def _abstention(reason: str) -> dict:
    text = reason.casefold()
    categories = (
        (("budget", "coverage is partial", "partially indexed"), "resource_or_index_coverage", "Provide a complete, bounded extract with original provenance and coordinates."),
        (("changed", "unreadable", "could not be audited"), "source_unavailable", "Provide accessible copies and a persistent source identifier."),
        (("circular", "derived provenance"), "circular_source", "Provide primary observations with provenance independent of the reported summary."),
        (("provenance", "independently supplied"), "unknown_provenance", "Identify which source holds the original observations and how they were collected."),
        (("unit",), "incompatible_or_unknown_unit", "Specify operand and result units and any transformations."),
        (("population", "group", "scope"), "ambiguous_population_or_scope", "Identify the eligible cohort, groups, exclusions and denominator."),
        (("no tabular data",), "data_unavailable", "Provide the underlying observation or aggregate table."),
        (("no indexed table",), "irrelevant_evidence", "Identify the table and column corresponding to the claimed variable."),
        (("does not establish a supported",), "method_unsupported", "Identify the exact statistic, design and analysis convention."),
        (("parameters", "comparison operator"), "insufficient_parameters", "State the test, hypothesis, sidedness and required parameters."),
        (("formula", "condition", "requires", "constant", "boundary", "operand", "invalid"), "statistical_or_operand_condition",
         "Provide valid literal operands and document test assumptions."),
    )
    for needles, code, action in categories:
        if any(needle in text for needle in needles):
            return {"code": code, "reason": reason, "action": action}
    return {"code": "unresolved_binding", "reason": reason, "action": "Confirm the source, method and scientific scope."}
