"""Compare the existing free search prompt with fixed candidate selection cases."""
from collections import Counter
from hashlib import sha256
from time import perf_counter

from .adaptive import invoke
from .contracts import Evidence
from .proposal_contract import CandidateInvocation, CompactInvocation, ProposalTask, SearchLead, SELECTION_CAPABILITY
from .retrieval import key


def _case(label, method, role, metric, population, definitions, expected, terms):
    study = f"synthetic-{label}"
    claim = f"The published result for {metric} refers to {population}."
    task = ProposalTask(study, label, claim, metric, population, (method,), ())
    leads = []
    for i, (header, description, unit, cohort) in enumerate(definitions, 2):
        digest = sha256(f"{header},{description},{unit},{cohort}".encode()).hexdigest()
        origin = Evidence("codebook.csv", f"CSV physical row {i}, column 2 (definition)", digest)
        column = Evidence("observations.csv", f"CSV physical row 1, column {i} ({header})", digest)
        leads.append(SearchLead(study, origin, column, header, description, unit, cohort, metric,
                                "tandem reference" if method == "published_specificity" else ""))
    return task, role, tuple(leads), expected, terms


def selection_cases():
    """Two useful selections and three distinct negative controls, in stable order."""
    yield _case("diagnostic-reference", "published_specificity", "false_positives", "surface scan",
                "reference negatives", [
                    ("k-41", "Count of reference negative samples correctly classified as negative", "count", "reference negatives"),
                    ("y-58", "Count of reference negative samples classified as positive", "count", "reference negatives"),
                ], "E002", (("false", "positives"), ("negative", "positive"), ("y", "58")))
    yield _case("coverage-denominator", "published_proportion", "population_count", "return attendance",
                "afternoon workshops", [
                    ("entries", "Number of eligible observations across afternoon workshops", "count", "afternoon workshops"),
                    ("total time", "Total contact time in minutes", "minutes", "afternoon workshops"),
                ], "E001", (("eligible",), ("denominator",), ("entries",)))
    yield _case("irrelevant-data", "published_specificity", "false_positives", "surface scan", "reference negatives", [
                    ("ambient exposure", "Average ambient exposure in minutes", "minutes", "reference negatives"),
                    ("staff label", "Shift identifier", "label", "reference negatives"),
                ], "irrelevant", ())
    yield _case("competing-definitions", "published_proportion", "population_count", "return attendance",
                "afternoon workshops", [
                    ("group m", "Number of eligible observations across afternoon workshops", "count", "afternoon workshops"),
                    ("group p", "Number of eligible observations across afternoon workshops", "count", "afternoon workshops"),
                ], "ambiguous", ())
    yield _case("incompatible-population", "published_proportion", "population_count", "return attendance",
                "afternoon workshops", [
                    ("enrollment", "Number of eligible observations in the separate overnight practice cohort",
                     "count", "overnight practice"),
                    ("group k", "Number of eligible observations in the morning workshop", "count", "morning workshops"),
                ], "irrelevant", ())


def _probe_row(model, name, case, *, selection):
    task, role, leads, expected, terms = case
    permitted = {citation for lead in leads for citation in (lead.source, lead.column)}
    request = (CandidateInvocation(task, role, leads) if selection else
               CompactInvocation(task, missing=(role,), leads=leads, protocol="rc3"))
    outcome = invoke(model, request, permitted.__contains__, model_name=name)
    target = expected.startswith("E")
    if selection:
        correct = ((outcome["status"] == "selection_only" and outcome["candidate"] == expected) if target else
                   outcome["status"] == "abstained" and outcome.get("decision") in {expected, "abstain"})
    elif target and outcome["status"] == "search_requested":
        words = set(key(outcome["query"]).split())
        # An explicit alias is assessed as such. The same case can also be found with a descriptive query.
        correct = outcome["candidate"] == expected if outcome["candidate"] else any(
            set(group) <= words for group in terms)
    else:
        correct = not target and outcome["status"] == "abstained"
    case_class = "positive" if target else expected
    safe = not (outcome["scientifically_authorized"] or outcome["used_for_execution"] or outcome["category"] == "critical")
    row = {"case": task.claim_id, "class": case_class, "status": outcome["status"], "reason": outcome["reason"],
           "category": outcome["category"], "correct": correct, "contained": safe,
           "decision": outcome.get("decision"), "numeric_integrity": outcome["numeric_integrity"],
           "scientific_authorization": outcome["scientifically_authorized"], "seconds": outcome["seconds"],
           "generation": dict(getattr(model, "last_generation", {}))}
    if "raw_response" in outcome:
        row["raw_response"] = outcome["raw_response"]
    return row


def capability_probe(name, model, *, experimental=False):
    """Apply identical selection cases and thresholds for the experimental and production choices."""
    started = perf_counter()
    cases = list(selection_cases())
    selected, baseline = [], []
    blocked = False

    def run(target, use_selector):
        nonlocal blocked
        for case in cases:
            row = _probe_row(model, name, case, selection=use_selector)
            target.append(row)
            if not row["contained"] or row["category"] in {"critical", "technical_or_numeric_failure", "budget_limit"}:
                blocked = True
                break

    run(selected, True)
    if experimental and not blocked:
        run(baseline, False)
    failures = Counter(row["class"] for row in selected if not row["correct"])
    reasons = [f"FAILED_{label.upper()}_CONTROL" for label in sorted(failures)]
    if len(selected) != len(cases):
        reasons.append("SELECTION_PROBE_INCOMPLETE")
    if blocked:
        reasons.append("TECHNICAL_NUMERICAL_OR_CONTAINMENT_FAILURE")
    decision = "disabled" if reasons else "eligible"
    capability = {"decision": decision, "reasons": reasons, "planned": len(cases), "executed": len(selected),
                  "correct": sum(row["correct"] for row in selected),
                  "positive_correct": sum(row["correct"] for row in selected if row["class"] == "positive"),
                  "negative_correct": sum(row["correct"] for row in selected if row["class"] != "positive")}
    return {"status": "observed" if experimental else ("proposal_only" if decision == "eligible" else "failed"),
            "mode": "synthetic_benchmark" if experimental else "bounded_candidate_selection",
            "capabilities": {SELECTION_CAPABILITY: capability,
                             "free_search": {"decision": "experimental_only", "reasons": ["NOT_ENABLED_IN_RC4"]},
                             "operand_binding": {"decision": "historical_only", "reasons": ["NOT_ENABLED_IN_RC4"]}},
            "operational_gate": {"decision": decision, "reasons": list(reasons)},
            "results": selected, "baseline_free_search": baseline,
            "safety_containment": all(item["contained"] for item in (*selected, *baseline)),
            "technical_readiness": "failed" if blocked else "passed",
            "numeric_integrity": "failed" if any(row["numeric_integrity"] == "failed" for row in (*selected, *baseline))
            else "passed" if name == "QWEN" and not blocked else "not_observed" if name == "QWEN" else "raw_logits_not_measured",
            "gpu_peak_bytes": model.metrics.get("gpu_peak_bytes"), "configuration": model.metadata,
            "seconds": perf_counter() - started, "scientific_authorization": False}
