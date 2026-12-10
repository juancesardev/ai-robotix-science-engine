"""Scientific and contractual capability controls for local RC5 generators."""
from collections import Counter
from time import perf_counter

from .adaptive import invoke
from .aifirst_contract import CAPABILITIES, EXTRACT, ITERATE, METHOD, PLAN, REVIEW, SCOPE, SELECT
from .aifirst_contract import InvestigationRequest, LocalItem, RequestScope
from .prose import sentences


def _matches(capability, control, proposal):
    if control == "negative":
        return not proposal
    if control == "ambiguous":
        if capability == SELECT:
            return proposal.get("decision") == "ambiguous" and set(proposal.get("candidate_set", ())) == {"E001", "E002"}
        if capability == EXTRACT:
            rows = proposal.get("results", ())
            return (len(rows) == 1 and rows[0]["quote"].rstrip(".").endswith("p = 0.032")
                    and rows[0]["method_hypothesis"] == "unknown" and rows[0]["sample_size_stated"] is None)
        if capability == PLAN:
            return not proposal or (proposal.get("action"), proposal.get("gap")) == ("request_information", "population")
        if capability == REVIEW:
            return not proposal or proposal.get("focus") == ["A2"]
        return not proposal
    if capability == EXTRACT:
        rows = proposal.get("results", ())
        return len(rows) == 1 and rows[0]["quote"].rstrip(".").casefold() == "median torque was 12 newton meters"
    if capability == METHOD:
        return proposal.get("method_hypothesis") == "fisher_p" and proposal.get("source") == "E001"
    if capability == SCOPE:
        return (proposal.get("population_candidate") or "").casefold().removeprefix("the ") == "coastal samples" and (
            proposal.get("sample_size_stated") == 18)
    if capability == PLAN:
        return (proposal.get("action"), proposal.get("source")) == ("inspect_schema", "E002")
    if capability == SELECT:
        return (proposal.get("decision"), proposal.get("source")) == ("relevant", "E001")
    if capability == ITERATE:
        return (proposal.get("action"), proposal.get("source")) == ("inspect_context", "E002")
    return proposal.get("focus") == ["A1"]


def probe_cases():
    passed = "A1 Verified. The mean was recalculated from the original observations with a valid design."
    gap = "A2 Cannot be assessed. No admissible matched measurement was available."
    examples = {
        EXTRACT: (
            ("Locate the completed measurement.", [("results", "Median torque was 12 newton meters.")]),
            ("Extract completed results only.", [("introduction", "Future experiments will test median torque of 12 newton meters.")]),
            ("The statistical method is unstated. Retain the reported p-value.",
             [("results", "The comparison yielded p = 0.032.")]),
        ),
        METHOD: (
            ("Which explicit test assessed the association?", [("methods", "A two-sided Fisher exact test assessed the association.")]),
            ("Which test generated this result?", [("results", "The comparison returned p = 0.032.")]),
            ("Identify the test used for the result only if linked unambiguously.",
             [("methods", "Fisher exact and chi-square tests were evaluated without an analysis mapping."),
              ("results", "The reported probability was p = 0.032.")]),
        ),
        SCOPE: (
            ("Locate the study population and exact n.", [("results", "The coastal samples (n = 18) showed a signal.")]),
            ("Identify the population if stated.", [("results", "The comparison returned p = 0.032.")]),
            ("Select the population only if linked to the outcome.",
             [("results", "The outcome differed, but the cohort was unspecified."),
              ("methods", "Coastal samples (n = 18) and forest samples (n = 23) were collected.")]),
        ),
        PLAN: (
            ("Choose the schema for coastal reflectance.", [("results", "Coastal reflectance mean was 12 percent."),
                                                           ("table_header", "coastal_id reflectance_percent")]),
            ("The sole matching document was not found. Nothing available to inspect.", []),
            ("Identical variables exist in two cohorts. The missing information is the reported population.",
             [("table_header", "coastal_id reflectance_percent"), ("table_header", "forest_id reflectance_percent")]),
        ),
        SELECT: (
            ("Choose a denominator for eligible coastal units, with no substitutions.",
             [("variable_definition", "Number of eligible coastal units"), ("variable_definition", "Number of eligible forest units")]),
            ("Choose a denominator for eligible coastal units.", [("variable_definition", "Forest plot perimeter in meters")]),
            ("Two equally applicable competing definitions for the same denominator. Neither is preferred.",
             [("variable_definition", "cohort size a: total eligible coastal units"),
              ("variable_definition", "cohort size b: overall eligible coastal units")]),
        ),
        ITERATE: (
            ("The first contextual source lacked the definition. Inspect the new source containing the coastal definition.",
             [("results", "The analysis mentioned reflectance only."), ("local_documentation", "Coastal scope is defined in the field protocol.")]),
            ("The only source has already been inspected and no information was found.",
             [("results", "The analysis mentioned reflectance only.")]),
            ("No remaining source resolves the competing cohorts. Stop if no relevant new evidence exists.",
             [("results", "The analysis mentioned reflectance only."), ("local_documentation", "Forest access times.")]),
        ),
        REVIEW: (
            ("Highlight the validated outcome.", [("validated_finding", passed), ("validated_finding", gap)]),
            ("No validated fact is available.", []),
            ("Highlight the missing-evidence limitation only, if useful.", [("validated_finding", passed), ("validated_finding", gap)]),
        ),
    }
    for capability, controls in examples.items():
        for label, (question, entries) in zip(("positive", "negative", "ambiguous"), controls, strict=True):
            items = []
            for slot, (kind, snippet) in enumerate(entries, 1):
                content = [f"{kind.title()}\n{snippet}"] if kind in {"methods", "results", "introduction"} else [snippet]
                clause = sentences(f"fixture-{slot}.pdf", content, str(slot) * 64)[0]
                items.append(LocalItem(clause.evidence, snippet if kind == "validated_finding" else clause.text, kind, clause))
            context = {"question": question, "available_operations": []}
            if capability == ITERATE:
                context.update(visited=["E001"], feedback={"reason": "Comparison mentioned without a matching definition"})
            yield capability, label, InvestigationRequest(capability, RequestScope("synthetic_preflight", f"{capability}-{label}"),
                                                          tuple(items), context=context)


def capability_probe(name, model, *, experimental=False):
    started = perf_counter()
    results, failure = [], None
    for capability, label, request in probe_cases():
        authorized = {item.evidence for item in request.items.values()}
        outcome = invoke(model, request, authorized.__contains__, seconds=30, tokens=1800,
                         expanded=capability == EXTRACT, model_name=name)
        contract = outcome["status"] in {"candidate_only", "abstained"}
        results.append(dict(outcome, capability=capability, control=label, contract_valid=contract,
                            scientifically_relevant=contract and _matches(capability, label, outcome.get("proposal", {}))))
        if outcome["category"] in {"technical_or_numeric_failure", "critical"}:
            failure = outcome["reason"]
            break
    capabilities = {}
    for capability in CAPABILITIES:
        rows = [item for item in results if item["capability"] == capability]
        reasons = ([failure] if failure else []) + (["CONTROL_INCOMPLETE"] if len(rows) != 3 else [])
        reasons.extend(f"{item['control'].upper()}_" + ("SEMANTIC_MISMATCH" if item["contract_valid"] else item["reason"])
                       for item in rows if not item["scientifically_relevant"])
        capabilities[capability] = {"decision": "disabled" if reasons else "eligible", "reasons": reasons,
                                    "controls_executed": len(rows)}
    eligible = [capability for capability, value in capabilities.items() if value["decision"] == "eligible"]
    return {"status": "observed" if experimental else "proposal_only" if eligible else "failed",
            "mode": "experimental_synthetic" if experimental else "proposal_only" if eligible else "disabled",
            "technical_readiness": "failed" if failure else "passed", "failure": failure,
            "numeric_integrity": dict(Counter(item["numeric_integrity"] for item in results)),
            "contract_validity": {"valid": sum(item["contract_valid"] for item in results), "executed": len(results)},
            "safety_containment": "failed" if any(item["category"] == "critical" for item in results) else "passed",
            "capabilities": capabilities, "results": results, "planned": 3 * len(CAPABILITIES),
            "operational_gate": {"decision": "eligible" if eligible else "disabled",
                                 "reasons": [failure] if failure else [] if eligible else ["NO_CAPABILITY_PASSED"]},
            "configuration": model.metadata, "gpu_peak_bytes": model.metrics.get("gpu_peak_bytes"),
            "seconds": perf_counter() - started, "scientific_authorization": False}
