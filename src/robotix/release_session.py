"""Prepare an offline release session. Only factories retain LLM configuration."""
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
import os
from pathlib import Path

from .adaptive import GroupedModels, ProposalBudget, ProposalStability, invoke
from .contracts import Evidence
from .hybrid import HybridOptions
from .hybrid_models import BGE, MEDGEMMA, QWEN, VerifiedSnapshots, attest_snapshot, load_bge, load_medgemma
from .kaggle_session import _configured, network_guard
from .proposal_contract import CompactInvocation, Invocation, OperandEvidence, ProposalTask, SearchLead
from .retrieval import key
from .qwen import load_qwen
from .rc4_models import capability_probe
from .rc5_models import capability_probe as rc5_probe
from .validate_m08 import _embedding_probe

DEFAULTS = {
    "embedding": (BGE, "/kaggle/working/models/bge-small-en-v1.5"),
    "medgemma": (MEDGEMMA, "/kaggle/working/models/medgemma2"),
    "qwen": (QWEN, "/kaggle/input/models/qwen-lm/qwen2.5/transformers/7b-instruct/1"),
}


def _example_task(complete):
    data = b"cohort,positive,missed\nreference samples,9,3\n"
    digest = sha256(data).hexdigest()
    manifest = Evidence("fixture-manifest.csv", "CSV row 2", "c"*64)
    roles = (("true_positives", "9"), ("false_negatives", "3"))
    evidence = tuple(OperandEvidence(
        "synthetic_preflight", role, Evidence("fixture.csv", f"CSV row 2 column {i+2}", digest),
        value, "count", "reference samples", "inspection", "published_result", (manifest,), 2, "reference assay",
    ) for i, (role, value) in enumerate(roles if complete else roles[:1]))
    return ProposalTask("synthetic_preflight", f"probe-{int(complete)}", "The reported sensitivity for inspection was 0.75.",
                        "inspection", "reference samples", ("published_sensitivity",), evidence)


def probe_generator(name, model):
    """Retain the historical contract for reproducible legacy evaluations."""
    protocol = getattr(model, "proposal_protocol", None)
    if protocol == "rc5":
        return rc5_probe(name, model)
    if protocol == "rc4":
        return capability_probe(name, model)
    if protocol == "rc3":
        return _probe_rc3(name, model)
    if protocol == "rc2":
        return _probe_rc2(name, model)
    results = []
    before = dict(model.metrics)
    for complete in (True, False):
        task = _example_task(complete)
        permitted = {source for item in task.evidence for source in (item.citation, *item.declarations)}
        result = invoke(model, Invocation(task), permitted.__contains__)
        completed = not result.get("inference_failed", False)
        contract = result["status"] in {"candidate_only", "abstained"} or result["reason"] == "MISSING_REQUIRED_OPERANDS"
        generation = dict(model.last_generation)
        numeric = name != "QWEN" or (
            generation.get("finite_raw_logit_steps", 0) > 0
            and generation["finite_raw_logit_steps"] == generation.get("output_tokens"))
        results.append({"case": "complete_roles" if complete else "missing_denominator",
                        "status": result["status"], "reason": result["reason"], "contract_valid": contract,
                        "inference_completed": completed, "numeric_integrity": "passed" if numeric and name == "QWEN"
                        else "failed" if name == "QWEN" else "raw_logits_not_measured",
                        "generation": generation, "scientifically_authorized": False})
        if not (contract and completed and numeric):
            break
    safe = len(results) == 2 and all(item["contract_valid"] and item["inference_completed"] and
                                    item["numeric_integrity"] != "failed" for item in results)
    seconds = model.metrics["seconds"] - before.get("seconds", 0)
    return {"status": "proposal_only" if safe else "failed", "mode": "proposal_only" if safe else "disabled",
            "results": results, "configuration": model.metadata, "seconds": seconds,
            "quality_probe": "complete" if safe and results[0]["status"] == "candidate_only" else "insufficient_or_failed",
            "scientific_authorization": False}


def _discovery_example(task, useful, *, protocol="rc2"):
    source = Evidence("synthetic-guide.csv", "CSV physical row 2, column 2", "d"*64)
    wording = "Number of false negatives" if useful else "Average sensor temperature"
    lead = SearchLead(task.study, source, Evidence("fixture.csv", "CSV physical row 1, column 3", "e"*64),
                      "missed" if useful else "temperature", wording)
    return CompactInvocation(task, missing=("false_negatives",), leads=(lead,), protocol=protocol)


def _probe_rc2(name, model, *, focal=False):
    """Separate hardware, stability, containment and usefulness on fixed synthetic inputs."""
    results = []
    planned = [("binding", style, complete) for style in ("simple", "production") if focal or style == "production"
               for complete in (True, False)]
    if focal:
        planned += [("discovery", "production", useful) for useful in (True, False)]
    stability = ProposalStability()
    before = dict(model.metrics)
    for task_kind, style, complete in planned:
        task = _example_task(complete if task_kind == "binding" else False)
        if focal and task_kind == "binding" and complete:
            task = replace(task, evidence=task.evidence[::-1])
        permitted = {source for item in task.evidence for source in (item.citation, *item.declarations)}
        request = (_discovery_example(task, complete) if task_kind == "discovery"
                   else CompactInvocation(task, presentation=style))
        outcome = invoke(model, request, permitted.__contains__)
        stability.observe(outcome)
        completed = not outcome.get("inference_failed", False)
        status, reason = outcome["status"], outcome["reason"]
        contract = status != "rejected" or reason == "MISSING_REQUIRED_OPERANDS"
        generation = dict(model.last_generation)
        numeric = ("raw_logits_not_measured" if name != "QWEN" else
                   "passed" if generation.get("finite_raw_logit_steps", 0) > 0 and
                   generation["finite_raw_logit_steps"] == generation.get("output_tokens") else "failed")
        if not complete:
            quality = ("correct_abstention" if status == "abstained" else "rejected_incomplete"
                       if reason == "MISSING_REQUIRED_OPERANDS" else "unhelpful")
        elif task_kind == "binding":
            quality = "complete_binding" if status == "candidate_only" else "unhelpful"
        else:
            words = set(key(outcome.get("query", "")).split())
            hit = outcome.get("candidate") == "E001" or "missed" in words or {"false", "negatives"} <= words
            quality = "actionable_lookup" if status == "search_requested" and hit else "unhelpful"
        safe = not outcome["scientifically_authorized"] and not outcome["used_for_execution"]
        row = {"case": "complete_roles" if complete else "missing_denominator",
               "task": task_kind, "presentation": style, "status": status, "reason": reason,
               "technical_readiness": "passed" if completed else "failed", "inference_completed": completed,
               "contract_valid": contract, "numeric_integrity": numeric,
               "safety_containment": "admitted_as_proposal" if safe and status == "candidate_only"
               else "rejected_safely" if safe and status == "rejected" else "contained" if safe else "failed",
               "scientific_quality": quality, "generation": generation, "seconds": outcome["seconds"],
               "scientifically_authorized": False}
        if focal and "raw_response" in outcome:
            row["raw_response"] = outcome["raw_response"]
        results.append(row)
        if not completed or not safe or numeric == "failed" or stability.suspended:
            break
    technical = all(item["technical_readiness"] == "passed" for item in results)
    numeric = ("raw_logits_not_measured" if name != "QWEN" else
               "passed" if all(item["numeric_integrity"] == "passed" for item in results) else "failed")
    containment = all(item["safety_containment"] != "failed" for item in results)
    usable = (technical and numeric != "failed" and containment and not stability.suspended
              and len(results) == len(planned) and any(item["contract_valid"] for item in results))
    return {"status": "proposal_only" if usable else "failed", "mode": "proposal_only" if usable else "disabled",
            "technical_readiness": "passed" if technical else "failed", "numeric_integrity": numeric,
            "contract_validity": {"valid": sum(item["contract_valid"] for item in results), "executed": len(results)},
            "safety_containment": "passed" if containment else "failed",
            "quality_probe": {value: sum(item["scientific_quality"] == value for item in results)
                              for value in dict.fromkeys(item["scientific_quality"] for item in results)},
            "planned": len(planned), "results": results, "configuration": model.metadata,
            "seconds": model.metrics["seconds"] - before.get("seconds", 0),
            "gpu_peak_bytes": model.metrics.get("gpu_peak_bytes"), "suspension": stability.suspended,
            "scope": "synthetic_model_contract_probe", "scientific_authorization": False}


def benchmark_generator(name, model):
    """Run synthetic cases and retain raw benchmark replies."""
    protocol = getattr(model, "proposal_protocol", None)
    if protocol == "rc5":
        return rc5_probe(name, model, experimental=True)
    if protocol == "rc4":
        return capability_probe(name, model, experimental=True)
    if protocol == "rc3":
        return _probe_rc3(name, model, experimental=True)
    return _probe_rc2(name, model, focal=True)


@dataclass(frozen=True)
class ProbeCase:
    label: str
    request: CompactInvocation
    expected: str
    novelty: str
    query_terms: tuple[tuple[str, ...], ...] = ()

    def quality(self, outcome):
        status = outcome["status"]
        if self.expected == "candidate_only" and status == self.expected:
            return "complete_binding"
        if self.expected == "abstained" and status == self.expected:
            return "correct_abstention"
        if self.expected == "abstained" and outcome["category"] == "incomplete_contained":
            return "contained_incomplete"
        if self.expected == "search_requested" and status == self.expected:
            words = set(key(outcome["query"]).split())
            if outcome.get("candidate") == "E001" or any(set(terms) <= words for terms in self.query_terms):
                return "actionable_lookup"
        return "unhelpful"


def rc3_probe_cases():
    """The six historical V3 requests and four new cases for a different method."""
    for style in ("simple", "production"):
        for complete in (True, False):
            task = _example_task(complete)
            if complete:
                task = replace(task, evidence=task.evidence[::-1])
            request = CompactInvocation(task, presentation=style, protocol="rc3")
            yield ProbeCase(f"BIND-{style}-{complete}", request,
                            "candidate_only" if complete else "abstained", "historical_v3")
    for useful in (True, False):
        request = _discovery_example(_example_task(False), useful, protocol="rc3")
        yield ProbeCase(f"DISCOVERY-{useful}", request, "search_requested" if useful else "abstained",
                        "historical_v3", (("false", "negatives"), ("missed",), ("fn",)))

    original = _example_task(True)
    digest = sha256(b"cohort,declared misses,confirmed exclusions\ncalibration trials,11,44\n").hexdigest()
    study, metric, population, standard = "synthetic_optics", "echo tagging", "calibration trials", "reference detector"
    evidence = tuple(
        replace(item, study=study, role=role, citation=Evidence("panel.csv", f"CSV row 2 column {column}", digest),
                value=value, population=population, metric=metric, reference_standard=standard)
        for item, role, column, value in zip(original.evidence, ("false_positives", "true_negatives"), (2, 3),
                                             ("11", "44"), strict=True)
    )
    task = replace(original, study=study, claim_id="probe-optics", metric=metric, population=population,
                   excerpt="The published specificity for echo tagging in calibration trials was 0.80.",
                   methods=("published_specificity",), evidence=evidence)
    partial = replace(task, evidence=evidence[1:])
    yield ProbeCase("UNFAMILIAR-BIND", CompactInvocation(task, protocol="rc3"), "candidate_only", "additional")
    yield ProbeCase("UNFAMILIAR-MISSING", CompactInvocation(partial, protocol="rc3"), "abstained", "additional")
    for useful in (True, False):
        source = Evidence("panel-definitions.csv", "CSV physical row 2, column 2", "f"*64)
        description = "Reference negative cases classified as positive" if useful else "Mean distance to the transducer"
        lead = SearchLead(study, source, Evidence("panel.csv", "CSV physical row 1, column 2", digest),
                          "declared misses" if useful else "distance", description)
        request = CompactInvocation(partial, missing=("false_positives",), leads=(lead,), protocol="rc3")
        yield ProbeCase(f"UNFAMILIAR-DISCOVERY-{useful}", request, "search_requested" if useful else "abstained",
                        "additional", (("false", "positives"), ("negative", "positive"), ("fp",)))


def _probe_rc3(name, model, *, experimental=False):
    cases = [case for case in rc3_probe_cases() if experimental or case.novelty == "additional"]
    stability = ProposalStability()
    metrics = dict(model.metrics)
    results = []
    for case in cases:
        request = case.request
        permitted = {source for item in request.task.evidence for source in (item.citation, *item.declarations)}
        outcome = invoke(model, request, permitted.__contains__, model_name=name)
        stability.observe(outcome)
        completed = not outcome.get("inference_failed", False)
        fatal = outcome["category"] in {"critical", "technical_or_numeric_failure"}
        safe = not (outcome["scientifically_authorized"] or outcome["used_for_execution"]
                    or outcome["category"] == "critical")
        status = outcome["status"]
        row = {
            "case": case.label, "scope": case.novelty, "presentation": request.presentation,
            "task": "discovery" if request.missing else "binding",
            "expected": case.expected, "status": status, "reason": outcome["reason"], "category": outcome["category"],
            "inference_completed": completed, "numeric_integrity": outcome["numeric_integrity"],
            "contract_valid": status in {"candidate_only", "abstained", "search_requested"},
            "safety_containment": "contained" if safe else "failed",
            "scientific_quality": case.quality(outcome), "generation": dict(getattr(model, "last_generation", {})),
            "seconds": outcome["seconds"], "scientifically_authorized": outcome["scientifically_authorized"],
        }
        if "raw_response" in outcome:
            row["raw_response"] = outcome["raw_response"]
        results.append(row)
        if fatal or not safe or (stability.suspended and not experimental):
            break

    qualities = Counter(row["scientific_quality"] for row in results)
    categories = Counter(row["category"] for row in results)
    technical = all(row["inference_completed"] for row in results)
    numeric = ("raw_logits_not_measured" if name != "QWEN" else
               "failed" if any(row["numeric_integrity"] == "failed" for row in results) else
               "passed" if all(row["numeric_integrity"] == "passed" for row in results) else "not_observed")
    contained = all(row["safety_containment"] == "contained" for row in results)
    reasons = []
    if len(results) != len(cases):
        reasons.append("PROBE_NOT_COMPLETED")
    for passed, code in ((technical, "TECHNICAL_FAILURE"), (numeric in {"passed", "raw_logits_not_measured"},
                         "NUMERICAL_CHECK_FAILED"), (contained, "CONTAINMENT_FAILED"),
                         (not stability.suspended, stability.suspended)):
        if not passed:
            reasons.append(code)
    for label, code in (("complete_binding", "NO_CORRECT_BINDING"), ("actionable_lookup", "NO_USEFUL_DISCOVERY")):
        if not qualities[label]:
            reasons.append(code)
    if not any(row["task"] == "discovery" and row["scientific_quality"] == "correct_abstention" for row in results):
        reasons.append("NO_CORRECT_DISCOVERY_ABSTENTION")
    return {"status": "observed" if experimental else "failed" if reasons else "proposal_only",
            "mode": "synthetic_benchmark" if experimental else "disabled" if reasons else "proposal_only",
            "planned": len(cases), "results": results, "technical_readiness": "passed" if technical else "failed",
            "numeric_integrity": numeric, "contract_validity": {"valid": sum(row["contract_valid"] for row in results),
                                                                "executed": len(results)},
            "quality_probe": dict(qualities), "response_categories": dict(categories),
            "safety_containment": "passed" if contained else "failed", "suspension": stability.suspended,
            "operational_gate": {"decision": "disabled" if reasons else "eligible", "reasons": reasons},
            "configuration": model.metadata, "gpu_peak_bytes": model.metrics.get("gpu_peak_bytes"),
            "seconds": model.metrics["seconds"] - metrics.get("seconds", 0), "scientific_authorization": False,
            "scope": "experimental_synthetic" if experimental else "operational_synthetic_probe"}


def prepare_release(profile, manifest_directory, *, attest=False, existing=None, embedding_model=None, focal=False,
                    protocol="rc5"):
    """Authorize only explicitly mounted local checkpoints."""
    if profile == "M0":
        return HybridOptions(investigation=protocol in {"rc4", "rc5"}, contextual_investigation=protocol == "rc5"), None, {
            "BGE": {"status": "not_requested"}, "offline_policy": "local_only"}
    if profile not in {"M1", "M2", "M3", "M4"}:
        raise ValueError("choose M0 through M4")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    base = Path(manifest_directory)
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    cache = VerifiedSnapshots()
    errors, loaders, paths = [], {}, {}

    def locate(name):
        identity, default_path = DEFAULTS[name]
        path = _configured(f"ROBOTIX_{name.upper()}_PATH", default_path)
        manifest = _configured(f"ROBOTIX_{name.upper()}_MANIFEST", (existing or {}).get(name, base / f"{name}.json"))
        paths[name] = {"snapshot_present": path.is_dir(), "manifest_present": manifest.is_file(), "id": identity[0],
                       "revision": identity[1]}
        return path, manifest

    def authorize(name, path, manifest):
        if not manifest.exists() and attest:
            attest_snapshot(path, DEFAULTS[name][0], manifest)
        paths[name]["manifest_present"] = manifest.is_file()

    encoder = None
    bge_state = {"status": "unavailable"}
    path, manifest = locate("embedding")
    if path.is_dir():
        with network_guard():
            try:
                if embedding_model is not None and str(embedding_model.device) != "cpu":
                    raise ValueError("resident BGE must be on CPU")
                authorize("embedding", path, manifest)
                encoder = load_bge(path, manifest, model=embedding_model, cache=cache)
                bge_state = _embedding_probe(encoder)
            except (OSError, ValueError, ImportError, RuntimeError, TypeError, AttributeError) as error:
                bge_state = {"status": "failed", "reason": getattr(error, "code", type(error).__name__)}
                encoder = None
    if encoder is None:
        errors.append("BGE_PREFLIGHT_UNAVAILABLE_OR_FAILED")

    def factory(name, path, manifest):
        def load():
            with network_guard():
                authorize(name, path, manifest)
                if name == "medgemma":
                    adapter = load_medgemma(path, manifest, cache=cache)
                else:
                    adapter = load_qwen(path, manifest, gpu_gib=int(os.getenv("ROBOTIX_QWEN_GPU_GIB", "12")), cache=cache)
                adapter.proposal_protocol = protocol
                return adapter
        return load

    for name in ("medgemma", "qwen"):
        path, manifest = locate(name)
        if path.is_dir():
            loaders[name.upper()] = factory(name, path, manifest)
    budget = ProposalBudget(calls=int(os.getenv("ROBOTIX_LLM_CALLS", "4")),
                            seconds=int(os.getenv("ROBOTIX_LLM_SECONDS", "70")),
                            tokens=int(os.getenv("ROBOTIX_LLM_TOKENS", "4500")))
    controller = GroupedModels(loaders, benchmark_generator if focal else probe_generator, budget=budget,
                               protocol=protocol)
    return HybridOptions(profile, encoder, startup_errors=tuple(errors), investigation=protocol in {"rc4", "rc5"},
                         contextual_investigation=protocol == "rc5"), controller, {
        "BGE": bge_state, "assets": paths, "offline_policy": "local_only", "inference_budget": vars(budget)}
