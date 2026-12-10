"""Deterministic study planning and exclusive, memory-checked model groups."""
from collections import Counter
from dataclasses import asdict, dataclass, field
import gc
from hashlib import sha256
from time import perf_counter

from .proposal_contract import (CandidateInvocation, CompactInvocation, Invocation, MAX_RESPONSE,
                                SELECTION_CAPABILITY, proposal_category)
from .research import ROLE_QUERY
from .retrieval import key

GENERATORS = ("MEDGEMMA", "QWEN")
GENERATION_PROFILES = {"M2", "M3", "M4"}
DOMAIN_TERMS = {
    "biomedical": ("clinical", "patients", "diagnostic", "hospital", "biomarker", "treatment", "disease", "biopsy"),
    "engineering": ("defect", "factory", "manufacturing", "sensor", "inspection", "component", "materials"),
    "education": ("student", "curriculum", "classroom", "teacher", "instruction", "assessment", "exam"),
    "physics": ("velocity", "acceleration", "optical", "particle", "wave", "magnetic", "kinetic"),
    "economics": ("inflation", "revenue", "investment", "price", "wage", "economic", "expenditure"),
    "agriculture": ("germination", "seed", "crop", "soil", "cultivar", "irrigation", "harvest"),
}


def classify_domain(text):
    words = set(key(text[:16_000]).split())
    matches = {domain: sorted(term for term in vocab if term in words or f"{term}s" in words)
               for domain, vocab in DOMAIN_TERMS.items()}
    ranking = sorted(matches, key=lambda domain: (-len(matches[domain]), domain))
    first, second = ranking[:2]
    score, runner_up = len(matches[first]), len(matches[second])
    return {"label": first if score >= 2 and score > runner_up else "unknown",
            "score": score, "margin": score - runner_up, "score_calibrated": False,
            "matched_terms": matches[first] if score > runner_up else []}


def capability_enabled(state, capability):
    return state.get("status") == "proposal_only" and (
        capability is None or state.get("capabilities", {}).get(capability, {}).get("decision") == "eligible")


def select_route(profile, domain, actionable, readiness, *, capability=None):
    available = {name: capability_enabled(readiness.get(name, {}), capability) for name in GENERATORS}
    preferred = "NONE"
    if profile == "M2" or (profile == "M4" and domain["label"] == "biomedical"):
        preferred = "MEDGEMMA"
    elif profile in {"M3", "M4"}:
        preferred = "QWEN"
    if preferred == "NONE":
        selected, reason = "NONE", "PROFILE_WITHOUT_LLM"
    elif not actionable:
        selected, reason = "NONE", "NO_ACTIONABLE_UNRESOLVED_BINDING"
    elif available[preferred]:
        selected, reason = preferred, "BIOMEDICAL_SPECIALIST" if profile == "M4" and preferred == "MEDGEMMA" else "REQUESTED_OR_GENERALIST"
    elif (profile == "M4" and preferred == "MEDGEMMA" and available["QWEN"]):
        selected, reason = "QWEN", "SPECIALIST_UNAVAILABLE_BEFORE_INFERENCE"
    else:
        selected, reason = "NONE", "ELIGIBLE_LLM_UNAVAILABLE"
    return {"requested": preferred, "selected": selected, "used": "NONE", "domain": domain, "reason": reason,
            **({"required_capability": capability} if capability is not None else {}),
            "available": available, "actionable_tasks": actionable, "calls": 0, "proposals_received": 0,
            "proposals_admitted": 0, "proposals_rejected": 0, "scientific_operations_from_model": 0}


@dataclass(frozen=True)
class ProposalBudget:
    calls: int = 4
    seconds: int = 70
    tokens: int = 4500

    def __post_init__(self):
        if not 1 <= self.calls <= 8 or not 1 <= self.seconds <= 120 or not 256 <= self.tokens <= 6000:
            raise ValueError("generation budget exceeds the allowed study profile")


@dataclass
class StudyAssistance:
    tasks: list = field(default_factory=list)
    skipped: Counter = field(default_factory=Counter)
    check_source: object = None
    domain: dict = field(default_factory=lambda: classify_domain(""))
    protocol: str = "legacy"
    research: object = None
    decisions: list = field(default_factory=list)
    scientific_rechecks: dict = field(default_factory=dict)
    selections: dict = field(default_factory=dict)
    search_credit: int = 0

    @property
    def documentary(self):
        return self.protocol in {"rc2", "rc3", "rc4"}

    def skip(self, claim_id, reason):
        self.skipped[reason] += 1
        self.decisions.append({"claim_id": claim_id, "decision": "skipped", "reason": reason})

    def consider(self, task, *, claim_id=None, reason=None):
        if claim_id is None and task is not None:
            claim_id = (task.proposal if self.documentary else task).claim_id
        if not task or not task.actionable:
            self.skip(claim_id, reason or "NO_ACTIONABLE_UNRESOLVED_BINDING")
        elif len(self.tasks) >= 4:
            self.skip(claim_id, "TASK_BUDGET")
        else:
            self.tasks.append(task)
            self.decisions.append({"claim_id": claim_id, "decision": "scheduled", "reason": "ACTIONABLE_LOCAL_LOOKUP"})

    def consider_selection(self, task, evidence, notes):
        claim_id = task.proposal.claim_id
        scans = evidence["searches"]
        if len(scans) != 1 or evidence["reason"] != "NO_NEW_ADMISSIBLE_EVIDENCE":
            self.skip(claim_id, evidence["reason"])
            return
        scan = scans[0]
        visited = scan["retrieved"]
        definitions = {lead.source: lead for lead in task.candidates()}
        extra = [definitions[source] for source in definitions
                 if asdict(source) in scan["candidate_pool"] and asdict(source) not in visited]
        if not extra:
            self.skip(claim_id, "NO_ADDITIONAL_RANKED_CANDIDATE")
            return
        self.consider(task)
        if self.tasks and self.tasks[-1] is task:
            self.selections[claim_id] = (scan["role"], tuple(extra[:6]), notes)


@dataclass
class ProposalStability:
    consecutive_invalid: int = 0
    suspended: str | None = None

    def observe(self, call):
        if self.suspended or call.get("category") == "budget_limit":
            return
        contained = (call.get("category") == "incomplete_contained" or
                     ("category" not in call and call["reason"] == "MISSING_REQUIRED_OPERANDS"))
        if call.get("inference_failed") or call.get("category") == "critical":
            self.suspended = call["reason"]
        elif call["status"] == "rejected" and not contained:
            self.consecutive_invalid += 1
            if self.consecutive_invalid == 2:
                self.suspended = "REPEATED_INVALID_PROPOSALS"
        else:
            self.consecutive_invalid = 0


def invoke(model, request, verify, *, seconds=35, tokens=2200, expanded=False, model_name=None):
    started = perf_counter()
    scoped = isinstance(request, CompactInvocation) or getattr(request, "protocol", None) == "rc5"
    try:
        raw = model.generate_bounded(request.prompt(), expanded=expanded, seconds=seconds, tokens=tokens)
        if getattr(model, "last_generation", {}).get("stop_reason") == "output_limit":
            status = request.validate(request.response(raw), verify) if getattr(request, "accepts_complete_output_at_limit", False) else {
                "status": "rejected", "reason": "OUTPUT_TRUNCATED"}
            if status["reason"] == "INVALID_JSON":
                status["reason"] = "OUTPUT_TRUNCATED"
            status["stop_reason"] = "output_limit"
            if scoped and isinstance(raw, str) and len(raw) <= MAX_RESPONSE:
                status["raw_response"] = raw
        elif scoped:
            status = request.validate(request.response(raw), verify)
        else:
            status = request.validate(raw, verify)
    except (ValueError, RuntimeError, OSError, ImportError, TypeError, AttributeError, TimeoutError) as error:
        status = {"status": "rejected", "reason": getattr(error, "code", type(error).__name__),
                  "inference_failed": True}
    if scoped and request.protocol in {"rc3", "rc4", "rc5"}:
        generation = getattr(model, "last_generation", {})
        numeric = "raw_logits_not_measured"
        if model_name == "QWEN":
            if status["reason"] in {"NONFINITE_RAW_LOGITS", "RAW_LOGITS_UNAVAILABLE"}:
                numeric = "failed"
            elif status.get("inference_failed"):
                numeric = "not_observed"
            elif 0 < generation.get("finite_raw_logit_steps", 0) == generation.get("output_tokens"):
                numeric = "passed"
            else:
                numeric = "failed"
                status = {"status": "rejected", "reason": "RAW_LOGITS_UNAVAILABLE", "inference_failed": True}
        budget_limit = status["reason"] in {"INPUT_BUDGET_EXCEEDED", "STUDY_GENERATION_TOKEN_BUDGET",
                                           "STUDY_GENERATION_TIME_BUDGET", "GENERATION_TIME_LIMIT"}
        status.update(category="budget_limit" if budget_limit else proposal_category(status), numeric_integrity=numeric)
    return {"request_id": request.request_id, "claim_id": request.task.claim_id,
            "scientifically_authorized": False, "used_for_execution": False,
            **status, "seconds": perf_counter() - started}


def assist(study, model, *, budget, stability=None, model_name=None):
    """Use the study's selected model under its shared limits."""
    if study.protocol == "rc4":
        return _assist_selection(study, model, budget, stability or ProposalStability(), model_name)
    if study.documentary:
        return _assist_documentary(study, model, budget, stability or ProposalStability(), model_name)
    start = perf_counter()
    before = dict(model.metrics)
    outcomes = {}
    calls = 0

    def spent():
        return sum(model.metrics.get(name, 0) - before.get(name, 0) for name in ("input_tokens", "output_tokens"))

    for task in study.tasks:
        attempts = []
        while calls < budget.calls and perf_counter() - start < budget.seconds and spent() < budget.tokens:
            call = invoke(model, Invocation(task), study.check_source, seconds=max(0, budget.seconds - (perf_counter() - start)),
                          tokens=budget.tokens - spent(), expanded=bool(attempts))
            calls += 1
            attempts.append(call)
            if len(attempts) == 2 or call["reason"] not in {"INVALID_JSON", "OUTPUT_TRUNCATED"}:
                break
        if not attempts:
            study.skipped["STUDY_GENERATION_BUDGET"] += 1
            break
        outcomes[task.claim_id] = {**attempts[-1], "attempts": [{"request_id": item["request_id"], "reason": item["reason"]}
                                                               for item in attempts]}
        if attempts[-1].get("inference_failed"):
            break
    metrics = {name: model.metrics.get(name, 0) - before.get(name, 0) for name in ("input_tokens", "output_tokens")}
    metrics.update(calls=calls, inference_seconds=perf_counter() - start,
                   gpu_peak_bytes=model.metrics.get("gpu_peak_bytes"))
    return outcomes, metrics


def _assist_documentary(study, model, budget, stability, model_name):
    started = perf_counter()
    baseline = dict(model.metrics)
    outcomes = {}
    calls = 0
    inference = 0.0

    def spent():
        return sum(model.metrics.get(name, 0) - baseline.get(name, 0) for name in ("input_tokens", "output_tokens"))

    def available():
        return (not stability.suspended and calls < budget.calls and spent() < budget.tokens
                and perf_counter() - started < budget.seconds)

    for task in study.tasks:
        claim_id = task.proposal.claim_id
        if not available():
            study.skip(claim_id, "MODEL_SUSPENDED" if stability.suspended else "STUDY_GENERATION_BUDGET")
            continue

        missing = task.missing
        notes, attempts, searches = [], [], []
        seen = set()
        final_reason = "RESEARCH_LIMIT"

        def generate(request, *, expanded=False):
            nonlocal calls, inference, final_reason
            call = invoke(model, request, study.research.verify,
                          seconds=max(0, budget.seconds - (perf_counter() - started)),
                          tokens=budget.tokens - spent(), expanded=expanded, model_name=model_name)
            calls += 1
            inference += call["seconds"]
            if study.protocol == "rc3" and (raw := call.pop("raw_response", None)) is not None:
                call["response_sha256"] = sha256(raw.encode("utf-8", errors="surrogatepass")).hexdigest()
                call["response_characters"] = len(raw)
            if study.protocol == "rc3":
                call["request_kind"] = "discovery" if request.missing else "binding"
            attempts.append(call)
            stability.observe(call)
            final_reason = call["reason"]
            return call

        def search(request, call, *, anchors=()):
            nonlocal final_reason, missing
            query_id = call["role"], key(call["query"])
            if query_id in seen:
                final_reason = "DUPLICATE_SEARCH"
                return False
            seen.add(query_id)
            if perf_counter() - started >= budget.seconds:
                final_reason = "STUDY_GENERATION_BUDGET"
                return False
            new, trace = study.research.search(task, request, call, notes, anchors=anchors)
            searches.append(trace)
            final_reason = trace["reason"]
            if not new:
                return False
            notes.extend(new)
            if perf_counter() - started >= budget.seconds:
                final_reason = "STUDY_GENERATION_BUDGET"
                return False
            calculation, final_reason = study.research.reevaluate(task, notes)
            if calculation:
                study.scientific_rechecks[claim_id] = calculation
                return False
            missing = tuple(role for role in missing if not any(note.role == role for note in notes))
            return True

        discovery = True
        retryable = {"INVALID_JSON", "OUTPUT_TRUNCATED"}
        if study.protocol == "rc3" and task.proposal.evidence:
            request = CompactInvocation(task.proposal, protocol=study.protocol)
            call = generate(request)
            if call["reason"] in retryable and available():
                request = CompactInvocation(task.proposal, protocol=study.protocol)
                call = generate(request, expanded=True)
            discovery = call["category"] in {"abstained", "binding_valid"}
            if call["category"] == "incomplete_contained":
                anchors = request.checked_anchors(call)
                for role in tuple(role for role in missing if role in call["pending_roles"])[:2]:
                    lookup = {"role": role, "query": role.replace("_", " "), "candidate": None}
                    if not search(request, lookup, anchors=anchors):
                        break

        discovery_attempts = 0
        while discovery and missing and len(searches) < 2 and available():
            request = CompactInvocation(task.proposal, missing=missing, leads=task.candidates(),
                                        verified_roles={note.role for note in notes}, protocol=study.protocol)
            call = generate(request, expanded=bool(attempts and attempts[-1]["reason"] in retryable))
            discovery_attempts += 1
            if call["status"] != "search_requested":
                if call["reason"] in retryable and discovery_attempts == 1:
                    continue
                break
            if not search(request, call):
                break
        if missing and notes and claim_id not in study.scientific_rechecks and not available() and not stability.suspended:
            final_reason = "STUDY_GENERATION_BUDGET"
        if discovery and not discovery_attempts and not available() and not stability.suspended:
            final_reason = "STUDY_GENERATION_BUDGET"
        if attempts:
            outcomes[claim_id] = {**attempts[-1], "attempts": attempts, "searches": searches,
                                  "research_result": final_reason, "new_bindings": len(notes)}
            if study.protocol == "rc3":
                outcomes[claim_id]["scientific_decision"] = ("level_B_calculation"
                                                            if claim_id in study.scientific_rechecks else "abstained")
    used = {name: model.metrics.get(name, 0) - baseline.get(name, 0) for name in ("input_tokens", "output_tokens")}
    used.update(calls=calls, inference_seconds=inference, phase_seconds=perf_counter() - started,
                gpu_peak_bytes=model.metrics.get("gpu_peak_bytes"), suspension=stability.suspended,
                retrieval_seconds=study.research.ranker.retrieval_seconds,
                embedding_batches=study.research.ranker.encoder_batches)
    return outcomes, used


def _assist_selection(study, model, budget, stability, model_name):
    started = perf_counter()
    recorded_retrieval = study.research.ranker.retrieval_seconds
    before, outcomes = dict(model.metrics), {}
    calls, inference = 0, 0.0

    def used_tokens():
        return {field: model.metrics.get(field, 0) - before.get(field, 0)
                for field in ("input_tokens", "output_tokens")}

    for task in study.tasks:
        claim_id = task.proposal.claim_id
        tokens_left = budget.tokens - sum(used_tokens().values())
        time_left = budget.seconds - (perf_counter() - started)
        if stability.suspended or calls >= budget.calls or time_left <= 0 or tokens_left <= 0 or study.search_credit <= 0:
            study.skip(claim_id, "MODEL_SUSPENDED" if stability.suspended else "STUDY_RESEARCH_OR_GENERATION_BUDGET")
            continue
        role, leads, notes = study.selections[claim_id]
        request = CandidateInvocation(task.proposal, role, leads)
        outcome = invoke(model, request, study.research.verify, seconds=time_left, tokens=tokens_left, model_name=model_name)
        calls += 1
        inference += outcome["seconds"]
        if (raw := outcome.pop("raw_response", None)) is not None:
            outcome["response_sha256"] = sha256(raw.encode("utf-8", errors="surrogatepass")).hexdigest()
        stability.observe(outcome)
        searches, added, decision = [], (), outcome["reason"]
        if outcome["status"] == "selection_only" and perf_counter() - started < budget.seconds:
            lookup = {"role": role, "query": ROLE_QUERY[role], "candidate": outcome["candidate"]}
            study.search_credit -= 1
            added, trace = study.research.search(task, request, lookup, notes, origin="candidate_selection")
            searches.append(trace)
            decision = trace["reason"]
            if added and perf_counter() - started < budget.seconds:
                calculated, decision = study.research.reevaluate(task, (*notes, *added))
                if calculated:
                    study.scientific_rechecks[claim_id] = calculated
        outcomes[claim_id] = dict(outcome, attempts=[outcome], searches=searches, new_bindings=len(added),
                                  research_result=decision, scientific_decision="level_B_calculation"
                                  if claim_id in study.scientific_rechecks else "abstained")
    return outcomes, dict(used_tokens(), calls=calls, inference_seconds=inference, phase_seconds=perf_counter() - started,
                          gpu_peak_bytes=model.metrics.get("gpu_peak_bytes"), suspension=stability.suspended,
                          retrieval_seconds=study.research.ranker.retrieval_seconds - recorded_retrieval)



def gpu_memory(*, cleanup=False):
    """Observe allocator state on the current CUDA process, when available."""
    try:
        import torch
    except ImportError:
        torch = None
    if torch is None or not torch.cuda.is_available():
        return {"observed": False, "allocated_bytes": [], "reserved_bytes": []}
    devices = range(torch.cuda.device_count())
    if cleanup:
        if torch.cuda.is_initialized():
            for i in devices:
                torch.cuda.synchronize(i)
        torch.cuda.empty_cache()
    return {"observed": True, "allocated_bytes": [torch.cuda.memory_allocated(i) for i in devices],
            "reserved_bytes": [torch.cuda.memory_reserved(i) for i in devices]}


@dataclass
class GroupedModels:
    """Sequential exclusive leases; factories must create fresh local adapters."""
    loaders: dict
    probe: object
    memory: object = gpu_memory
    budget: ProposalBudget = field(default_factory=ProposalBudget)
    protocol: str = "legacy"
    readiness: dict = field(default_factory=dict, init=False)
    events: list = field(default_factory=list, init=False)
    blocked: bool = field(default=False, init=False)
    _active: bool = field(default=False, init=False)

    def _run_group(self, name, phase, consume):
        if self._active:
            raise RuntimeError("attempted to overlap two model groups")
        if self.blocked or name not in self.loaders:
            return {"status": "unavailable", "reason": "EXCLUSIVE_MEMORY_BLOCK" if self.blocked else "MODEL_NOT_CONFIGURED"}
        before = self.memory()
        if any(value > 64 * 1024**2 for value in before["allocated_bytes"]):
            self.blocked = True
            return {"status": "unavailable", "reason": "GPU_ALREADY_IN_USE"}
        start = perf_counter()
        model = None
        self._active = True
        try:
            model = self.loaders[name]()
            load_seconds = perf_counter() - start
            self.events.append({"model": name, "phase": phase, "event": "loaded", "seconds": load_seconds,
                                "configuration": model.metadata, "gpu_memory": self.memory()})
            return consume(model)
        except (ValueError, RuntimeError, OSError, ImportError, TypeError, AttributeError, TimeoutError) as error:
            reason = getattr(error, "code", type(error).__name__)
            self.events.append({"model": name, "phase": phase, "event": "failed", "reason": reason})
            return {"status": "failed", "reason": reason}
        finally:
            if model is not None:
                del model
            gc.collect()
            try:
                after = self.memory(cleanup=True)
                fields = ("allocated_bytes", "reserved_bytes") if self.protocol in {"rc3", "rc4", "rc5"} else ("allocated_bytes",)
                released = before["observed"] == after["observed"] and all(
                    len(before[field]) == len(after[field]) and all(
                        new <= previous + 64 * 1024**2 for previous, new in zip(before[field], after[field], strict=True))
                    for field in fields)
            except (RuntimeError, OSError, ImportError, ValueError, AttributeError):
                after, released = None, False
            self.blocked |= not released
            self._active = False
            self.events.append({"model": name, "phase": phase, "event": "released", "gpu_memory": after,
                                "release_verified": released and before["observed"]})

    def preflight(self, profile):
        requested = ("MEDGEMMA",) if profile == "M2" else ("QWEN",) if profile == "M3" else GENERATORS if profile == "M4" else ()
        for name in requested:
            if name not in self.readiness:
                started = perf_counter()
                self.readiness[name] = self._run_group(name, "preflight", lambda model: self.probe(name, model))
                if self.protocol in {"rc3", "rc4", "rc5"}:
                    state = self.readiness[name]
                    last = self.events[-1] if self.events else {}
                    released = last.get("model") == name and last.get("event") == "released" and last["release_verified"]
                    state["gpu_release_verified"] = released
                    if not released and state["status"] in {"proposal_only", "observed"}:
                        state.update(status="failed", reason="GPU_RELEASE_UNVERIFIED", mode="disabled")
                        gate = state.setdefault("operational_gate", {"reasons": []})
                        gate["decision"] = "disabled"
                        gate["reasons"].append("GPU_RELEASE_UNVERIFIED")
                        for check in state.get("capabilities", {}).values():
                            if check["decision"] == "eligible":
                                check["decision"] = "disabled"
                                check["reasons"].append("GPU_RELEASE_UNVERIFIED")
                        self.blocked = True
                if self.protocol in {"rc2", "rc3", "rc4", "rc5"}:
                    self.events.append({"model": name, "phase": "preflight", "event": "preflight_result",
                                        "status": self.readiness[name]["status"], "seconds": perf_counter() - started})
        if self.protocol in {"rc4", "rc5"} and self.blocked:
            for state in self.readiness.values():
                enabled = [gate for capability, gate in state.get("capabilities", {}).items()
                           if capability_enabled(state, capability)]
                if enabled:
                    state.update(status="failed", reason="EXCLUSIVE_MEMORY_BLOCK", mode="disabled")
                    for gate in [state["operational_gate"], *enabled]:
                        gate["decision"] = "disabled"
                        gate["reasons"].append("EXCLUSIVE_MEMORY_BLOCK")
        return self.readiness

    def run(self, name, consume, *, capability=None):
        if (self.protocol == "rc4" and capability != SELECTION_CAPABILITY) or not capability_enabled(
                self.readiness.get(name, {}), capability) or (self.protocol == "rc5" and capability is None):
            return {"status": "unavailable", "reason": "MODEL_PREFLIGHT_NOT_PASSED"}
        return self._run_group(name, "study_group", consume)
