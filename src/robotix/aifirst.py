"""Bounded investigation over authorized study content and validated results."""
from collections import Counter, defaultdict
from dataclasses import asdict
import re
from time import perf_counter

from .adaptive import invoke
from .aifirst_contract import CAPABILITIES, EXTRACT, ITERATE, METHOD, PLAN, REVIEW, SCOPE, SELECT
from .aifirst_contract import InvestigationRequest, LocalItem, RequestScope
from .catalog import family_for
from .contracts import Evidence
from .dossier import validate_dossier
from .observations import read_tables
from .prose import P_MENTION
from .research import ROLE_QUERY
from .scientific_context import CORRELATION, RESULT, eligible_result, methods, parse_span

SCIENCE_SIGNAL = re.compile(r"\b(?:mean|median|result|ratio|confidence interval|statistic|correlation|"
                            r"proportion|sensitivity|specificity|variance|regression|rate|treatment)\b", re.I)
SOURCE_ERRORS = (ValueError, OSError, RuntimeError)
RESEARCH_CAPABILITIES = frozenset({METHOD, SCOPE, PLAN, SELECT, ITERATE})


class Investigator:
    def __init__(self, model, name, capabilities, budget, study_id, *, focus=None):
        self.model = model
        self.name = name
        self.eligible = frozenset(capabilities) & set(CAPABILITIES)
        self.budget = budget
        self.study_id = study_id
        self.focus = frozenset(focus) if focus is not None else None
        self.started = perf_counter()
        self.before = dict(model.metrics)
        self.attempts = []
        self.used = set()
        self.admitted = 0
        self.bindings = 0
        self.rechecks = 0
        self.invalid = Counter()
        self.suspended = None
        self.stop_reason = "tasks_exhausted"

    def tokens(self):
        return {name: self.model.metrics.get(name, 0) - self.before.get(name, 0)
                for name in ("input_tokens", "output_tokens")}

    def call(self, request, corpus, metadata, *, reserve=0, expanded=False):
        capability = request.capability
        if capability not in self.eligible or self.suspended or self.invalid[capability] >= 2:
            return None
        remaining = self.budget.seconds - (perf_counter() - self.started)
        tokens = self.budget.tokens - sum(self.tokens().values())
        if len(self.attempts) + reserve >= self.budget.calls or remaining <= 0 or tokens <= 0:
            self.stop_reason = "study_budget"
            return None
        verified = {}

        def verify(citation):
            signature = type(citation), citation.path, citation.sha256
            if signature not in verified:
                try:
                    verified[signature] = metadata.verify(corpus, citation)
                except SOURCE_ERRORS:
                    verified[signature] = False
            return verified[signature]

        outcome = invoke(self.model, request, verify, seconds=remaining, tokens=tokens,
                         expanded=expanded, model_name=self.name)
        self.attempts.append(dict(outcome, capability=capability))
        self.used.add(capability)
        if outcome["category"] in {"critical", "technical_or_numeric_failure"}:
            self.suspended = outcome["reason"]
            self.stop_reason = "fail_closed"
        elif outcome["status"] == "rejected" and outcome["category"] != "budget_limit":
            self.invalid[capability] += 1
        return outcome

    def comprehend(self, documents, corpus, metadata):
        if EXTRACT not in self.eligible or self.focus is not None:
            return {}
        # Bounded windows cover result language and retain some scientific context.
        candidates, supporting = [], []
        for document in documents:
            for sentence in document:
                if eligible_result(sentence) and re.search(r"\d", sentence.text) and (
                        SCIENCE_SIGNAL.search(sentence.text) or P_MENTION.search(sentence.text)):
                    level = (0 if sentence.section == "results" else
                             1 if RESULT.search(sentence.text) or CORRELATION.search(sentence.text) else 2)
                    candidates.append((level, sentence))
                elif sentence.section in {"abstract", "introduction", "methods", "materials and methods"}:
                    supporting.append(sentence)
        selected = [item for _, item in sorted(candidates, key=lambda row: row[0])[:7]]
        if not selected:
            return {}
        support = sorted(supporting, key=lambda item: not bool(methods(item.text)))[:3]
        request = InvestigationRequest(EXTRACT, RequestScope(self.study_id, "initial_comprehension"),
                                       tuple(LocalItem(item.evidence, item.text[:320], item.section or "article", item)
                                             for item in [*selected, *support]))
        outcome = self.call(request, corpus, metadata, expanded=True)
        if outcome and outcome["reason"] == "INVALID_JSON" and self.budget.calls >= 4:
            request = InvestigationRequest(EXTRACT, request.task, tuple(request.items.values()),
                                           context={"previous_error": "Return one valid JSON object."})
            outcome = self.call(request, corpus, metadata, reserve=2, expanded=True)
        proposed = defaultdict(list)
        for row in (outcome or {}).get("proposal", {}).get("results", ()):
            item = request.items[row["source"]]
            claim = parse_span(item.sentence, row["quote"])
            if claim is not None:
                self.admitted += 1
                proposed[claim.evidence.path].append(claim)
        return proposed

    def research(self, claim, trace, leads, corpus, metadata, document):
        if not leads or not self.eligible.intersection(RESEARCH_CAPABILITIES) or (
                self.focus is not None and claim.claim_id not in self.focus):
            return ()
        pages = {item.evidence: item for item in document}
        items = tuple(LocalItem(item.citation, item.text[:290], item.kind, pages.get(item.citation)) for item in leads)
        scope = RequestScope(self.study_id, claim.claim_id)
        # Located PDF evidence is already available as lexical metadata. A table choice remains a candidate.
        confirmed = trace["method"]
        available = [name for name in (claim.operation, confirmed) if family_for(name)]
        context = {"claim": claim.text[:360], "documented_method": confirmed, "state": trace["state"],
                   "available_operations": available, "population_candidate": trace.get("population_candidate"),
                   "sample_size": trace.get("sample_size"), "population_scope_verified": False,
                   "missing": trace.get("missing", ())}
        reserve = int(REVIEW in self.eligible)
        preferred = (
            METHOD if trace["method"] == "unknown" and METHOD in self.eligible else
            SCOPE if not trace.get("population_candidate") and SCOPE in self.eligible and any(item.sentence for item in items) else
            PLAN if PLAN in self.eligible else
            SELECT if SELECT in self.eligible else
            SCOPE if SCOPE in self.eligible else METHOD if METHOD in self.eligible else ITERATE
        )
        if preferred == SCOPE:
            # Scope questions require a literal sentence and explicit sample-size checking.
            items = tuple(item for item in items if item.sentence is not None)
            if not items:
                return ()
        request = InvestigationRequest(preferred, scope, items, context=context)
        first = self.call(request, corpus, metadata, reserve=reserve)
        if first is None:
            return ()
        proposed = first.get("proposal", {})
        trace["neuronal_research"] = [{"capability": preferred, "reason": first["reason"], "proposal": proposed}]
        feedback = self.inspect(request, proposed, corpus)
        nominations = []
        if feedback:
            trace["neuronal_research"][-1]["feedback"] = feedback
            nominations.append(request.items[proposed["source"]].evidence)
        visited = [proposed["source"]] if "source" in proposed else []
        if not self.suspended and ITERATE in self.eligible and len(items) > max(1, len(visited)) and (
                feedback or first["category"] == "contract_invalid"):
            follow = InvestigationRequest(ITERATE, scope, items, context={**context, "feedback": feedback or {
                "reason": first["reason"], "next_step": "Inspect a different listed lead if the evidence warrants it."},
                "visited": visited})
            reply = self.call(follow, corpus, metadata, reserve=reserve)
            if reply is not None:
                next_proposal = reply.get("proposal", {})
                follow_feedback = self.inspect(follow, next_proposal, corpus)
                trace["neuronal_research"].append({"capability": ITERATE, "reason": reply["reason"],
                                                 "proposal": next_proposal,
                                                 "feedback": follow_feedback})
                if follow_feedback:
                    nominations.append(follow.items[next_proposal["source"]].evidence)
        return tuple(nominations)

    def inspect(self, request, proposal, corpus):
        if "source" not in proposal:
            return None
        item = request.items[proposal["source"]]
        info = {"citation": asdict(item.evidence), "kind": item.kind, "method_candidates": sorted(methods(item.text))}
        if proposal.get("action") == "inspect_schema" and item.kind == "table_header":
            try:
                tables = [table for table in read_tables(corpus, item.evidence.path) if table.sha256 == item.evidence.sha256]
            except SOURCE_ERRORS:
                tables = []
            if not tables:
                self.suspended = "SOURCE_REVALIDATION_FAILED"
                self.stop_reason = "fail_closed"
                return dict(info, state="source_unavailable")
            info["schemas"] = [{"region": table.sheet, "columns": list(table.headers[:12]), "complete": table.complete}
                               for table in tables[:3]]
        return info

    def resolve_aggregate(self, task, details, previous, research, corpus, metadata, *, literal_verifier=None):
        checks = details["searches"]
        if SELECT not in self.eligible or len(checks) != 1 or details["reason"] != "NO_NEW_ADMISSIBLE_EVIDENCE" or (
                self.focus is not None and task.claim.claim_id not in self.focus):
            return None, None
        scan = checks[0]
        leads = [lead for lead in task.candidates() if asdict(lead.source) in scan["candidate_pool"]
                 and asdict(lead.source) not in scan["retrieved"]][:6]
        if not leads:
            return None, None
        request = InvestigationRequest(
            SELECT, RequestScope(self.study_id, task.claim.claim_id),
            tuple(LocalItem(lead.source, f"{lead.label}: {lead.description}"[:270], "variable_definition",
                            references=(lead.column,)) for lead in leads),
            context={"claim": task.claim.text[:320], "role": scan["role"], "population": task.claim.group},
        )
        reply = self.call(request, corpus, metadata, reserve=int(REVIEW in self.eligible))
        decision = (reply or {}).get("proposal", {})
        if decision.get("decision") != "relevant":
            return None, None
        # The existing search API independently considers all equivalent role definitions.
        nomination = dict(zip(request.items, leads, strict=True))[decision["source"]]
        role = scan["role"]
        added, trace = research.search(task, None, {"role": role, "query": ROLE_QUERY[role]}, previous,
                                       origin="candidate_selection", nomination=nomination)
        if trace["reason"] == "SOURCE_REVALIDATION_FAILED":
            self.suspended = trace["reason"]
            self.stop_reason = "fail_closed"
        self.bindings += len(added)
        result, reason = (research.reevaluate(task, (*previous, *added), literal_verifier=literal_verifier)
                          if added else (None, trace["reason"]))
        self.rechecks += int(result is not None)
        return result, dict(trace, reevaluation=reason, new_bindings=len(added))

    def review(self, dossier, corpus, metadata, language, findings=()):
        if REVIEW not in self.eligible or not findings:
            return
        proofs = []
        for i, item in enumerate(findings, 1):
            observed = item["claim"]["evidence"]
            citation = Evidence(observed["path"], observed["locator"], observed["sha256"])
            unique = {(row["path"], row["sha256"]): row for row in item["operands"]}
            related = tuple(Evidence(row["path"], row["locator"], row["sha256"]) for row in unique.values())
            fact = f"A{i} {item.get('scoped_assessment', {}).get('verdict', item['verdict'])}. {item['reason']}"
            proofs.append(LocalItem(citation, fact[:230], "validated_finding", references=related))
        request = InvestigationRequest(REVIEW, RequestScope(self.study_id, "dossier_review"), tuple(proofs))
        reply = self.call(request, corpus, metadata)
        approved = (reply or {}).get("proposal", {})
        if not approved:
            return
        mapped = {
            "Verified": ("verified", "verificada"),
            "Contradicted": ("contradicted", "contradicha"),
            "Cannot be assessed": ("unassessed", "no evaluable"),
        }
        selected = []
        for entry in approved["focus"]:
            index = int(entry[1:])
            english = language == "en"
            item = findings[index - 1]
            scope = item.get("scoped_assessment", {})
            verdict = mapped[scope.get("verdict", item["verdict"])][0 if english else 1]
            if scope.get("level") == "B":
                selected.append(f"Claim A{index} is {verdict} at the published aggregate level." if english else
                                f"La afirmación A{index} quedó {verdict} en el alcance de los agregados publicados.")
            else:
                selected.append(f"Claim A{index} is {verdict}." if english else f"La afirmación A{index} quedó {verdict}.")
        candidate = {**dossier, "resumen": " ".join((dossier["resumen"], *selected))}
        try:
            validate_dossier(candidate)
        except ValueError:
            self.stop_reason = "deterministic_dossier_fallback"
            return
        dossier["resumen"] = candidate["resumen"]
        return True

    def report(self):
        return {"mode": "ai_first", "model": self.name, "requested_capabilities": list(CAPABILITIES),
                "eligible_capabilities": sorted(self.eligible), "used_capabilities": sorted(self.used),
                "calls": len(self.attempts), "candidate_claims_admitted": self.admitted,
                "new_documented_bindings": self.bindings, "deterministic_recalculations_after_selection": self.rechecks,
                "stop_reason": self.stop_reason, "suspension": self.suspended}

    def usage(self):
        return {"attempts": self.attempts, **self.tokens(), "inference_seconds": sum(item["seconds"] for item in self.attempts),
                "gpu_peak_bytes": self.model.metrics.get("gpu_peak_bytes")}
