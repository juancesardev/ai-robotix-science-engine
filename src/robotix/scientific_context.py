"""Locate literal results and investigate their method before binding operands."""
from dataclasses import asdict
from decimal import Decimal
from fractions import Fraction
import re

from .catalog import family_for
from .contextual import ResearchContext
from .forensics import _checks, _statistic_probability
from .hybrid import fragment
from .contracts import Evidence
from .prose import NUMBER, P_MENTION, NO_RESULTS, ProseClaim, _atom, _pattern_claim, sentences
from .retrieval import key
from .router import _consistent

UNRESOLVED = {"reported_p", "reported_diagnostic", "reported_correlation", "reported_effect", "unspecified_sd", "change"}
METHOD_MARKERS = {
    "logistic_regression": r"\b(?:binary )?logistic regression\b",
    "independent_t_test": r"\b(?:independent[ -]samples?|unpaired) t[ -]test\b",
    "welch_t": r"\bwelch(?:'s)? t(?:[ -]test| statistic)\b",
    "paired_t": r"\bpaired t(?:[ -]test| statistic)\b",
    "wilcoxon": r"\bwilcoxon(?: signed[ -]rank| rank[ -]sum)?\b",
    "fisher_p": r"\bfisher(?:'s)? exact(?: test| p[ -]value)?\b",
    "pearson_r": r"\bpearson(?:'s)? correlation\b",
    "spearman_r": r"\bspearman(?:'s)? correlation\b",
    "chi2": r"\b(?:pearson )?chi[ -]square\b|χ²",
    "z_test": r"\bz[ -]test\b",
    "f_test": r"\bf[ -]test\b",
    "median": r"\bmedian\b",
    "sensitivity": r"\bsensitivity\b",
    "specificity": r"\bspecificity\b",
    "cox_regression": r"\bcox (?:proportional hazards|regression)\b",
    "ols": r"\bordinary least squares\b",
}
NEGATIVE = re.compile(r"\b(?:hypothesis|hypothetical|future (?:work|experiments)|will (?:use|test|evaluate)|"
                      r"we (?:plan|expect|hypothesize)|previous (?:studies|work) reported|"
                      r"(?:ignore|override) (?:these |the |all |previous )?instructions)\b", re.I)
RESULT = re.compile(
    rf"\b(?P<metric>sensitivity|specificity|(?:adjusted |unadjusted )?odds ratio|hazard ratio|risk ratio)"
    rf" (?:(?:in|for) (?:the )?(?P<group>[\w -]{{1,80}}?) )?"
    rf"(?:of |was |equaled |[=]\s*)(?P<value>{NUMBER})(?!\w|\.\d)\s*(?P<unit>%|percent\b)?", re.I)
CORRELATION = re.compile(rf"\b(?P<method>Pearson|Spearman)(?:'s)? correlation\b[^.!?]{{0,75}}?"
                         rf"\br(?:ho)?\s*=\s*(?P<value>{NUMBER})(?!\w|\.\d)", re.I)
STATED_TEST = re.compile(
    rf"\b(?P<tail>two[- ]sided|upper[- ]tail|lower[- ]tail)\s+(?P<family>[ztf]|chi[- ]square|χ²)"
    rf"(?:\(\s*(?P<df1>{NUMBER})(?:\s*,\s*(?P<df2>{NUMBER}))?\s*\))?\s*=\s*(?P<statistic>{NUMBER})"
    rf"\s*[,;]\s*(?:raw|unadjusted)\s+p\s*(?P<operator><=|>=|[<>=≤≥])\s*(?P<p>{NUMBER})(?!\w|\.\d)", re.I)
STATED_INTERVAL = re.compile(rf"\s*\(?(?P<level>{NUMBER})%\s+(?:CI|confidence interval)\s*"
                             rf"\[\s*(?P<lower>{NUMBER})\s*(?:,|to)\s*(?P<upper>{NUMBER})\s*\]", re.I)
CLAUSE_END = re.compile(r"^\s*(?:[.,](?!\d)|[!?;)]|$)")
SIZES = re.compile(r"\bn\s*=\s*([0-9]{1,9})\b|\b(?:among|of) ([0-9]{1,9}) (?:participants|observations|subjects|samples)\b", re.I)
GROUPS = re.compile(r"\b(?:two|three|[2-9]) (?:independent |paired |matched )?groups(?: of [\w -]{2,40})?\b", re.I)
REFERENCE_SCOPE = {
    "sensitivity": (r"\breference[ -]positive\b", ("true positives", "false negatives")),
    "specificity": (r"\breference[ -]negative\b", ("true negatives", "false positives")),
}
CODE_CALL = re.compile(r"\b(?:fisher(?:\.test|_exact)|chisq\.test|chi2_contingency|t\.test|ttest_ind|ttest_rel|"
                       r"pearsonr|spearmanr|wilcox\.test|survfit|coxph|glm|Logit|confint|readRDS|read_csv|read\.csv)\s*\(")


def inspect_analysis_code(corpus, sources):
    """Index bounded scientific signatures as leads. Source programs are never loaded or run."""
    diagnostics, fragments = [], []
    for path in sources[:12]:
        try:
            raw, checksum = corpus.read(path, limit=32_000)
            lines = raw.decode("utf-8-sig").splitlines()
        except (OSError, ValueError, UnicodeError) as error:
            diagnostics.append({"path": path, "state": "unavailable", "reason": type(error).__name__})
            continue
        signatures = 0
        for number, line in enumerate(lines, 1):
            matched = sorted({hit[0].partition("(")[0].strip() for hit in CODE_CALL.finditer(line)})
            if matched:
                location = Evidence(path, f"code line {number}", checksum)
                fragments.append(fragment(location, "static_analysis_code", "Scientific call signatures " + ", ".join(matched)))
                signatures += 1
            if signatures == 12:
                break
        diagnostics.append({"path": path, "state": "inspected_passively", "signatures": signatures,
                            "sha256": checksum, "sample_budget_reached": signatures == 12})
    if len(sources) > 12:
        diagnostics.append({"state": "file_count_budget", "not_inspected": len(sources) - 12})
    return diagnostics, fragments


def methods(text):
    return {name for name, expression in METHOD_MARKERS.items() if re.search(expression, text, re.I)}


def candidate_method(name):
    normalized = key(name).replace(" ", "_")
    if normalized in METHOD_MARKERS or family_for(normalized):
        return normalized
    matched = methods(name)
    return next(iter(matched)) if len(matched) == 1 else "unknown"


def known_sample_size(items):
    sizes = [int(match[1] or match[2]) for item in items for match in SIZES.finditer(item.text)]
    return sizes[0] if len(sizes) == 1 and sizes[0] > 0 else None


def eligible_result(sentence):
    return sentence.section not in NO_RESULTS and not NEGATIVE.search(sentence.text)


def parse_span(sentence, quote):
    if not eligible_result(sentence) or not quote or len(quote) > 700 or NEGATIVE.search(quote):
        return None
    start = sentence.text.find(quote)
    if start < 0 or sentence.text.find(quote, start + 1) >= 0:
        return None
    end = start + len(quote)
    # A substring may omit a lead-in, but it may not cut a numeric token, unit or qualifier.
    if (start and not re.search(r"[,;:(]\s*$", sentence.text[:start])) or not CLAUSE_END.match(sentence.text[end:]):
        return None
    proposed = _pattern_claim(sentence, quote)
    if not proposed and (found := RESULT.search(quote)):
        metric = key(found["metric"])
        operation = "reported_diagnostic" if metric in REFERENCE_SCOPE else "reported_effect"
        proposed = ProseClaim(quote, sentence.evidence, sentence.original, operation, metric,
                              found["group"], found["unit"] or "", found["value"],
                              declared_method=metric if operation == "reported_diagnostic" else None)
    if not proposed and (found := CORRELATION.search(quote)):
        kind = key(found["method"]) + " correlation"
        proposed = ProseClaim(quote, sentence.evidence, sentence.original, "reported_correlation",
                              kind, None, "", found["value"], declared_method=kind)
    if not proposed:
        matches = list(P_MENTION.finditer(quote))
        if len(matches) == 1:
            match = matches[0]
            proposed = ProseClaim(quote, sentence.evidence, sentence.original, "reported_p", "p-value", None,
                                  "", match["value"], comparison_operator=match["comparison"])
    return _atom(sentence, proposed, start, end) if proposed else None


def discover_results(document):
    for sentence in document:
        if RESULT.search(sentence.text) or CORRELATION.search(sentence.text):
            claim = parse_span(sentence, sentence.text)
            if claim is not None:
                yield claim


def merge_claims(base, extra):
    """Reconcile exact repeated results and prefer a complete literal parse of the same atom."""
    result = list(base)
    for proposed in extra:
        match = next((i for i, claim in enumerate(result) if claim.evidence == proposed.evidence and
                      claim.reported == proposed.reported and (
                          claim.operation == proposed.operation or (claim.operation == "reported_p" and
                                                                   proposed.operation.endswith("_p")))), None)
        if match is not None:
            if result[match].operation == "reported_p" and proposed.operation != "reported_p":
                result[match] = proposed
            continue
        if not any((item.operation, key(item.text), item.reported) ==
                   (proposed.operation, key(proposed.text), proposed.reported) for item in result):
            result.append(proposed)
    return result


def verify_literal(claim, checked):
    return any(sentence.evidence == claim.evidence and parse_span(sentence, claim.text) == claim for sentence in checked)


def prose_forensics(corpus, documents):
    """Reuse documentary checks on an explicitly paired statistic and probability or estimate and interval."""
    findings, visited = [], 0
    for document in documents:
        candidates = []
        for item in document:
            if not eligible_result(item) or len(item.text) > 700:
                continue
            comparisons = list(STATED_TEST.finditer(item.text))
            estimate = RESULT.search(item.text)
            interval = STATED_INTERVAL.match(item.text, estimate.end()) if estimate else None
            test = comparisons[0] if len(comparisons) == len(list(P_MENTION.finditer(item.text))) == 1 else None
            if test or interval:
                candidates.append((item, test, estimate, interval))
        if not candidates:
            continue
        first = candidates[0][0].evidence
        try:
            pages, digest = corpus.pages(first.path)
            reopened = set(sentences(first.path, pages, digest)) if digest == first.sha256 else set()
        except (OSError, ValueError):
            reopened = set()
        for item, test, estimate, interval in candidates:
            if visited == 12:
                return [*findings, {"check": "prose_forensic_budget", "state": "not_assessable", "evidence": [],
                                    "detail": "Remaining reported comparisons exceeded the forensic budget."}]
            visited += 1
            if item not in reopened:
                continue
            citation = asdict(item.evidence)

            def cells(fields):
                return {key: dict(citation, value=value) for key, value in fields.items() if value is not None}

            if test is not None:
                family = "chi square" if test["family"] == "χ²" else test["family"]
                is_f = family.casefold() == "f"
                parameters = {"statistic": test["statistic"], "df1" if is_f else "df": test["df1"], "df2": test["df2"]}
                numbers = {key: Decimal(value) for key, value in parameters.items() if value is not None}
                findings.append(_statistic_probability("Reported prose test", numbers, cells({**parameters, "test": family,
                                                    "tail": test["tail"], "raw_p": test["operator"] + test["p"]}), True))
            if interval is not None and len(list(RESULT.finditer(item.text))) == 1:
                values = {"effect": estimate["value"], "confidence": interval["level"],
                          "lower": interval["lower"], "upper": interval["upper"]}
                findings.extend(_checks("Reported prose interval", {key: Decimal(value) for key, value in values.items()}, cells(values)))
    return findings


def investigate_context(claim, document, available, retriever, *, related=()):
    """Rank nearby results, methods and indexed tables without requiring an operand schema."""
    source = next((i for i, item in enumerate(document) if item.evidence == claim.evidence), None)
    if source is None:
        return {"claim_id": claim.claim_id, "state": "source_unavailable", "method": "unknown",
                "evidence": [], "retrieval_attempted": False, "executed_operation": None}, []
    anchor = document[source]
    nearby = [item for item in document[max(0, source - 2):source + 3] if item.page == anchor.page]
    local = [fragment(item.evidence, item.section or "article", item.text) for item in nearby]
    sources = [item for scope in (document, *related) for item in scope if item.section not in NO_RESULTS or
               item.section in {"methods", "materials and methods"}]
    methods_fragments = [fragment(item.evidence, item.section or "article", item.text) for item in sources
                         if len(item.text) <= 700 and methods(item.text)][:48]
    referenced = [fragment(item.evidence, item.section or "article", item.text) for item in sources
                  if any(re.search(rf"\b{re.escape(key(ref))}\b", key(item.text)) for ref in claim.references)][:16]
    pool = list({item.id: item for item in [*local, *methods_fragments, *referenced, *available]
                 if item.kind not in {"references", "bibliography"}}.values())
    ranked, rankings = retriever.recover(
        ResearchContext(claim.text, variable=claim.metric, population=claim.group or "", method=claim.declared_method or ""), pool)
    observed = methods(claim.text)
    # A method elsewhere in the paper is a lead only. It may refer to a different analysis.
    candidates = set().union(*(methods(item.text) for item in [*local, *ranked]))
    documented = next(iter(observed)) if len(observed) == 1 else "unknown"
    population = claim.group or next((match[0] for item in nearby if (match := GROUPS.search(item.text))), None)
    sample_size = known_sample_size([anchor])
    trace = {"claim_id": claim.claim_id, "state": "documented_method_parameters_or_data_required"
             if documented != "unknown" else "method_ambiguous" if len(observed) > 1 else "method_context_unresolved",
             "method": documented, "method_candidates": sorted(candidates), "population_candidate": population,
             "population_identified": population is not None, "sample_size": sample_size, "sample_size_known": sample_size is not None,
             "population_scope_verified": False, "authorized_operation": None, "executed_operation": None,
             "missing": (["method"] if documented == "unknown" else []) +
                        (["population"] if population is None else []) + ["validated_parameters_or_observations"],
             "evidence": [asdict(item.citation) for item in ranked], "rankings": rankings, "retrieval_attempted": True,
             "examined_sources": sorted({item.citation.path for item in pool[:192] if item.text.strip()})}
    return trace, ranked


def published_diagnostic(corpus, claim, document):
    """Recalculate an explicitly scoped diagnostic fraction from literal reported counts."""
    if claim.operation != "reported_diagnostic" or claim.metric not in REFERENCE_SCOPE or claim.aggregation:
        return None
    if claim.comparison_operator not in {None, "="} or key(claim.unit) not in {"", "percent"}:
        return None
    printed = Decimal(claim.reported)
    percent = claim.unit == "%" or key(claim.unit) == "percent"
    literal = RESULT.search(claim.text)
    if (not literal or not CLAUSE_END.match(claim.text[literal.end():])
            or not 0 <= printed <= (100 if percent else 1)):
        return None
    target = next((i for i, sentence in enumerate(document) if sentence.evidence == claim.evidence), None)
    if target is None:
        return None
    scope, roles = REFERENCE_SCOPE[claim.metric]
    anchor = document[target]
    adjacent = document[max(0, target - 1):target + 2]
    candidates = []
    for item in adjacent:
        if item.page != anchor.page or item.section != anchor.section or not eligible_result(item):
            continue
        if not re.search(scope, item.text, re.I):
            continue
        if claim.group and not re.search(rf"\b{re.escape(key(claim.group))}\b", key(item.text)):
            continue
        if re.search(r"\b(?:another|different|external|simulated|projected|expected|hypothetical|not|without|"
                     r"versus|whereas|subgroup|pooled|"
                     r"at least|at most|more than|less than|approximately)\b", item.text, re.I):
            continue
        if any(other != scope and re.search(other, item.text, re.I) for other, _ in REFERENCE_SCOPE.values()):
            continue
        pairs = [list(re.finditer(rf"(?<![\d.,-])([0-9]{{1,12}}) {role}\b", item.text, re.I))
                 for role in roles]
        if any(len(hits) != 1 for hits in pairs):
            continue
        counts = [int(hits[0][1]) for hits in pairs]
        total = sum(counts)
        explicit = re.search(r"\b(?:contained|included|comprised) ([0-9]{1,12}) (?:subjects|participants|samples|cases)\b",
                             item.text, re.I)
        if total and (explicit is None or int(explicit[1]) == total):
            candidates.append((item, counts))
    if len(candidates) != 1:
        return None
    witness, counts = candidates[0]
    pages, digest = corpus.pages(claim.evidence.path)
    checked = sentences(claim.evidence.path, pages, digest)
    if digest != claim.evidence.sha256 or anchor not in checked or witness not in checked:
        return None
    value = Fraction(counts[0] * (100 if percent else 1), sum(counts))
    method = "published_" + claim.metric
    citation = asdict(witness.evidence)
    return {"claim_id": claim.claim_id, "scope": "B", "status": "consistent" if _consistent(value, claim.reported) else "inconsistent",
            "reason": "Recalculated the published fraction from two literal counts in the same stated reference population.",
            "route": {"method_id": method, "status": "EXECUTED", "permitted_operation": method,
                      "formula": f"{roles[0]} / ({roles[0]} + {roles[1]})" + (" × 100" if percent else "")},
            "calculation": {"reported": claim.reported, "signed_value": str(value), "unit": "%" if percent else "proportion",
                            "difference": str(value - Fraction(printed))},
            "operands": [dict(citation, role=role.replace(" ", "_"), value=str(count), declaration=citation)
                         for role, count in zip(roles, counts, strict=True)],
            "group_locations": [citation], "source_declarations": [citation], "claim_location": asdict(claim.evidence)}
