"""Conservative local extraction of quantitative English prose."""
import re
from bisect import bisect_right
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import PurePosixPath

from .contracts import Evidence

NUMBER = r"[+-]?(?:[0-9]{1,18}(?:\.[0-9]{1,12})?|\.[0-9]{1,12})(?:[eE][+-]?[0-9]{1,2})?"
RELATION = r"<=|>=|[<>=≤≥]"
P_MENTION = re.compile(rf"(?<!\w)p\s*(?P<comparison>{RELATION})\s*(?P<value>{NUMBER})(?!\w|\.\d)", re.I)
TERM = r"[\w /-]{1,96}?"
GROUP = rf"(?:(?: in| for| among) (?:the )?(?P<group>{TERM})(?: group)?)?"
PREFIX = r"(?:(?:we (?:found|observed|report) that|results showed that) )?(?:the )?"
TAIL = (
    rf"(?: (?:was|were|equaled|averaged) |\s*[,;:]?\s*\(\s*(?=p\s*[<>=≤≥]))"
    rf"(?:p\s*)?(?:(?P<comparison>{RELATION})\s*)?"
    rf"(?P<value>{NUMBER})\s*(?P<unit>[%\w /-]{{0,45}})\)?[.!?]?"
)
STATISTICS = {
    "mean": "mean", "arithmetic mean": "mean", "average": "mean",
    "median": "median", "sum": "sum", "total": "sum",
    "sample standard deviation": "sample_sd",
    "population standard deviation": "population_sd",
    "standard deviation": "unspecified_sd",
    "sample variance": "sample_variance",
    "population variance": "population_variance",
    "standard error of the mean": "sem",
}
METHOD = "|".join(sorted(STATISTICS, key=len, reverse=True))
ADVANCED_METHODS = {
    "two-sided fisher exact p-value": "fisher_p",
    "uncorrected pearson chi-square statistic": "chi2",
    "uncorrected pearson chi-square p-value": "chi2_p",
    "odds ratio": "odds_ratio", "risk ratio": "risk_ratio", "relative risk": "risk_ratio",
    "pearson correlation": "pearson_r", "spearman correlation": "spearman_r",
    "ordinary least squares slope with intercept": "ols_slope",
    "ordinary least squares r squared with intercept": "ols_r2",
    "paired t statistic": "paired_t", "two-sided paired t p-value": "paired_t_p",
    "one-sample t statistic": "one_sample_t", "two-sided one-sample t p-value": "one_sample_t_p",
    "one-sample z statistic": "z", "two-sided one-sample z p-value": "z_p",
}

EXTENDED_METHODS = {
    "sensitivity": "sensitivity", "specificity": "specificity", "positive predictive value": "ppv",
    "negative predictive value": "npv", "multiple ols": "multiple_ols",
    "unpenalized logistic": "adjusted_logistic",
}
INTERVAL = rf" (?:was|ranged from) \[?(?P<value>{NUMBER})\s*(?:to|through|,)\s*(?P<upper>{NUMBER})\]?\s*(?P<unit>[%\w /-]{{0,45}})[.!?]?"

TEMPLATES = (
    ("published_rate", rf"published (?P<method>proportion|percentage) of (?P<metric>{TERM}) in (?P<group>{TERM}){TAIL}"),
    ("published_diagnostic", rf"published (?P<method>sensitivity|specificity) for (?P<metric>{TERM}) in (?P<group>{TERM}){TAIL}"),
    ("published_comparison", rf"published (?P<method>ratio|difference|odds ratio) of proportions for (?P<metric>{TERM})"
     rf" in (?P<group>{TERM}) (?:versus|compared with) (?:reference group )?(?P<second_group>{TERM}){TAIL}"),
    ("published_wilson", rf"published (?P<confidence>{NUMBER})% Wilson interval for the proportion of (?P<metric>{TERM})"
     rf" in (?P<group>{TERM}){INTERVAL}"),
    ("binomial_p", rf"(?P<alternative>two-sided|one-sided greater|one-sided less) exact binomial p-value for (?P<metric>{TERM})"
     rf" equal to (?P<category>{TERM}) against (?:null )?probability (?P<null>{NUMBER}){GROUP}{TAIL}"),
    ("diagnostic", rf"(?P<method>sensitivity|specificity|positive predictive value|negative predictive value)"
     rf" of (?P<metric>{TERM}) against (?P<predictor>{TERM}){GROUP}{TAIL}"),
    ("wilson_ci", rf"(?P<confidence>{NUMBER})% Wilson confidence interval for (?P<metric>{TERM}) equal to (?P<category>{TERM}){GROUP}{INTERVAL}"),
    ("risk_difference", rf"risk difference for (?P<metric>{TERM}) equal to (?P<category>{TERM}) comparing (?:the )?(?P<group>{TERM}) group"
     rf" (?:with|versus) (?:the )?(?P<second_group>{TERM}) group{TAIL}"),
    ("katz_rr_ci", rf"(?P<confidence>{NUMBER})% Katz confidence interval for the risk ratio of (?P<metric>{TERM}) equal to (?P<category>{TERM})"
     rf" comparing (?:the )?(?P<group>{TERM}) group (?:with|versus) (?:the )?(?P<second_group>{TERM}) group{INTERVAL}"),
    ("adjusted", rf"(?P<method>multiple OLS|unpenalized logistic) coefficient for (?P<predictor>{TERM}) predicting (?P<metric>{TERM})"
     rf" controlling for (?P<control>{TERM}){GROUP}{TAIL}"),
    ("kaplan_meier", rf"Kaplan[- ]Meier survival at (?P<at_time>{NUMBER}) (?P<metric_unit>{TERM})"
     rf" using (?P<metric>{TERM}) and (?P<predictor>{TERM}){GROUP}{TAIL}"),
    ("contingency", rf"(?P<method>(?:two-sided )?Fisher exact p-value|uncorrected Pearson chi-square (?:statistic|p-value)|odds ratio|risk ratio|relative risk)"
     rf" for (?P<metric>{TERM}) equal to (?P<category>{TERM}) comparing (?:the )?(?P<group>{TERM}) group"
     rf" (?:with|versus) (?:the )?(?P<second_group>{TERM}) group{TAIL}"),
    ("paired_numeric", rf"(?P<method>Pearson correlation|Spearman correlation|ordinary least squares (?:slope|R squared) with intercept|paired t statistic|two-sided paired t p-value)"
     rf" (?:for|between) (?P<metric>{TERM}) (?:on|and) (?P<predictor>{TERM}){GROUP}{TAIL}"),
    ("one_sample", rf"(?P<method>one-sample [tZ] statistic|two-sided one-sample [tZ] p-value)"
     rf" for (?P<metric>{TERM}) \((?P<metric_unit>{TERM})\) against (?P<null>{NUMBER})"
     rf"(?: with known population SD (?P<sigma>{NUMBER}))?{GROUP}{TAIL}"),
    ("confidence_interval", rf"(?P<confidence>{NUMBER})% Student t (?:confidence interval|CI) for (?:the )?mean"
     rf"(?: of)? (?P<metric>{TERM}){GROUP} (?:was|ranged from) \[?(?P<value>{NUMBER})(?:\s*(?:to|through|,)\s*)"
     rf"(?P<upper>{NUMBER})\]?\s*(?P<unit>[%\w /-]{{0,45}})[.!?]?"),
    ("period_change", rf"(?P<method>mean|arithmetic mean|average|median|sum|total)(?: of)? (?P<metric>{TERM})"
     rf"{GROUP}(?: \((?P<metric_unit>{TERM})\))? (?P<direction>decreased|increased|fell|rose) by "
     rf"(?P<value>{NUMBER})\s*(?P<unit>[%\w /-]{{1,45}}?) from (?P<before>{TERM}) to (?P<after>{TERM})[.!?]?"),
    ("welch", rf"(?P<method>Welch t statistic|two-sided Welch p-value) for (?P<metric>{TERM}) "
     rf"\((?P<metric_unit>{TERM})\) comparing (?:the )?(?P<group>{TERM}) group "
     rf"with (?:the )?(?P<second_group>{TERM}) group{TAIL}"),
    ("variance", rf"(?P<method>sample variance|population variance) of (?P<metric>{TERM}) "
     rf"\((?P<metric_unit>{TERM})\){GROUP}{TAIL}"),
    ("statistic", rf"(?P<method>{METHOD})(?: of)? (?P<metric>{TERM}){GROUP}{TAIL}"),
    ("count", rf"(?:number|count) of (?P<entity>{TERM})(?: with (?P<metric>{TERM}) equal to (?P<category>{TERM}))?{GROUP}{TAIL}"),
    ("rate", rf"(?P<method>percentage|proportion) of (?P<entity>{TERM}) with (?P<metric>{TERM}) equal to (?P<category>{TERM}){GROUP}{TAIL}"),
    ("published_rate", rf"(?:published |reported )?(?P<method>proportion|percentage) of (?P<metric>{TERM}) (?:in|among) (?P<group>{TERM}){TAIL}"),
    ("ratio", rf"ratio of (?P<metric>{TERM}) (?P<num>{TERM}) to (?P<denom>{TERM}){GROUP}{TAIL}"),
    ("change", rf"(?P<metric>{TERM}){GROUP} (?P<direction>decreased|increased|fell|rose) by (?P<value>{NUMBER})\s*(?P<unit>[%\w /-]{{1,45}})[.!?]?"),
)
PATTERNS = [(kind, re.compile(PREFIX + template, re.IGNORECASE)) for kind, template in TEMPLATES]
SOURCE_PATH = r"""["']?(?P<path>[\w .-]+(?:/[\w .-]+)*\.(?:csv|xlsx|xls|rda|rdata|rds))["']?"""
SOURCE_PATTERNS = (
    ("transcription", re.compile(
        rf"(?:the )?(?:summary|reported|published) (?:values|results|data) (?:were|are) "
        rf"(?:transcribed|copied) from .{{1,120}} into {SOURCE_PATH}[.!]?", re.I
    )),
    ("declared_primary_observations", re.compile(
        rf"(?:the )?(?:source|raw|original)(?: (?:field|individual|experimental|underlying))? "
        rf"(?:observations|measurements|records|data) (?:are|were) "
        rf"(?:provided|available|recorded|stored) in (?:(?:supplementary )?file )?{SOURCE_PATH}[.!]?", re.I
    )),
    ("declared_derived", re.compile(
        rf"(?:the )?(?:derived|processed|aggregated|summary) (?:values|results|data) "
        rf"(?:are|were) (?:provided|available|recorded|stored) in (?:(?:supplementary )?file )?{SOURCE_PATH}[.!]?", re.I
    )),
)


@dataclass(frozen=True)
class Sentence:
    text: str
    evidence: Evidence
    original: str
    section: str | None = None
    page: int | None = None
    page_start: int | None = None
    offsets: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class ProseClaim:
    text: str
    evidence: Evidence
    original: str
    operation: str
    metric: str
    group: str | None
    unit: str
    reported: str
    category: str | None = None
    denominator: str | None = None
    entity: str | None = None
    direction: str | None = None
    second_group: str | None = None
    metric_unit: str | None = None
    baseline: str | None = None
    follow_up: str | None = None
    aggregation: str | None = None
    predictor: str | None = None
    null_value: str | None = None
    known_sigma: str | None = None
    confidence: str | None = None
    upper: str | None = None
    comparison_operator: str | None = None
    control: str | None = None
    at_time: str | None = None
    claim_id: str = ""
    section: str | None = None
    population_size: str | None = None
    declared_method: str | None = None
    references: tuple[str, ...] = ()
    qualifiers: tuple[str, ...] = ()
    original_span: tuple[int, int] | None = None
    normalized_span: tuple[int, int] | None = None
    extraction_confidence: str = "bounded_pattern"
    alternative: str | None = None


SECTION = re.compile(r"^[ \t]*(?:\d+\.?[ \t]+)?(results|methods|materials and methods|abstract|introduction|discussion|conclusions?|references|bibliography)[ \t]*(?:\n|$)", re.I | re.M)
SEPARATOR = re.compile(r"(?<=[.!?])\s+|\n\s*\n")
REFERENCES = re.compile(r"\b(?:Table|Fig(?:ure)?\.?)\s+[A-Z]?\d+[a-z]?\b", re.I)
SCIENTIFIC_POWER = re.compile(r"\s*[×x]\s*10(?:\s*\^\s*([-−+]?\d{1,2})|([⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹]{1,3}))")
SUPERSCRIPT = str.maketrans("⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹−", "-+0123456789-")
TOKEN = re.compile(f"{SCIENTIFIC_POWER.pattern}|\\s+|.", re.S)
MEASURES = "sensitivity|specificity|positive predictive value|negative predictive value|odds ratio|hazard ratio|risk ratio"
COMPOUND = re.compile(rf"(?:,?\s+and\s+|;\s*)(?=(?:the\s+)?(?:{METHOD}|{MEASURES})\b)", re.I)
TRAILING_REFERENCE = re.compile(rf"\s*\(\s*{REFERENCES.pattern}\s*\)\s*(?=[.!?]?$)", re.I)
NATURAL_MEASURE = re.compile(
    rf"(?:(?:the )?(?P<aggregation>median|mean) )?(?:the )?(?P<method>{MEASURES}){GROUP}{TAIL}", re.I
)
TEST_NAME = re.compile(
    r"\b(?:(?:two|one)[ -]sided\s+)?(?:Fisher(?:'s)? exact|Pearson chi[- ]square|Welch(?:'s)? t|"
    r"paired t|binomial|log[- ]rank|Cox proportional hazards)(?: test| model)?\b", re.I
)
SAMPLE_SIZE = re.compile(r"\b[nN]\s*=\s*(\d{1,9})\b")
QUALIFIER = re.compile(r"\b(?:adjusted|unadjusted|exploratory|unilateral|bilateral|two-sided|one-sided|estimated)\b", re.I)
NO_RESULTS = {"methods", "materials and methods", "references", "bibliography"}
HYPHENATED = re.compile(r"(?<=[a-z])(?:-\r?\n\s*|\u00ad\s*)(?=[a-z])")
UNWRAP_WORDS = frozenset({
    "correlation", "confidence", "measurements", "observations", "proportional", "proportion",
    "sensitivity", "specificity", "significant", "statistical", "comparison", "population",
    "variance", "regression", "survival", "difference", "deviation", "prevalence",
})


def _normalize(original: str) -> tuple[str, tuple[tuple[int, int], ...]]:
    skip = set()
    for split in HYPHENATED.finditer(original):
        before = re.search(r"[a-z]+$", original[:split.start()])
        after = re.match(r"[a-z]+", original[split.end():])
        if before and after and before[0] + after[0] in UNWRAP_WORDS:
            skip.update(range(split.start(), split.end()))
    text, spans = [], []
    for token in TOKEN.finditer(original):
        if token.start() in skip:
            continue
        value = token[0]
        if token[1] or token[2]:
            value = "e" + (token[1] or token[2]).translate(SUPERSCRIPT)
        elif value.isspace():
            value = " "
        elif value == "−":
            value = "-"
        text.append(value)
        spans.extend([(token.start(), token.end())] * len(value))
    return "".join(text), tuple(spans)


def sentences(path: str, pages: list[str], digest: str, diagnostics: dict | None = None) -> list[Sentence]:
    result = []
    section = None
    for page_index, page in enumerate(pages, 1):
        starts = [0] + [match.end() for match in re.finditer("\n", page)]
        sections = list(SECTION.finditer(page))
        boundaries = sorted([*( (item.start(), item.end(), item[1].casefold()) for item in sections ),
                             *((item.start(), item.end(), None) for item in SEPARATOR.finditer(page)),
                             (len(page), len(page), None)])
        position = 0
        for end, next_position, heading in boundaries:
            if end < position and heading is None:
                continue
            raw = page[position:end]
            literal = raw.strip()
            if literal:
                left = position + len(raw) - len(raw.lstrip())
                right = left + len(literal) - 1
                first, last = bisect_right(starts, left), bisect_right(starts, right)
                lines = str(first) if first == last else f"{first}-{last}"
                location = f"page {page_index}, extracted lines {lines}, characters {left + 1}-{right + 1}"
                normalized, offsets = _normalize(literal)
                result.append(Sentence(normalized, Evidence(path, location, digest), literal,
                                       section, page_index, left, offsets))
                if len(result) >= 2048:
                    if diagnostics is not None:
                        diagnostics["sentence_budget_reached"] = True
                    return result
            if heading:
                section = heading
            position = max(position, next_position)
    return result


def _pattern_claim(sentence: Sentence, clause: str) -> ProseClaim | None:
    for kind, pattern in PATTERNS:
        match = pattern.fullmatch(clause)
        if not match:
            continue
        groups = match.groupdict()
        method = (groups.get("method") or kind).casefold()
        metric = groups.get("metric") or groups.get("entity") or ""
        aggregation = STATISTICS.get(method) if kind == "period_change" else None
        if aggregation is not None:
            method = "period_change"
        if kind.startswith("published_") and groups.get("method"):
            method = "published_" + method.replace(" ", "_")
        return ProseClaim(
            clause, sentence.evidence, sentence.original,
            {"welch t statistic": "welch_t", "two-sided welch p-value": "welch_p_two_sided"}.get(
                method, EXTENDED_METHODS.get(method, ADVANCED_METHODS.get(method, STATISTICS.get(method, method)))
            ), metric, groups.get("group"),
            groups["unit"].strip(), groups["value"], groups.get("category") or groups.get("num"),
            groups.get("denom"), groups.get("entity"), groups.get("direction"),
            groups.get("second_group"), groups.get("metric_unit"),
            groups.get("before"), groups.get("after"), aggregation,
            groups.get("predictor"), groups.get("null"), groups.get("sigma"),
            groups.get("confidence"), groups.get("upper"), groups.get("comparison"),
            groups.get("control"), groups.get("at_time"),
            declared_method=groups.get("method") or kind, alternative=groups.get("alternative"),
        )
    if match := NATURAL_MEASURE.fullmatch(clause):
        measure = match["method"].casefold()
        return ProseClaim(clause, sentence.evidence, sentence.original, "reported_diagnostic", measure,
                          match["group"], match["unit"].strip(), match["value"], aggregation=match["aggregation"],
                          comparison_operator=match["comparison"], declared_method=measure)
    return None


def _atom(sentence: Sentence, claim: ProseClaim, start: int, end: int) -> ProseClaim:
    identity = "\n".join((sentence.evidence.path, sentence.evidence.locator, sentence.evidence.sha256,
                          str(start), str(end), claim.operation))
    span = None
    if sentence.page_start is not None and sentence.offsets and 0 <= start < end <= len(sentence.offsets):
        span = (sentence.page_start + sentence.offsets[start][0], sentence.page_start + sentence.offsets[end - 1][1])
    sample = list(SAMPLE_SIZE.finditer(claim.text))
    method = list(TEST_NAME.finditer(sentence.text))
    return replace(
        claim, claim_id=sha256(identity.encode()).hexdigest()[:24], section=sentence.section,
        population_size=sample[0][1] if len(sample) == 1 else None,
        declared_method=claim.declared_method or (method[0][0] if len(method) == 1 else None),
        references=tuple(dict.fromkeys(match[0] for match in REFERENCES.finditer(sentence.text))),
        qualifiers=tuple(dict.fromkeys(match[0] for match in QUALIFIER.finditer(sentence.text))),
        original_span=span, normalized_span=(start, end),
    )


def extract(document: list[Sentence], diagnostics: dict | None = None) -> list[ProseClaim]:
    claims, known = [], set()
    excluded = duplicate = 0
    for sentence in document:
        if sentence.section in NO_RESULTS or len(sentence.text) > 700:
            excluded += 1
            continue
        fragments = []
        start = 0
        for boundary in [*COMPOUND.finditer(sentence.text), None]:
            end = boundary.start() if boundary else len(sentence.text)
            clause = sentence.text[start:end]
            if not re.search(r"\b(?:not|false|might|could|hypothetical|expected|approximately)\b", clause, re.I):
                mentions = list(P_MENTION.finditer(clause))
                prefix = clause
                # In a compound result a trailing p-value is its own atom.
                if mentions and re.search(r"[,;]\s*$", clause[:mentions[0].start()]):
                    prefix = clause[:mentions[0].start()].rstrip(" ,;")
                body = TRAILING_REFERENCE.sub("", prefix).strip()
                claim = _pattern_claim(sentence, body)
                if claim:
                    fragments.append(_atom(sentence, claim, start, start + len(prefix.rstrip())))
                if not claim or prefix != clause:
                    for mention in mentions:
                        text = sentence.text if start == 0 and end == len(sentence.text) and len(mentions) == 1 else mention[0]
                        fragments.append(_atom(sentence, ProseClaim(
                            text, sentence.evidence, sentence.original, "reported_p", "p-value", None, "",
                            mention["value"], comparison_operator=mention["comparison"],
                            extraction_confidence="value_located_scope_unresolved",
                        ), start + mention.start(), start + mention.end()))
            if boundary:
                start = boundary.end()
        for claim in fragments:
            signature = (claim.operation, claim.text.casefold(), claim.declared_method, claim.references)
            if claim.operation != "reported_p" and signature in known:
                duplicate += 1
                continue
            known.add(signature)
            claims.append(claim)
    if diagnostics is not None:
        diagnostics.update({"sentence_count": len(document), "sentences_excluded": excluded,
                            "candidate_claims": len(claims) + duplicate, "duplicate_claims": duplicate})
    return claims


def source_declarations(document: list[Sentence]) -> dict[str, list[tuple[str, Sentence]]]:
    found = {}
    for sentence in document:
        for provenance, pattern in SOURCE_PATTERNS:
            match = pattern.fullmatch(sentence.text)
            if not match:
                continue
            declared = PurePosixPath(match["path"])
            if ".." not in declared.parts and not declared.is_absolute():
                path = str(PurePosixPath(sentence.evidence.path).parent / declared)
                found.setdefault(path, []).append((provenance, sentence))
            break
    return found
