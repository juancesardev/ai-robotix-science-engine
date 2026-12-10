"""Check internal consistency of explicitly typed reported results tables."""
import re
from dataclasses import asdict
from decimal import Decimal
from fractions import Fraction

from .contracts import Evidence
from .observations import Table
from .metadata import published_sources_ready
from .profiles import header_parts
from .prose import NUMBER
from .scientific_shape import SURVIVAL_ESTIMATE
from .retrieval import key

FIELDS = {
    "result": {"result", "result label", "reported result", "outcome", "effect label"},
    "p": {"p", "p value", "reported p value", "probability value"},
    "interval": {"95 ci", "95 confidence interval", "confidence interval", "ci"},
    "lower": {"ci lower", "confidence interval lower"},
    "upper": {"ci upper", "confidence interval upper"},
    "confidence": {"confidence level percent", "ci level percent"},
    "effect": {"effect size", "point estimate"},
    "null": {"null value", "null effect"},
    "n": {"denominator", "eligible count", "sample size", "n"},
    "events": {"numerator", "event count", "observed events"},
    "fraction": {"reported proportion", "proportion"},
    "percent": {"reported percentage", "percentage"},
    "method": {"interval test relationship"},
}
TEST_FIELDS = {
    "statistic": {"statistic", "test statistic", "observed statistic"},
    "test": {"statistical test", "statistic family", "test family", "test"},
    "tail": {"tail", "sidedness", "alternative"},
    "df": {"df", "degrees of freedom"},
    "df1": {"numerator df", "df numerator", "numerator degrees of freedom", "df1"},
    "df2": {"denominator df", "df denominator", "denominator degrees of freedom", "df2"},
    "raw_p": {"unadjusted p", "unadjusted p value", "raw p", "raw p value"},
    "p_basis": {"p value basis", "p adjustment", "p correction", "probability basis"},
}

TEST_FAMILIES = {
    "z": "z", "z test": "z", "standard normal z": "z",
    "t": "t", "t test": "t", "student t": "t", "student t test": "t",
    "f": "f", "f test": "f",
    "chi square": "chi2", "chi square test": "chi2", "pearson chi square": "chi2",
    "uncorrected pearson chi square": "chi2", "chi2": "chi2",
}
TAILS = {"upper": "upper", "upper tail": "upper", "greater": "upper", "one sided greater": "upper",
         "lower": "lower", "lower tail": "lower", "less": "lower", "one sided less": "lower",
         "two sided": "two", "two tailed": "two", "bilateral": "two"}


def _bound(value: Decimal) -> Fraction:
    return Fraction(Decimal(5).scaleb(value.as_tuple().exponent - 1))


def describe_results(tables: list[Table], shapes=None, metadata=None, *, statistic_checks=False) -> tuple[list[dict], list[dict]]:
    statements, review = [], []
    omitted = 0
    for table in tables:
        normalized = [key(header) for header in table.headers]
        indices = {}
        fields = {**FIELDS, **TEST_FIELDS} if statistic_checks else FIELDS
        for field, labels in fields.items():
            matching = [i for i, label in enumerate(normalized) if label in labels]
            if len(matching) == 1:
                indices[field] = matching[0]
        shape = (shapes or {}).get((table.path, table.sheet))
        if shape and shape.estimates:
            notes = [note for note in metadata.sources if note.path == table.path] if metadata else []
            if table.complete and published_sources_ready(notes):
                omitted += _discrimination(table, shape.estimates, statements, review, notes)
            else:
                review.append({"check": "discrimination_source", "state": "not_assessable",
                               "level": "documentary_consistency", "detail": "Complete, scoped published results are required.",
                               "path": table.path, "evidence": [asdict(note.evidence) for note in notes]})
        if shape and shape.kind == "published_estimates":
            scoped = [note for note in metadata.sources if note.path == table.path] if metadata else []
            if table.complete and published_sources_ready(scoped):
                omitted += _survival_results(table, statements, review, scoped)
        if "result" not in indices or not (indices.keys() - {"result"}):
            continue
        scoped = statistic_checks and table.complete and metadata and published_sources_ready(
            [note for note in metadata.sources if note.path == table.path])
        for row in table.rows:
            label = row.values[indices["result"]].strip()
            if not label or indices["result"] in row.invalid:
                continue
            if len(statements) == 512:
                omitted += 1
                continue
            cells, numbers = {}, {}
            for field, index in indices.items():
                value = row.values[index].strip()
                if not value or index in row.invalid:
                    continue
                cells[field] = dict(asdict(Evidence(table.path, table.cell(row, index), table.sha256)),
                                    value=value, row=row.number, sheet=table.sheet)
                if field not in {"result", "method", "test", "tail", "p_basis"} and re.fullmatch(NUMBER, value):
                    numbers[field] = Decimal(value)
            # A composite CI cell contributes exact coordinates to both bounds,
            # with the printed level taken only from an explicit 95% heading.
            if "interval" in cells and not ({"lower", "upper"} & cells.keys()):
                interval = re.fullmatch(rf"\[?\s*({NUMBER})\s*(?:,|to|–)\s*({NUMBER})\s*\]?", cells["interval"]["value"], re.I)
                if interval:
                    for field, group in (("lower", 1), ("upper", 2)):
                        cells[field] = cells["interval"]
                        numbers[field] = Decimal(interval[group])
                    if "confidence" not in cells and normalized[indices["interval"]].startswith("95 "):
                        cells["confidence"] = cells["interval"]
                        numbers["confidence"] = Decimal(95)
            statements.append({
                "label": label, "level": "documentary_consistency", "table_complete": table.complete,
                "provenance": "reported result table; independent replication not established", "cells": cells,
            })
            review.extend(_checks(label, numbers, cells))
            if statistic_checks and "statistic" in cells and {"raw_p", "p"} & cells.keys():
                review.append(_statistic_probability(label, numbers, cells, bool(scoped)))
    if omitted:
        review.append({"check": "coverage", "state": "not_assessable", "level": "documentary_consistency",
                       "detail": f"Forensic result-row budget exceeded; {omitted} rows omitted.", "evidence": []})
    return statements, review


def _statistic_probability(label, numbers, cells, scoped):
    fields = ("statistic", "test", "tail", "df", "df1", "df2", "p", "raw_p", "p_basis")
    evidence = [cells[field] for field in fields if field in cells]

    def result(state, detail, **parameters):
        return {"result": label, "check": "statistic_p_compatibility", "level": "documentary_consistency",
                "state": state, "detail": detail, "evidence": evidence, **parameters}

    def text(field):
        return key(cells.get(field, {}).get("value", ""))

    family, tail = TEST_FAMILIES.get(text("test")), TAILS.get(text("tail"))
    field = "raw_p" if "raw_p" in cells else "p"
    basis = text("p_basis")
    unadjusted = basis in {"none", "raw", "unadjusted", "uncorrected"} or (field == "raw_p" and not basis)
    if not scoped:
        return result("not_assessable", "A complete, admissible published table is required.")
    if not (family and tail and unadjusted) or (family in {"f", "chi2"} and tail != "upper"):
        return result("not_assessable", "An explicit distribution, supported tail and raw p-value are required.")
    required = {"z": (), "t": ("df",), "chi2": ("df",), "f": ("df1", "df2")}[family]
    if any(name not in numbers or not 0 < numbers[name] <= 1_000_000 for name in required):
        return result("not_assessable", "The stated reference distribution needs valid degrees of freedom.")
    statistic = numbers.get("statistic")
    if statistic is None or abs(statistic) > 1_000_000 or (family in {"f", "chi2"} and statistic < 0):
        return result("not_assessable", "The published statistic is outside the supported numeric domain.")

    from scipy import stats

    distribution = {"z": stats.norm, "t": stats.t, "f": stats.f, "chi2": stats.chi2}[family]
    dfs = [float(numbers[name]) for name in required]
    radius = float(_bound(statistic))
    low, high = float(statistic) - radius, float(statistic) + radius
    if family in {"f", "chi2"}:
        low = max(low, 0.0)
    if tail == "two":
        closest = 0.0 if low <= 0 <= high else min(abs(low), abs(high))
        bottom, top = 2 * distribution.sf(max(abs(low), abs(high)), *dfs), 2 * distribution.sf(closest, *dfs)
    elif tail == "upper":
        bottom, top = distribution.sf(high, *dfs), distribution.sf(low, *dfs)
    else:
        bottom, top = distribution.cdf(low, *dfs), distribution.cdf(high, *dfs)
    bottom, top = float(bottom), float(top)
    if not 0 <= bottom <= top <= 1:
        return result("not_assessable", "The reference distribution produced an invalid probability range.")
    comparison = re.fullmatch(rf"(?:p\s*)?(<=|>=|[<>=≤≥])?\s*({NUMBER})", cells[field]["value"], re.I)
    if not comparison:
        return result("not_assessable", "A numeric probability or explicit inequality is required.")
    operator, printed = comparison[1] or "=", Decimal(comparison[2])
    if not 0 <= printed <= 1:
        state = "inconsistent"
    else:
        value = float(printed)
        if operator in {">", ">=", "≥"}:
            certain = bottom > value if operator == ">" else bottom >= value
            impossible = top <= value if operator == ">" else top < value
        elif operator in {"<", "<=", "≤"}:
            certain = top < value if operator == "<" else top <= value
            impossible = bottom >= value if operator == "<" else bottom > value
        else:
            tolerance = float(_bound(printed))
            p_min, p_max = max(0.0, value - tolerance), min(1.0, value + tolerance)
            certain = p_min <= bottom <= top <= p_max
            impossible = top < p_min or bottom > p_max
        state = "inconsistent" if impossible else "consistent" if certain else "not_assessable"
    return result(state, "The stated reference distribution is checked at the printed precision of the statistic.",
                  distribution=family, tail=tail, degrees_of_freedom=dfs, implied_probability_range=[bottom, top])


def _discrimination(table, estimates, statements, review, notes):
    """Check discrimination estimates only against their own reported intervals."""
    omitted = 0
    names = [key(header) for header in table.headers]
    labels = [i for i, name in enumerate(names) if name in {"model", "model name", "model specification"}]
    p_slots = [i for i, name in enumerate(names) if name in {"p", "p value", "p value for difference"}]

    def cell(row, index):
        if index is None or index in row.invalid or not row.values[index].strip():
            return None
        return dict(asdict(Evidence(table.path, table.cell(row, index), table.sha256)),
                    value=row.values[index].strip(), row=row.number, sheet=table.sheet)

    for row in table.rows:
        anchor = cell(row, labels[0]) if len(labels) == 1 else None
        comparisons = []
        for qualifier, estimate, lower, upper in estimates:
            if len(statements) >= 512:
                omitted += 1
                continue
            evidence = {role: item for role, index in (("result", estimate), ("lower", lower), ("upper", upper))
                        if (item := cell(row, index))}
            if "result" not in evidence:
                continue
            label = " · ".join(filter(None, (anchor["value"] if anchor else "", table.headers[estimate])))
            numeric = {role: Decimal(item["value"]) for role, item in evidence.items()
                       if re.fullmatch(NUMBER, item["value"])}

            def check(rule, state, detail, *fields):
                review.append({"result": label, "check": rule, "level": "documentary_consistency",
                               "state": state, "detail": detail, "evidence": [evidence[key] for key in fields]})

            statements.append({"label": label, "level": "documentary_consistency", "table_complete": True,
                               "provenance": "published discrimination estimate", "qualifier": qualifier,
                               "source_declarations": [asdict(note.evidence) for note in notes], "cells": evidence})
            outside = any(not 0 <= value <= 1 for value in numeric.values())
            check("discrimination_range", "inconsistent" if outside else
                  "consistent" if len(numeric) == len(evidence) else "not_assessable",
                  "The reported discrimination measure and any numeric bounds must lie in [0, 1].", *evidence)
            if {"lower", "upper"} <= numeric.keys():
                low, high = numeric["lower"], numeric["upper"]
                check("ci_order", "consistent" if low <= high else "inconsistent",
                      "The two bounds belong to the same reported estimand and must be ordered.", "lower", "upper")
                if "result" in numeric and low <= high and not outside:
                    point = numeric["result"]
                    tolerance = _bound(point)
                    contains = Fraction(low) - _bound(low) < Fraction(point) + tolerance and (
                        Fraction(point) - tolerance < Fraction(high) + _bound(high))
                    check("discrimination_ci_contains_estimate", "consistent" if contains else "inconsistent",
                          "Point and interval overlap at their printed precision; the interval construction remains unverified.",
                          "result", "lower", "upper")
            else:
                check("discrimination_interval", "not_assessable",
                      "Two compatible numeric limits for this estimate are required.", *evidence)
            if "result" in numeric and 0 <= numeric["result"] <= 1:
                comparisons.append((key(table.headers[estimate]).removesuffix(" " + qualifier) if qualifier
                                    else key(table.headers[estimate]), numeric["result"], evidence["result"]))
        if not comparisons:
            continue
        if len(comparisons) == 2 and comparisons[0][0] == comparisons[1][0]:
            first, second = comparisons
            review.append({"result": anchor["value"] if anchor else "reported model",
                           "check": "discrimination_displayed_difference", "level": "documentary_consistency",
                           "state": "descriptive", "difference": str(Fraction(second[1]) - Fraction(first[1])),
                           "detail": "Second displayed estimate minus first. No significance or model performance is inferred.",
                           "evidence": [first[2], second[2]]})
        if len(p_slots) == 1 and (p := cell(row, p_slots[0])):
            value = {"p": Decimal(p["value"])} if re.fullmatch(NUMBER, p["value"]) else {}
            review.extend(_checks(anchor["value"] if anchor else "reported comparison", value, {"p": p}))
    return omitted


def _survival_results(table, statements, review, notes):
    """Record published medians and cohort sizes at documentary level only."""
    headers = [header_parts(header) for header in table.headers]
    medians = [(i, unit) for i, (label, unit) in enumerate(headers) if SURVIVAL_ESTIMATE.fullmatch(label)]
    if not medians:
        return 0
    groups = [i for i, (label, _) in enumerate(headers) if label in {"group", "cohort", "arm", "population", "stratum"}]
    sizes = [i for i, (label, unit) in enumerate(headers) if label in {"n", "sample size", "number at risk"}
             and unit in {"", "count", "n"}]
    units = {"day", "days", "week", "weeks", "month", "months", "year", "years", "hour", "hours"}
    omitted = 0

    def present(row, index):
        if index not in row.invalid and (value := row.values[index].strip()):
            return dict(asdict(Evidence(table.path, table.cell(row, index), table.sha256)),
                        value=value, row=row.number, sheet=table.sheet)
        return None

    for row in table.rows:
        for index, unit in medians:
            if not (center := present(row, index)):
                continue
            if len(statements) >= 512:
                omitted += 1
                continue
            cells = {"result": center}
            if len(groups) == 1 and (item := present(row, groups[0])):
                cells["cohort"] = item
            if len(sizes) == 1 and (size := present(row, sizes[0])):
                cells["n"] = size
            label = " · ".join(filter(None, (table.headers[index], cells.get("cohort", {}).get("value"))))
            statements.append({"label": label, "level": "documentary_consistency",
                               "provenance": "reported survival summary", "unit": unit, "table_complete": True,
                               "source_declarations": [asdict(note.evidence) for note in notes], "cells": cells,
                               "limitations": ["Individual times and censoring are required to reproduce a survival analysis."]})
            numeric = re.fullmatch(NUMBER, center["value"])
            assessment = "not_assessable" if not numeric or unit not in units else (
                "consistent" if Decimal(center["value"]) >= 0 else "inconsistent")
            review.append({"result": label, "check": "survival_median_domain", "state": assessment,
                           "level": "documentary_consistency",
                           "detail": "A reported median survival time needs a numeric value and a time unit.",
                           "evidence": [center]})
            if "n" in cells:
                review.append({"result": label, "check": "survival_reported_population_size",
                               "state": "consistent" if re.fullmatch(r"[0-9]{1,18}", cells["n"]["value"])
                               and int(cells["n"]["value"]) > 0 else "inconsistent",
                               "level": "documentary_consistency", "detail": "The reported cohort size must be a positive integer.",
                               "evidence": [cells["n"]]})
    return omitted


def _checks(label: str, v: dict[str, Decimal], cells: dict[str, dict]) -> list[dict]:
    checks = []

    def add(rule: str, inconsistent: bool, detail: str, *fields: str, uncertain: bool = False):
        checks.append({
            "result": label, "check": rule, "level": "documentary_consistency",
            "state": "not_assessable" if uncertain else "inconsistent" if inconsistent else "consistent",
            "detail": detail, "evidence": [cells[name] for name in fields],
        })

    if "p" in cells and "p" not in v:
        bound = re.fullmatch(rf"(?:p\s*)?(<=|>=|[<>≤≥])\s*({NUMBER})", cells["p"]["value"], re.I)
        if bound:
            relation, value = bound[1], Decimal(bound[2])
            impossible = (not 0 <= value <= 1) or (relation == "<" and value == 0) or (relation == ">" and value == 1)
            add("p_bound_domain", impossible, "The printed probability bound is checked against the domain [0, 1].", "p")
    if "p" in v:
        add("p_range", not Decimal(0) <= v["p"] <= Decimal(1), "A numeric p-value must be between zero and one.", "p")
    if {"lower", "upper"} <= v.keys():
        low, high = v["lower"], v["upper"]
        add("ci_order", low > high, "Confidence interval endpoints must be ordered.", "lower", "upper")
        method = key(cells.get("method", {}).get("value", ""))
        if low <= high and "effect" in v and method in {"central wald", "central wald dual two sided"}:
            effect = v["effect"]
            outside = Fraction(effect) < Fraction(low) - _bound(low) - _bound(effect) or Fraction(effect) > Fraction(high) + _bound(high) + _bound(effect)
            add("effect_within_ci", outside, "A central Wald interval must contain its corresponding point estimate.", "effect", "lower", "upper", "method")
        if low <= high and {"confidence", "p", "null"} <= v.keys() and method == "central wald dual two sided" and 0 < v["confidence"] < 100 and 0 <= v["p"] <= 1:
            null = Fraction(v["null"])
            l, h = Fraction(low), Fraction(high)
            excludes = l - _bound(low) > null or h + _bound(high) < null
            includes = l + _bound(low) <= null <= h - _bound(high)
            alpha = 1 - Fraction(v["confidence"]) / 100
            alpha_bound = _bound(v["confidence"]) / 100
            p = Fraction(v["p"])
            significant = p + _bound(v["p"]) < alpha - alpha_bound
            equivalent_nonsignificant = p - _bound(v["p"]) >= alpha + alpha_bound
            add("ci_p_duality", (excludes and equivalent_nonsignificant) or (includes and significant),
                "The documented dual two-sided test and central Wald interval must agree after rounding.",
                "lower", "upper", "p", "null", "confidence", "method",
                uncertain=not ((excludes or includes) and (significant or equivalent_nonsignificant)))
    if {"events", "n"} <= v.keys():
        n, k = v["n"], v["events"]
        invalid = n <= 0 or not 0 <= k <= n or any(value != value.to_integral_value() for value in (n, k))
        add("count_domain", invalid, "Counts must be integers with 0 ≤ events ≤ denominator and denominator > 0.", "events", "n")
        if not invalid:
            for field, multiplier in (("fraction", 1), ("percent", 100)):
                if field in v:
                    reported = Fraction(v[field])
                    expected = multiplier * Fraction(k) / Fraction(n)
                    add("counts_to_" + field, not 0 <= reported <= multiplier or abs(expected - reported) > _bound(v[field]),
                        "The reported proportion or percentage must match the reported counts after rounding.", "events", "n", field)
    return checks
