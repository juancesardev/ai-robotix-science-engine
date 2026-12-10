"""Bind a located result to an explicitly scoped method and a local schema."""
from dataclasses import asdict, replace
import re

from .prose import P_MENTION
from .prose_audit import GROUP_COLUMNS, _fields
from .retrieval import key
from .scientific_context import NEGATIVE, methods
from .scientific_shape import header_evidence


PROBABILITY_METHODS = {
    "fisher_p": r"\bfisher(?:'s)? exact(?: test)?\b",
    "welch_p_two_sided": r"\bwelch(?:'s)? (?:unequal variance )?t[ -]test\b",
    "chi2_p": r"\b(?:uncorrected pearson chi[ -]square|pearson chi[ -]square without(?: continuity)? correction)\b",
}
TWO_SIDED = re.compile(r"\b(?:two[ -]sided|two[ -]tailed|bilateral)\b", re.I)
COMPARISON = re.compile(r"\b(?:between|compar\w*|versus|differ\w*)\b", re.I)
UNSUPPORTED_DESIGN = re.compile(r"\b(?:adjusted|clustered|matched pairs|paired samples|propensity|weighted|one[ -]sided|"
                                r"post[ -]hoc|imputed|stratified|multivariable|repeated[ -]measures)\b", re.I)
MODEL_FAMILIES = {"fisher_p", "welch_t", "chi2", "wilcoxon", "independent_t_test", "paired_t",
                  "z_test", "f_test", "logistic_regression", "cox_regression"}


def _mentions(text, term):
    return bool(term and re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text))


def _probability_methods(sentence):
    if sentence.section in {"references", "bibliography"} or NEGATIVE.search(sentence.text) or re.search(
            r"\b(?:not|instead of|neither|previous studies|other studies)\b", sentence.text, re.I):
        return ()
    return tuple(operation for operation, pattern in PROBABILITY_METHODS.items()
                 if re.search(pattern, sentence.text, re.I) and (operation == "chi2_p" or TWO_SIDED.search(sentence.text)))


def _schema_for_probability(table, anchor):
    fields = _fields(table)
    grouping = [column for column, name, _ in fields if name in GROUP_COLUMNS]
    if len(grouping) != 1 or not table.rows:
        return []
    group, = grouping
    outcome_fields = [(column, name, unit) for column, name, unit in fields
                      if column != group and name not in GROUP_COLUMNS and name != "id" and not name.endswith(" id")
                      and len(name) >= 2 and _mentions(anchor, name)]
    if not outcome_fields or not COMPARISON.search(anchor):
        return []
    labels = {key(row.values[group]) for row in table.rows if group not in row.invalid}
    groups = sorted((label for label in labels if _mentions(anchor, label)), key=anchor.find)
    # Comparators come from the wording of the result and must occur in the table.
    if len(groups) != 2:
        return []
    return [(column, name, unit, group, groups) for column, name, unit in outcome_fields]


def _event(table, column, metric, anchor):
    labels = {key(row.values[column]) for row in table.rows if column not in row.invalid}
    if len(labels) != 2:
        return None
    named = [label for label in labels if label and re.search(
        rf"(?<!\w){re.escape(metric)} (?:equal to |coded as |category |is )?{re.escape(label)}(?!\w)", anchor)]
    return named[0] if len(named) == 1 else None


def bind_probability(claim, document, related_documents, tables, leads, nominations=()):
    """Find one supported method for a real, uniquely scoped probability statement.

    The model can nominate where to inspect. Names, groups and units must come
    from literal study evidence. All competing schema and method matches remain visible.
    """
    if claim.operation != "reported_p":
        return None, None, {}
    anchor = next((sentence for sentence in document if sentence.evidence == claim.evidence), None)
    if anchor is None or len(list(P_MENTION.finditer(anchor.text))) != 1 or UNSUPPORTED_DESIGN.search(anchor.text):
        return None, None, {"reason": "RESULT_SCOPE_AMBIGUOUS_OR_UNSUPPORTED"}
    phrase = key(anchor.text)
    nominated = set(nominations)
    ranked = {item.citation: i for i, item in enumerate(leads)}
    source_sentences = [sentence for doc in (document, *related_documents) for sentence in doc
                        if sentence.section not in {"references", "bibliography"}]
    potential = [(sentence, methods(sentence.text) & MODEL_FAMILIES, _probability_methods(sentence))
                 for sentence in source_sentences if len(sentence.text) <= 700]
    potential = [(sentence, names, operations) for sentence, names, operations in potential if names or operations]
    if len(potential) > 128:
        return None, None, {"reason": "METHOD_EVIDENCE_BUDGET", "method_mentions": len(potential)}
    potential.sort(key=lambda item: (item[0].evidence not in nominated, ranked.get(item[0].evidence, len(ranked))))
    options, conflicts, examined = {}, set(), []
    for table in tables:
        if not table.complete:
            continue
        applicable = _schema_for_probability(table, phrase)
        for column, metric, unit, group, groups in applicable:
            examined.append(asdict(header_evidence(table, column)))
            for sentence, names, operations in potential:
                text = key(sentence.text)
                if not all(_mentions(text, name) for name in (metric, *groups)) or not COMPARISON.search(text):
                    continue
                if len(names) != 1 or not operations or UNSUPPORTED_DESIGN.search(sentence.text):
                    conflicts.add((metric, tuple(groups)))
                    continue
                for operation in operations:
                    if operation == "welch_p_two_sided":
                        if unit and not (_mentions(phrase, key(unit)) or _mentions(text, key(unit))):
                            continue
                        category = None
                    else:
                        category = _event(table, column, metric, phrase) or _event(table, column, metric, text)
                        if unit or not category:
                            continue
                    typed = replace(claim, operation=operation, metric=metric, group=groups[0], second_group=groups[1],
                                    category=category, metric_unit=unit or None, declared_method=operation)
                    semantic_key = operation, metric, tuple(groups), category, unit
                    options.setdefault(semantic_key, (typed, sentence, table, column, group))
    evidence = {"examined_columns": examined[:32], "examined_column_count": len(examined),
                "linked_method_candidates": sorted({identifier[0] for identifier in options}),
                "method_mentions": len(potential)}
    if len(options) != 1 or any((item[1], item[2]) in conflicts for item in options):
        reason = "COMPETING_METHODS_OR_SCOPE" if len(options) > 1 or options and conflicts else "NO_VERIFIED_METHOD_AND_OPERANDS"
        return None, None, dict(evidence, reason=reason)
    typed, sentence, table, column, group = next(iter(options.values()))
    return typed, sentence, dict(evidence, reason="LITERAL_METHOD_AND_SCOPE_LINKED", method=typed.operation,
                                method_location=asdict(sentence.evidence),
                                nominated_method_validated=sentence.evidence in nominated,
                                operand_headers=[asdict(header_evidence(table, index)) for index in (column, group)])
