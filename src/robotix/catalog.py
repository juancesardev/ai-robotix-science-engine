"""Method families and executable scope for deterministic routing."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Method:
    identifier: str
    family: str
    formula: str
    roles: tuple[str, ...]
    scale: str
    assumptions: tuple[str, ...]
    reference: str


COUNT_ROLES = ("event_count", "population_count")
COUNTS = ("literal non-negative integers", "positive denominator", "event subset of the stated population")
COMPARE = (*COUNTS, "explicit reference group", "comparable definition and denominator for both groups")
AGGREGATES = {
    name: Method(name, family, formula, roles, scale, assumptions, reference)
    for name, family, formula, roles, scale, assumptions, reference in (
        ("published_proportion", "counts", "events / population", COUNT_ROLES, "proportion", COUNTS, "definition of a sample proportion"),
        ("published_percentage", "counts", "100 × events / population", COUNT_ROLES, "%", COUNTS, "definition of a sample percentage"),
        ("published_ratio", "group_comparison", "(events / population) / (reference events / reference population)",
         COUNT_ROLES, "ratio", COMPARE, "ratio of two explicitly identified sample proportions"),
        ("published_difference", "group_comparison", "events / population − reference events / reference population",
         COUNT_ROLES, "proportion", COMPARE, "difference of two explicitly identified sample proportions"),
        ("published_odds_ratio", "group_comparison", "odds of comparison group / odds of reference group",
         COUNT_ROLES, "ratio", COMPARE, "cross-product ratio for two groups with events and non-events"),
        ("published_wilson", "counts", "Wilson score interval for a binomial proportion", COUNT_ROLES, "proportion",
         (*COUNTS, "independent Bernoulli trials", "explicit confidence level"), "Wilson, JASA (1927), doi:10.1080/01621459.1927.10502953"),
        ("published_sensitivity", "diagnostic", "TP / (TP + FN)", ("true_positives", "false_negatives"), "proportion",
         ("literal non-negative integers", "positive denominator", "same reference standard and confirmed population"),
         "definition of diagnostic sensitivity conditional on reference-positive status"),
        ("published_specificity", "diagnostic", "TN / (TN + FP)", ("true_negatives", "false_positives"), "proportion",
         ("literal non-negative integers", "positive denominator", "same reference standard and confirmed population"),
         "definition of diagnostic specificity conditional on reference-negative status"),
    )
}

PRIMARY = {
    name: family
    for family, names in {
        "descriptive": "mean median sum sample_sd population_sd sample_variance population_variance sem",
        "counts": "count percentage proportion ratio binomial_p wilson_ci",
        "group_comparison": "period_change welch_t welch_p_two_sided risk_difference katz_rr_ci odds_ratio risk_ratio",
        "association": "fisher_p chi2 chi2_p pearson_r spearman_r",
        "inference": "paired_t paired_t_p one_sample_t one_sample_t_p z z_p confidence_interval",
        "prediction": "ols_slope ols_r2 multiple_ols adjusted_logistic",
        "diagnostic": "sensitivity specificity ppv npv",
        "survival": "kaplan_meier",
    }.items()
    for name in names.split()
}


def family_for(operation):
    if operation in AGGREGATES:
        return AGGREGATES[operation].family
    return PRIMARY.get(operation)
