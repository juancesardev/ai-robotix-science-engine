"""Pure operation registry for the implemented M0 calculation slice."""
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
import math


@dataclass(frozen=True)
class Change:
    value: Fraction
    operation_id: str
    formula: str
    version: str = "1"

    def decimal_text(self) -> str:
        with localcontext() as context:
            context.prec = 28
            return str(Decimal(self.value.numerator) / Decimal(self.value.denominator))


def _operands(baseline: Decimal, follow_up: Decimal) -> tuple[Fraction, Fraction]:
    if not baseline.is_finite() or not follow_up.is_finite():
        raise ValueError("operands must be finite")
    return Fraction(baseline), Fraction(follow_up)


def relative_change(baseline: Decimal, follow_up: Decimal) -> Change:
    before, after = _operands(baseline, follow_up)
    if before <= 0 or after < 0:
        raise ValueError("relative change requires positive baseline and nonnegative follow-up")
    return Change((after - before) * 100 / before, "O02.relative_change", "(follow_up - baseline) / baseline * 100")


def absolute_change(baseline: Decimal, follow_up: Decimal) -> Change:
    before, after = _operands(baseline, follow_up)
    return Change(after - before, "O02.absolute_change", "follow_up - baseline")


def percentage_point_change(baseline: Decimal, follow_up: Decimal) -> Change:
    before, after = _operands(baseline, follow_up)
    if not (0 <= before <= 100 and 0 <= after <= 100):
        raise ValueError("rates must be within 0–100 percent")
    return Change(after - before, "O02.percentage_point_change", "follow_up percent - baseline percent")


OPERATIONS = {
    "O02.relative_change": relative_change,
    "O02.absolute_change": absolute_change,
    "O02.percentage_point_change": percentage_point_change,
}


@dataclass(frozen=True)
class Statistic:
    value: Decimal
    formula: str
    exact: Fraction | None = None


def _fraction_result(value: Fraction, formula: str) -> Statistic:
    with localcontext() as context:
        context.prec = 48
        decimal = Decimal(value.numerator) / Decimal(value.denominator)
    return Statistic(decimal, formula, value)


def summarize(operation: str, values: tuple[Decimal, ...]) -> Statistic:
    if not values or any(not value.is_finite() for value in values):
        raise ValueError("complete finite observations required")
    data = [Fraction(value) for value in values]
    n = len(data)
    total = sum(data)
    if operation == "sum":
        return _fraction_result(total, "sum(x)")
    if operation == "mean":
        return _fraction_result(total / n, "sum(x) / n")
    if operation == "median":
        ordered = sorted(data)
        return _fraction_result((ordered[(n - 1) // 2] + ordered[n // 2]) / 2, "middle value(s) in sorted observations")
    if operation not in {"sample_sd", "population_sd", "sem", "sample_variance", "population_variance"}:
        raise ValueError("unsupported statistic or unspecified variance convention")
    ddof = int(operation in {"sample_sd", "sem", "sample_variance"})
    if n <= ddof:
        raise ValueError("not enough observations for the declared convention")
    mean = total / n
    variance = sum((value - mean) ** 2 for value in data) / (n - ddof)
    if operation.endswith("_variance"):
        return _fraction_result(variance, f"sum((x - mean)^2) / (n - {ddof})")
    formula = f"sqrt(sum((x - mean)^2) / (n - {ddof}))"
    if operation == "sem":
        variance /= n
        formula += " / sqrt(n)"
    with localcontext() as context:
        context.prec = 48
        return Statistic((Decimal(variance.numerator) / Decimal(variance.denominator)).sqrt(), formula)


def count_or_rate(operation: str, numerator: int, denominator: int) -> Statistic:
    if denominator <= 0 or numerator < 0 or (operation != "ratio" and numerator > denominator):
        raise ValueError("invalid counts or empty population")
    if operation == "count":
        return _fraction_result(Fraction(numerator), "count(matching observations)")
    if operation == "proportion":
        return _fraction_result(Fraction(numerator, denominator), "matching observations / eligible observations")
    if operation == "percentage":
        return _fraction_result(100 * Fraction(numerator, denominator), "100 * matching observations / eligible observations")
    if operation == "ratio":
        return _fraction_result(Fraction(numerator, denominator), "numerator category count / denominator category count")
    raise ValueError("unsupported count-based operation")


def exact_binomial(successes: int, trials: int, null: Decimal, alternative: str) -> Statistic:
    """Exact tail mass under independent Bernoulli trials."""
    if not 1 <= trials <= 512 or not 0 <= successes <= trials or not 0 < null < 1:
        raise ValueError("binomial requires valid counts, 1–512 trials and a null probability between 0 and 1")
    if alternative not in {"one-sided less", "one-sided greater", "two-sided"}:
        raise ValueError("binomial requires an explicit alternative")
    probability = Fraction(null)
    if probability.denominator > 10**12:
        raise ValueError("binomial null probability exceeds exact arithmetic budget")
    p, q = probability.numerator, probability.denominator - probability.numerator
    masses = [math.comb(trials, k) * p**k * q**(trials-k) for k in range(trials + 1)]
    if alternative == "two-sided":
        tail = sum(mass for mass in masses if mass <= masses[successes])
        formula = "sum of binomial masses at most the observed outcome mass"
    elif alternative == "one-sided less":
        tail = sum(masses[:successes+1])
        formula = "P(X <= observed successes)"
    else:
        tail = sum(masses[successes:])
        formula = "P(X >= observed successes)"
    return _fraction_result(Fraction(tail, probability.denominator**trials), formula)


def welch(operation: str, first: tuple[Decimal, ...], second: tuple[Decimal, ...]) -> Statistic:
    """Compute an unpaired Welch test for explicitly independent groups."""
    if operation not in {"welch_t", "welch_p_two_sided"}:
        raise ValueError("unsupported Welch operation")
    if min(len(first), len(second)) < 2 or any(not value.is_finite() for value in (*first, *second)):
        raise ValueError("Welch requires two complete samples of at least two observations")
    groups = [tuple(map(Fraction, group)) for group in (first, second)]
    means = [sum(group) / len(group) for group in groups]
    sample_terms = [
        sum((value - mean) ** 2 for value in group) / ((len(group) - 1) * len(group))
        for group, mean in zip(groups, means, strict=True)
    ]
    if not all(sample_terms):
        raise ValueError("constant groups are outside the Welch profile")
    denominator = sum(sample_terms)
    degrees_of_freedom = denominator**2 / sum(
        term**2 / (len(group) - 1) for term, group in zip(sample_terms, groups, strict=True)
    )
    with localcontext() as context:
        context.prec = 48
        variance = Decimal(denominator.numerator) / Decimal(denominator.denominator)
        delta = means[0] - means[1]
        statistic = Decimal(delta.numerator) / Decimal(delta.denominator) / variance.sqrt()
    if operation == "welch_t":
        return Statistic(statistic, "(mean(first) - mean(second)) / sqrt(s1²/n1 + s2²/n2)")
    from scipy.special import stdtr
    probability = 2 * float(stdtr(float(degrees_of_freedom), -abs(float(statistic))))
    if not math.isfinite(probability) or not 0 < probability <= 1:
        raise ValueError("Welch tail probability is outside the numerical profile")
    return Statistic(Decimal(str(probability)), "2 * Student-t CDF(-abs(t), Welch-Satterthwaite df)")


def change_of_aggregates(unit: str, baseline: Statistic, follow_up: Statistic) -> Statistic:
    before, after = baseline.exact, follow_up.exact
    if before is None or after is None:
        raise ValueError("an exact descriptive aggregate is required for period comparison")
    delta = after - before
    if unit == "%":
        if before <= 0 or after < 0:
            raise ValueError("relative change requires positive baseline and nonnegative follow-up")
        return _fraction_result(100 * delta / before, "100 * (follow-up aggregate - baseline aggregate) / baseline aggregate")
    if unit == "percentage points" and not (0 <= before <= 100 and 0 <= after <= 100):
        raise ValueError("rates must be within 0–100 percent")
    return _fraction_result(delta, "follow-up aggregate - baseline aggregate")


def _float_stat(value: float, formula: str) -> Statistic:
    if not math.isfinite(value):
        raise ValueError("non-finite statistic")
    return Statistic(Decimal(str(value)), formula)


def _probability(value: float, formula: str) -> Statistic:
    if not 0 < value <= 1:
        raise ValueError("tail probability is outside the numerical profile")
    return _float_stat(value, formula)


def contingency(operation: str, a: int, b: int, c: int, d: int) -> Statistic:
    """Rows are first and second groups; columns are event and non-event."""
    from scipy.stats import chi2_contingency, fisher_exact

    if min(a, b, c, d) < 0 or not all((a + b, c + d, a + c, b + d)):
        raise ValueError("positive group and outcome margins are required")
    if operation == "odds_ratio":
        if not b * c:
            raise ValueError("odds ratio is undefined without a zero-cell policy")
        return _fraction_result(Fraction(a * d, b * c), "first event odds / second event odds")
    if operation == "risk_ratio":
        if not c:
            raise ValueError("risk ratio requires positive referent risk")
        return _fraction_result(Fraction(a * (c + d), c * (a + b)), "first event proportion / second event proportion")
    if operation == "fisher_p":
        p = fisher_exact(((a, b), (c, d)), alternative="two-sided").pvalue
        return _probability(float(p), "two-sided Fisher exact probability at fixed margins")
    if operation not in {"chi2", "chi2_p"}:
        raise ValueError("unsupported contingency operation")
    result = chi2_contingency(((a, b), (c, d)), correction=False)
    if float(result.expected_freq.min()) < 5:
        raise ValueError("Pearson chi-square requires all expected cells to be at least five")
    if operation == "chi2":
        return _float_stat(float(result.statistic), "Pearson sum((observed - expected)^2 / expected), no correction")
    return _probability(float(result.pvalue), "upper chi-square tail (1 df, Pearson, no correction)")


def paired_numeric(operation: str, x: tuple[Decimal, ...], y: tuple[Decimal, ...]) -> Statistic:
    from scipy.stats import spearmanr

    if len(x) != len(y) or len(x) < 3 or any(not v.is_finite() for v in (*x, *y)):
        raise ValueError("paired statistics require at least three complete numeric pairs")
    n = len(x)
    first, second = [Fraction(v) for v in x], [Fraction(v) for v in y]
    mean_x, mean_y = sum(first) / n, sum(second) / n
    xx = sum((v - mean_x)**2 for v in first)
    yy = sum((v - mean_y)**2 for v in second)
    xy = sum((a - mean_x) * (b - mean_y) for a, b in zip(first, second, strict=True))
    if operation in {"paired_t", "paired_t_p"}:
        return one_sample(operation, tuple(b - a for a, b in zip(x, y, strict=True)), Decimal(0))
    if not xx or not yy:
        raise ValueError("nonconstant measurements are required")
    if operation == "ols_slope":
        return _fraction_result(xy / xx, "slope of response on predictor with intercept = Sxy/Sxx")
    if operation == "ols_r2":
        return _fraction_result(xy**2 / (xx * yy), "simple OLS with intercept R² = Sxy²/(Sxx*Syy)")
    if operation == "pearson_r":
        return _float_stat(math.copysign(math.sqrt(float(xy**2 / (xx * yy))), float(xy)), "Pearson r = Sxy/sqrt(Sxx*Syy)")
    if operation == "spearman_r":
        r = spearmanr([float(v) for v in x], [float(v) for v in y]).statistic
        return _float_stat(float(r), "Pearson correlation of average ranks (Spearman rho)")
    raise ValueError("unsupported paired operation")


def one_sample(operation: str, values: tuple[Decimal, ...], null: Decimal, sigma: Decimal | None = None) -> Statistic:
    from scipy.stats import norm, t

    if len(values) < 2 or not null.is_finite() or any(not value.is_finite() for value in values):
        raise ValueError("complete sample, null and at least two values are required")
    mean = summarize("mean", values).value
    if operation in {"z", "z_p"}:
        if sigma is None or not sigma.is_finite() or sigma <= 0:
            raise ValueError("a positive known population SD is required for Z")
        z = float((mean - null) / sigma) * math.sqrt(len(values))
        if operation == "z_p":
            return _probability(float(2 * norm.sf(abs(z))), "two-sided normal tail")
        return _float_stat(z, "(mean - null) / (known sigma / sqrt(n))")
    if operation not in {"one_sample_t", "one_sample_t_p", "paired_t", "paired_t_p"}:
        raise ValueError("unsupported one-sample test")
    standard_error = summarize("sem", values).value
    if not standard_error:
        raise ValueError("sample standard error must be positive")
    statistic = float((mean - null) / standard_error)
    if operation.endswith("_p"):
        return _probability(float(2 * t.sf(abs(statistic), len(values) - 1)), "two-sided Student t tail (n-1 df)")
    return _float_stat(statistic, "(mean - null) / sample standard error")


def mean_confidence_interval(values: tuple[Decimal, ...], percent: Decimal) -> tuple[Statistic, Decimal]:
    from scipy.stats import t

    if not 0 < percent < 100:
        raise ValueError("confidence level must be between 0 and 100 percent")
    mean = summarize("mean", values).value
    sem = summarize("sem", values).value
    if sem <= 0:
        raise ValueError("the sample standard error must be positive")
    df = len(values) - 1
    if df == 2:
        # For a Student t distribution with 2 df, central coverage is
        # q / sqrt(q*q + 2). Invert analytically to avoid inverse-CDF error.
        with localcontext() as context:
            context.prec = 48
            coverage = percent / 100
            critical = coverage * (2 / (1 - coverage**2)).sqrt()
    else:
        critical = Decimal(str(t.isf(float((100 - percent) / 200), df)))
    if not critical.is_finite():
        raise ValueError("confidence level is beyond numerical resolution")
    radius = critical * sem
    return Statistic(mean - radius, "sample mean ± Student t critical value × sample standard error"), mean + radius
