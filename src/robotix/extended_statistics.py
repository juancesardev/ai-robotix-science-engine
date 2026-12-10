"""Bounded statistical contracts for diagnostic, adjusted and survival estimates."""
from decimal import Decimal, localcontext
from fractions import Fraction

import math

from .science import Statistic, _float_stat, _fraction_result


def diagnostic(operation: str, tp: int, fp: int, tn: int, fn: int) -> Statistic:
    if min(tp, fp, tn, fn) < 0 or not tp + fp + tn + fn:
        raise ValueError("invalid diagnostic counts")
    ratios = {
        "sensitivity": (tp, tp + fn, "TP / (TP + FN)"),
        "specificity": (tn, tn + fp, "TN / (TN + FP)"),
        "ppv": (tp, tp + fp, "TP / (TP + FP)"),
        "npv": (tn, tn + fn, "TN / (TN + FN)"),
    }
    if operation not in ratios:
        raise ValueError("unsupported diagnostic operation")
    numerator, denominator, formula = ratios[operation]
    if not denominator:
        raise ValueError("diagnostic denominator is zero")
    return _fraction_result(Fraction(numerator, denominator), formula)


def _normal_critical(level: Decimal) -> Decimal:
    if not Decimal(0) < level < Decimal(100):
        raise ValueError("invalid confidence level")
    from scipy.special import ndtri

    critical = -float(ndtri(float((100 - level) / 200)))
    if not math.isfinite(critical) or critical <= 0:
        raise ValueError("confidence level outside numerical profile")
    return Decimal(str(critical))


def wilson(events: int, size: int, level: Decimal) -> tuple[Statistic, Decimal]:
    if size <= 0 or not 0 <= events <= size:
        raise ValueError("invalid binomial denominator")
    with localcontext() as ctx:
        ctx.prec = 48
        z = _normal_critical(level)
        p = Decimal(events) / size
        adjustment = 1 + z*z / size
        center = (p + z*z / (2*size)) / adjustment
        width = z * (p*(1-p)/size + z*z/(4*size*size)).sqrt() / adjustment
        return Statistic(max(Decimal(0), center-width), "Wilson score interval without continuity correction"), min(Decimal(1), center+width)


def risk_effect(
    operation: str, events_a: int, size_a: int, events_b: int, size_b: int, level: Decimal,
) -> tuple[Statistic, Decimal | None]:
    if min(size_a, size_b) <= 0 or not 0 <= events_a <= size_a or not 0 <= events_b <= size_b:
        raise ValueError("invalid risk denominators")
    a, b = Fraction(events_a, size_a), Fraction(events_b, size_b)
    if operation == "risk_difference":
        return _fraction_result(a-b, "risk(first group) − risk(second group)"), None
    if operation != "katz_rr_ci" or not 0 < events_a < size_a or not 0 < events_b < size_b:
        raise ValueError("Katz log risk interval requires event and non-event observations in each group")
    with localcontext() as ctx:
        ctx.prec = 48
        ratio = Decimal(events_a * size_b) / Decimal(events_b * size_a)
        se = (1/Decimal(events_a) - 1/Decimal(size_a) + 1/Decimal(events_b) - 1/Decimal(size_b)).sqrt()
        radius = _normal_critical(level) * se
        center = ratio.ln()
        return Statistic((center-radius).exp(), "Katz log risk ratio ± z × standard error"), (center+radius).exp()


def regression(operation: str, columns: tuple[tuple[Decimal, ...], ...], response: tuple[Decimal, ...]) -> Statistic:
    """Coefficient of the first predictor, with intercept and complete cases."""
    import numpy as np
    from scipy.special import expit

    if not 2 <= len(columns) <= 4:
        raise ValueError("declare the target predictor and at least one control")
    size = len(response)
    if any(len(col) != size for col in columns) or size <= len(columns) + 1:
        raise ValueError("insufficient complete observations for an adjusted coefficient")
    y = np.asarray(response, dtype=float)
    x = np.column_stack((np.ones(size), *[np.asarray(col, dtype=float) for col in columns]))
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("non-finite regression inputs")
    if np.linalg.matrix_rank(x) != x.shape[1] or np.linalg.cond(x) > 10**8:
        raise ValueError("predictors are singular or numerically ill-conditioned")
    if operation == "multiple_ols":
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        return _float_stat(float(beta[1]), "unweighted ordinary least squares, with intercept and controls")
    if operation != "adjusted_logistic" or set(y) != {0.0, 1.0}:
        raise ValueError("adjusted logistic regression requires both binary outcomes coded 0 and 1")
    beta = np.zeros(x.shape[1])
    for _ in range(80):
        linear = x @ beta
        mu = expit(linear)
        weight = mu * (1 - mu)
        if not np.isfinite(linear).all() or np.min(weight) < 1e-9:
            raise ValueError("logistic fit has possible separation or extreme leverage")
        hessian = x.T @ (x * weight[:, None])
        if np.linalg.cond(hessian) > 10**10:
            raise ValueError("logistic information matrix is ill-conditioned")
        delta = np.linalg.solve(hessian, x.T @ (y - mu))
        beta += delta
        if np.linalg.norm(delta, ord=np.inf) <= 1e-10:
            return _float_stat(float(beta[1]), "unpenalized binary logit maximum likelihood, with intercept and controls")
    raise ValueError("binary logit failed to converge")


def kaplan_meier(times: tuple[Decimal, ...], events: tuple[int, ...], at_time: Decimal) -> Statistic:
    if len(times) != len(events) or len(times) < 2 or not at_time.is_finite() or at_time < 0:
        raise ValueError("survival requires a nonnegative time and complete subject pairs")
    if any(not time.is_finite() or time < 0 for time in times) or any(event not in (0, 1) for event in events):
        raise ValueError("survival times or binary event coding are invalid")
    if at_time > max(times):
        raise ValueError("requested survival is outside observed follow-up")
    exits: dict[Decimal, list[int]] = {}
    for time, event in zip(times, events, strict=True):
        count = exits.setdefault(time, [0, 0])
        count[0] += 1
        count[1] += event
    risk, result = len(times), Fraction(1)
    for time, (count, failures) in sorted(exits.items()):
        if time > at_time:
            break
        result *= Fraction(risk - failures, risk)
        risk -= count
    return _fraction_result(result, "Kaplan–Meier product over event times; events precede tied censoring")
