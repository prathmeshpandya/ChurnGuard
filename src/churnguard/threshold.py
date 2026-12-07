"""Choose the churn-probability cut-off by what mistakes cost the business.

The model outputs a probability. A cut-off (threshold) turns it into a decision:
    probability >= threshold  ->  "will churn"  ->  send a retention offer
The default 0.5 treats both mistakes as equally bad. They aren't: losing a customer usually
costs far more than an unneeded discount. So we try every threshold and keep the cheapest.
"""

import numpy as np

# Candidate thresholds: 0.05, 0.06, ..., 0.95. round() removes float noise like 0.30000000004.
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)


def total_cost(
    y_true, churn_probability, threshold: float, cost_missed: float, cost_false_alarm: float
) -> float:
    """Cost of all mistakes at one threshold. Correct predictions cost 0."""
    churned = np.asarray(y_true) == 1
    flagged = np.asarray(churn_probability) >= threshold
    missed = np.sum(churned & ~flagged)        # really churned, we said "stays"  (false negative)
    false_alarms = np.sum(~churned & flagged)  # really stayed, we said "churns"  (false positive)
    return float(missed * cost_missed + false_alarms * cost_false_alarm)


def find_best_threshold(
    y_true, churn_probability, cost_missed: float, cost_false_alarm: float
) -> tuple[float, np.ndarray]:
    """Return (cheapest threshold, cost at every threshold in THRESHOLDS).

    Call this with predictions on data the model did NOT train on (cross-validation
    predictions), never with the test set, or the test score is no longer honest.
    """
    costs = np.array([
        total_cost(y_true, churn_probability, t, cost_missed, cost_false_alarm) for t in THRESHOLDS
    ])
    # argmin = position of the smallest cost (the first one, if several tie).
    return float(THRESHOLDS[costs.argmin()]), costs
