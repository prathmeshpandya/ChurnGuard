"""Unit tests for the business-cost threshold (threshold.py).

Small hand-made examples, so the right answer can be worked out on paper.
"""

import numpy as np
import pytest

from churnguard.threshold import THRESHOLDS, find_best_threshold, total_cost

# 2 churners (1) and 2 customers who stayed (0), with the model's churn probabilities.
Y_TRUE = [1, 1, 0, 0]
PROBABILITY = [0.9, 0.2, 0.8, 0.1]


def test_total_cost_counts_each_mistake_type():
    # At 0.5: customer 2 (churner, 0.2) is missed -> 5; customer 3 (stayed, 0.8) is a false alarm -> 1.
    assert total_cost(Y_TRUE, PROBABILITY, 0.5, cost_missed=5, cost_false_alarm=1) == 6


@pytest.mark.parametrize(
    ("threshold", "expected"),
    [
        (0.0, 2.0),   # everyone flagged: no churner missed, both stayers are false alarms -> 2 x 1
        (0.95, 10.0),  # nobody flagged: both churners missed -> 2 x 5
    ],
)
def test_total_cost_extremes(threshold, expected):
    # parametrize runs this test once per (threshold, expected) pair above.
    assert total_cost(Y_TRUE, PROBABILITY, threshold, cost_missed=5, cost_false_alarm=1) == expected


def test_best_threshold_on_perfectly_separated_data():
    # Every churner scores above every stayer, so some threshold makes no mistakes at all.
    threshold, costs = find_best_threshold([0, 0, 1, 1], [0.1, 0.2, 0.7, 0.9], 5, 1)
    assert costs.min() == 0
    assert len(costs) == len(THRESHOLDS)  # one cost per candidate threshold
    assert 0.2 < threshold <= 0.7          # between the highest stayer and the lowest churner


def test_dearer_missed_churners_never_raise_the_threshold():
    # The business idea behind Day 5: the more a missed churner costs, the more customers we flag,
    # i.e. the threshold can only go down (or stay the same), never up.
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=500)
    # Noisy but informative probabilities: churners tend to score higher.
    probability = np.clip(0.3 * y + rng.uniform(0, 0.7, size=500), 0, 1)

    thresholds = [find_best_threshold(y, probability, cost, 1)[0] for cost in (1, 2, 5, 10)]
    assert thresholds == sorted(thresholds, reverse=True)
