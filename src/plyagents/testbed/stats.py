from __future__ import annotations

import numpy as np
from plybench.analysis.statistics.intervals import percentile_bootstrap_ci


# the mean over states with its 95% percentile bootstrap interval, as text; the generator is shared by the calls of an analysis, so its order is part of
# the result
def interval(values: list[float], rng: np.random.Generator) -> str:
    mean, lower, upper = percentile_bootstrap_ci(values, rng).unwrap()
    return f"{mean:.2f} [{lower:.2f}, {upper:.2f}]"


def difference(values: list[float], rng: np.random.Generator) -> str:
    d, lower, upper = percentile_bootstrap_ci(values, rng).unwrap()
    return f"{d:+.2f} [{lower:+.2f}, {upper:+.2f}]" + (", excludes 0" if lower > 0 or upper < 0 else ", includes 0")
