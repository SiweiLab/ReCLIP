"""Domain co-localization for Figure 6e and 6f (right)."""

import math
from statistics import NormalDist

from scipy.stats import fisher_exact


def wilson(k, n):
    z = NormalDist().inv_cdf(0.975)
    p = k / n
    t = z * z / n
    center = (p + t / 2) / (1 + t)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + t)
    return center - half, center + half


def domain_result(x, y, n):
    xl, xh = wilson(x, n)
    yl, yh = wilson(y, n)
    return dict(
        paired_neighborhoods=n,
        colocalized_learned_neighborhoods=x,
        colocalized_random_residue_sets=y,
        learned_domain_colocalization_fraction=x / n,
        learned_fraction_ci95_lower=xl,
        learned_fraction_ci95_upper=xh,
        random_domain_colocalization_fraction=y / n,
        random_fraction_ci95_lower=yl,
        random_fraction_ci95_upper=yh,
        fold_enrichment=x / y,
        p_value=fisher_exact([[x, n - x], [y, n - y]], alternative="two-sided")[1],
    )
