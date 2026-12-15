"""Functional-site enrichment for Figure 6c and 6f (left)."""

import math
from collections import Counter

from scipy.stats import fisher_exact
from .statistics_core import positions_in

SITES = ("all", "catalytic", "binding", "modified", "lipid", "disulfide")


def add_enrichment(counts, features, learned, background):
    # Repeated selections across heads count repeatedly; background is distinct positions.
    if not learned or not background:
        return
    lc = Counter(learned)
    bg = set(background)
    lo = min(min(lc), min(bg))
    hi = max(max(lc), max(bg))
    for site in SITES:
        spans = features.get(site, [])
        if not spans:
            continue
        mask = positions_in(spans, lo, hi)
        counts[site].update(
            annotated_neighborhood_residues=sum(lc[p] for p in mask & lc.keys()),
            total_neighborhood_residues=len(learned),
            annotated_background_residues=len(bg & mask),
            total_background_residues=len(bg),
        )


def enrichment(counts):
    for site in ("all", "catalytic", "binding", "modified", "disulfide"):
        c = counts[site].copy()
        if site == "modified":
            c.update(counts["lipid"])
        a, n, b, m = (
            c[k]
            for k in ("annotated_neighborhood_residues", "total_neighborhood_residues", "annotated_background_residues", "total_background_residues")
        )
        table = [[a, n - a], [b, m - b]]
        p = fisher_exact(table, alternative="two-sided")[1]
        aa, bb, cc, dd = a, n - a, b, m - b
        if 0 in (aa, bb, cc, dd):
            aa, bb, cc, dd = [v + 0.5 for v in (aa, bb, cc, dd)]
        odds = aa * dd / (bb * cc)
        half = 1.96 * math.sqrt(sum(1 / i for i in (aa, bb, cc, dd)))
        yield dict(
            functional_site_type=site,
            **c,
            odds_ratio=odds,
            odds_ratio_ci95_lower=math.exp(math.log(odds) - half),
            odds_ratio_ci95_upper=math.exp(math.log(odds) + half),
            p_value=p,
        )
