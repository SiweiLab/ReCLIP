"""Measure functional-site enrichment and domain co-localization by distance category (Figure 6f)."""

from collections import Counter, defaultdict
import numpy as np
from .functional_site_enrichment import add_enrichment, enrichment
from .domain_colocalization import domain_result
from .statistics_core import positions_in, records, write
from .config import SEQ_CUTOFF_AA, STRUCT_CUTOFF_A

GROUPS = ("seq_proximal", "seq_distant_struct_proximal", "seq_struct_distant")
LABELS = (
    "Proximal in sequence",
    "Distant in sequence, proximal in structure",
    "Distant in both sequence and structure",
)


def category(q, p, d):
    if abs(q - p) <= SEQ_CUTOFF_AA:
        return 0
    if d is not None:
        if d <= STRUCT_CUTOFF_A["proximal"]:
            return 1
        if d >= STRUCT_CUTOFF_A["distant"]:
            return 2
    return None


def stratify(data, out, ann):
    # Fixed query and head order keeps the random control reproducible.
    qs = sorted(records(data / "residue_geometry.jsonl.gz"), key=lambda r: r["key"])
    if len({q["key"] for q in qs}) != len(qs):
        raise ValueError("Duplicate mutation query")
    counts = [defaultdict(Counter) for _ in GROUPS]
    totals = [Counter() for _ in GROUPS]
    proteins = [set() for _ in GROUPS]
    rngs = [np.random.default_rng(20260818 + i + 2000) for i in range(3)]
    for row in qs:
        uid = row["protein"]
        q = row["query"]
        pools = [[] for _ in GROUPS]
        heads = [{} for _ in GROUPS]
        if len(row["background_positions"]) != len(row["background_distances"]):
            raise ValueError(row["key"])
        for p, d in zip(row["background_positions"], row["background_distances"]):
            g = category(q, p, d)
            if g is not None:
                pools[g].append(p)
        for h, ps, ds in row["heads"]:
            if len(ps) != 5 or len(ds) != 5:
                raise ValueError(row["key"])
            for p, d in zip(ps, ds):
                g = category(q, p, d)
                if g is not None:
                    heads[g].setdefault(h, []).append(p)
        for i, (hs, bg, rng, t) in enumerate(zip(heads, pools, rngs, totals)):
            if not hs:
                continue
            if len(set(bg)) != len(bg):
                raise ValueError(f"Duplicate candidate in {row['key']}")
            t["mutation_queries"] += 1
            proteins[i].add(uid)
            t["eligible_positions"] += len(bg)
            t["ranked_pairs"] += sum(map(len, hs.values()))
            # Include a head only if the category has at least as many eligible positions.
            top = [p for ps in hs.values() if len(ps) <= len(bg) for p in ps]
            add_enrichment(counts[i], ann[uid]["features"], top, bg)
            pool = [p for p in bg if p != q]
            spans = [ab for ab in ann[uid]["domains"] if ab[0] <= q <= ab[1]]
            flat = [p for ps in hs.values() for p in ps]
            allowed = (
                positions_in(spans, min(flat + pool), max(flat + pool))
                if spans
                else set()
            )
            for h, ps in sorted(hs.items(), key=lambda v: str(v[0])):
                if len(pool) < len(ps):
                    continue
                picked = [
                    pool[j] for j in rng.choice(len(pool), size=len(ps), replace=False)
                ]
                # Draw controls before applying the domain-annotation filter.
                if spans:
                    t["domain_n"] += 1
                    t["learned"] += int(allowed.issuperset(ps))
                    t["random"] += int(allowed.issuperset(picked))
    write(
        out / "category_sizes.csv",
        (
            dict(
                distance_category=g,
                distance_category_label=LABELS[i],
                mutation_queries=t["mutation_queries"],
                proteins=len(proteins[i]),
                neighborhood_residue_selections=t["ranked_pairs"],
                eligible_background_positions=t["eligible_positions"],
            )
            for i, (g, t) in enumerate(zip(GROUPS, totals))
        ),
    )
    write(
        out / "enrichment_by_category.csv",
        (dict(distance_category=g, **r) for g, c in zip(GROUPS, counts) for r in enrichment(c)),
    )
    write(
        out / "domain_colocalization_by_category.csv",
        (
            dict(distance_category=g, **domain_result(t["learned"], t["random"], t["domain_n"]))
            for g, t in zip(GROUPS, totals)
        ),
    )
