"""Calculate biological interpretation statistics from the supplied residue neighborhoods."""

import argparse
import csv
import gzip
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from neighborhood_strata.functional_site_enrichment import add_enrichment, enrichment
from neighborhood_strata.domain_colocalization import domain_result
from neighborhood_strata.statistics_core import positions_in, records, write
from neighborhood_strata.stratify_neighborhoods import stratify

BASE = Path(__file__).resolve().parent
AA = "ACDEFGHIKLMNPQRSTVWY"


def unstratified_statistics(data, out, ann):
    pairs = defaultdict(dict)
    with gzip.open(data / "paired_distances.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            key = (r["panel"], r["comparison"])
            i = r["paired_observation_id"]
            if i in pairs[key]:
                raise ValueError(f"Duplicate pair {key} {i}")
            pairs[key][i] = [float(r["learned_neighborhood_mean_distance"]), float(r["random_residue_mean_distance"])]
    distances = []
    for (panel, label), items in pairs.items():
        x, y = np.asarray(list(items.values())).T
        if not np.isfinite([x, y]).all():
            raise ValueError(label)
        stat, p = wilcoxon(x, y, alternative="two-sided")
        distances.append(
            dict(
                panel=panel,
                comparison=label,
                distance_unit="aa" if panel == "a" else "angstrom",
                paired_observations=len(x),
                learned_neighborhood_mean_distance=x.mean(),
                random_residue_mean_distance=y.mean(),
                learned_neighborhood_median_distance=np.median(x),
                random_residue_median_distance=np.median(y),
                learned_neighborhood_q1_distance=np.quantile(x, 0.25),
                learned_neighborhood_q3_distance=np.quantile(x, 0.75),
                random_residue_q1_distance=np.quantile(y, 0.25),
                random_residue_q3_distance=np.quantile(y, 0.75),
                wilcoxon_statistic=stat,
                p_value=p,
            )
        )
    write(out / "paired_distance_statistics.csv", distances)
    queries = {r["key"]: r for r in records(data / "ranked_neighborhoods.jsonl.gz")}
    counts = defaultdict(Counter)
    obs = Counter()
    control = Counter()
    ordered = []
    for key, q in queries.items():
        ps = []
        lo = q["start"]
        w = q["window"]
        site = q["query"] - lo
        if q["substitution"] in AA and 0 <= site < len(w):
            w = w[:site] + q["substitution"] + w[site + 1 :]
        pool = [i for i in range(len(w)) if i != site]
        for _, order, positions, aas in q["heads"]:
            ps.extend(positions)
            obs.update(aa for aa in aas if aa in AA)
            ordered.append((order, w, pool))
        add_enrichment(
            counts, ann[q["protein"]]["features"], ps, range(lo, lo + q["length"])
        )
    write(out / "functional_site_enrichment.csv", enrichment(counts))
    rng = random.Random(20260411)
    for j, (order, w, pool) in enumerate(sorted(ordered, key=lambda r: r[0])):
        if order != j:
            raise ValueError("Head order is not unique/complete")
        for pos in pool if len(pool) <= 5 else rng.sample(pool, 5):
            if w[pos] in AA:
                control[w[pos]] += 1
    n = sum(obs.values())
    m = sum(control.values())
    write(
        out / "amino_acid_composition.csv",
        (
            dict(
                amino_acid=a,
                neighborhood_residue_count=obs[a],
                total_neighborhood_residues=n,
                neighborhood_composition_percent=100 * obs[a] / n,
                random_residue_count=control[a],
                total_random_residues=m,
                random_composition_percent=100 * control[a] / m,
                fold_enrichment=(obs[a] / n) / (control[a] / m),
            )
            for a in AA
        ),
    )
    n = x = y = 0
    for r in records(data / "domain_selections.jsonl.gz"):
        q = queries[r["key"]]
        lo = q["start"]
        hi = lo + q["length"] - 1
        intervals = [
            ab for ab in ann[q["protein"]]["domains"] if ab[0] <= q["query"] <= ab[1]
        ]
        if not intervals or len(r["learned"]) != 100 or len(r["random"]) != 100:
            raise ValueError(q["key"])
        allowed = positions_in(intervals, lo, hi)
        for j in range(0, 100, 5):
            x += int(allowed.issuperset(r["learned"][j : j + 5]))
            y += int(allowed.issuperset(r["random"][j : j + 5]))
            n += 1
    write(out / "domain_colocalization.csv", [domain_result(x, y, n)])

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=BASE / "outputs")
    out = p.parse_args().output
    out.mkdir(exist_ok=True, parents=True)
    data = BASE.parents[2] / "data" / "biological_interpretation" / "learned_neighborhoods"
    ann = {r["protein"]: r for r in records(data / "residue_annotations.jsonl.gz")}
    unstratified_statistics(data, out, ann)
    stratify(data, out, ann)
