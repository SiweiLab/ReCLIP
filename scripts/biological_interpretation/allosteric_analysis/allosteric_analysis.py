"""Measure recovery of annotated allosteric and active sites for each attention head."""

import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path

from scipy.stats import wilcoxon

BASE = Path(__file__).resolve().parent


def positions(value):
    return tuple(map(int, value.split(";")))


def score(data, out):
    groups = {}
    unique = set()
    with gzip.open(data / "mapped_sites.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            key = (r["allobench_record_id"], r["uniprot_id"])
            allosteric, active = (set(positions(r[k])) for k in ("allosteric_site_positions", "active_site_positions"))
            start, end = int(r["sequence_window_start"]), int(r["sequence_window_end"])
            if (
                key in groups
                or not allosteric
                or not active
                or not all(start <= p <= end for p in allosteric | active)
            ):
                raise ValueError(key)
            groups[key] = (allosteric, active, start, end)
            unique.update((key[1], p) for p in allosteric | active)
    seen = set()
    hit = Counter()
    n = Counter()
    with gzip.open(data / "selections.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            key = (r["allobench_record_id"], r["uniprot_id"])
            allosteric, active, start, end = groups[key]
            q, h = int(r["queried_residue"]), int(r["attention_head"])
            obs = (*key, q, h)
            if obs in seen or not 1 <= h <= 20 or q not in allosteric | active:
                raise ValueError(obs)
            seen.add(obs)
            n[h] += 1
            for arm, column in (("learned", "learned_neighborhood_residues"), ("random", "matched_random_residues")):
                selected = positions(r[column])
                p = set(selected)
                if (
                    len(p) != 5
                    or len(selected) != 5
                    or min(p) < start
                    or max(p) > end
                ):
                    raise ValueError(obs)
                hit[h, arm] += bool((q in allosteric and p & active) or (q in active and p & allosteric))
    nq = sum(len(allosteric | active) for allosteric, active, _, _ in groups.values())
    if any(n[h] != nq for h in range(1, 21)):
        raise ValueError("Incomplete query/head coverage")
    out.mkdir(exist_ok=True, parents=True)
    with (out / "allosteric_recovery_per_head.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "attention_head",
                "query_count",
                "learned_neighborhood_hits",
                "random_residue_set_hits",
                "learned_neighborhood_hit_frequency",
                "random_residue_set_hit_frequency",
            ]
        )
        for h in range(1, 21):
            x, y = hit[h, "learned"], hit[h, "random"]
            w.writerow([h, n[h], x, y, x / n[h], y / n[h]])
    # Each head has the same number of queries, so count differences preserve the ranks of rate differences.
    diff = [hit[h, "learned"] - hit[h, "random"] for h in range(1, 21)]
    stat, p = wilcoxon(diff, alternative="two-sided")
    result = dict(
        records=len(groups),
        proteins=len({k[1] for k in groups}),
        unique_sites=len(unique),
        record_queries=nq,
        query_head_observations=len(seen),
        paired_heads=20,
        learned_successes=sum(hit[h, "learned"] for h in n),
        random_successes=sum(hit[h, "random"] for h in n),
        wilcoxon_statistic=float(stat),
        p_value=float(p),
    )
    for arm in ("learned", "random"):
        result[arm + "_rate"] = result[arm + "_successes"] / len(seen)
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=BASE / "outputs")
    args = ap.parse_args()
    score(BASE.parents[2] / "data" / "biological_interpretation" / "allosteric_analysis", args.output)
