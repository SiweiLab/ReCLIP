"""Evaluate aligned four-class predictions and paired record bootstrap intervals."""

import argparse
from pathlib import Path

import numpy as np

from ..common.metrics import MulticlassMetrics, holm_log, wald_log_p
from ..common.tables import read_csv, write_csv
from .folds import PROTOCOLS, ROW_KEYS, read_folds

OUTCOMES = ("overall", "no_effect", "disrupting", "increasing", "decreasing")


def load_predictions(path, methods):
    groups = {name: {} for name in methods}
    for row in read_csv(path):
        name, key = row["method"], row["row_id"]
        if name not in groups:
            continue
        if key in groups[name]:
            raise ValueError(f"Duplicate row for {name}: {key}")
        groups[name][key] = (int(row["label"]), int(row["fold"]),
                             *[float(row[f"p{c}"]) for c in range(4)])
    keys = list(groups[methods[0]])
    if not keys or any(set(group) != set(keys) for group in groups.values()):
        raise ValueError("All methods must have the same non-empty set of row IDs")
    data = np.asarray([[groups[name][key] for key in keys] for name in methods])
    if not (data[:, :, :2] == data[0, :, :2]).all():
        raise ValueError("Methods disagree on labels or fold IDs")
    y, fold = data[0, :, :2].astype(int).T
    p = data[:, :, 2:]
    if set(y) != {0, 1, 2, 3} or (fold < 0).any():
        raise ValueError("Expected four class IDs (0–3) and nonnegative fold IDs")
    if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(axis=-1), 1, atol=1e-5):
        raise ValueError("p0…p3 must be finite normalized probabilities")
    return keys, y, fold, p


def analyze(y, fold, probabilities, methods, outcomes, draws, seed, method_groups=None):
    plans = [MulticlassMetrics(y, p, fold) for p in probabilities]
    if method_groups is None:
        method_groups = [(i,) for i in range(len(methods))]

    def evaluate(w):
        estimates = np.stack([plan.evaluate(w) for plan in plans])
        return np.stack([estimates[list(indices)].mean(axis=0) for indices in method_groups])

    observed = evaluate(np.ones(len(y)))
    if not np.isfinite(observed).all():
        raise ValueError("Each fold must include all four classes")
    rng = np.random.default_rng(seed)
    values = []
    sampling_probability = np.full(len(y), 1/len(y))
    for _ in range(draws):
        draw = evaluate(rng.multinomial(len(y), sampling_probability))
        if np.isfinite(draw).all():
            values.append(draw)
    if len(values) < 2:
        raise ValueError("At least two paired bootstrap draws must have all defined metrics")
    sampled = np.stack(values)
    summaries, contrasts, logs = [], [], []
    for i, method in enumerate(methods):
        for outcome in outcomes:
            j = OUTCOMES.index(outcome)
            for k, metric in enumerate(MulticlassMetrics.names):
                v = sampled[:, i, j, k]
                lo, hi = np.percentile(v, [2.5, 97.5])
                summaries.append(dict(outcome=outcome, method=method, metric=metric,
                                      estimate=observed[i, j, k], ci_low=lo, ci_high=hi,
                                      n=len(y), bootstrap_draws=draws, valid_draws=len(v)))
                if i == 0:
                    continue
                paired = sampled[:, 0, j, k] - v
                se = paired.std(ddof=1)
                delta = observed[0, j, k] - observed[i, j, k]
                lo, hi = np.percentile(paired, [2.5, 97.5])
                log_p = wald_log_p(delta, se)
                logs.append(log_p)
                contrasts.append(dict(outcome=outcome, metric=metric, reference=methods[0],
                                      comparator=method, delta=delta, difference_ci_low=lo,
                                      difference_ci_high=hi, bootstrap_se=se,
                                      p_raw=np.exp(log_p), log_p_raw=log_p))
    if contrasts:
        for row, log_p in zip(contrasts, holm_log(logs)):
            row.update(p_adjusted=np.exp(log_p), log_p_adjusted=log_p,
                       holm_family=len(contrasts))
    return summaries, contrasts


def parse_method_groups(methods, averages):
    groups = {method: [method] for method in methods}
    specified = set()
    for average in averages:
        method, _, members = average.partition("=")
        sources = members.split(",")
        if (method not in groups or method in specified or len(sources) < 2
                or any(not source for source in sources) or len(sources) != len(set(sources))):
            raise ValueError("Use --average-method METHOD=SOURCE1,SOURCE2 with distinct source keys")
        groups[method] = sources
        specified.add(method)
    names = list(dict.fromkeys(name for group in groups.values() for name in group))
    indices = {name: i for i, name in enumerate(names)}
    return names, [[indices[name] for name in group] for group in groups.values()]


def check_test_membership(keys, labels, folds, protocol):
    manifest = read_csv(ROW_KEYS)
    expected = {(str(i), int(manifest[i]["label"]), fold)
                for fold, partitions in read_folds(protocol).items()
                for i in partitions["test"]}
    if set(zip(keys, labels, folds)) != expected:
        raise ValueError(f"Prediction row IDs, labels or folds differ from {protocol}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("--methods", nargs="+", required=True, help="The first method is the reference")
    parser.add_argument("--outcome", action="append", choices=OUTCOMES, help="Defaults to overall")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--bootstrap-draws", type=int, default=200)
    parser.add_argument("--protocol", choices=PROTOCOLS, help="Check the exact reference test membership")
    parser.add_argument("--average-method", action="append", default=[], metavar="METHOD=SOURCE1,SOURCE2",
                        help="Average a method's seed-level metrics within each bootstrap draw")
    args = parser.parse_args()
    if len(set(args.methods)) != len(args.methods) or args.bootstrap_draws < 2:
        parser.error("Use distinct method names and at least two bootstrap draws")
    try:
        source_methods, method_groups = parse_method_groups(args.methods, args.average_method)
    except ValueError as error:
        parser.error(str(error))
    keys, y, fold, scores = load_predictions(args.scores, source_methods)
    if args.protocol:
        check_test_membership(keys, y, fold, args.protocol)
    summaries, contrasts = analyze(y, fold, scores, args.methods,
                                  args.outcome or ["overall"], args.bootstrap_draws, args.seed,
                                  method_groups)
    write_csv(args.out_dir / "metrics.csv", summaries)
    if contrasts:
        write_csv(args.out_dir / "comparisons.csv", contrasts)


if __name__ == "__main__":
    main()
