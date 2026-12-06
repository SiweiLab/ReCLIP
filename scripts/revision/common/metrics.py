"""Tie-aware ROC metrics and paired inference used by the evaluation commands."""

import math

import numpy as np

from .tables import area


def holm_log(log_p):
    """Holm adjustment in log space, including probabilities below float range."""
    values = np.asarray(log_p, dtype=float)
    order = np.argsort(values, kind="stable")
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(
        0, np.maximum.accumulate(values[order] + np.log(np.arange(len(values), 0, -1)))
    )
    return adjusted


def normal_log_p(z):
    """Log two-sided standard normal probability."""
    z = abs(float(z))
    if math.isinf(z):
        return -math.inf
    if z < 30:
        return math.log(math.erfc(z / math.sqrt(2)))
    z2 = z * z
    correction = 1 - 1/z2 + 3/z2**2 - 15/z2**3 + 105/z2**4
    return math.log(2 / math.sqrt(2 * math.pi)) - math.log(z) - z2 / 2 + math.log(correction)


def wald_log_p(delta, se):
    return normal_log_p(delta / se) if se else (0.0 if delta == 0 else -math.inf)


def delong(labels, scores):
    """Return AUROCs and the paired DeLong covariance matrix."""
    labels = np.asarray(labels)
    scores = np.atleast_2d(scores)
    if scores.shape[1] != len(labels) or not np.isfinite(scores).all():
        raise ValueError("Labels and finite scores must be aligned")
    if set(labels) != {0, 1} or min((labels == 0).sum(), (labels == 1).sum()) < 2:
        raise ValueError("DeLong requires at least two observations of each class")
    positives, negatives = scores[:, labels == 1], scores[:, labels == 0]
    v_pos, v_neg = [], []
    for pos, neg in zip(positives, negatives):
        sorted_pos, sorted_neg = np.sort(pos), np.sort(neg)
        v_pos.append((np.searchsorted(sorted_neg, pos, "left")
                      + np.searchsorted(sorted_neg, pos, "right")) / (2 * len(neg)))
        v_neg.append(1 - (np.searchsorted(sorted_pos, neg, "left")
                          + np.searchsorted(sorted_pos, neg, "right")) / (2 * len(pos)))
    cov = (np.atleast_2d(np.cov(v_pos, ddof=1)) / positives.shape[1]
           + np.atleast_2d(np.cov(v_neg, ddof=1)) / negatives.shape[1])
    return np.mean(v_pos, axis=1), cov


def delong_interval(estimate, variance):
    halfwidth = 1.959963984540054 * math.sqrt(max(variance, 0))
    return max(0, estimate - halfwidth), min(1, estimate + halfwidth)


def paired_delong(aucs, covariance, a, b):
    delta = float(aucs[a] - aucs[b])
    se = math.sqrt(max(0, covariance[a, a] + covariance[b, b] - 2 * covariance[a, b]))
    halfwidth = 1.959963984540054 * se
    return delta, se, delta - halfwidth, delta + halfwidth, wald_log_p(delta, se)


class RankedScores:
    """Cache score order and ties for weighted ROC and average precision."""

    def __init__(self, labels, scores):
        self.order = np.argsort(-scores, kind="stable")
        sorted_scores = scores[self.order]
        self.starts = np.r_[0, 1 + np.flatnonzero(np.diff(sorted_scores))]
        self.positive = np.asarray(labels)[self.order] == 1

    def groups(self, weights):
        w = weights[self.order]
        pos = np.add.reduceat(w * self.positive, self.starts)
        neg = np.add.reduceat(w * ~self.positive, self.starts)
        keep = pos + neg > 0
        return pos[keep], neg[keep]

    def roc(self, weights):
        pos, neg = self.groups(weights)
        tpr, fpr = np.cumsum(pos), np.cumsum(neg)
        if not len(fpr) or not fpr[-1] or not tpr[-1]:
            return None
        # Keep the same corner points as sklearn's drop_intermediate=True.
        if len(fpr) > 2:
            keep = np.r_[True, (np.diff(fpr, 2) != 0) | (np.diff(tpr, 2) != 0), True]
            fpr, tpr = fpr[keep], tpr[keep]
        return np.column_stack((np.r_[0., fpr] / fpr[-1], np.r_[0., tpr] / tpr[-1]))

    def average_precision(self, weights):
        pos, neg = self.groups(weights)
        tp = np.cumsum(pos)
        if not len(tp) or not tp[-1]:
            return np.nan
        return float(np.dot(pos, tp / np.cumsum(pos + neg)) / tp[-1])


def macro_auc(curves):
    """Area under the mean one-vs-rest ROC on the union of the FPR grids."""
    if any(c is None for c in curves):
        return np.nan
    grid = np.unique(np.concatenate([c[:, 0] for c in curves]))
    mean_roc = np.mean([np.interp(grid, c[:, 0], c[:, 1]) for c in curves], axis=0)
    return area(np.column_stack((grid, mean_roc)))


class MulticlassMetrics:
    """Compute pooled ROC area and fold-mean metrics on fixed OOF scores."""

    names = ("auroc", "average_precision", "balanced_accuracy", "precision", "recall", "f1")

    def __init__(self, labels, scores, folds):
        self.labels = labels
        self.predicted = scores.argmax(axis=1)
        self.groups = [np.flatnonzero(folds == f) for f in np.unique(folds)]
        self.classes = scores.shape[1]
        self.ranks = [RankedScores(labels == c, scores[:, c]) for c in range(self.classes)]
        self.fold_ranks = [[RankedScores(labels[ix] == c, scores[ix, c])
                            for c in range(self.classes)] for ix in self.groups]

    def evaluate(self, weights):
        """Return overall then one-vs-rest metrics for each class."""
        n = self.classes
        curves = [r.roc(weights) for r in self.ranks]
        if any(c is None for c in curves):
            return np.full((n + 1, len(self.names)), np.nan)
        overall_auc = macro_auc(curves)
        by_fold = []
        for ix, ranks in zip(self.groups, self.fold_ranks):
            w = weights[ix]
            cf = np.bincount(n*self.labels[ix] + self.predicted[ix], weights=w,
                             minlength=n*n).reshape(n, n)
            true_pos = cf.diagonal()
            actual, predicted = cf.sum(axis=1), cf.sum(axis=0)
            negatives = cf.sum() - actual
            if (actual == 0).any() or (negatives == 0).any():
                return np.full((n + 1, len(self.names)), np.nan)
            recall = true_pos / actual
            specificity = (negatives - predicted + true_pos) / negatives
            precision = np.divide(true_pos, predicted, where=predicted>0,
                                  out=np.zeros(n))
            f1 = 2 * true_pos / (predicted + actual)
            ap = [r.average_precision(w) for r in ranks]
            by_fold.append(np.stack((ap, (recall + specificity)/2, precision, recall, f1), axis=1))
        average = np.mean(by_fold, axis=0)
        overall = np.mean(average, axis=0)
        overall[1] = overall[3]
        return np.column_stack(([overall_auc, *map(area, curves)], np.vstack((overall, average))))
