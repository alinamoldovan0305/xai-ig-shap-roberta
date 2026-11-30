

import numpy as np
from scipy.stats import spearmanr, wilcoxon


def top_k(scores, k):
    """Indices of the k highest scores (stable order for ties)."""
    k = min(k, len(scores))
    return list(np.argsort(-np.asarray(scores), kind="stable")[:k])


def topk_overlap(a, b, k):
    """Share of the top-k words that both methods have in common (0..1)."""
    k = min(k, len(a))
    if k == 0:
        return np.nan
    return len(set(top_k(a, k)) & set(top_k(b, k))) / k


def spearman(a, b):
    """Rank correlation over all words (nan if too short or constant)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(spearmanr(a, b).statistic)


def remove_words(words, indices):
    drop = set(int(i) for i in indices)
    return " ".join(w for i, w in enumerate(words) if i not in drop)


def comprehensiveness_texts(words, scores, k):
    """Text with the top-k words removed (to be scored by the model)."""
    return remove_words(words, top_k(scores, k))


def random_texts(words, k, rng, repeats=5):
    """Texts with k random words removed (random-attribution baseline)."""
    k = min(k, len(words))
    return [remove_words(words, rng.choice(len(words), size=k, replace=False))
            for _ in range(repeats)]


def paired_test(x, y):
    """Wilcoxon signed-rank test for paired values x vs y (nan pairs dropped)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = ~(np.isnan(x) | np.isnan(y))
    x, y = x[keep], y[keep]
    d = x - y
    res = {"n": int(len(d)), "median_x": _r(np.median(x)), "median_y": _r(np.median(y)),
           "median_diff": _r(np.median(d))}
    if len(d) < 5 or np.all(d == 0):
        res.update(statistic=None, p=None)
        return res
    t = wilcoxon(x, y)
    res.update(statistic=_r(t.statistic), p=float(f"{t.pvalue:.3g}"))
    return res


def describe(values):
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return {"n": 0}
    return {"n": int(len(v)), "mean": _r(v.mean()), "sd": _r(v.std(ddof=1)) if len(v) > 1 else None,
            "median": _r(np.median(v)), "min": _r(v.min()), "max": _r(v.max())}


def _r(x, d=4):
    return None if x is None or np.isnan(x) else round(float(x), d)