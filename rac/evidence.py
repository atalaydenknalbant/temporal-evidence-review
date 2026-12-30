"""Compare action and setting evidence with shared temporal weights."""
import numpy as np
from scipy.optimize import nnls

TOL = 1e-8


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if (norm < 1e-14).any():
        raise ValueError("The contextual vectors must be nonzero")
    return x / norm


def upper_support(x, direction):
    """Bound mean support over 3 separately normalized nonnegative mixtures.

    Each row of x contains unit directions for the 3 views. If the largest
    column projection is nonpositive it is exact. Otherwise we use the cone
    projection, with a cap bound if its numerical solution fails.
    """
    if x.ndim != 4 or x.shape[1] != 3 or direction.shape != (len(x), x.shape[-1]):
        raise ValueError("Inconsistent feature and direction shapes")
    single = np.einsum("nvik,nk->nvi", x, direction).max(2)
    positive = single > 0
    centers = x.mean(2)
    centers /= np.maximum(1e-12, np.linalg.norm(centers, axis=2, keepdims=True))
    cap = np.einsum("nvk,nvik->nvi", centers, x).min(2)
    radius = np.linalg.norm(direction, axis=1)[:, None]
    ceiling = np.where(cap > 1e-6, np.minimum(radius, single / np.maximum(cap, 1e-6)), radius)
    upper = np.where(positive, ceiling, single)
    lower = single.copy()
    for i, j in np.argwhere(positive):
        bank = x[i, j]
        axis = direction[i]
        try:
            coeff, _ = nnls(bank.T, axis, maxiter=160)
        except RuntimeError:
            continue
        point = coeff @ bank
        norm = np.linalg.norm(point)
        if norm <= 1e-14:
            continue
        lower[i, j] = max(single[i, j], np.einsum("k,k->", axis, point) / norm)
        if cap[i, j] > 1e-6:
            error = max(0.0, float((bank @ (axis - point)).max())) + 1e-12
            upper[i, j] = min(upper[i, j], norm + error / cap[i, j])
    if (lower > upper + TOL).any():
        raise ArithmeticError("Inconsistent support bounds")
    return np.maximum(upper, lower).mean(1)


def verify(features, pooled, title, enriched, words):
    """Default to the enriched decision and consider only the title alternative."""
    pred = enriched.copy()
    rows = np.flatnonzero(title != enriched)
    if not len(rows):
        return pred
    a, e = title[rows], enriched[rows]
    v = pooled[rows].astype(np.float64)

    def difference(key):
        table = words[key]
        return table[a].astype(np.float64) - table[e].astype(np.float64)

    directions = []
    keep = np.ones(len(rows), dtype=bool)
    for phrase in ("first", "second"):
        action = difference(phrase + "_real")
        setting = difference(phrase + "_blank")
        keep &= np.einsum("nk,nk->n", v, action) > TOL
        keep &= np.einsum("nk,nk->n", v, setting) <= 0
        directions.append(setting - action)

    # All 24 slots participate in this test, including those omitted in pooling.
    use = np.flatnonzero(keep)
    if not len(use):
        return pred
    x = unit(features[rows[use]].detach().cpu().numpy().astype(np.float64))
    for direction in directions:
        d = direction[use]
        single = np.einsum("nvik,nk->nvi", x, d).max(2).mean(1)
        keep[use[single >= -TOL]] = False
        active = keep[use]
        if not active.any():
            return pred
        keep[use[active]] &= upper_support(x[active], d[active]) < -TOL
    pred[rows[keep]] = a[keep]
    return pred
