"""Reference search and faithful accelerated author-code hyperbox operations."""

import numpy as np
from scipy.sparse import issparse, csr_matrix
from numba import njit
from sklearn.preprocessing import MinMaxScaler


def nearest(x, bank, k, query_keys=None, bank_keys=None):
    if issparse(x):
        distance = np.maximum(
            np.asarray(x.multiply(x).sum(1))
            + np.asarray(bank.multiply(bank).sum(1)).ravel()[None, :]
            - 2 * (x @ bank.T).toarray(),
            0,
        )
    else:
        distance = np.maximum(
            (x * x).sum(1)[:, None] + (bank * bank).sum(1)[None, :] - 2 * x @ bank.T, 0
        )
    if query_keys is not None:
        distance[query_keys[:, None] == bank_keys[None, :]] = np.inf
    cutoff = np.partition(distance, k - 1, axis=1)[:, k - 1]
    result = []
    for row, limit in zip(distance, cutoff):
        lower = np.flatnonzero(row < limit)
        tied = np.flatnonzero(row == limit)[: k - len(lower)]
        candidates = np.r_[lower, tied]
        result.append(candidates[np.lexsort((candidates, row[candidates]))])
    result = np.asarray(result)
    assert np.isfinite(np.take_along_axis(distance, result, 1)).all()
    return result


@njit(cache=True)
def inside(x, low, high, n):
    for box in range(n):
        contained = True
        for d in range(len(x)):
            if not (low[box, d] < x[d] and high[box, d] > x[d]):
                contained = False
                break
        if contained:
            return True
    return False


def build_boxes(x, theta=0.27, cache_distances=True):
    """Same strict containment/expansion and first-nearest-box rule as author code.

    BLAS only screens nearest candidates. Every candidate within a conservative
    floating-point guard is re-evaluated with the author's 1D np.linalg.norm.
    """
    n, d = x.shape
    if n == 0:
        return (np.empty((0, d)), np.empty((0, d)))
    low = np.empty((n, d))
    high = np.empty((n, d))
    centers = np.empty((n, d))
    norm = np.empty(n)
    pair_distance = None
    if cache_distances and 256 <= n <= 6000:
        pair_distance = x @ x.T
        pair_distance *= -2
        xn = np.einsum("ij,ij->i", x, x)
        pair_distance += xn[:, None]
        pair_distance += xn[None, :]
        np.maximum(pair_distance, 0, out=pair_distance)
    sources = np.empty(n, np.int64)
    expanded = np.zeros(n, bool)
    count = 0
    for row_index, row in enumerate(x):
        if count and inside(row, low, high, count):
            continue
        if count:
            if pair_distance is None:
                distances = np.maximum(
                    norm[:count] + row @ row - 2 * centers[:count] @ row, 0
                )
            else:
                distances = pair_distance[row_index, sources[:count]].copy()
                changed = np.flatnonzero(expanded[:count])
                if len(changed):
                    distances[changed] = np.maximum(
                        norm[changed] + row @ row - 2 * centers[changed] @ row, 0
                    )
            guard = 1e-10 * d * max(1, float(np.max(np.abs(row))) ** 2)
            candidates = np.flatnonzero(distances <= distances.min() + guard)
            best = np.inf
            chosen = -1
            for candidate in candidates:
                value = np.linalg.norm(row - centers[candidate])
                if value < best:
                    best = value
                    chosen = candidate
            lo = np.minimum(low[chosen], row)
            hi = np.maximum(high[chosen], row)
            if np.all(hi - lo < theta):
                low[chosen] = lo
                high[chosen] = hi
                centers[chosen] = (lo + hi) / 2
                norm[chosen] = centers[chosen] @ centers[chosen]
                expanded[chosen] = True
                continue
        low[count] = row
        high[count] = row
        centers[count] = row
        norm[count] = row @ row
        sources[count] = row_index
        count += 1
    return (low[:count], high[:count])


@njit(cache=True)
def expanded_squared_distance(x, low, high):
    out = np.empty((len(x), len(low)))
    for i in range(len(x)):
        for j in range(len(low)):
            total = 0.0
            for d in range(x.shape[1]):
                delta = max(low[j, d] - x[i, d], x[i, d] - high[j, d], 0.0)
                total += delta * delta
            out[i, j] = total
    return out


@njit(cache=True)
def sparse_membership(indptr, indices, values, center, half, baseline, sqrt_d):
    out = np.empty(len(indptr) - 1)
    for i in range(len(out)):
        first = -np.inf
        second = -np.inf
        for j in range(len(center)):
            total = baseline[j]
            for k in range(indptr[i], indptr[i + 1]):
                d = indices[k]
                before = max(abs(center[j, d]) - half[j, d], 0.0)
                after = max(abs(values[k] - center[j, d]) - half[j, d], 0.0)
                total += after * after - before * before
            if total < 1e-10:
                total = 0.0
                cursor = indptr[i]
                for d in range(center.shape[1]):
                    v = 0.0
                    if cursor < indptr[i + 1] and indices[cursor] == d:
                        v = values[cursor]
                        cursor += 1
                    delta = max(abs(v - center[j, d]) - half[j, d], 0.0)
                    total += delta * delta
            value = (1 - np.sqrt(max(total, 0.0)) / sqrt_d) ** 4
            if value >= first:
                second = first
                first = value
            elif value > second:
                second = value
        out[i] = first if len(center) == 1 else 0.7 * first + 0.3 * second
    return out


def prepare_competence(low, high, sparse_input=False):
    center = (low + high) / 2
    half = (high - low) / 2
    cache = dict(center=center, half=half, root=np.sqrt(low.shape[1]))
    if sparse_input:
        cache["base"] = (np.maximum(np.abs(center) - half, 0) ** 2).sum(1)
    else:
        single = np.all(low == high, axis=1)
        c = center[single]
        cache.update(
            single=single,
            points=c,
            point_norm=(c * c).sum(1),
            expanded_low=low[~single],
            expanded_high=high[~single],
        )
    return cache


def competence(x, low, high, prepared=None):
    """Top-two 0.7/0.3 membership; zero for empty correct-region map."""
    if len(low) == 0:
        return np.zeros(x.shape[0])
    cache = prepare_competence(low, high, issparse(x)) if prepared is None else prepared
    center = cache["center"]
    half = cache["half"]
    root = cache["root"]
    if issparse(x):
        x = x.tocsr()
        return sparse_membership(
            x.indptr, x.indices, x.data, center, half, cache["base"], root
        )
    single = cache["single"]
    values = []
    if single.any():
        c = cache["points"]
        dist = np.maximum(
            (x * x).sum(1)[:, None] + cache["point_norm"][None, :] - 2 * x @ c.T, 0
        )
        for row, col in zip(*np.where(dist < 1e-10)):
            delta = x[row] - c[col]
            dist[row, col] = delta @ delta
        values.append((1 - np.sqrt(dist) / root) ** 4)
    if (~single).any():
        dist = expanded_squared_distance(
            np.ascontiguousarray(x), cache["expanded_low"], cache["expanded_high"]
        )
        values.append((1 - np.sqrt(np.maximum(dist, 0)) / root) ** 4)
    members = np.concatenate(values, axis=1)
    if members.shape[1] == 1:
        return members[:, 0]
    best = np.partition(members, -2, axis=1)[:, -2:]
    return 0.7 * best.max(1) + 0.3 * best.min(1)
