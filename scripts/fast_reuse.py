"""O(nnz log nnz) reuse distance, identical in value to spmatkit._compute_reuse_distance.

For each repeated column index, count distinct column values strictly between the
previous and current occurrence. A Fenwick tree marks the latest occurrence of every
value seen so far; the distinct count over (prev, cur) is the marked count in that range.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _reuse(indices):
    n = len(indices)
    if n == 0:
        return 0
    ncol = indices.max() + 1
    last = np.full(ncol, -1, dtype=np.int64)
    tree = np.zeros(n + 1, dtype=np.int32)
    total = 0
    for i in range(n):
        u = indices[i]
        p = last[u]
        if p >= 0:
            # marked positions in (p, i): prefix(i-1) - prefix(p)
            s = 0
            k = i
            while k > 0:
                s += tree[k]
                k -= k & -k
            k = p + 1
            while k > 0:
                s -= tree[k]
                k -= k & -k
            total += s
            k = p + 1
            while k <= n:
                tree[k] -= 1
                k += k & -k
        k = i + 1
        while k <= n:
            tree[k] += 1
            k += k & -k
        last[u] = i
    return total


def reuse_distance(csr):
    return int(_reuse(np.ascontiguousarray(csr.indices, dtype=np.int64)))
