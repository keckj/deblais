"""Sparse implementation of HOT's ordered gluing of two reduced flow arrays."""
import numpy as np
from numba import njit


@njit(cache=True)
def recover(first, second):
    n = first.shape[0]
    # Each match exhausts an incoming or outgoing arc at the midpoint.
    capacity = np.count_nonzero(first) + np.count_nonzero(second)
    sources = np.empty(capacity, np.int64)
    targets = np.empty(capacity, np.int64)
    weights = np.empty(capacity, np.float64)
    k = 0
    for y in range(n):
        for x in range(n):
            i, j = 0, 0
            while i < n and j < n:
                left = first[y,x,i]
                right = second[j,y,x]
                if left <= 0:
                    i += 1
                    continue
                if right <= 0:
                    j += 1
                    continue
                amount = min(left, right)
                first[y,x,i] -= amount
                second[j,y,x] -= amount
                sources[k] = i*n + y
                targets[k] = x*n + j
                weights[k] = amount
                k += 1
                if left <= right:
                    i += 1
                if right <= left:
                    j += 1
    return sources[:k], targets[:k], weights[:k]
