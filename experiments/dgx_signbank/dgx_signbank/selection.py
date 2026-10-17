"""Exhaustive cosine search: equivalent to normalized inner-product retrieval without FAISS."""
import random
from collections import defaultdict
import numpy as np


def normalized(vectors):
    a = np.asarray(vectors, dtype=np.float64)
    if a.ndim != 2 or not np.isfinite(a).all(): raise ValueError('Invalid embedding matrix')
    lengths = np.linalg.norm(a, axis=1, keepdims=True)
    if (lengths <= 0).any(): raise ValueError('Zero embedding vector')
    return a / lengths


def nearest(pool_vectors, query_vectors, k):
    p, q = normalized(pool_vectors), normalized(query_vectors)
    if not 1 <= k <= len(p): raise ValueError('k exceeds pool size')
    # Stable sorting makes exact ties reproducible by pool order.
    return np.argsort(-(q @ p.T), axis=1, kind='stable')[:, :k]


def diverse_static(pool, k, seed):
    if not 1 <= k <= len(pool): raise ValueError('Static k exceeds pool size')
    rng = random.Random(seed); groups = defaultdict(list)
    for i, row in enumerate(pool): groups[row['doc_id']].append(i)
    docs = sorted(groups); rng.shuffle(docs)
    for values in groups.values(): rng.shuffle(values)
    indices = []
    while len(indices) < k:
        for doc in docs:
            if groups[doc]: indices.append(groups[doc].pop())
            if len(indices) == k: break
    return indices
