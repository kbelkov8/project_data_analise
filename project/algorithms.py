import random
from collections import defaultdict
import numpy as np


class MyHashMap:
    MAX_LOAD_FACTOR = 0.75

    def __init__(self, capacity=8):
        if capacity < 1:
            raise ValueError("capacity должна быть положительной")

        self.capacity = capacity
        self.size = 0
        self.buckets = [[] for _ in range(capacity)]

    def _index(self, key):
        return hash(key) % self.capacity

    def load_factor(self):
        return self.size / self.capacity

    def _resize(self):
        old_buckets = self.buckets
        self.capacity *= 2
        self.buckets = [[] for _ in range(self.capacity)]
        self.size = 0

        for bucket in old_buckets:
            for key, value in bucket:
                self.put(key, value)

    def put(self, key, value):
        index = self._index(key)

        for i, (old_key, _) in enumerate(self.buckets[index]):
            if old_key == key:
                self.buckets[index][i] = (key, value)
                return

        if (self.size + 1) / self.capacity > self.MAX_LOAD_FACTOR:
            self._resize()
            index = self._index(key)

        self.buckets[index].append((key, value))
        self.size += 1

    def get(self, key):
        index = self._index(key)

        for old_key, value in self.buckets[index]:
            if old_key == key:
                return value

        return None

    def contains(self, key):
        index = self._index(key)

        for old_key, _ in self.buckets[index]:
            if old_key == key:
                return True

        return False

    def remove(self, key):
        index = self._index(key)

        for i, (old_key, _) in enumerate(self.buckets[index]):
            if old_key == key:
                del self.buckets[index][i]
                self.size -= 1
                return True

        return False

    def __len__(self):
        return self.size


class SegmentTreeIndex:

    def __init__(self, values):
        self.n = len(values)
        self.values = list(values)
        self.tree = [0] * (4 * self.n)

        if self.n:
            self._build(1, 0, self.n - 1)

    def _build(self, v, tl, tr):
        if tl == tr:
            self.tree[v] = self.values[tl]
            return

        tm = (tl + tr) // 2
        self._build(v * 2, tl, tm)
        self._build(v * 2 + 1, tm + 1, tr)
        self.tree[v] = self.tree[v * 2] + self.tree[v * 2 + 1]

    def query(self, left, right):
        if not (0 <= left <= right < self.n):
            raise IndexError("Некорректные границы диапазона")
        return self._query(1, 0, self.n - 1, left, right)

    def _query(self, v, tl, tr, left, right):
        if right < tl or tr < left:
            return 0
        if left <= tl and tr <= right:
            return self.tree[v]

        tm = (tl + tr) // 2
        return (
            self._query(v * 2, tl, tm, left, right)
            + self._query(v * 2 + 1, tm + 1, tr, left, right)
        )

    def update(self, pos, value):
        if not (0 <= pos < self.n):
            raise IndexError("Некорректная позиция")
        self.values[pos] = value
        self._update(1, 0, self.n - 1, pos, value)

    def _update(self, v, tl, tr, pos, value):
        if tl == tr:
            self.tree[v] = value
            return

        tm = (tl + tr) // 2
        if pos <= tm:
            self._update(v * 2, tl, tm, pos, value)
        else:
            self._update(v * 2 + 1, tm + 1, tr, pos, value)

        self.tree[v] = self.tree[v * 2] + self.tree[v * 2 + 1]


class IsolationForest:

    def __init__(self, n_trees=100, sample_size=256, seed=42):
        self.n_trees, self.sample_size = n_trees, sample_size
        self.rng = np.random.default_rng(seed)

    def fit(self, X):
        self.size = min(self.sample_size, len(X))
        limit = int(np.ceil(np.log2(self.size)))
        self.trees = [self._build(X[self.rng.choice(len(X), self.size, replace=False)], 0, limit)
                      for _ in range(self.n_trees)]
        return self

    def _build(self, X, depth, limit):
        if depth >= limit or len(X) <= 1:
            return len(X)
        lo, hi = X.min(axis=0), X.max(axis=0)
        features = np.flatnonzero(hi > lo)
        if not len(features):
            return len(X)
        f = self.rng.choice(features)
        split = self.rng.uniform(lo[f], hi[f])
        mask = X[:, f] < split
        return (f, split, self._build(X[mask], depth + 1, limit),
                self._build(X[~mask], depth + 1, limit))

    def _walk(self, node, X, idx, depth, out):
        if not isinstance(node, tuple):
            out[idx] += depth + _c(node)
            return
        f, split, left, right = node
        mask = X[idx, f] < split
        self._walk(left, X, idx[mask], depth + 1, out)
        self._walk(right, X, idx[~mask], depth + 1, out)

    def score(self, X):
        depth = np.zeros(len(X))
        for tree in self.trees:
            self._walk(tree, X, np.arange(len(X)), 0, depth)
        return 2 ** (-depth / self.n_trees / _c(self.size))

def _c(n):
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2 * (np.log(n - 1) + 0.5772156649) - 2 * (n - 1) / n

def bootstrap(values, repeats=1000, statistic=np.mean, seed=42):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    results = np.empty(repeats)

    for i in range(repeats):
        sample = rng.choice(values, size=len(values), replace=True)
        results[i] = statistic(sample)

    return results

PRIME = 1000003

def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 1.0

def bands_of(sig, width):
    return [tuple(sig[i:i + width]) for i in range(0, len(sig), width)]

def generate_hash_params(num_hashes=128, p=PRIME, seed=42):
    rng = random.Random(seed)
    params = set()
    while len(params) < num_hashes:
        a = rng.randint(1, p - 1)
        b = rng.randint(0, p - 1)
        params.add((a, b))
    return sorted(params)

def custom_signature(item_ids, hash_params, p=PRIME):
    return tuple(
        min((a * x + b) % p for x in item_ids)
        for a, b in hash_params
    )

def estimate_jaccard(sig_a, sig_b):
    return sum(x == y for x, y in zip(sig_a, sig_b)) / len(sig_a)

def build_index(signatures, width):
    index = defaultdict(set)
    for user, sig in signatures.items():
        for band_number, part in enumerate(bands_of(sig, width)):
            index[(band_number, part)].add(user)
    return index

def find_candidates(user, signatures, index, width):
    candidates = set()
    for band_number, part in enumerate(bands_of(signatures[user], width)):
        candidates.update(index[(band_number, part)])
    candidates.discard(user)
    return candidates

def lower_bound(a, x, strict=False):
    lo, hi, steps = 0, len(a), 0
    while lo < hi:
        mid = (lo + hi) // 2
        steps += 1
        if a[mid] < x or (strict and a[mid] == x):
            lo = mid + 1
        else:
            hi = mid
    return lo, steps
