"""hnsw64.py with its loops compiled by Numba.

Same data, same parameters, same algorithm. The distance counts and the recall it
prints match hnsw64.py. Only the cost of each distance changes. Two of the 10,658
neighbour lists differ, because compiled code adds the squares in another order and
rounding then settles a near-tie the other way.

    pip install numba
    python code/hnsw64_fast.py
"""
import heapq
import math
import time

import numpy as np
from numba import njit

N, M, EFC, DIM = 10000, 16, 100, 64


@njit(cache=True, fastmath=True)
def dist(a, b):
    total = np.float32(0)
    for k in range(a.shape[0]):
        diff = a[k] - b[k]
        total += diff * diff
    return total


@njit(cache=True)
def search_layer(X, links, count, q, entries, ef, L, seen, stamp):
    """Beam search in layer L. Returns ids and distances, nearest first, and the distances computed.

    seen[n] == stamp means "visited in this search", so nothing is cleared between searches.
    """
    cand = [(dist(X[e], q), np.int64(e)) for e in entries]
    res = [(-d, e) for d, e in cand]
    seen[entries] = stamp
    comps = len(cand)
    heapq.heapify(cand)
    heapq.heapify(res)
    while cand:
        cd, c = heapq.heappop(cand)
        if len(res) >= ef and cd > -res[0][0]:
            break
        for j in range(count[L, c]):
            n = np.int64(links[L, c, j])
            if seen[n] == stamp:
                continue
            seen[n] = stamp
            dn = dist(X[n], q)
            comps += 1
            if len(res) < ef or dn < -res[0][0]:
                heapq.heappush(cand, (dn, n))
                heapq.heappush(res, (-dn, n))
                if len(res) > ef:
                    heapq.heappop(res)
    ids, dists = np.empty(len(res), np.int64), np.empty(len(res), np.float32)
    for j in range(len(res) - 1, -1, -1):         # the heap gives the worst first
        d, ids[j] = heapq.heappop(res)
        dists[j] = -d
    return ids, dists, comps


@njit(cache=True)
def add_link(X, links, count, node, new, cap, L):
    """Link node -> new, then keep only the cap closest. Returns the distances computed."""
    links[L, node, count[L, node]] = new
    count[L, node] += 1
    size = count[L, node]
    if size <= cap:
        return 0
    linked = links[L, node, :size].copy()
    order = np.argsort(np.array([dist(X[x], X[node]) for x in linked]))
    links[L, node, :cap] = linked[order[:cap]]
    count[L, node] = cap
    return size


@njit(cache=True)
def build(X, levels, M, efc):
    layers = levels.max() + 1
    links = np.full((layers, len(X), 2 * M + 1), -1, np.int32)      # one spare slot: link first, prune after
    count = np.zeros((layers, len(X)), np.int32)
    seen, stamp = np.zeros(len(X), np.int64), 0
    ep, top, comps = 0, levels[0], 0
    for i in range(1, len(X)):
        cur = np.array([ep])
        for L in range(top, levels[i], -1):       # ride down, ef=1
            stamp += 1
            found, _, c = search_layer(X, links, count, X[i], cur, 1, L, seen, stamp)
            cur, comps = found[:1], comps + c
        for L in range(min(levels[i], top), -1, -1):                # link in, ef=efConstruction
            stamp += 1
            cur, _, c = search_layer(X, links, count, X[i], cur, efc, L, seen, stamp)
            comps += c
            nearest = cur[:M]
            links[L, i, :len(nearest)] = nearest
            count[L, i] = len(nearest)
            for n in nearest:
                comps += add_link(X, links, count, n, i, 2 * M if L == 0 else M, L)
        if levels[i] > top:
            ep, top = i, levels[i]
    return links, count, ep, top, comps


@njit(cache=True)
def query(X, links, count, ep, top, q, ef, seen, stamp):
    """Returns the nearest id found, its squared distance, and the distances computed."""
    cur, comps = np.array([ep]), 0
    for L in range(top, 0, -1):
        found, _, c = search_layer(X, links, count, q, cur, 1, L, seen, stamp + L)
        cur, comps = found[:1], comps + c
    ids, dists, c = search_layer(X, links, count, q, cur, ef, 0, seen, stamp)
    return ids[0], dists[0], comps + c


def make_data():
    """The same random draws, in the same order, as hnsw64.py."""
    rng = np.random.default_rng(7)
    X = rng.random((N, DIM)).astype(np.float32)
    levels = np.floor(-np.log(rng.random(N)) / math.log(M)).astype(np.int64)
    return X, levels, rng.random((300, DIM)).astype(np.float32)


def main():
    X, levels, Q = make_data()
    start = time.perf_counter()
    small = build(X[:200], levels[:200], M, EFC)
    query(X[:200], *small[:4], Q[0], 1, np.zeros(200, np.int64), 1)
    print(f"compiled in {time.perf_counter() - start:.1f} s (cached for the next run)")

    start = time.perf_counter()
    links, count, ep, top, comps = build(X, levels, M, EFC)
    seconds = time.perf_counter() - start
    print(f"built {N} nodes in {seconds:.2f} s | layers={[int((levels >= L).sum()) for L in range(top + 1)]}")
    print(f"build cost = {comps / 1e6:.2f}M dist comps")

    truth = np.array([np.sqrt(((X - q) ** 2).sum(1)).min() for q in Q])
    seen, step = np.zeros(N, np.int64), top + 1
    for r, ef in enumerate((1, 4, 16, 64)):
        start = time.perf_counter()
        out = [query(X, links, count, ep, top, q, ef, seen, (r * len(Q) + k + 1) * step) for k, q in enumerate(Q)]
        ms = (time.perf_counter() - start) / len(Q) * 1e3
        found = np.sqrt([d for _, d, _ in out])
        print(f"efSearch={ef:3d}  dist comps/query={np.mean([c for *_, c in out]):7.1f}  "
              f"recall@1={np.mean(np.abs(found - truth) < 1e-5) * 100:5.1f}%  "
              f"avg err={np.mean(found / truth):5.3f}x  {ms:.3f} ms/query")


if __name__ == "__main__":
    main()
