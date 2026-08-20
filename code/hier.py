import numpy as np
rng = np.random.default_rng(7)
N, M = 10000, 16
X = rng.random((N, 2)).astype(np.float32)

def knn_among(ids, k):
    """k nearest neighbours of each node in `ids`, restricted to `ids`."""
    P = X[ids]
    n = len(ids)
    k = min(k, n - 1)
    out = {}
    for s in range(0, n, 500):
        e = min(s + 500, n)
        d = ((P[s:e, None, :] - P[None, :, :]) ** 2).sum(-1)
        d[np.arange(e - s), np.arange(s, e)] = np.inf
        idx = np.argpartition(d, k, axis=1)[:, :k]
        for r in range(e - s):
            out[ids[s + r]] = ids[idx[r]]
    return out

# ---- flat baselines ----
flat_nn = knn_among(np.arange(N), M)
nn   = np.array([flat_nn[i] for i in range(N)])
rand = rng.integers(0, N, size=(N, M)).astype(np.int32)

# ---- the hierarchy: level = floor(-ln(U) / ln(M)) ----
lv = np.floor(-np.log(rng.random(N)) / np.log(M)).astype(int)
top = lv.max()
layers = []
for L in range(top + 1):
    ids = np.where(lv >= L)[0]
    layers.append(knn_among(ids, M) if len(ids) > 1 else {ids[0]: np.array([ids[0]])})
print("layer sizes (0=bottom):", [len(l) for l in layers])
entry = np.where(lv == top)[0][0]

def greedy(nbrs_of, q, start, cost):
    cur = start
    cd = ((X[cur] - q) ** 2).sum(); cost[0] += 1
    while True:
        nb = nbrs_of(cur)
        nd = ((X[nb] - q) ** 2).sum(1); cost[0] += len(nb)
        j = nd.argmin()
        if nd[j] >= cd:
            return cur
        cur, cd = nb[j], nd[j]

def search_flat(adj, q, start, cost):
    return greedy(lambda c: adj[c], q, start, cost)

def search_hier(q, cost):
    cur = entry
    for L in range(top, -1, -1):
        cur = greedy(lambda c: layers[L][c], q, cur, cost)
    return cur

Q = rng.random((300, 2)).astype(np.float32)
starts = rng.integers(0, N, 300)
truth = [np.sqrt(((X - q) ** 2).sum(1)).min() for q in Q]

def report(name, fn):
    cost, exact, ratio = [0], 0, []
    for q, st, td in zip(Q, starts, truth):
        f = fn(q, st, cost)
        fd = np.sqrt(((X[f] - q) ** 2).sum())
        ratio.append(fd / td); exact += (abs(fd - td) < 1e-9)
    print(f"{name}  dist_computations/query={cost[0]/300:7.1f}   "
          f"true NN={exact/3:5.1f}%   avg err={np.mean(ratio):5.2f}x")

report("A: 16 local          ", lambda q, st, cost: search_flat(nn,   q, st, cost))
report("B: 16 random         ", lambda q, st, cost: search_flat(rand, q, st, cost))
report("C: 8 local+8 random  ", lambda q, st, cost: search_flat(np.hstack([nn[:, :8], rand[:, :8]]), q, st, cost))
report("D: HIERARCHY (yours) ", lambda q, st, cost: search_hier(q, cost))
