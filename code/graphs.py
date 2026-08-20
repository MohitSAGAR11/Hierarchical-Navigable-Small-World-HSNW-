import numpy as np
rng = np.random.default_rng(7)

N, M = 10000, 16
X = rng.random((N, 2)).astype(np.float32)   # 10k "people" on a map

# --- exact 16 nearest neighbours for every node (chunked) ---
nn = np.empty((N, M), dtype=np.int32)
for s in range(0, N, 500):
    e = min(s + 500, N)
    d = ((X[s:e, None, :] - X[None, :, :]) ** 2).sum(-1)
    d[np.arange(e - s), np.arange(s, e)] = np.inf      # exclude self
    nn[s:e] = np.argpartition(d, M, axis=1)[:, :M]

rand_links = rng.integers(0, N, size=(N, M)).astype(np.int32)

graphs = {
    "A: 16 local        ": nn,
    "B: 16 random       ": rand_links,
    "C: 8 local+8 random": np.hstack([nn[:, :8], rand_links[:, :8]]),
}

def greedy(adj, q, start):
    cur, hops = start, 0
    cd = ((X[cur] - q) ** 2).sum()
    while True:
        nb = adj[cur]
        nd = ((X[nb] - q) ** 2).sum(1)
        j = nd.argmin()
        if nd[j] >= cd:
            return cur, hops
        cur, cd, hops = nb[j], nd[j], hops + 1

Q = rng.random((300, 2)).astype(np.float32)
starts = rng.integers(0, N, 300)

for name, adj in graphs.items():
    hops, exact, ratio = [], 0, []
    for q, st in zip(Q, starts):
        true_d = np.sqrt(((X - q) ** 2).sum(1)).min()
        found, h = greedy(adj, q, st)
        fd = np.sqrt(((X[found] - q) ** 2).sum())
        hops.append(h); ratio.append(fd / true_d)
        exact += (abs(fd - true_d) < 1e-9)
    print(f"{name}  avg hops={np.mean(hops):8.1f}   found true NN={exact/3:5.1f}%   "
          f"avg dist vs best={np.mean(ratio):5.2f}x")
