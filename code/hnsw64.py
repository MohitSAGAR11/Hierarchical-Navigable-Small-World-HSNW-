import numpy as np, heapq, math
rng = np.random.default_rng(7)
N, M, EFC = 10000, 16, 100
X = rng.random((N, 64)).astype(np.float32)
DC = [0]                                        # distance-computation counter
def dist(i, q):
    DC[0] += 1
    return float(((X[i] - q) ** 2).sum())

graph = []                                       # graph[L][node] = list of neighbours
levels = np.floor(-np.log(rng.random(N)) / math.log(M)).astype(int)
ep = None                                        # entry point

def search_layer(q, entries, ef, L):
    visited = set(entries)
    cand = [(dist(e, q), e) for e in entries]
    heapq.heapify(cand)
    res = [(-d, e) for d, e in cand]; heapq.heapify(res)
    while cand:
        cd, c = heapq.heappop(cand)
        if len(res) >= ef and cd > -res[0][0]: break
        for n in graph[L].get(c, ()):
            if n in visited: continue
            visited.add(n)
            dn = dist(n, q)
            if len(res) < ef or dn < -res[0][0]:
                heapq.heappush(cand, (dn, n)); heapq.heappush(res, (-dn, n))
                if len(res) > ef: heapq.heappop(res)
    return sorted((-d, n) for d, n in res)

def insert(i):
    global ep
    l = levels[i]
    old_top = len(graph) - 1
    if ep is None:
        for L in range(l + 1): graph.append({i: []})
        ep = i; return
    for L in range(old_top + 1, l + 1):          # brand-new empty layers on top
        graph.append({i: []})
    cur = [ep]
    for L in range(old_top, l, -1):              # ride down, ef=1
        cur = [search_layer(X[i], cur, 1, L)[0][1]]
    for L in range(min(l, old_top), -1, -1):     # link in, ef=efConstruction
        found = search_layer(X[i], cur, EFC, L)
        nbrs = [n for _, n in found[:M]]
        graph[L][i] = list(nbrs)
        cap = M * 2 if L == 0 else M
        for n in nbrs:
            graph[L][n].append(i)
            if len(graph[L][n]) > cap:
                graph[L][n] = [x for _, x in sorted((dist(x, X[n]), x)
                                                    for x in graph[L][n])][:cap]
        cur = [n for _, n in found]
    if l > old_top: ep = i

for i in range(N): insert(i)
build_dc = DC[0]
print(f"built {N} nodes incrementally | layers={[len(g) for g in graph]}")
print(f"build cost = {build_dc/1e6:.2f}M dist comps   "
      f"(brute-force build would be {N*N/2/1e6:.0f}M)")

Q = rng.random((300, 64)).astype(np.float32)
truth = np.array([np.sqrt(((X - q) ** 2).sum(1)).min() for q in Q])
for ef in (1, 4, 16, 64):
    DC[0] = 0; hit = 0; err = []
    for q, td in zip(Q, truth):
        cur = [ep]
        for L in range(len(graph) - 1, 0, -1):
            if graph[L]: cur = [search_layer(q, cur, 1, L)[0][1]]
        best = search_layer(q, cur, ef, 0)[0]
        fd = math.sqrt(best[0]); err.append(fd / td); hit += abs(fd - td) < 1e-6
    print(f"efSearch={ef:3d}  dist comps/query={DC[0]/300:7.1f}  "
          f"recall@1={hit/3:5.1f}%  avg err={np.mean(err):5.3f}x")
