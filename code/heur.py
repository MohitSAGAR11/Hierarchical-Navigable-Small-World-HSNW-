import numpy as np, heapq, math
N, M, EFC, D = 10000, 16, 100, 64

def make_clustered(seed=3, k=25):
    r = np.random.default_rng(seed)
    centres = r.random((k, D)).astype(np.float32) * 40      # far apart
    lab = r.integers(0, k, N)
    return (centres[lab] + r.normal(0, .5, (N, D))).astype(np.float32), centres, r

class HNSW:
    def __init__(self, X, heuristic):
        self.X, self.heuristic, self.DC = X, heuristic, [0]
        self.graph, self.ep = [], None
        r = np.random.default_rng(11)
        self.levels = np.floor(-np.log(r.random(len(X))) / math.log(M)).astype(int)

    def d(self, i, q):
        self.DC[0] += 1
        return float(((self.X[i] - q) ** 2).sum())

    def search_layer(self, q, entries, ef, L):
        vis = set(entries)
        cand = [(self.d(e, q), e) for e in entries]; heapq.heapify(cand)
        res = [(-x, e) for x, e in cand]; heapq.heapify(res)
        while cand:
            cd, c = heapq.heappop(cand)
            if len(res) >= ef and cd > -res[0][0]: break
            for n in self.graph[L].get(c, ()):
                if n in vis: continue
                vis.add(n); dn = self.d(n, q)
                if len(res) < ef or dn < -res[0][0]:
                    heapq.heappush(cand, (dn, n)); heapq.heappush(res, (-dn, n))
                    if len(res) > ef: heapq.heappop(res)
        return sorted((-x, n) for x, n in res)

    def select(self, base_vec, cands, m):
        """cands: [(dist_to_base, node)] sorted. Returns <= m node ids."""
        if not self.heuristic:
            return [n for _, n in cands[:m]]
        keep, drop = [], []
        for de, e in cands:
            if all(de < self.d(r, self.X[e]) for r in keep):
                keep.append(e)
                if len(keep) == m: return keep
            else:
                drop.append(e)
        keep += drop[:m - len(keep)]            # keepPrunedConnections
        return keep

    def insert(self, i):
        l, top = self.levels[i], len(self.graph) - 1
        if self.ep is None:
            for _ in range(l + 1): self.graph.append({i: []})
            self.ep = i; return
        for _ in range(top + 1, l + 1): self.graph.append({i: []})
        cur = [self.ep]
        for L in range(top, l, -1):
            cur = [self.search_layer(self.X[i], cur, 1, L)[0][1]]
        for L in range(min(l, top), -1, -1):
            found = self.search_layer(self.X[i], cur, EFC, L)
            nbrs = self.select(self.X[i], found, M)
            self.graph[L][i] = list(nbrs)
            cap = M * 2 if L == 0 else M
            for n in nbrs:
                self.graph[L][n].append(i)
                if len(self.graph[L][n]) > cap:
                    c = sorted((self.d(x, self.X[n]), x) for x in self.graph[L][n])
                    self.graph[L][n] = self.select(self.X[n], c, cap)
            cur = [n for _, n in found]
        if l > top: self.ep = i

    def build(self):
        for i in range(len(self.X)): self.insert(i)
        return self

    def query(self, q, ef):
        cur = [self.ep]
        for L in range(len(self.graph) - 1, 0, -1):
            cur = [self.search_layer(q, cur, 1, L)[0][1]]
        return self.search_layer(q, cur, ef, 0)[0]

X, centres, r = make_clustered()
Q = (centres[r.integers(0, len(centres), 300)] + r.normal(0, .5, (300, D))).astype(np.float32)
truth = np.array([np.sqrt(((X - q) ** 2).sum(1)).min() for q in Q])

for name, h in (("naive  (M closest)", False), ("heuristic (diverse)", True)):
    idx = HNSW(X, h).build()
    print(f"\n{name}   layers={[len(g) for g in idx.graph]}")
    for ef in (1, 16, 64):
        idx.DC[0] = 0; hit = 0; err = []
        for q, td in zip(Q, truth):
            dd, _ = idx.query(q, ef); fd = math.sqrt(dd)
            err.append(fd / td); hit += abs(fd - td) < 1e-5
        print(f"   efSearch={ef:3d}  comps/query={idx.DC[0]/300:7.1f}  "
              f"recall@1={hit/3:5.1f}%  avg err={np.mean(err):6.3f}x")
