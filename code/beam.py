import heapq
pos = {'A':0, 'D':20, 'B':30, 'C':65, 'E':97, 'F':99}
adj = {'A':['B'], 'B':['A','C'], 'C':['B','D'], 'D':['C','E'], 'E':['D','F'], 'F':['E']}
q = 100
d = lambda n: abs(pos[n] - q)

def beam(start, ef):
    visited, order = {start}, [start]
    cand = [(d(start), start)]                  # min-heap: closest first
    res  = [(-d(start), start)]                 # max-heap: worst on top
    while cand:
        cd, c = heapq.heappop(cand)
        if len(res) >= ef and cd > -res[0][0]:
            break
        for n in adj[c]:
            if n in visited: continue
            visited.add(n); order.append(n)
            if len(res) < ef or d(n) < -res[0][0]:
                heapq.heappush(cand, (d(n), n))
                heapq.heappush(res, (-d(n), n))
                if len(res) > ef: heapq.heappop(res)
    best = sorted([(dd, n) for nd, n in res for dd in [-nd]])
    return best, order

for ef in (1, 2, 3, 4):
    best, order = beam('A', ef)
    got = ", ".join(f"{n}({dd})" for dd, n in best)
    print(f"ef={ef}  visited: {' -> '.join(order):22}  results: {got}")
print("\ntrue nearest = F(1)")
