import numpy as np
rng = np.random.default_rng(0)
N = 20000
for d in (2, 10, 100, 768):
    X = rng.random((N, d))
    q = rng.random(d)
    dist = np.linalg.norm(X - q, axis=1)
    near, far = dist.min(), dist.max()
    print(f"d={d:4d}  nearest={near:7.3f}  farthest={far:7.3f}  ratio far/near={far/near:6.2f}")
