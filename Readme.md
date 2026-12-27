# HNSW from scratch

**The search method inside vector databases like Qdrant and pgvector, built step by step in Python and NumPy.**

<p align="center">
  <a href="https://cdn.jsdelivr.net/gh/MohitSAGAR11/Hierarchical-Navigable-Small-World-HSNW-@e2990888e621b89851d620cff92dd86db9251262/assets/demo.mp4">
    <img src="assets/demo.gif" alt="Animated demo. Find the closest of 10,000 dots. Walking from dot to dot on one map checks 497 dots. With sparser maps stacked on top, the search takes long jumps first and checks 122. On average that is 497 checks against 121, and 299 of 300 answers right against 300 of 300." width="800">
  </a>
  <br>
  <sub><a href="https://cdn.jsdelivr.net/gh/MohitSAGAR11/Hierarchical-Navigable-Small-World-HSNW-@e2990888e621b89851d620cff92dd86db9251262/assets/demo.mp4"><b>Watch it with sound</b></a> (20 seconds)</sub>
</p>

Find the closest of 10,000 dots without checking all of them. HNSW links every dot to its neighbours and walks towards the target. Its trick is to stack sparser maps on top, so that the search starts with long jumps and ends with short steps.

| 10,000 points in 2D, 300 searches | Dots checked per search | Found the closest |
|---|---|---|
| Check every dot | 10,000 | 100% |
| One map, 16 nearest neighbours each | 496.9 | 99.7% |
| One map, 16 random links each | 42.3 | 0.7% |
| **Stacked maps (HNSW)** | **121.1** | **100%** |

Two dimensions are the easy case. Real embeddings have hundreds, and there the search has to keep several candidates open. In 64 dimensions, on 10,000 vectors, it finds the closest one 90.3% of the time after checking 1,449 ([section 7](#7-problem-you-cant-build-the-index-without-the-index)).

## Try it

```bash
git clone https://github.com/MohitSAGAR11/Hierarchical-Navigable-Small-World-HSNW-.git
cd Hierarchical-Navigable-Small-World-HSNW-
pip install numpy
python code/hier.py          # the comparison in the table above, in a few seconds

pip install numba
python code/hnsw64_fast.py   # the full index in 64 dimensions, compiled
```

You need Python 3. The eight scripts in `code/` are short, and each one stands alone. [Reproducing the numbers](#reproducing-the-numbers) says what each one shows and how to run it. [What the code leaves out](#what-the-code-leaves-out) lists its limits.

---

# How I worked it out

> **Note on the name:** it's **HNSW** — *Hierarchical Navigable Small World*. (The name of this repository says HSNW; the literature says HNSW. Worth knowing when you go looking for papers.)

This is the record of how I worked HNSW out from first principles — every piece of the algorithm arrived as the **answer to a failure I hit myself**. Read it in order. Each section is: *here's what broke → here's the fix → here's why the fix is obvious in hindsight.*

Paper: Malkov & Yashunin, *"Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs"* (2016), [arXiv:1603.09320](https://arxiv.org/abs/1603.09320).

---

## Table of contents

| # | Problem hit | Fix invented |
|---|---|---|
| 1 | Brute force too slow; kd-trees collapse in high dimensions | Give up exactness; use a **graph** |
| 2–3 | Greedy search gets stuck | (diagnose it first) |
| 4 | Local links = accurate but slow. Long links = fast but useless | You need **both**, and they fight for one budget |
| 5 | The budget fight | **Hierarchy** — layers of different density |
| 6 | Greedy returns 1 result and is fragile | **Beam search** with patience `ef` |
| 7 | Can't build the index without the index | **Bootstrap** + coin-flip levels |
| 8 | Clustered data fragments into islands | **Diversity** neighbour selection |
| 9–12 | — | Parameters, memory, deletes, recap, self-test |
| 13 | Python needs a minute to index 10,000 vectors | **Compile the loops**, keep the algorithm |

---

## 1. The problem

10 million vectors, 768 dimensions each. A query vector `q` arrives. Return the 10 nearest.

**Brute force:** compute all 10M distances, sort, take 10. That's ~7.7 billion multiply-adds per query. Dead on arrival for anything interactive.

**Why the classic fix fails.** In 2D you'd build a kd-tree and prune whole regions away. In 768D that collapses, for two separate reasons.

### Reason 1 — "far away" stops existing

Measured: 20,000 random points, one random query, distance to nearest vs farthest point.

```
d=   2   nearest= 0.004   farthest= 1.165   farthest is 333x further
d=  10   nearest= 0.347   farthest= 1.999   farthest is 5.8x further
d= 100   nearest= 3.301   farthest= 5.047   farthest is 1.5x further
d= 768   nearest=10.384   farthest=12.124   farthest is 1.2x further
```

In 768D the closest point out of 20,000 sits at 10.4, and the single most distant point in the entire dataset sits at 12.1. **Everything is roughly equidistant from you.**

Pruning needs the argument *"the best this region could possibly hold is 8.0, I already have 6.0, so skip it."* That needs a real gap between those two numbers. When every distance is squeezed into 10.4–12.1, the gap never appears — so the tree checks nearly every branch. You paid to build a tree and still did brute force, plus overhead.

> Pruning only helps if some suspects are obviously innocent. In high dimensions everyone's alibi looks equally mediocre.

### Reason 2 — you never get to ask about most of the dimensions

A kd-tree splits on **one dimension per level**. With 10M points the tree is only ~23 levels deep (2^23 ≈ 8M). So you get **23 splits to pin down a point in 768 dimensions.** Your final "region" is constrained in 23 directions and completely unconstrained in the other 745. That's not a small neighbourhood — it's a sliver stretching across the whole space.

> It's 20 Questions where the object has 768 attributes. You can't win; you haven't asked enough.

### The bargain

Both reasons say the same thing: *carve space into boxes and rule boxes out* needs a low-dimensional world to work in. So:

> **Give up exactness.** Return vectors *almost certainly* among the nearest, far faster.

Measured by **recall@k** — of the k true nearest, how many did you return. Production systems run 0.95–0.99 while touching ~0.1% of the data. A fine trade: your embeddings are a lossy approximation of meaning anyway, so the 11th-nearest is rarely meaningfully worse than the 10th.

---

## 2. The pivot: stop carving space, build a graph

Nodes = vectors. Edges = "these two are close to each other". Searching means **walking**.

![Flat navigable small world graph: entry point, greedy walk, query vector, nearest neighbour](assets/5ca4fca27b2a9bf89b06748b39b7b6238fd4548c-1920x1080.png)

Nobody has to reason about regions any more. "Who is near whom" is stored explicitly, as edges.

### Greedy search

```
current = entry_point
loop:
    best = the neighbour of `current` closest to q
    if dist(best, q) < dist(current, q):
        current = best          # step downhill
    else:
        return current          # nothing improves -> stop
```

**The stopping condition is the whole story.** You stop when every neighbour looks worse than where you stand. From inside the node, *"I've arrived"* and *"I'm trapped"* are indistinguishable.

---

## 3. Problem: the local minimum

Six nodes on a number line, so distance is just the difference. **Query `q = 100`.**

```
position:  0        20   30        65        97 99
           A         D    B         C         E  F
                                                 ^ q=100

edges:   A-B    B-C    C-D    D-E    E-F
```

| node | position | dist to q | neighbours |
|---|---|---|---|
| A | 0 | 100 | B |
| B | 30 | 70 | A, C |
| C | 65 | **35** | B, D |
| D | 20 | 80 | C, E |
| E | 97 | 3 | D, F |
| F | 99 | **1** | E |

Run greedy from A:

```
A(100) -> B(70) -> C(35) -> STOP.     answer: C, distance 35
                                      truth:  F, distance 1
```

At **C**, the neighbours are B(70) and D(80). Both worse than 35. Greedy halts. Recall: **0**.

### Why — and this is the load-bearing insight

The only route from C to F is `C -> D -> E -> F`. Watch what that route does to your distance:

```
    35  ---->  80  ---->   3   ---->  1
    C          D           E          F
         uphill!      big payoff
```

**You must get worse to get much better.** Greedy will never do that — it's a hill-climber with no memory and no patience.

`D` is a **deceptive bridge**: badly positioned (distance 80, near-worst in the graph) but well connected (the only path to the answer). A human reading the whole map spots it instantly; greedy, seeing one hop, walks straight past it.

Note this is **not a bug in the rule.** The same rule on a better-shaped graph works fine. So the real question is:

> **What shape must a graph have so that greedy rarely gets trapped?**

That question *is* HNSW.

Two distinct diseases in that graph:

- **Stringy** — reaching q's region took 5 hops down a narrow chain. At 10M nodes that's thousands of hops. Even when greedy *works*, it crawls.
- **Missing edge** — C had no edge to anything near q. Blind to the entire right side of the space.

A useful pair of terms for the rest of this document:

- **Reachable** — a path from C to F exists. True here.
- **Findable by greedy** — every step of that path decreases distance to q. **False** here.

HNSW needs the second property, not just the first. A graph can be perfectly connected and still be a maze greedy can't solve.

---

## 4. Problem: local vs long-range links fight over one budget

Physical framing. 10 million people, each at an address. A package must reach **the person nearest a given Delhi address**. You're in a village in Kerala. Each person has a contact list of **16 people**, looks at them, and passes the package to whoever lives closest to the target. Stop when nobody's closer than you.

**Who should be in everyone's 16?**

![High-degree vs low-degree vertex — the edge budget](assets/high_degree_vertex.png)

### Design A — 16 nearest neighbours

Your contacts are the 16 people on your street. Each handoff moves the package ~100 m, because that's how far anyone's contacts live. 2,500 km at 100 m a hop ≈ **25,000 handoffs.**

**The trap I fell into:** *"but 16 contacts, then 16×16, then 16³ — that's thousands of people, so it's fast!"* Wrong, and this is the key correction:

> **The number of reachable people grows exponentially. The reachable *distance* grows linearly.**
>
> ```
> hop 1 -> reach <= 100 m
> hop 2 -> reach <= 200 m
> hop 3 -> reach <= 300 m
> ```
>
> Only the second one gets you to Delhi.

And the count doesn't really reach 16³ either, because of **overlap** — your neighbours' neighbours are mostly your own neighbours. In a purely local network everyone's contact list is nearly the same list. You get thousands of *paths* to the same few hundred people. (High **clustering coefficient** — exactly what makes local-only graphs slow.)

### Design B — 16 random contacts

From Kerala you're 2,500 km out. Draw 16 people from anywhere in the country — decent odds one is much closer. Now 500 km. Next hop, 16 fresh randoms — good odds one beats 500 km. Now 80 km. Then 20 km.

Distance gets **cut by a factor each hop** instead of reduced by a fixed 100 m. Geometric, not linear. Four or five hops and you're in Delhi.

**Then it dies.** At 3 km out, a random contact would have to land inside a 3 km circle out of the whole country. Sixteen draws never will. You stop **in the right city, at the wrong house.** Not bad luck — structural.

### Measured

10,000 points on a 2D map, 300 queries, greedy from a random start, cost in distance computations:

| design | dist comps/query | found true NN | avg error |
|---|---|---|---|
| A: 16 local | 496.9 | 99.7% | 1.66x |
| B: 16 random | 42.3 | **0.7%** | **23.45x** |
| C: 8 local + 8 random | 151.6 | 79.0% | 1.92x |

(`hier.py` prints this table. `graphs.py` counts hops instead, for other random queries: **27.4** on average for design A. Hop count grows like sqrt(N) in 2D — so roughly **1,000 hops at 10M**.)

- **A: accurate, slow.** 99.7% correct, but sqrt(N) hops.
- **B: fast, worthless.** Found the true NN 7 times in 1000, and landed **23× too far** on average. The long links have no resolution.
- **C: the mix beats both extremes** — 3× faster than A, still 79% correct.

> **Long links buy speed. Short links buy accuracy. They compete for the same 16 edges.**

That's the **NSW** in HNSW — a *navigable small world*.

### But C's accuracy dropped (99.7% -> 79%)

Cutting local links from 16 to 8 **punches holes in the downhill slope**. With 16 local neighbours greedy almost always has an improving option; with 8, there are more configurations where every remaining neighbour points the wrong way. More traps.

There's also pure waste: every node carries both link types, but any given node only ever needs **one** of them for a given query. Far from q, its local links are useless. Near q, its long links are dead weight it pays to check on every hop.

---

## 5. Fix: the hierarchy

> **Stop making every node carry both. Do the long jumps first, in a separate sparse graph, then the fine search — without splitting the budget at all.**

This is the skip-list trick: progressively sparser express lanes stacked over the full data. The paper is explicit about the debt.

![Skip list: express lanes at layers 3, 2, 1 down to the full list at layer 0](assets/skip_list_structure.webp)

Applied to the graph:

![HNSW layered graph — sparse layer 2 entry layer, layer 1, and layer 0 containing every node](assets/layered_graph_hsnw.png)

```
Layer 3    o-----------------------o              2 nodes   - continental jumps
Layer 2    o----o----o---o---------o             40 nodes   - regional
Layer 1    o-o-o-o-o-o-o-o-o-o-o-o-o            600 nodes   - city-level
Layer 0    ooooooooooooooooooooooooo         10,000 nodes   - every point, street-level
```

Every node is in layer 0. A 1-in-M sample also appears in layer 1, a 1-in-M² sample in layer 2, and so on. **Search enters at the top and works down; where you stop in one layer is your entry point in the next.**

### The elegant part — you never design a "long link"

> **In every layer, each node connects to its M nearest neighbours *within that layer*.**

Layer 2 holds 40 nodes scattered over the whole space, so its "nearest neighbours" are hundreds of km apart. **Long links emerge for free from sparsity.** Same rule at every layer; the layer's density picks the length scale for you.

### The reversal — a local minimum becomes useful

The natural idea is to switch scales "when the margin gets small". HNSW doesn't need to measure that. The trigger is:

> **Descend when greedy gets stuck.**

Being stuck in layer 2 means every long-range neighbour is now further from q than you are — i.e. *this length scale has nothing left to give.* Drop to a denser layer with shorter links.

**Same event, opposite meaning.** In a flat graph a local minimum is catastrophic failure. In the hierarchy it's routine control flow.

### Measured — the hierarchy wins on both axes at once

Same 16-edge budget, same queries:

| design | dist comps/query | found true NN | avg error |
|---|---|---|---|
| A: 16 local | 496.9 | 99.7% | 1.66x |
| B: 16 random | 42.3 | 0.7% | 23.45x |
| C: 8 local + 8 random | 151.6 | 79.0% | 1.92x |
| **D: hierarchy** | **121.1** | **100.0%** | **1.00x** |

4× cheaper than local-only **and** exact on every query. Not a better point on the trade-off curve — a strictly better structure. This is why Faiss, pgvector, Qdrant, Weaviate, Milvus and Lucene all offer HNSW.

Layer sizes it produced: `10000, 569, 29, 3, 1` — each ~1/16 of the one below. So depth is `log_M(N)`: about 6 layers for 10M nodes.

> **sqrt(N) hops (flat local graph) versus log(N) hops (hierarchy).** That's the whole ballgame.

### Why D beat A on *accuracy*, not just speed

Both finish by running greedy on the **identical** layer-0 graph. The only difference is where the layer-0 walk starts.

> **Every hop is a chance to fail.** Greedy gets trapped when it lands on a node whose neighbours all point away from q — a dice roll, taken fresh at each step.
>
> - **A** walks ~27 hops across unknown territory. 27 dice rolls. Some queries lose.
> - **D** arrives at layer 0 already standing next to the answer. Usually 1–3 hops. Almost nothing loses.

The upper layers don't do *more careful* work — they do **coarse work that can't go badly wrong**, because at that scale being slightly off doesn't matter. Then layer 0 does precise work over a very short distance. **Risk accumulates with path length; the hierarchy makes the risky part short.**

**Correction to a natural misreading:** layer 0 is **not** a filtered subset. It holds all N nodes with all their edges, fully available — nothing is forbidden. The upper layers hand down exactly **one thing: a good starting node.** Nor are upper-layer nodes "better" or "more precise" — they're the same points, a random sample. The only thing that changes between layers is **density**, and therefore link length.

> The hierarchy is not a filter. It's a **launchpad**.

---

## 6. Problem: greedy returns one node, and it's fragile

Real queries want k=10. Greedy returns wherever it stopped — and we know that's sometimes a trap.

**Tempting patch:** return that node plus its 9 graph neighbours. **Why it fails:** a node's neighbours are near *it*, not near `q`. `q` isn't in the graph at all. Being C's neighbour says nothing about your rank relative to a point sitting off to the side.

### Fix: beam search — two lists instead of one

```
candidates  - discovered but not yet expanded.  Pop closest to q first.
results     - the best `ef` nodes found so far, ever.
visited     - never process a node twice.

pop the closest candidate c
if dist(c,q) > dist(worst in results) and results is full:
        stop                                    <- new stopping rule
for each unvisited neighbour n of c:
        if dist(n,q) < dist(worst in results) or results not full:
                add n to candidates AND results
                trim results to size ef
```

**Nothing here requires a node to be an improvement in order to be explored.** A worse node still gets parked in `candidates`, and if nothing better pans out it gets popped and expanded anyway.

> **Beam search can walk uphill.** Exactly the move greedy refused.

### Measured on the six-node trap

```
ef=1   A -> B -> C -> D            results: C(35)                      MISS
ef=2   A -> B -> C -> D            results: C(35), B(70)               MISS
ef=3   A -> B -> C -> D -> E -> F  results: F(1), E(3), C(35)          HIT
ef=4   A -> B -> C -> D -> E -> F  results: F(1), E(3), C(35), B(70)   HIT
```

**Why 3 is the threshold.** When the search examines **D at distance 80**, it asks *"is 80 better than the worst thing I'm currently keeping?"*

- **ef=2:** results are `{C(35), B(70)}`, worst = 70. D's 80 is worse → **rejected.** The bridge is discarded and F is unreachable forever.
- **ef=3:** results are `{C(35), B(70), A(100)}`, worst = 100 — because the terrible start node A is still squatting in a slot. D's 80 beats 100 → **admitted**, later popped and expanded → `E(3) -> F(1)`.

> **The search only escaped because it was willing to hold onto a node that looked bad.** The margin was razor-thin: a node at 80, kept alive only by comparison to one at 100.

So `ef` isn't really "beam width" in spirit:

> **`ef` = how many currently-unpromising options you keep on the table, in case one turns out to be a bridge.** Patience.

`ef=1` is plain greedy — zero patience. And `efSearch >= k` always; you can't return 10 results from a beam of 5.

(Small distinction: at `ef=1` the log shows D as *visited* — its distance was computed — but never *expanded*. Distance computations are the cost; expansions are the progress.)

### The full search, visually

![HNSW search process — descending from the entry point through layers to the nearest neighbour at layer 0](assets/search_process_hsnw.png)

---

## 7. Problem: you can't build the index without the index

To build layer 0 I originally computed **exact** M-nearest-neighbours for every node — an all-pairs `O(N²)`. For 10M vectors that's 10^14 distance computations. And note the absurdity: *to build the index that makes NN search fast, I used brute-force NN search.*

### Fix: bootstrap off yourself

> When vector #500,001 arrives, there's already a working index over 500,000 vectors. **Treat the new vector as a query.** Run the ordinary search. The results *are* its approximate nearest neighbours. Link to them.

Node 2 is inserted using the index of node 1; node 500,001 using an index that's already fast and accurate. Each insertion costs one search, `O(log N)`, so the whole build is **`O(N log N)`** instead of `O(N²)`.

```
INSERT(new vector)
1. roll a level  l
2. layers top ... l+1 :  greedy search, ef=1        -- just riding down for an entry point
3. layers l ... 0     :  beam search, ef=efConstruction
                         pick M neighbours from the results
                         link them BIDIRECTIONALLY
                         if a neighbour now exceeds its degree cap, prune it
```

Two details that matter:

- **Bidirectional links** — the new node points to them *and* they point back, otherwise nobody could ever find the newcomer.
- **Degree cap** — because of that back-linking, a popular node's edge list would grow without bound. Cap is `M` in upper layers, `2M` in layer 0 (layer 0 does the precision work, so it gets the richer budget).

`hnsw.py`, `hnsw64.py` and `hnsw64_fast.py` simply keep the `M` closest, both when linking and when pruning. [Section 8](#8-problem-keep-the-m-closest-destroys-the-graph) shows where that fails.

### Which layer? A coin flip, with no knowledge of N

```
level = floor( -ln(uniform(0,1)) / ln(M) )        =>   P(level >= L) = 1 / M^L
```

With `M=16`: 15/16 of nodes stay at level 0, 1/16 reach level 1, 1/256 reach level 2. That produces layer sizes `N, N/16, N/256, …` **automatically** — no coordination, no knowledge of the final N, no rebalancing, ever. Insert 10 vectors or 10 billion and the shape stays right. Every node decides its own level in isolation and the global structure just comes out correct.

Why not be clever and promote "important" nodes? Because the upper layers only need to be a **geometrically representative sample** to work as a launchpad, and a random sample is exactly that. Cleverness buys nothing and costs coordination.

![Layer-by-layer algorithm with colour legend: nodes inherited from the previous layer, query vector, nodes added in the present layer, node where searching begins](assets/algorithm_visually.jpeg)

### Measured — built incrementally, no brute force anywhere

```
2D, 10,000 nodes:  layers = [10000, 613, 25, 3]   (about N / 16^L, as predicted)
build cost = 4.67M dist comps   vs   50M for the brute-force build
```

Recall in **2D** was 100% at every `efSearch`, including 1 — the patience dial did nothing. That's not HNSW being perfect, it's 2D being trivially easy. Same code in **64 dimensions**, both with `M=16` and `efConstruction=100`:

| efSearch | dist comps/query | recall@1 | avg error |
|---|---|---|---|
| 1 | 113.5 | **11.7%** | 1.073x |
| 4 | 229.5 | 32.7% | 1.038x |
| 16 | 546.3 | 63.7% | 1.014x |
| 64 | 1449.1 | 90.3% | 1.003x |

Three lessons:

1. **Plain greedy is nearly worthless in high dimensions** — 11.7% vs 100% in 2D. Everything about local minima being rare in low dimensions *inverts*: in high dimensions traps are the normal case. `ef` is load-bearing, not a nice-to-have.
2. **Brutal diminishing returns.** 63.7% → 90.3% costs 2.7× more work. 90% → 99% costs several times more again. This is the shape of every ANN system you will ever tune: **the last few points of recall are the expensive ones.**
3. **The last column is the most important one.** At `efSearch=1`, recall@1 is a dismal 11.7% — but the average error is **1.073×**. When it misses the true nearest neighbour, it returns something only 7% further away.

> `recall@1` is a savage, all-or-nothing metric. But for search, RAG, recommendations you don't need *the* nearest embedding — you need something genuinely relevant. A vector 7% further out in embedding space is often equally good to a human. **That's why shipping at 90% recall is not a compromise anyone loses sleep over.**

---

## 8. Problem: "keep the M closest" destroys the graph

The obvious neighbour choice: from your `efConstruction` candidates, keep the M nearest. **HNSW deliberately does not do this**, and the reason is the deepest idea in the paper.

Picture two dense, far-apart clusters — cricket documents and tax-law documents. Node `Z` sits at the cricket edge nearest the tax cluster.

```
   cricket cluster                            tax cluster
  ooooooooooooooooZ                          oooooooooooooo
                    <------ big empty gap ------>
```

`Z`'s 16 closest candidates are **all cricket documents** — of course they are, it's inside a dense cluster. Every cricket node does the same. Result: **two islands with no bridge.** A query landing in cricket whose true NN is in tax converges to a local minimum and returns a cricket doc.

**And the pruning makes it worse.** Suppose a bridge edge *does* appear by chance via back-linking. Later `Z` exceeds its cap and prunes by "keep the 16 closest". The bridge is `Z`'s longest edge. **It gets deleted first.** The graph actively destroys its own bridges.

That is **node `D` from section 3** — the badly-positioned, well-connected node that was the only route to F.

### Fix: select for diversity, not closeness

```
walk candidates from nearest to farthest
accept candidate e  only if  e is closer to me than to anything already accepted
```

**Intuition:** if `e` is closer to an already-chosen neighbour `r` than it is to me, then `e` sits **behind** `r` from my point of view. I can reach `e` by hopping to `r` and continuing — so a direct edge to `e` is **redundant.** Spend that edge on a direction nothing covers yet.

```
        naive: 16 closest                heuristic: 16 diverse

              o o o                          o
            o o Z o  o o o o              o     o
              o o o                     o    Z    o ------------o
                                          o     o           (bridge!)
        all edges point one way              o
        the gap is never crossed        each edge owns a direction
```

Each accepted edge casts a **shadow** over the region behind it, and later candidates in that shadow are skipped. Across an empty gap there is no shadow — nothing has been accepted in that direction — so **`Z` accepts the first candidate across the gap.** The bridge stops being a lucky accident; the rule manufactures it. (This makes the graph approximate a *relative neighbourhood graph* — the paper's actual justification.)

If too few candidates pass, `heur.py` fills the free places with the nearest ones it skipped. The paper calls this option `keepPrunedConnections`.

### Measured — clustered data, 64 dimensions, 25 clusters

| selection | efSearch | dist comps | recall@1 | avg error |
|---|---|---|---|---|
| naive (M closest) | 1 | 101.2 | 34.3% | **6.257x** |
| naive | 16 | 252.8 | 71.3% | 1.020x |
| naive | 64 | 358.0 | **72.0%** | 1.020x |
| **diverse** | 1 | 114.0 | 52.7% | 1.026x |
| **diverse** | 16 | 307.3 | 97.7% | 1.000x |
| **diverse** | 64 | 437.9 | **100.0%** | 1.000x |

**The naive graph hits a ceiling at 72% and stops.** Quadrupling `efSearch` from 16 to 64 buys 0.7 percentage points. All that extra patience is spent thrashing inside an island whose bridges were pruned away at build time.

> **You cannot search your way out of a missing edge.**
>
> **Diagnostic:** if raising `efSearch` stops improving recall, the problem is **graph structure**, not search effort. Fix it at build time — raise `M` or `efConstruction` and rebuild.

Also note `avg err = 6.257x` for naive at `ef=1`. It isn't returning a slightly worse neighbour — it's returning something **six times further away**, i.e. a different cluster entirely. **Wrong topic, not just wrong document.** The diverse graph at the same cost returns 1.026× — wrong document, right topic. Same algorithm, same budget, completely different failure character.

---

## 9. Parameters

| knob | typical | raise it when | costs |
|---|---|---|---|
| `M` | 16 (range 5–48) | high dimensionality, clustered data, need >95% recall | memory (permanent), build time |
| `efConstruction` | 100–200 | recall plateaus below target | build time only — **free at query time** |
| `efSearch` | tune live, `>= k` | need more recall right now | latency, per query |

**Tuning order that works:** set `M=16`, `efConstruction=200`, build, then sweep `efSearch` and read off your recall/latency curve. Only if the curve **plateaus below target** do you touch `M` and rebuild.

`efSearch` being a pure query-time dial is why HNSW is pleasant in production: ship one index, dial recall at runtime, no rebuild.

The indexes measured in sections 7, 8 and 13 were built with `M=16` and `efConstruction=100`.

## 10. Memory and deletes

At `M=16`, layer 0 stores up to `2M=32` neighbour ids at 4 bytes = **~132 bytes/node** including upper layers.

- **768-dim float32 vectors:** 3,072 B each → graph is ~**4%** overhead. Negligible.
- **Quantized to 64 bytes (PQ):** graph is now **2× the vectors**. Dominant.

So the graph only dominates once you compress the vectors — which is exactly when you're fighting for RAM. Hence the folklore that "the graph costs more than the data": true only in the quantized case.

**Deletes are genuinely hard.** Removing a node can destroy a bridge other nodes depend on. Implementations mark **tombstones** and filter at query time, then periodically rebuild. A delete-heavy workload is a bad fit for HNSW.

---

## 11. The whole algorithm

```
BUILD (per vector)      roll a level by coin flip:  floor(-ln(U)/ln(M))
                        greedy (ef=1) down the top layers -> entry point
                        beam search (efConstruction) in each layer from your level down
                        select M neighbours by DIVERSITY
                        link BIDIRECTIONALLY
                        prune over-capacity nodes by DIVERSITY  (cap M, or 2M at layer 0)

SEARCH                  greedy (ef=1) from the top down          -- the launchpad
                        beam search (efSearch) at layer 0        -- the precision work
                        return the top k
```

`heur.py` comes closest to this. Like the other scripts, it returns only the nearest vector and not the top `k`.

Every line answers a failure from this document:

| line | failure it fixes |
|---|---|
| graph instead of tree | curse of dimensionality (§1) |
| hierarchy | local-vs-long-range budget fight (§4) |
| descend on local minimum | greedy getting stuck (§3) |
| beam search / `ef` | can't walk uphill to a bridge (§6) |
| bootstrap insertion | `O(N²)` build (§7) |
| diversity selection | pruned bridges, cluster islands (§8) |

---

## 12. Self-test

Cover the document and try these cold.

1. Give the two independent reasons kd-trees fail at 768 dimensions.
2. In the six-node graph, why does greedy stop at C? What would it have to do to reach F?
3. A local-only graph reaches 16³ people in 3 hops. Why doesn't that make it fast?
4. What creates the long-range links in HNSW's upper layers? (Careful — nobody adds them.)
5. In a flat graph a local minimum is a disaster. In HNSW it's useful. Why?
6. `ef=2` misses F but `ef=3` finds it. What exactly happens differently at node D?
7. Layer 0 contains all N nodes. So what do the upper layers actually contribute?
8. Insertion needs a node's nearest neighbours — but that's the problem we're solving. Why isn't that circular?
9. Your recall is 70% and raising `efSearch` doesn't help. What's wrong, and which knob fixes it?
10. Why is `avg error = 1.07x` reassuring even when `recall@1` is only 11.7%?

---

## 13. Where the time goes

`hnsw64.py` computes 18.6 million distances to build its index and takes about a minute. That is 3.4 µs per distance, and nearly all of it is Python and NumPy call overhead. Compiled, the same step takes about 0.05 µs.

`hnsw64_fast.py` is the same algorithm with its loops compiled by [Numba](https://numba.pydata.org/):

| 10,000 vectors, 64 dimensions | `hnsw64.py` | `hnsw64_fast.py` | |
|---|---|---|---|
| build | 63.1 s | 1.0 s | **62x faster** |
| search at `efSearch=64` | 4.79 ms | 0.08 ms | **60x faster** |
| distances computed to build | 18.61M | 18.61M | same |
| recall@1 at `efSearch=64` | 90.3% | 90.3% | same |

Measured on one core of an i7-14700HX. The first run also spends about 10 seconds compiling. `hnsw64.py` itself prints no times, only counts and recall.

**None of the gain comes from doing less work.** Of the 10,658 neighbour lists, 10,656 come out identical. The other two differ because the squares are added in another order, and rounding settles a near-tie the other way.

---

## Reproducing the numbers

Every measurement here came from from-scratch implementations, in `code/`:

| file | what it shows |
|---|---|
| `conc.py` | distance concentration across dimensions (§1) |
| `graphs.py` | hop counts of local, random and mixed graphs (§4) |
| `hier.py` | the 4-way comparison including the hierarchy (the table at the top, §4 and §5) |
| `beam.py` | the `ef=1..4` sweep on the six-node trap (§6) |
| `hnsw.py` | full incremental HNSW, 2D (§7) |
| `hnsw64.py` | same, 64 dimensions — the real recall curve (§7) |
| `hnsw64_fast.py` | the same index with compiled loops, needs `pip install numba` (§13) |
| `heur.py` | naive vs diversity neighbour selection (§8) |

```bash
pip install numpy            # for every script except beam.py, which needs nothing
pip install numba            # for hnsw64_fast.py

# these finish in seconds
python code/beam.py
python code/conc.py
python code/graphs.py
python code/hier.py

# these build an index in plain Python and take longer, up to a few minutes
python code/hnsw.py
python code/hnsw64.py
python code/heur.py          # builds two, one for each rule

# compiles once, then finishes in seconds
python code/hnsw64_fast.py
```

The scripts take no options. `N`, `M` and `EFC` (`efConstruction`) are set at the top of each file that uses them. The random seeds are fixed, so you should see the same distance counts and recall as in this document. Checked with Python 3.13, NumPy 2.3 and Numba 0.62.

## What the code leaves out

These scripts explain and measure the algorithm. They are not a library.

- They index random vectors, print their measurements and exit. An index can't be saved, and your own vectors need a change to the script.
- Apart from the six nodes of section 3, all data is random: uniform points, or 25 clusters in `heur.py`. No real embeddings were tested.
- A search returns only the nearest vector.
- Vectors can't be deleted or changed once they are in ([section 10](#10-memory-and-deletes) says why that is hard).
- Only `heur.py` has the diversity rule from section 8.
- Distance is always Euclidean. An index is built and searched on one core.
- `hnsw64_fast.py` gives every node a full row of links in every layer. That is simple, but takes more memory than section 10 says.
- There are no automated tests.
