"""
engines/gp.py — Genetic Programming (hyper-heuristic) untuk TSP
Diekstrak dari notebook 06_gp.ipynb.
Referensi: Koza (1992), Poli & Langdon (1998)
"""
import numpy as np
import math
from dataclasses import dataclass
from typing import Optional


# ── Primitif GP ────────────────────────────────────────────────────────────
def _add(a, b): return a + b
def _sub(a, b): return a - b
def _mul(a, b): return a * b
def _div(a, b): return a / b if abs(b) > 1e-6 else 1.0
def _neg(a):    return -a

FUNCTIONS = [('add',2,_add),('sub',2,_sub),('mul',2,_mul),('div',2,_div),('neg',1,_neg)]
TERMINALS = ['d_current','d_near','d_far','const']


class Node:
    def __init__(self, value, children=None, const_val=None):
        self.value     = value
        self.children  = children or []
        self.const_val = const_val

    def evaluate(self, d_current, d_near, d_far):
        if self.value == 'd_current': return float(d_current)
        if self.value == 'd_near':    return float(d_near)
        if self.value == 'd_far':     return float(d_far)
        if self.value == 'const':     return float(self.const_val)
        cv = [c.evaluate(d_current, d_near, d_far) for c in self.children]
        try:
            fn  = next(f for nm, _, f in FUNCTIONS if nm == self.value)
            res = fn(*cv)
            return max(-1e6, min(float(res), 1e6)) if math.isfinite(res) else 1e9
        except:
            return 1e9

    def depth(self):
        return 0 if not self.children else 1 + max(c.depth() for c in self.children)

    def copy(self):
        return Node(self.value, [c.copy() for c in self.children], self.const_val)

    def _all_nodes(self, result=None):
        if result is None: result = []
        result.append(self)
        for c in self.children: c._all_nodes(result)
        return result


@dataclass
class GPConfig:
    pop_size:       int   = 60
    n_generations:  int   = 80
    max_depth:      int   = 5
    tournament_size:int   = 5
    crossover_rate: float = 0.8
    mutation_rate:  float = 0.15
    elitism:        int   = 2
    seed: Optional[int]   = 42


class GP:
    def __init__(self, dist: np.ndarray, cfg: GPConfig):
        self.dist = dist
        self.n    = dist.shape[0]
        self.cfg  = cfg
        self.rng  = np.random.default_rng(cfg.seed)

    def _random_tree(self, max_depth, full=False):
        if max_depth == 0 or (not full and self.rng.random() < 0.4):
            t  = TERMINALS[self.rng.integers(0, len(TERMINALS))]
            cv = float(self.rng.uniform(-10, 10)) if t == 'const' else None
            return Node(t, const_val=cv)
        fn, arity, _ = FUNCTIONS[self.rng.integers(0, len(FUNCTIONS))]
        return Node(fn, [self._random_tree(max_depth-1, full) for _ in range(arity)])

    def _build_tour(self, prog):
        visited = np.zeros(self.n, dtype=bool)
        tour    = [0]; visited[0] = True
        for _ in range(self.n - 1):
            curr      = tour[-1]
            d_all     = self.dist[curr]
            unvisited = np.where(~visited)[0]
            if len(unvisited) == 0: break
            d_near = float(np.min(d_all[unvisited]))
            d_far  = float(np.max(d_all[unvisited]))
            scores = sorted([(prog.evaluate(float(d_all[j]), d_near, d_far), j) for j in unvisited])
            nxt    = scores[0][1]; tour.append(nxt); visited[nxt] = True
        return np.array(tour)

    def _fitness(self, prog):
        try:
            t = self._build_tour(prog)
            if len(t) < self.n: return float('inf')
            n = len(t)
            return float(sum(self.dist[t[i], t[(i+1)%n]] for i in range(n)))
        except:
            return float('inf')

    def _tournament(self, pop, fits):
        idxs = self.rng.choice(len(pop), size=self.cfg.tournament_size, replace=False)
        return pop[min(idxs, key=lambda i: fits[i])].copy()

    def _crossover(self, p1, p2):
        c1, c2 = p1.copy(), p2.copy()
        n1 = c1._all_nodes(); n2 = c2._all_nodes()
        if len(n1) > 1 and len(n2) > 1:
            a = n1[self.rng.integers(1, len(n1))]
            b = n2[self.rng.integers(1, len(n2))]
            a.value, b.value = b.value, a.value
            a.children, b.children = b.children, a.children
            a.const_val, b.const_val = b.const_val, a.const_val
        return c1

    def _mutate(self, prog):
        c     = prog.copy()
        nodes = c._all_nodes()
        if len(nodes) > 1:
            node    = nodes[self.rng.integers(1, len(nodes))]
            new_sub = self._random_tree(max(1, self.cfg.max_depth - node.depth()))
            node.value, node.children, node.const_val = new_sub.value, new_sub.children, new_sub.const_val
        return c

    def run(self) -> dict:
        cfg = self.cfg
        pop = [self._random_tree(2 + (i % (cfg.max_depth-1)), i%2==0) for i in range(cfg.pop_size)]
        best_prog, best_len, best_tour = None, float('inf'), None
        history = []

        for _ in range(cfg.n_generations):
            fits     = [self._fitness(p) for p in pop]
            best_idx = int(np.argmin(fits))
            if fits[best_idx] < best_len:
                best_len  = fits[best_idx]
                best_prog = pop[best_idx].copy()
                best_tour = self._build_tour(best_prog)
            history.append(best_len)

            elite   = [pop[i].copy() for i in sorted(range(len(fits)), key=lambda i: fits[i])[:cfg.elitism]]
            new_pop = elite[:]
            while len(new_pop) < cfg.pop_size:
                child = self._crossover(self._tournament(pop, fits), self._tournament(pop, fits)) \
                        if self.rng.random() < cfg.crossover_rate \
                        else self._tournament(pop, fits).copy()
                if self.rng.random() < cfg.mutation_rate: child = self._mutate(child)
                if child.depth() > cfg.max_depth: child = self._random_tree(cfg.max_depth)
                new_pop.append(child)
            pop = new_pop

        return {
            'best_tour':           list(best_tour) if best_tour is not None else [],
            'best_length':         best_len,
            'convergence_history': history,
        }
