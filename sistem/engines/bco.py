"""
engines/bco.py — Robust Hybrid BCO untuk TSP
Diekstrak dari notebook 02_aco_bco.ipynb.
Referensi: Lučić & Teodorović (2001), hibridisasi dengan 2-opt
"""
import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class BCOConfig:
    n_bees:  int   = 10
    n_iter:  int   = 100
    n_steps: int   = 5
    alpha:   float = 3.0
    seed: Optional[int] = 42


def _tour_length(tour, dist):
    n = len(tour)
    return float(sum(dist[tour[i], tour[(i+1) % n]] for i in range(n)))


def _nearest_neighbor(start, dist):
    n       = dist.shape[0]
    visited = np.zeros(n, dtype=bool)
    tour    = [start]; visited[start] = True
    for _ in range(n - 1):
        curr      = tour[-1]
        unvisited = np.where(~visited)[0]
        nxt       = unvisited[np.argmin(dist[curr, unvisited])]
        tour.append(nxt); visited[nxt] = True
    return np.array(tour)


def _two_opt(tour, dist):
    n    = len(tour)
    best = tour.copy()
    best_len = _tour_length(best, dist)
    improved = True
    while improved:
        improved = False
        for i in range(1, n-2):
            for j in range(i+1, n):
                if j-i == 1: continue
                new = best.copy(); new[i:j] = best[i:j][::-1]
                nl  = _tour_length(new, dist)
                if nl < best_len:
                    best_len, best, improved = nl, new, True
            if improved: break
    return best, best_len


class RobustHybridBCO:
    """BCO klasik dengan Nearest Neighbor fallback + 2-opt refinement."""
    def __init__(self, dist: np.ndarray, cfg: BCOConfig):
        self.dist = dist
        self.n    = dist.shape[0]
        self.cfg  = cfg
        self.rng  = np.random.default_rng(cfg.seed)

    def run(self) -> dict:
        cfg = self.cfg
        best_tour, best_len = None, float('inf')
        history = []

        for _ in range(cfg.n_iter):
            bee_tours = []
            for b in range(cfg.n_bees):
                start = self.rng.integers(0, self.n)
                visited = np.zeros(self.n, dtype=bool)
                tour    = [int(start)]; visited[start] = True

                for _ in range(cfg.n_steps):
                    if len(tour) >= self.n: break
                    curr      = tour[-1]
                    unvisited = np.where(~visited)[0]
                    if len(unvisited) == 0: break
                    d_unv = self.dist[curr, unvisited]
                    scores = 1.0 / (d_unv ** cfg.alpha + 1e-9)
                    probs  = scores / scores.sum()
                    nxt    = self.rng.choice(unvisited, p=probs)
                    tour.append(int(nxt)); visited[nxt] = True

                # Fallback: lengkapi dengan nearest neighbor
                while len(tour) < self.n:
                    curr      = tour[-1]
                    unvisited = np.where(~visited)[0]
                    nxt       = int(unvisited[np.argmin(self.dist[curr, unvisited])])
                    tour.append(nxt); visited[nxt] = True

                tour_arr, length = _two_opt(np.array(tour), self.dist)
                bee_tours.append((tour_arr, length))

            iter_best_tour, iter_best_len = min(bee_tours, key=lambda x: x[1])
            if iter_best_len < best_len:
                best_len  = iter_best_len
                best_tour = iter_best_tour

            history.append(best_len)

        return {
            'best_tour':           list(best_tour),
            'best_length':         float(best_len),
            'convergence_history': history,
        }
