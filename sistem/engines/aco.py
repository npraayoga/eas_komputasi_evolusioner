"""
engines/aco.py — Ant Colony System (ACS) untuk TSP
Diekstrak dari notebook 02_aco_bco.ipynb.
Referensi: Dorigo & Gambardella (1997)
"""
import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class ACSConfig:
    n_ants:    int   = 20
    n_iter:    int   = 200
    alpha:     float = 1.0
    beta:      float = 3.0
    rho:       float = 0.1
    phi:       float = 0.1
    q0:        float = 0.9
    seed: Optional[int] = 42


class AntColonySystem:
    def __init__(self, dist: np.ndarray, cfg: ACSConfig):
        self.dist = dist
        self.n    = dist.shape[0]
        self.cfg  = cfg
        self.rng  = np.random.default_rng(cfg.seed)

        with np.errstate(divide='ignore'):
            self.heuristic = np.where(dist > 0, 1.0 / dist, 0.0)

        tau0 = 1.0 / (self.n * float(np.mean(dist[dist > 0])))
        self.pheromone = np.full((self.n, self.n), tau0)

    def _tour_length(self, tour):
        n = len(tour)
        return float(sum(self.dist[tour[i], tour[(i+1) % n]] for i in range(n)))

    def _build_tour(self, start):
        cfg      = self.cfg
        visited  = np.zeros(self.n, dtype=bool)
        tour     = [start]
        visited[start] = True

        for _ in range(self.n - 1):
            curr      = tour[-1]
            unvisited = np.where(~visited)[0]
            tau       = self.pheromone[curr, unvisited] ** cfg.alpha
            eta       = self.heuristic[curr, unvisited] ** cfg.beta
            scores    = tau * eta

            if self.rng.random() < cfg.q0:
                next_city = unvisited[np.argmax(scores)]
            else:
                total = scores.sum()
                probs = scores / total if total > 0 else np.ones(len(unvisited)) / len(unvisited)
                next_city = self.rng.choice(unvisited, p=probs)

            # Local pheromone update
            self.pheromone[curr, next_city] *= (1 - cfg.phi)
            self.pheromone[next_city, curr]  = self.pheromone[curr, next_city]

            tour.append(next_city)
            visited[next_city] = True

        return tour

    def run(self) -> dict:
        cfg = self.cfg
        best_tour, best_len = None, float('inf')
        history = []

        for _ in range(cfg.n_iter):
            iter_best_tour, iter_best_len = None, float('inf')
            for ant in range(cfg.n_ants):
                start = self.rng.integers(0, self.n)
                tour  = self._build_tour(start)
                length = self._tour_length(tour)
                if length < iter_best_len:
                    iter_best_len  = length
                    iter_best_tour = tour
            if iter_best_len < best_len:
                best_len  = iter_best_len
                best_tour = iter_best_tour

            # Global pheromone update
            delta = cfg.rho / best_len
            for i in range(self.n):
                a, b = best_tour[i], best_tour[(i+1) % self.n]
                self.pheromone[a, b] = (1 - cfg.rho) * self.pheromone[a, b] + delta
                self.pheromone[b, a] = self.pheromone[a, b]

            history.append(best_len)

        return {
            'best_tour':           best_tour,
            'best_length':         best_len,
            'convergence_history': history,
        }
