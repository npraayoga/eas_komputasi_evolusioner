"""
engines/es.py — (mu,lambda)-Evolution Strategy untuk TSP
Diekstrak dari notebook 05_es.ipynb.
Referensi: Rechenberg (1973), adaptasi Fogel (1988)
"""
import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class ESConfig:
    mu:            int   = 15
    lam:           int   = 80
    n_generations: int   = 200
    sigma_init:    float = 3.0
    tau:           float = 0.1
    seed: Optional[int]  = 42


def _tour_length(tour, dist):
    n = len(tour)
    return float(sum(dist[tour[i], tour[(i+1) % n]] for i in range(n)))


class ES:
    def __init__(self, dist: np.ndarray, cfg: ESConfig):
        self.dist = dist
        self.n    = dist.shape[0]
        self.cfg  = cfg
        self.rng  = np.random.default_rng(cfg.seed)

    def _insertion_mutation(self, tour, sigma):
        t     = tour.copy()
        n_ops = max(1, int(round(sigma)))
        for _ in range(n_ops):
            i    = self.rng.integers(0, self.n)
            city = t[i]
            t    = np.delete(t, i)
            j    = self.rng.integers(0, self.n)
            t    = np.insert(t, j, city)
        return t

    def run(self) -> dict:
        cfg        = self.cfg
        population = [(self.rng.permutation(self.n), cfg.sigma_init) for _ in range(cfg.mu)]
        best_tour, best_len = None, float('inf')
        history = []

        for _ in range(cfg.n_generations):
            offspring = []
            for _ in range(cfg.lam):
                pt, ps = population[self.rng.integers(0, cfg.mu)]
                ns     = max(0.5, min(ps * np.exp(cfg.tau * self.rng.standard_normal()), self.n // 2))
                offspring.append((self._insertion_mutation(pt, ns), ns))

            evaluated = sorted([(t, s, _tour_length(t, self.dist)) for t, s in offspring], key=lambda x: x[2])
            population = [(t, s) for t, s, _ in evaluated[:cfg.mu]]

            if evaluated[0][2] < best_len:
                best_len  = evaluated[0][2]
                best_tour = evaluated[0][0].copy()
            history.append(best_len)

        return {
            'best_tour':           list(best_tour),
            'best_length':         best_len,
            'convergence_history': history,
        }
