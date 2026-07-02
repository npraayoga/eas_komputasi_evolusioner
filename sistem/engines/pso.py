"""
engines/pso.py — Discrete PSO untuk TSP
Diekstrak dari notebook 04_pso.ipynb.
Referensi: Wang et al. (2003)
"""
import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class PSOConfig:
    n_particles:  int   = 40
    n_iterations: int   = 200
    w:            float = 0.7
    c1:           float = 1.5
    c2:           float = 1.5
    seed: Optional[int] = 42


def _tour_length(tour, dist):
    n = len(tour)
    return float(sum(dist[tour[i], tour[(i+1) % n]] for i in range(n)))

def _swap_distance(a, b):
    return [(i, int(np.where(a == b[i])[0][0])) for i in range(len(a)) if a[i] != b[i]]

def _apply_swaps(pos, swaps):
    r = pos.copy()
    for i, j in swaps:
        r[i], r[j] = r[j], r[i]
    return r


class PSO:
    def __init__(self, dist: np.ndarray, cfg: PSOConfig):
        self.dist = dist
        self.n    = dist.shape[0]
        self.cfg  = cfg
        self.rng  = np.random.default_rng(cfg.seed)

    def run(self) -> dict:
        cfg        = self.cfg
        positions  = [self.rng.permutation(self.n) for _ in range(cfg.n_particles)]
        velocities = [[] for _ in range(cfg.n_particles)]
        pbest      = [p.copy() for p in positions]
        pbest_len  = [_tour_length(p, self.dist) for p in pbest]
        gi         = int(np.argmin(pbest_len))
        gbest, gbest_len = pbest[gi].copy(), pbest_len[gi]
        history    = []

        for _ in range(cfg.n_iterations):
            for i in range(cfg.n_particles):
                vel = [s for s in velocities[i] if self.rng.random() < cfg.w]
                cog = _swap_distance(positions[i], pbest[i])
                vel += [s for s in cog if self.rng.random() < cfg.c1 / (len(cog) + 1)]
                soc = _swap_distance(positions[i], gbest)
                vel += [s for s in soc if self.rng.random() < cfg.c2 / (len(soc) + 1)]
                velocities[i] = vel
                positions[i]  = _apply_swaps(positions[i], vel)
                length = _tour_length(positions[i], self.dist)
                if length < pbest_len[i]:
                    pbest[i], pbest_len[i] = positions[i].copy(), length
                if length < gbest_len:
                    gbest, gbest_len = positions[i].copy(), length
            history.append(gbest_len)

        return {
            'best_tour':           list(gbest),
            'best_length':         gbest_len,
            'convergence_history': history,
        }
