"""
engines/ga.py — Genetic Algorithm untuk TSP
Diekstrak dari notebook 03_ga.ipynb.
Referensi: Goldberg & Lingle (1985)
"""
import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class GAConfig:
    pop_size:       int   = 100
    n_generations:  int   = 200
    tournament_size:int   = 5
    crossover_rate: float = 0.9
    mutation_rate:  float = 0.02
    elitism:        int   = 2
    seed: Optional[int]   = 42


class GeneticAlgorithm:
    def __init__(self, dist: np.ndarray, cfg: GAConfig):
        self.dist = dist
        self.n    = dist.shape[0]
        self.cfg  = cfg
        self.rng  = np.random.default_rng(cfg.seed)

    def _tour_length(self, tour):
        n = len(tour)
        return float(sum(self.dist[tour[i], tour[(i+1) % n]] for i in range(n)))

    def _init_population(self):
        return [self.rng.permutation(self.n) for _ in range(self.cfg.pop_size)]

    def _tournament(self, pop, fitnesses):
        idxs = self.rng.choice(len(pop), size=self.cfg.tournament_size, replace=False)
        return pop[min(idxs, key=lambda i: fitnesses[i])].copy()

    def _order_crossover(self, p1, p2):
        n    = self.n
        a, b = sorted(self.rng.choice(n, size=2, replace=False))
        child = np.full(n, -1, dtype=int)
        child[a:b] = p1[a:b]
        fill  = [c for c in p2 if c not in child[a:b]]
        fi    = 0
        for i in range(n):
            if child[i] == -1:
                child[i] = fill[fi]; fi += 1
        return child

    def _mutate(self, ind):
        if self.rng.random() < self.cfg.mutation_rate:
            i, j = self.rng.choice(self.n, size=2, replace=False)
            ind[i], ind[j] = ind[j], ind[i]
        return ind

    def run(self) -> dict:
        cfg        = self.cfg
        population = self._init_population()
        best_tour, best_len = None, float('inf')
        history = []

        for _ in range(cfg.n_generations):
            lengths    = [self._tour_length(ind) for ind in population]
            best_idx   = int(np.argmin(lengths))
            if lengths[best_idx] < best_len:
                best_len  = lengths[best_idx]
                best_tour = population[best_idx].copy()
            history.append(best_len)

            elite   = [population[i].copy() for i in np.argsort(lengths)[:cfg.elitism]]
            new_pop = elite[:]
            while len(new_pop) < cfg.pop_size:
                p1 = self._tournament(population, lengths)
                p2 = self._tournament(population, lengths)
                child = self._order_crossover(p1, p2) if self.rng.random() < cfg.crossover_rate else p1.copy()
                new_pop.append(self._mutate(child))
            population = new_pop

        return {
            'best_tour':           list(best_tour),
            'best_length':         best_len,
            'convergence_history': history,
        }
