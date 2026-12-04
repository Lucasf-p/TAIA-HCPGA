"""
Registro da aptidão (makespan) de todos os indivíduos em cada geração.
"""
import csv
import os

from code.local_search import JobShopGraph


class FitnessLogger:
    """
    Intercepta o observer do GA e guarda a aptidão de cada indivíduo.

    Uso:
        logger = FitnessLogger()
        logger.attach(ga_solver)      # antes de chamar solve()
        ga_solver.solve(args)
        logger.save_csv("fitness.csv")
    """

    HEADER = ["generation", "individual", "fitness"]

    def __init__(self):
        self.records = []  # (geração, posição no ranking, aptidão)
        self.diversity = []  # (geração, cromossomos, cronogramas, cópias do melhor)
        self._graph = None

    def attach(self, ga_solver):
        """Envolve o observer original, que continua sendo executado."""
        original_observer = ga_solver.observer
        self._graph = JobShopGraph(ga_solver.instance)

        def observer(population, num_generations, num_evaluations, args):
            self.record(population, num_generations)
            original_observer(population, num_generations,
                              num_evaluations, args)

        ga_solver.observer = observer

    def record(self, population, generation):
        # Ordena da melhor (menor makespan) para a pior.
        # O índice é a posição no ranking, não a identidade do indivíduo.
        for rank, fitness in enumerate(sorted(ind.fitness for ind in population)):
            self.records.append((generation, rank, fitness))
        if self._graph:
            self._record_diversity(population, generation)

    def _record_diversity(self, population, generation):
        # Cromossomos diferentes podem representar o mesmo cronograma
        schedules = [tuple(map(tuple, self._graph.sequences(ind.candidate)))
                     for ind in population]
        best = min(range(len(population)), key=lambda i: population[i].fitness)
        self.diversity.append((
            generation,
            len({tuple(ind.candidate) for ind in population}),
            len(set(schedules)),
            schedules.count(schedules[best])))

    def save_diversity_csv(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["generation", "unique_chromosomes",
                             "unique_schedules", "copies_of_best"])
            writer.writerows(self.diversity)

    def save_csv(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(self.HEADER)
            writer.writerows(self.records)
