"""
Operadores de cruzamento alternativos para cromossomos de IDs de job
(cada job aparece uma vez para cada uma de suas tarefas).

POX e JBX dividem os jobs em dois grupos aleatórios, J1 e J2. Cada filho
mantém um grupo nas mesmas posições de um pai e preenche as posições restantes
com os demais jobs, na ordem em que aparecem no outro pai. Os filhos são sempre
válidos, sem necessidade de reparo.

              grupo mantido do próprio pai
              filho 1 (pai 1)     filho 2 (pai 2)
        POX         J1                  J1
        JBX         J1                  J2

Todos os operadores usam a assinatura do inspyred: (random, candidates, args).
"""


def _fill(keeper, donor, kept_jobs):
    """Mantém `kept_jobs` nas posições de `keeper`; o resto segue a ordem de `donor`."""
    others = iter(job for job in donor if job not in kept_jobs)
    return [job if job in kept_jobs else next(others) for job in keeper]


def _split_jobs(random, chromosome):
    """Divide os jobs em dois grupos aleatórios e não vazios."""
    jobs = sorted(set(chromosome))
    if len(jobs) < 2:
        return set(jobs), set()
    first = set(random.sample(jobs, random.randint(1, len(jobs) - 1)))
    return first, set(jobs) - first


def _apply_to_pairs(random, candidates, same_group):
    children = []
    for i in range(0, len(candidates) - 1, 2):
        parent1, parent2 = candidates[i], candidates[i + 1]
        group1, group2 = _split_jobs(random, parent1)
        children.append(_fill(parent1, parent2, group1))
        children.append(_fill(parent2, parent1, group1 if same_group else group2))
    # Indivíduo sem par passa direto
    if len(candidates) % 2 == 1:
        children.append(list(candidates[-1]))
    return children


def pox_crossover(random, candidates, args):
    """Precedence Operation Crossover (POX)."""
    return _apply_to_pairs(random, candidates, same_group=True)


def jbx_crossover(random, candidates, args):
    """Job-Based Crossover (JBX)."""
    return _apply_to_pairs(random, candidates, same_group=False)


CROSSOVERS = {"pox": pox_crossover, "jbx": jbx_crossover}
