"""
Operadores extras do AG (só usados pelo compare_params.py; o ga.py original
não muda e continua sendo o controle).

Mutações (parâmetro "mutation"), todas com 1 a 5 movimentos por indivíduo,
como a troca original:
    "swap"      : troca original (pode trocar dois genes iguais = sem efeito)
    "swap_diff" : troca só genes de jobs diferentes (todo movimento tem efeito)
    "insert"    : remove um gene e o reinsere em outra posição (shift)
    "inversion" : inverte um trecho curto (até max(2, n // 10) genes)

Decodificadores (parâmetro "decoder"):
    "semiativo" : original; cada operação começa no fim da última da máquina
    "ativo"     : a operação ocupa o primeiro intervalo ocioso da máquina em
                  que cabe (depois do fim da operação anterior do mesmo job).
                  Gera cronogramas ativos, um subconjunto que sempre contém um
                  ótimo, e nunca piora o makespan do mesmo cromossomo.
    "ativo_lamarck": igual ao "ativo", mas reescreve o cromossomo avaliado na
                  ordem de início das operações do cronograma ativo
                  (aprendizado lamarckiano). Os filhos herdam a ordem já
                  melhorada e cromossomos iguais passam a significar
                  cronogramas iguais. Funciona porque o inspyred guarda no
                  indivíduo a mesma lista que o evaluator recebe.

Todas as mutações mantêm a contagem de cada job, então o cromossomo continua
válido sem reparo.
"""
import collections

from code.utils import Task

MUTATIONS = ("swap", "swap_diff", "insert", "inversion")
DECODERS = ("semiativo", "ativo", "ativo_lamarck")


def _swap_diff(random, c):
    n = len(c)
    for _ in range(20):  # evita laço infinito se quase todos os genes forem iguais
        i, j = random.randrange(n), random.randrange(n)
        if c[i] != c[j]:
            c[i], c[j] = c[j], c[i]
            return


def _insert(random, c):
    i, j = random.sample(range(len(c)), 2)
    c.insert(j, c.pop(i))


def _inversion(random, c):
    n = len(c)
    size = random.randint(2, max(2, n // 10))
    i = random.randrange(0, n - size + 1)
    c[i:i + size] = c[i:i + size][::-1]


def _swap(random, c):
    i, j = random.sample(range(len(c)), 2)
    c[i], c[j] = c[j], c[i]


_MOVES = {"swap": _swap, "swap_diff": _swap_diff,
          "insert": _insert, "inversion": _inversion}


def make_mutation(kind):
    move = _MOVES[kind]

    def mutation(random, candidates, args):
        mutants = []
        for chromosome in candidates:
            mutant = list(chromosome)
            if random.random() < args["mutation_rate"]:
                for _ in range(random.randint(1, 5)):
                    move(random, mutant)
            mutants.append(mutant)
        return mutants

    return mutation


def make_active_decoder(ga, lamarck=False):
    """Devolve decoder(chromosome, args) -> (schedule, makespan) com inserção."""
    tasks = ga.instance.tasks
    num_jobs, num_machines = ga.instance.num_jobs, ga.instance.num_machines

    def decoder(chromosome, args=None):
        original = chromosome
        if not ga.is_valid_chromosome(chromosome):
            chromosome = ga.repair_chromosome(chromosome)
        order = []  # (início, máquina, job) para a reescrita lamarckiana
        next_task = [0] * num_jobs
        job_ends = [0] * num_jobs
        busy = [[] for _ in range(num_machines)]  # (início, fim) ordenados
        schedule = collections.defaultdict(list)

        for job_id in chromosome:
            task_id = next_task[job_id]
            next_task[job_id] += 1
            machine, duration = tasks[job_id][task_id]
            ready = job_ends[job_id]
            slots = busy[machine]

            start, pos = None, len(slots)
            prev_end = 0
            for k, (s, e) in enumerate(slots):
                candidate = max(ready, prev_end)
                if candidate + duration <= s:
                    start, pos = candidate, k
                    break
                prev_end = e
            if start is None:
                start = max(ready, prev_end)
            slots.insert(pos, (start, start + duration))

            schedule[machine].append(Task(start_time=start, job_id=job_id,
                                          task_id=task_id, duration=duration,
                                          machine=machine))
            job_ends[job_id] = start + duration
            if lamarck:
                order.append((start, machine, job_id))

        if lamarck and chromosome is original:
            order.sort()
            original[:] = [job for _, _, job in order]
        return schedule, max(job_ends)

    return decoder
