"""
Busca local no caminho crítico para o Job Shop.

A solução é representada pela ordem das operações em cada máquina. Os movimentos
trocam duas operações vizinhas no início ou no fim de um bloco crítico (trecho
do caminho crítico executado na mesma máquina).

    "descent" : aceita apenas trocas que reduzem o makespan.
    "tabu"    : escolhe a melhor troca permitida, mesmo que piore, e proíbe por
                algumas iterações que ela seja desfeita. Devolve a melhor
                solução visitada.
"""
import time

METHODS = ("none", "descent", "tabu")


class JobShopGraph:
    def __init__(self, instance):
        self.job, self.machine, self.duration = [], [], []
        self.first_op = []  # índice da primeira operação de cada job
        for job_id, job in enumerate(instance.tasks):
            self.first_op.append(len(self.job))
            for machine, duration in job:
                self.job.append(job_id)
                self.machine.append(machine)
                self.duration.append(duration)
        self.size = len(self.job)
        self.num_machines = instance.num_machines

    def sequences(self, chromosome):
        """Ordem das operações em cada máquina, a partir do cromossomo."""
        next_op = list(self.first_op)
        machines = [[] for _ in range(self.num_machines)]
        for job_id in chromosome:
            op = next_op[job_id]
            next_op[job_id] += 1
            machines[self.machine[op]].append(op)
        return machines

    def evaluate(self, machines):
        """
        Devolve (makespan, inícios, ordem topológica, predecessor na máquina),
        ou None se a ordem das máquinas formar um ciclo.
        """
        n, job, duration = self.size, self.job, self.duration
        before = [-1] * n
        after = [-1] * n
        for sequence in machines:
            for a, b in zip(sequence, sequence[1:]):
                after[a] = b
                before[b] = a
        waiting = [(before[o] >= 0) + (o > 0 and job[o - 1] == job[o])
                   for o in range(n)]
        order = [o for o in range(n) if not waiting[o]]
        start = [0] * n
        makespan = 0
        for op in order:  # a lista cresce enquanto é percorrida
            end = start[op] + duration[op]
            if end > makespan:
                makespan = end
            following = op + 1 if op + 1 < n and job[op + 1] == job[op] else -1
            for successor in (following, after[op]):
                if successor >= 0:
                    if end > start[successor]:
                        start[successor] = end
                    waiting[successor] -= 1
                    if not waiting[successor]:
                        order.append(successor)
        if len(order) < n:
            return None
        return makespan, start, order, before

    def critical_blocks(self, state):
        """Blocos de um caminho crítico, do início para o fim."""
        makespan, start, order, before = state
        job, duration = self.job, self.duration
        op = next(o for o in order if start[o] + duration[o] == makespan)
        path = [op]
        while start[op] > 0:
            previous = before[op]
            if previous < 0 or start[previous] + duration[previous] != start[op]:
                previous = op - 1  # o atraso vem da operação anterior do job
                assert job[previous] == job[op]
            op = previous
            path.append(op)
        path.reverse()
        blocks = [[path[0]]]
        for op in path[1:]:
            if self.machine[op] == self.machine[blocks[-1][-1]]:
                blocks[-1].append(op)
            else:
                blocks.append([op])
        return blocks

    def moves(self, state):
        """Trocas (a, b) de operações vizinhas nas pontas dos blocos críticos."""
        blocks = self.critical_blocks(state)
        moves = []
        for i, block in enumerate(blocks):
            if len(block) < 2:
                continue
            pairs = []
            # No primeiro e no último bloco, uma das pontas não traz ganho
            if i > 0 or len(blocks) == 1:
                pairs.append((block[0], block[1]))
            if i < len(blocks) - 1 or len(blocks) == 1:
                pairs.append((block[-2], block[-1]))
            moves.extend(p for p in dict.fromkeys(pairs))
        return moves

    def swap(self, machines, move):
        """Troca duas operações vizinhas. Aplicar de novo (invertida) desfaz."""
        a, b = move
        sequence = machines[self.machine[a]]
        i = sequence.index(a)
        assert sequence[i + 1] == b
        sequence[i], sequence[i + 1] = b, a

    def try_move(self, machines, move):
        self.swap(machines, move)
        state = self.evaluate(machines)
        self.swap(machines, (move[1], move[0]))
        return state

    def chromosome(self, order):
        return [self.job[op] for op in order]


def descent(graph, chromosome, random, max_steps=50, deadline=None):
    """Primeira melhora até um ótimo local ou `max_steps` trocas."""
    machines = graph.sequences(chromosome)
    state = graph.evaluate(machines)
    for _ in range(max_steps):
        moves = graph.moves(state)
        random.shuffle(moves)
        for move in moves:
            candidate = graph.try_move(machines, move)
            if candidate and candidate[0] < state[0]:
                graph.swap(machines, move)
                state = candidate
                break
        else:
            break  # nenhuma troca melhora
        if deadline and time.time() >= deadline:
            break
    return graph.chromosome(state[2]), state[0]


def tabu_search(graph, chromosome, random, max_steps=50, deadline=None,
                tenure=(8, 14), on_improvement=None):
    """Busca tabu curta; devolve a melhor solução visitada."""
    machines = graph.sequences(chromosome)
    state = graph.evaluate(machines)
    best, best_order = state[0], state[2]
    forbidden = {}  # (x, y): iteração até a qual x não pode voltar antes de y
    for step in range(max_steps):
        if deadline and time.time() >= deadline:
            break
        allowed, blocked = [], []
        for move in graph.moves(state):
            candidate = graph.try_move(machines, move)
            if not candidate:
                continue
            a, b = move
            is_tabu = forbidden.get((b, a), -1) > step
            # Aspiração: um movimento proibido vale se bater o recorde
            group = blocked if is_tabu and candidate[0] >= best else allowed
            group.append((candidate[0], random.random(), move, candidate))
        if allowed:
            _, _, move, state = min(allowed)
        elif blocked:
            _, _, move, state = random.choice(blocked)
        else:
            break  # caminho crítico sem trocas possíveis
        graph.swap(machines, move)
        forbidden[move] = step + random.randint(*tenure)
        if state[0] < best:
            best, best_order = state[0], state[2]
            if on_improvement:
                on_improvement(step + 1, best)
    return graph.chromosome(best_order), best


SEARCHES = {"descent": descent, "tabu": tabu_search}


def add_local_search(ga, method, rate=0.1, steps=50):
    """
    Aplica a busca local a uma fração `rate` dos filhos, depois da mutação.
    Chamar antes de ga.solve(). Com method="none", não altera nada.
    """
    if method == "none":
        return
    search = SEARCHES[method]
    graph = JobShopGraph(ga.instance)
    mutation = ga.custom_mutation
    started = []

    def mutation_with_local_search(random, candidates, args):
        children = mutation(random=random, candidates=candidates, args=args)
        # Respeita o limite de tempo mesmo no meio de uma geração
        deadline = None
        if "start_time" in args:
            deadline = args["start_time"] + args["max_time"]
        for i, child in enumerate(children):
            if random.random() < rate:
                if deadline and time.time() >= deadline:
                    break
                children[i] = search(graph, child, random, max_steps=steps,
                                     deadline=deadline)[0]
        return children

    ga.custom_mutation = mutation_with_local_search
