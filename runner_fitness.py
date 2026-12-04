"""
Executa o experimento original do runner.py (CP-SAT, HCPGA e GA, nessa ordem)
e grava a aptidão de todos os indivíduos de cada geração do HCPGA e do GA.

O runner.py não é alterado: as funções dele são reaproveitadas, com os mesmos
parâmetros padrão. Todas as opções do runner.py continuam disponíveis.

Opções extras:
    --instances   nomes das instâncias (padrão: todas as de --folder)
    --output_dir  pasta dos resultados (padrão: results/original/<data>)

Exemplos (rodar na raiz do repositório):
    python runner_fitness.py --instances jobshop_abz7 --max_time_budget 300
    python runner_fitness.py --instances jobshop_abz7 jobshop_swv11 --num_runs 3
"""
import argparse
import concurrent.futures
import csv
import glob
import json
import os
import sys
from datetime import datetime

import runner
from code.fitness_logger import FitnessLogger
from code.ga import GA
from code.hcpga import HCPGA

_context = {}  # execução em andamento neste processo


class StreamingLogger(FitnessLogger):
    """
    Grava cada geração direto no disco. Assim os dados não se acumulam na
    memória e não inflam o consumo medido pelo runner.py.
    """

    def __init__(self, file):
        super().__init__()
        self.writer = csv.writer(file)
        self.writer.writerow(self.HEADER)
        self.first_best = self.last_best = self.last_generation = None

    def attach(self, ga_solver):
        original_observer = ga_solver.observer

        def observer(population, num_generations, num_evaluations, args):
            values = sorted(ind.fitness for ind in population)
            self.writer.writerows(
                (num_generations, rank, value)
                for rank, value in enumerate(values))
            if num_generations == 0:
                self.first_best = values[0]
            self.last_best, self.last_generation = values[0], num_generations
            original_observer(population, num_generations,
                              num_evaluations, args)

        ga_solver.observer = observer


def install_hooks(output_dir):
    """Intercepta o GA e o HCPGA dentro do processo atual."""
    _context["output_dir"] = output_dir
    if _context.get("installed"):
        return
    _context["installed"] = True
    ga_solve, hcpga_solve = GA.solve, HCPGA.solve

    def logged_ga_solve(self, args):
        mode = "hcpga" if self.hybrid else "ga"
        run_dir = _run_dir(mode)
        with open(os.path.join(run_dir, "fitness.csv"), "w", newline="") as f:
            logger = StreamingLogger(f)
            logger.attach(self)
            result = ga_solve(self, args)
        _context["run"].update(
            generation0_best=logger.first_best,
            final_best=logger.last_best,
            generations=logger.last_generation,
            ga_time=result[2], ga_time_limit=self.max_time,
            stop="tempo" if result[2] >= self.max_time else "patience")
        return result

    def logged_hcpga_solve(self):
        result = hcpga_solve(self)
        # (cronograma, makespan final, makespan do CP-SAT interno, tempo, memória)
        _context["run"].update(final_best=result[1],
                               internal_cpsat=result[2])
        return result

    GA.solve = logged_ga_solve
    HCPGA.solve = logged_hcpga_solve

    for name, mode in (("run_hcpga", "hcpga"), ("run_ga", "ga")):
        setattr(runner, name, _tracked(getattr(runner, name), mode))


def _tracked(function, mode):
    """Anota instância e seed e salva o resumo depois que a medição termina."""
    def wrapper(instance, seed, *args):
        _context["run"] = {"instance": os.path.basename(instance.name),
                           "seed": seed, "mode": mode}
        result = function(instance, seed, *args)
        run = _context["run"]
        run["reported_makespan"] = result[0]
        with open(os.path.join(_run_dir(mode), "run.json"), "w",
                  encoding="utf-8") as f:
            json.dump(run, f, indent=2)
        return result
    return wrapper


def _run_dir(mode):
    run = _context["run"]
    path = os.path.join(_context["output_dir"], run["instance"],
                        f"seed_{run['seed']}_{mode}")
    os.makedirs(path, exist_ok=True)
    return path


def worker(file_path, args, index, output_dir):
    install_hooks(output_dir)
    return runner.process_instance(file_path, args, index)


def summarize(output_dir):
    """Gera os boxplots e a tabela-resumo depois de todas as execuções."""
    from plot_fitness import plot_boxplot

    fields = ["instance", "seed", "mode", "reported_makespan",
              "internal_cpsat", "generation0_best", "final_best",
              "ga_improvement", "generations", "ga_time", "ga_time_limit",
              "stop"]
    rows = []
    for path in sorted(glob.glob(os.path.join(output_dir, "*", "*", "run.json"))):
        with open(path, encoding="utf-8") as f:
            run = json.load(f)
        data = os.path.join(os.path.dirname(path), "fitness.csv")
        if run.get("generations") is not None:
            # Quanto o GA reduziu o makespan em relação à geração 0
            run["ga_improvement"] = run["generation0_best"] - run["final_best"]
            plot_boxplot(data, title=f"{run['instance']} | {run['mode'].upper()}"
                         f" | seed {run['seed']} | melhor: {run['final_best']}")
        else:
            run["stop"] = "GA não executado (CP-SAT ótimo, sem solução ou erro)"
        rows.append(run)

    summary = os.path.join(output_dir, "summary_fitness.csv")
    with open(summary, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'instância':16}{'seed':>5} {'modo':6}{'CP interno':>11}"
          f"{'geração 0':>10}{'final':>8}{'gerações':>9}  parada")
    for r in rows:
        cells = [r.get(k) for k in ("internal_cpsat", "generation0_best",
                                    "final_best", "generations")]
        a, b, c, d = ("-" if v is None else v for v in cells)
        print(f"{r['instance']:16}{r['seed']:>5} {r['mode']:6}{a:>11}{b:>10}"
              f"{c:>8}{d:>9}  {r.get('stop', '-')}")
    return summary


def main():
    extra = argparse.ArgumentParser(add_help=False)
    extra.add_argument("--instances", nargs="+")
    extra.add_argument("--output_dir")
    own, remaining = extra.parse_known_args()
    if {"-h", "--help"} & set(remaining):
        print(__doc__)
    sys.argv = [sys.argv[0], *remaining]
    args = runner.args_parser()  # mesmas opções e padrões do runner.py

    output_dir = own.output_dir or os.path.join(
        "results", "original", datetime.now().strftime("%Y%m%d-%H%M%S"))
    if os.path.isdir(output_dir) and os.listdir(output_dir):
        raise SystemExit(f"A pasta {output_dir} não está vazia. Escolha outra.")
    os.makedirs(output_dir, exist_ok=True)
    if not any(a.startswith("--csv_file") for a in remaining):
        args.csv_file = os.path.join(output_dir, "results.csv")

    names = own.instances or sorted(
        n for n in os.listdir(args.folder)
        if os.path.isfile(os.path.join(args.folder, n)))
    files = [os.path.join(args.folder, n) for n in names]
    missing = [f for f in files if not os.path.isfile(f)]
    if missing:
        raise SystemExit(f"Instâncias não encontradas: {missing}")

    hours = 3 * args.max_time_budget * args.num_runs * len(files) / 3600
    print(f"{len(files)} instância(s) x {args.num_runs} execução(ões), "
          f"{args.max_time_budget} s por solver")
    print(f"Tempo máximo aproximado (1 worker): {hours:.2f} h\n")

    with open(os.path.join(output_dir, "config.json"), "w",
              encoding="utf-8") as f:
        json.dump({**vars(args), "instances": names}, f, indent=2)
    runner.create_csv_file(os.path.abspath(args.csv_file))

    with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers or None) as executor:
        futures = {executor.submit(worker, path, args, i, output_dir): path
                   for i, path in enumerate(files)}
        for future in concurrent.futures.as_completed(futures):
            try:
                ok, total = future.result()
                print(f"{futures[future]}: {ok}/{total} execuções concluídas")
            except Exception as error:
                print(f"{futures[future]}: erro: {error}")

    summary = summarize(output_dir)
    print(f"\nResultados do runner: {args.csv_file}")
    print(f"Resumo da aptidão:    {summary}")


if __name__ == "__main__":
    main()
