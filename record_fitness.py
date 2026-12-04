"""
Executa o HCPGA (ou o GA puro) em UMA instância, salva a aptidão de todos os
indivíduos de cada geração e gera o boxplot.

Exemplos (rodar na raiz do repositório):
    python record_fitness.py --instance instances/ClassicBenchmark/jobshop_swv11
    python record_fitness.py --instance instances/ClassicBenchmark/jobshop_swv11 --mode ga
"""
import argparse
import json
import os
import random
from datetime import datetime

from code.crossovers import CROSSOVERS
from code.fitness_logger import FitnessLogger
from code.ga import GA
from code.hcpga import HCPGA
from code.utils import load_instance
from plot_fitness import plot_boxplot


def parse_args():
    p = argparse.ArgumentParser(description="Registra a aptidão por geração")
    p.add_argument("--instance", required=True, help="Arquivo da instância")
    p.add_argument("--mode", choices=["hcpga", "ga"], default="hcpga")
    p.add_argument("--time_budget", type=float, default=300,
                   help="Tempo total em segundos")
    p.add_argument("--seed", type=int, default=10)
    p.add_argument("--output_dir", default="results")
    # Mesmos valores padrão do runner.py
    p.add_argument("--split", type=float, default=0.3)
    p.add_argument("--num_copies", type=int, default=1)
    p.add_argument("--num_random", type=int, default=30)
    p.add_argument("--pop_size", type=int, default=100)
    p.add_argument("--max_generations", type=int, default=1000)
    p.add_argument("--mutation_rate", type=float, default=0.7)
    p.add_argument("--crossover_rate", type=float, default=0.6)
    p.add_argument("--crossover", choices=["original", *CROSSOVERS],
                   default="original", help="Operador de cruzamento")
    p.add_argument("--num_selected", type=int, default=70)
    p.add_argument("--num_elites", type=int, default=10)
    p.add_argument("--tournament_size", type=int, default=5)
    p.add_argument("--patience", type=int, default=3)
    return p.parse_args()


def main():
    args = parse_args()
    instance = load_instance(args.instance)
    name = os.path.basename(args.instance)

    # O HCPGA usa o módulo random global ao criar a população inicial
    random.seed(args.seed)

    ga_keys = ["pop_size", "max_generations", "mutation_rate", "crossover_rate",
               "num_selected", "num_elites", "tournament_size", "patience"]
    ga_args = {key: getattr(args, key) for key in ga_keys}

    logger = FitnessLogger()
    cpsat_makespan = None

    if args.mode == "hcpga":
        solver = HCPGA(instance, seed=args.seed, time_budget=args.time_budget,
                       split=args.split, num_copies=args.num_copies,
                       num_random=args.num_random, ga_args=ga_args)
        if args.crossover != "original":
            solver.ga_solver.multi_custom_crossover = CROSSOVERS[args.crossover]
        logger.attach(solver.ga_solver)
        _, makespan, cpsat_makespan, total_time, _ = solver.solve()
    else:
        solver = GA(instance, seed=args.seed, hybrid=False)
        solver.max_time = args.time_budget
        if args.crossover != "original":
            solver.multi_custom_crossover = CROSSOVERS[args.crossover]
        logger.attach(solver)
        _, makespan, total_time, _ = solver.solve(args=ga_args)

    if not logger.records:
        raise SystemExit(
            "Nenhuma geração foi registrada: o CP-SAT provou a solução ótima "
            "(o GA não roda) ou não achou solução no tempo dado. Use uma "
            "instância maior ou ajuste --time_budget / --split.")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(
        args.output_dir, f"{name}_{args.mode}_{args.crossover}_seed{args.seed}_{stamp}")
    csv_path = os.path.join(run_dir, "fitness.csv")
    logger.save_csv(csv_path)

    # Guarda a configuração para comparar experimentos depois
    summary = {**vars(args),
               "best_makespan": makespan,
               "cpsat_makespan": cpsat_makespan,
               "total_time": total_time,
               "generations": logger.records[-1][0]}
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(summary, f, indent=2)

    image = plot_boxplot(
        csv_path,
        title=f"{name} | {args.mode.upper()} | seed {args.seed} | "
              f"melhor makespan: {makespan}")

    print(f"Melhor makespan: {makespan}")
    if cpsat_makespan is not None:
        print(f"Makespan do CP-SAT (antes do GA): {cpsat_makespan}")
    print(f"Dados:   {csv_path}")
    print(f"Gráfico: {image}")


if __name__ == "__main__":
    main()
