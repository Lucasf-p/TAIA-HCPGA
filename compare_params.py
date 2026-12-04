"""
Testa várias configurações de parâmetros do HCPGA / GA e compara os resultados.

As configurações são descritas em um arquivo JSON (veja a pasta experiments/).

Exemplos (rodar na raiz do repositório):
    python compare_params.py experiments/mutacao.json --dry_run
    python compare_params.py experiments/mutacao.json
    python compare_params.py experiments/mutacao.json --plot_only
"""
import argparse
import glob
import hashlib
import itertools
import json
import os
import random
import re
import time
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from code.crossovers import CROSSOVERS
from code.ga_operadores import DECODERS, MUTATIONS, make_active_decoder, make_mutation
from code.local_search import METHODS, add_local_search
from plot_fitness import draw_boxes, plot_boxplot

# Mesmos valores padrão do runner.py
DEFAULTS = {
    "mode": "hcpga",          # "hcpga" ou "ga"
    "time_budget": 300,       # segundos por execução
    "split": 0.3,             # fração do tempo para o CP-SAT (só hcpga)
    "num_copies": 1,          # só hcpga
    "num_random": 30,         # só hcpga
    "pop_size": 100,
    "max_generations": 1000,
    "mutation_rate": 0.7,
    "crossover_rate": 0.6,
    "crossover": "original",  # "original", "pox" ou "jbx"
    "local_search": "none",   # "none", "descent" ou "tabu"
    "ls_rate": 0.1,           # fração dos filhos que passa pela busca local
    "ls_steps": 50,           # máximo de trocas por filho
    "num_crossover_points": 3,  # só no cruzamento original
    "mutation": "swap",       # "swap" (original), "swap_diff", "insert", "inversion"
    "decoder": "semiativo",   # "semiativo" (original), "ativo" ou "ativo_lamarck"
    # False = código original (todos os pares são cruzados, crossover_rate é
    # ignorado). True = cada par é cruzado com probabilidade crossover_rate.
    "apply_crossover_rate": False,
    "num_selected": 70,
    "num_elites": 10,
    "tournament_size": 5,
    "patience": 3,
}
GA_KEYS = ["pop_size", "max_generations", "mutation_rate", "crossover_rate",
           "num_selected", "num_elites", "tournament_size", "patience"]
HYBRID_ONLY = ["split", "num_copies", "num_random"]


# -
# Configuração

def load_experiment(path):
    """Lê o JSON e devolve (nome, instâncias, seeds, configs, grupos)."""
    with open(path, encoding="utf-8") as f:
        spec = json.load(f)

    unknown = set(spec) - {"name", "instances", "seeds", "base", "configs", "grid",
                           "groups"}
    if unknown:
        raise SystemExit(f"Chaves desconhecidas no arquivo: {sorted(unknown)}")

    base = spec.get("base", {})
    overrides = dict(spec.get("configs", {}))
    grid = spec.get("grid", {})
    if grid:
        # Todas as combinações dos valores listados
        for values in itertools.product(*grid.values()):
            combo = dict(zip(grid, values))
            label = "_".join(f"{k}={v}" for k, v in combo.items())
            overrides[label] = combo
    if not overrides:
        overrides = {"base": {}}

    configs = {}
    for label, changes in overrides.items():
        if not re.fullmatch(r"[\w.=+-]+", label):
            raise SystemExit(f"Nome de configuração inválido: '{label}' "
                             "(use letras, números, _ . = + -)")
        wrong = (set(base) | set(changes)) - set(DEFAULTS)
        if wrong:
            raise SystemExit(f"Parâmetro desconhecido: {sorted(wrong)}. "
                             f"Disponíveis: {sorted(DEFAULTS)}")
        configs[label] = {**DEFAULTS, **base, **changes}
        validate(label, configs[label])

    instances = spec.get("instances", [])
    seeds = spec.get("seeds", [10])
    if not instances or not seeds:
        raise SystemExit("Informe ao menos uma instância e uma seed.")
    missing = [i for i in instances if not os.path.isfile(i)]
    if missing:
        raise SystemExit(f"Instâncias não encontradas: {missing}")
    if len({os.path.basename(i) for i in instances}) != len(instances):
        raise SystemExit("Há instâncias com o mesmo nome de arquivo.")

    name = spec.get("name") or os.path.splitext(os.path.basename(path))[0]
    # Grupos: subconjuntos de configurações para gráficos separados
    groups = spec.get("groups", {})
    for group, members in groups.items():
        if not re.fullmatch(r"[\w.=+-]+", group):
            raise SystemExit(f"Nome de grupo inválido: '{group}'")
        absent = [m for m in members if m not in configs]
        if absent:
            raise SystemExit(f"Grupo '{group}' cita configurações que não "
                             f"existem: {absent}")
    return name, instances, seeds, configs, groups


def validate(label, p):
    def check(condition, message):
        if not condition:
            raise SystemExit(f"Configuração '{label}': {message}")

    check(p["mode"] in ("hcpga", "ga"), "mode deve ser 'hcpga' ou 'ga'")
    check(p["time_budget"] > 0, "time_budget deve ser positivo")
    check(0 < p["split"] < 1, "split deve estar entre 0 e 1")
    check(0 <= p["mutation_rate"] <= 1, "mutation_rate deve estar entre 0 e 1")
    check(0 <= p["crossover_rate"] <= 1, "crossover_rate deve estar entre 0 e 1")
    check(isinstance(p["apply_crossover_rate"], bool),
          "apply_crossover_rate deve ser true ou false")
    check(p["pop_size"] >= 2, "pop_size deve ser pelo menos 2")
    check(2 <= p["num_selected"], "num_selected deve ser pelo menos 2")
    check(0 <= p["num_elites"] <= p["pop_size"], "num_elites inválido")
    check(1 <= p["tournament_size"] <= p["pop_size"], "tournament_size inválido")
    options = ["original", *CROSSOVERS]
    check(p["crossover"] in options, f"crossover deve ser um de {options}")
    check(p["local_search"] in METHODS,
          f"local_search deve ser um de {list(METHODS)}")
    check(0 <= p["ls_rate"] <= 1, "ls_rate deve estar entre 0 e 1")
    check(p["ls_steps"] >= 1, "ls_steps deve ser >= 1")
    check(p["num_crossover_points"] >= 1, "num_crossover_points deve ser >= 1")
    check(p["patience"] >= 1, "patience deve ser >= 1")
    check(p["mutation"] in MUTATIONS, f"mutation deve ser um de {list(MUTATIONS)}")
    check(p["decoder"] in DECODERS, f"decoder deve ser um de {list(DECODERS)}")


def warnings_for(configs):
    messages = []
    for label, p in configs.items():
        size = p["num_selected"] + p["num_elites"]
        if size < p["pop_size"]:
            messages.append(f"'{label}': a população cai de {p['pop_size']} para "
                            f"{size} (num_selected + num_elites < pop_size).")
    ignored = {p["crossover_rate"] for p in configs.values()
               if not p["apply_crossover_rate"]}
    if len(ignored) > 1:
        messages.append("crossover_rate é ignorado com apply_crossover_rate = "
                        "false: variar esse valor não muda o algoritmo.")
    others = [p for p in configs.values() if p["crossover"] != "original"]
    if len({p["num_crossover_points"] for p in others}) > 1:
        messages.append("num_crossover_points não tem efeito em POX e JBX.")
    ga = [p for p in configs.values() if p["mode"] == "ga"]
    for key in HYBRID_ONLY:
        if len({p[key] for p in ga}) > 1:
            messages.append(f"'{key}' não tem efeito no modo 'ga'.")
    if len({p["time_budget"] for p in configs.values()}) > 1:
        messages.append("As configurações têm time_budget diferentes.")
    return messages


# -
# Execução

def crossover_with_rate(crossover, rng, candidates, args, rate):
    """Cruza cada par com probabilidade `rate`; senão, os filhos copiam os pais."""
    children = []
    for i in range(0, len(candidates) - 1, 2):
        pair = candidates[i:i + 2]
        if rng.random() < rate:
            children.extend(crossover(rng, pair, args))
        else:
            children.extend(list(parent) for parent in pair)
    if len(candidates) % 2 == 1:
        children.append(candidates[-1])
    return children


def same_params(result, params):
    """Resultados antigos podem não ter parâmetros criados depois."""
    return {**DEFAULTS, **result["params"]} == params


def code_version():
    """Identifica o conteúdo atual dos arquivos da pasta code/."""
    digest = hashlib.sha1()
    for path in sorted(glob.glob(os.path.join("code", "*.py"))):
        with open(path, "rb") as f:
            digest.update(f.read().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:12]


def run_once(instance_path, params, seed, run_dir, cp_cache):
    """Executa uma configuração com uma seed e salva os dados em run_dir."""
    # Importados aqui para que --plot_only não precise de ortools/inspyred
    from code.fitness_logger import FitnessLogger
    from code.ga import GA
    from code.hcpga import HCPGA
    from code.utils import load_instance

    instance = load_instance(instance_path)
    random.seed(seed)
    ga_args = {k: params[k] for k in GA_KEYS}
    logger = FitnessLogger()
    elapsed = {}  # geração -> segundos desde o início do GA

    def prepare(ga):
        # O solve() original não repassa num_crossover_points ao operador
        crossover = CROSSOVERS.get(params["crossover"], ga.multi_custom_crossover)

        # O inspyred chama operadores e observers pelo NOME dos argumentos
        def configured_crossover(random, candidates, args):
            args = {**args, "num_crossover_points": params["num_crossover_points"]}
            if not params["apply_crossover_rate"]:
                return crossover(random, candidates, args)
            return crossover_with_rate(crossover, random, candidates, args,
                                       params["crossover_rate"])

        ga.multi_custom_crossover = configured_crossover
        # "swap" mantém o operador original do ga.py (controle)
        if params["mutation"] != "swap":
            ga.custom_mutation = make_mutation(params["mutation"])
        if params["decoder"] in ("ativo", "ativo_lamarck"):
            ga.decoder = make_active_decoder(
                ga, lamarck=params["decoder"] == "ativo_lamarck")
        add_local_search(ga, params["local_search"], params["ls_rate"],
                         params["ls_steps"])
        logger.attach(ga)
        record_and_observe = ga.observer
        clock = []

        def timed_observer(population, num_generations, num_evaluations, args):
            clock.append(time.time())
            elapsed[num_generations] = clock[-1] - clock[0]
            record_and_observe(population, num_generations,
                               num_evaluations, args)

        ga.observer = timed_observer

    cpsat_makespan = None
    if params["mode"] == "hcpga":
        solver = HCPGA(instance, seed=seed, time_budget=params["time_budget"],
                       split=params["split"], num_copies=params["num_copies"],
                       num_random=params["num_random"], ga_args=ga_args)
        prepare(solver.ga_solver)

        # Reaproveita o CP-SAT entre configurações com a mesma instância, seed
        # e tempo, para que todas partam das mesmas soluções
        key = (instance_path, seed, params["time_budget"] * params["split"])
        original_cp = solver.cpsat_solver.solve

        def cached_cp():
            if key not in cp_cache:
                cp_cache[key] = original_cp()
            return cp_cache[key]

        solver.cpsat_solver.solve = cached_cp
        _, makespan, cpsat_makespan, total_time, _ = solver.solve()
    else:
        solver = GA(instance, seed=seed, hybrid=False)
        solver.max_time = params["time_budget"]
        prepare(solver)
        _, makespan, total_time, _ = solver.solve(args=ga_args)

    if logger.records:
        status = "ok"
        csv_path = os.path.join(run_dir, "fitness.csv")
        logger.save_csv(csv_path)
        logger.save_diversity_csv(os.path.join(run_dir, "diversity.csv"))
        pd.DataFrame({"generation": list(elapsed), "seconds": list(elapsed.values())}
                     ).to_csv(os.path.join(run_dir, "time.csv"), index=False)
        plot_boxplot(csv_path, title=f"{os.path.basename(instance_path)} | "
                     f"seed {seed} | melhor makespan: {makespan}")
    elif makespan:
        status = "otimo_cpsat"  # GA não rodou
    else:
        status = "sem_solucao"
        makespan = None

    return {"status": status, "best_makespan": makespan,
            "cpsat_makespan": cpsat_makespan, "total_time": total_time,
            "generations": logger.records[-1][0] if logger.records else None}


def run_all(instances, seeds, configs, out_dir):
    total = len(instances) * len(seeds) * len(configs)
    count = 0
    cp_cache = {}
    version = code_version()
    for instance in instances:
        name = os.path.basename(instance)
        # Alterna as configurações dentro de cada seed
        for seed in seeds:
            for label, params in configs.items():
                count += 1
                run_dir = os.path.join(out_dir, name, label, f"seed_{seed}")
                result_path = os.path.join(run_dir, "result.json")
                tag = f"[{count}/{total}] {name} | {label} | seed {seed}"

                previous = read_json(result_path)
                if (previous and same_params(previous, params)
                        and previous["status"] != "erro"):
                    print(f"{tag}: já executado, pulando")
                    if previous.get("code_version") != version:
                        print("  AVISO: não há garantia de que este resultado "
                              "use o código atual de code/. Se alterou o "
                              f"algoritmo, apague {run_dir} e execute de novo.")
                    continue

                os.makedirs(run_dir, exist_ok=True)
                if os.path.exists(result_path):
                    os.remove(result_path)
                print(f"{tag}: executando...", flush=True)
                try:
                    result = run_once(instance, params, seed, run_dir, cp_cache)
                except ImportError:
                    raise
                except Exception as error:
                    traceback.print_exc()
                    result = {"status": "erro", "error": str(error),
                              "best_makespan": None}
                result.update(instance=name, config=label, seed=seed, params=params,
                              code_version=version)
                with open(result_path, "w", encoding="utf-8") as f:
                    json.dump(result, f, indent=2)
                print(f"{tag}: {result['status']}, "
                      f"makespan = {result['best_makespan']}")


def read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


# -
# Comparação

def collect_results(instances, seeds, configs, out_dir):
    """Reúne apenas os resultados que correspondem ao arquivo atual."""
    rows = []
    for instance in instances:
        name = os.path.basename(instance)
        for label, params in configs.items():
            for seed in seeds:
                run_dir = os.path.join(out_dir, name, label, f"seed_{seed}")
                result = read_json(os.path.join(run_dir, "result.json"))
                if result and same_params(result, params):
                    result.pop("params")
                    rows.append({**result, "run_dir": run_dir})
    return pd.DataFrame(rows)


def statistics(ok, labels):
    """Estatísticas por instância/configuração, comparadas à primeira configuração."""
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        wilcoxon = None

    reference = labels[0]
    rows = []
    for instance, group in ok.groupby("instance"):
        table = group.pivot(index="seed", columns="config", values="best_makespan")
        for label in labels:
            if label not in table:
                continue
            values = table[label].dropna()
            row = {"instance": instance, "config": label, "n": len(values),
                   "mean": values.mean(), "std": values.std(),
                   "median": values.median(), "best": values.min(),
                   "worst": values.max(),
                   "mean_generations": group[group.config == label].generations.mean()}
            if label != reference and reference in table:
                pairs = table[[reference, label]].dropna()  # mesmas seeds
                diff = pairs[label] - pairs[reference]
                row.update(paired_n=len(diff), mean_diff=diff.mean(),
                           wins=int((diff < 0).sum()), ties=int((diff == 0).sum()),
                           losses=int((diff > 0).sum()))
                if wilcoxon and len(diff) >= 6 and (diff != 0).any():
                    row["p_wilcoxon"] = wilcoxon(diff).pvalue
            rows.append(row)
    return pd.DataFrame(rows)


def plot_final(ok, labels, path, title):
    """Boxplot do melhor makespan final de cada configuração."""
    present = [c for c in labels if c in set(ok.config)]
    data = [ok[ok.config == c].best_makespan.to_numpy(dtype=float) for c in present]
    fig, ax = plt.subplots(figsize=(max(7, 1.5 * len(present)), 6))
    positions = np.arange(1, len(present) + 1)
    ax.boxplot(data, positions=positions, showfliers=False)
    jitter = np.random.default_rng(0)
    for x, values in zip(positions, data):
        ax.scatter(x + jitter.uniform(-0.12, 0.12, len(values)), values,
                   color="#2a5a9c", alpha=0.7, zorder=3)
    ax.set_xticks(positions, [f"{c}\n(n={len(v)})" for c, v in zip(present, data)],
                  rotation=30, ha="right")
    ax.set_ylabel("Melhor makespan final (menor é melhor)")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def best_so_far(run_dir):
    """Melhor makespan acumulado por geração, com o tempo correspondente."""
    fitness = pd.read_csv(os.path.join(run_dir, "fitness.csv"))
    best = fitness.groupby("generation").fitness.min().cummin()
    seconds = pd.read_csv(os.path.join(run_dir, "time.csv")).set_index("generation")
    return pd.DataFrame({"best": best, "seconds": seconds.seconds})


def plot_convergence(ok, labels, path, title):
    """Mediana entre seeds do melhor acumulado, por geração e por tempo."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    colors = plt.get_cmap("tab10" if len(labels) <= 10 else "turbo")
    for i, label in enumerate(labels):
        runs = [best_so_far(d) for d in ok[ok.config == label].run_dir]
        if not runs:
            continue
        color = colors(i if len(labels) <= 10 else i / (len(labels) - 1))
        for ax, axis in zip(axes, ("generation", "seconds")):
            series = [r.best if axis == "generation"
                      else r.set_index("seconds").best for r in runs]
            series = [s[~s.index.duplicated(keep="last")] for s in series]
            grid = sorted(set().union(*(s.index for s in series)))
            # Execuções que terminaram antes mantêm seu último valor
            table = pd.concat([s.reindex(grid).ffill() for s in series], axis=1)
            table = table.dropna()  # só onde todas as execuções já começaram
            ax.plot(table.index, table.median(axis=1), color=color, label=label)
            ax.fill_between(table.index, table.quantile(0.25, axis=1),
                            table.quantile(0.75, axis=1), color=color, alpha=0.15)
    axes[0].set_xlabel("Geração")
    axes[1].set_xlabel("Tempo de GA (s)")
    axes[0].set_ylabel("Melhor makespan acumulado (mediana e quartis)")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_populations(ok, labels, seed, path, title):
    """Boxplots da população, um painel por configuração, na mesma escala."""
    runs = ok[ok.seed == seed].set_index("config")
    present = [c for c in labels if c in runs.index]
    if not present:
        return
    data = [pd.read_csv(os.path.join(runs.loc[c].run_dir, "fitness.csv"))
            for c in present]
    # Mesmo espaçamento entre caixas em todos os painéis
    last = max(d.generation.max() for d in data)
    step = max(1, -(-(int(last) + 1) // 40))
    fig, axes = plt.subplots(len(present), 1, figsize=(14, 3.5 * len(present)),
                             sharex=True, sharey=True, squeeze=False)
    for ax, label, df in zip(axes[:, 0], present, data):
        draw_boxes(ax, df, step)
        ax.set_title(label)
        ax.set_ylabel("Makespan")
        ax.grid(axis="y", alpha=0.3)
    axes[-1, 0].set_xlabel("Geração")
    axes[-1, 0].set_xlim(-step, last + step)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def compare(instances, seeds, configs, out_dir, groups):
    results = collect_results(instances, seeds, configs, out_dir)
    if results.empty:
        raise SystemExit("Nenhum resultado encontrado para este arquivo.")
    results.drop(columns="run_dir").to_csv(
        os.path.join(out_dir, "summary.csv"), index=False)

    expected = len(instances) * len(seeds) * len(configs)
    ok = results[results.status == "ok"]
    if len(ok) < expected:
        print(f"\nAtenção: {len(ok)} de {expected} execuções entram na comparação "
              "(veja a coluna status em summary.csv).")
    if ok.empty:
        return

    labels = list(configs)
    table = statistics(ok, labels)
    table.to_csv(os.path.join(out_dir, "statistics.csv"), index=False)
    print(f"\nReferência da comparação: '{labels[0]}' "
          "(mean_diff negativo = melhor que a referência)")
    print(table.to_string(index=False, na_rep="-", float_format="%.4g"))

    # Os gráficos são separados por instância: as escalas de makespan diferem
    for instance, group in ok.groupby("instance"):
        folder = os.path.join(out_dir, instance)
        plot_final(group, labels, os.path.join(folder, "compare_final.png"),
                   f"{instance}: resultado final por configuração")
        plot_convergence(group, labels,
                         os.path.join(folder, "compare_convergence.png"),
                         f"{instance}: convergência")
        for seed in seeds:
            plot_populations(
                group, labels, seed,
                os.path.join(folder, f"compare_population_seed{seed}.png"),
                f"{instance}: população por geração (seed {seed})")

        for name, members in groups.items():
            subset = group[group.config.isin(members)]
            if subset.empty:
                continue
            target = os.path.join(folder, "grupos", name)
            os.makedirs(target, exist_ok=True)
            title = f"{instance}: {name}"
            plot_final(subset, members, os.path.join(target, "final.png"), title)
            plot_convergence(subset, members,
                             os.path.join(target, "convergencia.png"), title)
            for seed in seeds:
                plot_populations(
                    subset, members, seed,
                    os.path.join(target, f"populacao_seed{seed}.png"),
                    f"{title} (seed {seed})")
    print(f"\nResultados em {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Compara parâmetros do HCPGA/GA")
    parser.add_argument("experiment", help="Arquivo JSON do experimento")
    parser.add_argument("--output_dir", default="results/experimentos")
    parser.add_argument("--dry_run", action="store_true",
                        help="Só mostra o que seria executado")
    parser.add_argument("--plot_only", action="store_true",
                        help="Refaz tabelas e gráficos sem executar")
    args = parser.parse_args()

    name, instances, seeds, configs, groups = load_experiment(args.experiment)
    runs = len(instances) * len(seeds) * len(configs)
    hours = len(instances) * len(seeds) * sum(
        p["time_budget"] for p in configs.values()) / 3600
    print(f"Experimento '{name}': {len(configs)} configurações x "
          f"{len(instances)} instâncias x {len(seeds)} seeds = {runs} execuções")
    print(f"Tempo máximo aproximado: {hours:.2f} h")
    for label, params in configs.items():
        changed = {k: v for k, v in params.items() if v != DEFAULTS[k]}
        print(f"  {label}: {changed or 'valores padrão'}")
    for message in warnings_for(configs):
        print(f"AVISO: {message}")
    if args.dry_run:
        return

    out_dir = os.path.join(args.output_dir, name)
    os.makedirs(out_dir, exist_ok=True)
    if not args.plot_only:
        run_all(instances, seeds, configs, out_dir)
    compare(instances, seeds, configs, out_dir, groups)


if __name__ == "__main__":
    main()
