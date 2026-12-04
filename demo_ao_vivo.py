"""
Demonstração ao vivo: AG original x AG final, lado a lado.

Roda as duas versões AO MESMO TEMPO (um processo cada), na mesma instância,
com a mesma seed (mesma população inicial aleatória) e o mesmo tempo, e mostra
o melhor makespan de cada uma enquanto rodam.

As duas configurações vêm de experiments/ag_final.json ("original" e
"melhorado_mut_1.0"), então são exatamente as usadas nos testes.

Exemplos (na raiz do repositório):
    python demo_ao_vivo.py                       # swv01, seed 10, 60 s
    python demo_ao_vivo.py --instancia ft10 --tempo 30
    python demo_ao_vivo.py --instancia la26 --seed 11 --grafico
"""
import argparse
import multiprocessing as mp
import os
import queue
import random
import time

EXPERIMENTO = "experiments/ag_final.json"
VERSOES = {"original": "original", "final": "melhorado_mut_1.0"}
# Ótimos conhecidos (só para mostrar a distância)
OTIMOS = {"ft06": 55, "ft10": 930, "ft20": 1165, "la21": 1046, "la26": 1218,
          "la36": 1268, "abz5": 1234, "abz6": 943, "abz7": 656, "orb01": 1059,
          "swv01": 1407, "swv11": 2983}


def preparar(ga, params):
    """Liga no GA original os operadores da configuração (igual ao compare_params)."""
    from compare_params import crossover_with_rate
    from code.crossovers import CROSSOVERS
    from code.ga_operadores import make_active_decoder, make_mutation

    crossover = CROSSOVERS.get(params["crossover"], ga.multi_custom_crossover)

    def configured_crossover(random, candidates, args):
        args = {**args, "num_crossover_points": params["num_crossover_points"]}
        if not params["apply_crossover_rate"]:
            return crossover(random, candidates, args)
        return crossover_with_rate(crossover, random, candidates, args,
                                   params["crossover_rate"])

    ga.multi_custom_crossover = configured_crossover
    if params["mutation"] != "swap":
        ga.custom_mutation = make_mutation(params["mutation"])
    if params["decoder"] in ("ativo", "ativo_lamarck"):
        ga.decoder = make_active_decoder(
            ga, lamarck=params["decoder"] == "ativo_lamarck")


def rodar(nome, params, caminho, seed, tempo, fila):
    """Processo filho: roda uma versão e manda o progresso pela fila."""
    from compare_params import GA_KEYS
    from code.ga import GA
    from code.utils import load_instance

    random.seed(seed)
    ga = GA(load_instance(caminho), seed=seed, hybrid=False)
    ga.max_time = tempo
    preparar(ga, params)

    observer_original = ga.observer
    inicio, ultimo_envio = [None], [0.0]

    # O inspyred chama o observer pelo NOME dos argumentos
    def observer(population, num_generations, num_evaluations, args):
        observer_original(population, num_generations, num_evaluations, args)
        agora = time.time()
        if inicio[0] is None:
            inicio[0] = agora
        if agora - ultimo_envio[0] >= 0.5:
            ultimo_envio[0] = agora
            fila.put((nome, agora - inicio[0], ga.best_makespan, num_generations))

    ga.observer = observer
    _, makespan, _, _ = ga.solve(args={k: params[k] for k in GA_KEYS})
    fila.put((nome, "fim", makespan, None))


def main():
    parser = argparse.ArgumentParser(description="AG original x AG final, ao vivo")
    parser.add_argument("--instancia", default="swv01",
                        help="nome (ex.: ft10, la26) ou caminho do arquivo")
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--tempo", type=float, default=60, help="segundos")
    parser.add_argument("--grafico", action="store_true",
                        help="mostra e salva o gráfico de convergência no fim")
    args = parser.parse_args()

    from compare_params import load_experiment
    configs = load_experiment(EXPERIMENTO)[3]
    params = {nome: dict(configs[cfg], time_budget=args.tempo)
              for nome, cfg in VERSOES.items()}

    caminho = args.instancia
    if not os.path.isfile(caminho):
        caminho = os.path.join("instances", "ClassicBenchmark",
                               "jobshop_" + args.instancia.removeprefix("jobshop_"))
    if not os.path.isfile(caminho):
        raise SystemExit(f"Instância não encontrada: {args.instancia}")
    curta = os.path.basename(caminho).removeprefix("jobshop_")
    otimo = OTIMOS.get(curta)

    print(f"\nInstância {curta} | seed {args.seed} | {args.tempo:.0f} s cada | "
          f"ótimo conhecido: {otimo or '?'}")
    print("Original: decodificador semiativo, cruzamento 3 pontos, mutação 0,7")
    print("Final:    decodificador ativo + reescrita lamarckiana, POX, mutação 1,0\n")
    print(f"{'tempo':>6} | {'original':>9} | {'final':>9} | final melhor em")
    print("-" * 52)

    fila = mp.Queue()
    processos = [mp.Process(target=rodar, args=(nome, params[nome], caminho,
                                                args.seed, args.tempo, fila))
                 for nome in VERSOES]
    for p in processos:
        p.start()

    atual = {nome: None for nome in VERSOES}
    geracoes = {nome: 0 for nome in VERSOES}
    historico = {nome: [] for nome in VERSOES}
    final = {}
    proxima_linha = 2.0
    while len(final) < len(VERSOES):
        try:
            nome, t, makespan, geracao = fila.get(timeout=1)
        except queue.Empty:
            if not any(p.is_alive() for p in processos):
                raise SystemExit("Um dos processos terminou com erro.")
            continue
        if t == "fim":
            final[nome] = makespan
            continue
        atual[nome], geracoes[nome] = makespan, geracao
        historico[nome].append((t, makespan))
        if t >= proxima_linha and all(atual.values()):
            o, f = atual["original"], atual["final"]
            print(f"{t:5.0f}s | {o:>9} | {f:>9} | {o - f:>5} ({100 * (o - f) / o:4.1f}%)")
            proxima_linha += 2.0
    for p in processos:
        p.join()

    o, f = final["original"], final["final"]
    print("-" * 52)
    print(f"{'FIM':>6} | {o:>9} | {f:>9} | {o - f:>5} ({100 * (o - f) / o:4.1f}%)")
    print(f"gerações: original {geracoes['original']}, final {geracoes['final']}")
    if otimo:
        print(f"distância do ótimo: original {100 * (o - otimo) / otimo:.1f}% | "
              f"final {100 * (f - otimo) / otimo:.1f}%")
    # Quanto tempo o final precisou para superar o resultado do original
    passou = next((t for t, m in historico["final"] if m < o), None)
    if passou is not None:
        print(f"o final superou o resultado do original em {passou:.1f} s")

    if args.grafico:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(9, 5))
        for nome, cor in (("original", "#2E6FB7"), ("final", "#E07A2E")):
            ts, ms = zip(*historico[nome])
            plt.step(ts, ms, where="post", color=cor, label=nome, linewidth=2)
        if otimo:
            plt.axhline(otimo, color="gray", linestyle="--", label=f"ótimo ({otimo})")
        plt.xlabel("tempo (s)")
        plt.ylabel("melhor makespan")
        plt.title(f"{curta} | seed {args.seed}")
        plt.legend()
        plt.grid(alpha=0.3)
        os.makedirs("results", exist_ok=True)
        saida = os.path.join("results", f"demo_{curta}_seed{args.seed}.png")
        plt.savefig(saida, dpi=150, bbox_inches="tight")
        print(f"gráfico salvo em {saida}")
        plt.show()


if __name__ == "__main__":
    main()
