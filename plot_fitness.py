"""
Boxplot da aptidão (makespan) ao longo das gerações, a partir do CSV salvo.

Exemplos:
    python plot_fitness.py results/<pasta>/fitness.csv
    python plot_fitness.py results/<pasta>/fitness.csv --step 1 --end 50
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")  # salva em arquivo, sem precisar de tela
import matplotlib.pyplot as plt
import pandas as pd


def draw_boxes(ax, df, step=None, max_boxes=40):
    """
    Desenha em `ax` o boxplot por geração e a linha do melhor indivíduo.
    Retorna o intervalo de gerações usado entre as caixas.
    """
    generations = sorted(df.generation.unique())
    if step is None:
        step = max(1, -(-len(generations) // max_boxes))  # divisão para cima
    selected = generations[::step]
    if selected[-1] != generations[-1]:
        # sempre mostra a última geração, sem sobrepor a caixa anterior
        if len(selected) > 1 and generations[-1] - selected[-1] < step:
            selected[-1] = generations[-1]
        else:
            selected.append(generations[-1])

    grouped = df.groupby("generation").fitness
    ax.boxplot(
        [grouped.get_group(g).to_numpy() for g in selected],
        positions=selected, widths=step * 0.6, manage_ticks=False,
        patch_artist=True,
        boxprops={"facecolor": "#cfe0f5", "edgecolor": "#2a5a9c"},
        medianprops={"color": "#c0392b", "linewidth": 1.5},
        flierprops={"marker": ".", "markersize": 3, "alpha": 0.5})
    best = grouped.min()
    ax.plot(best.index, best, color="#1e7d4f", linewidth=1.5,
            label="Melhor da geração")
    return step


def plot_boxplot(csv_path, output=None, step=None, start=0, end=None,
                 max_boxes=40, title=None):
    """
    Gera dois painéis:
        1. boxplot da aptidão por geração, com a linha do melhor indivíduo;
        2. diversidade (desvio padrão e nº de valores distintos) em todas as gerações.

    step : plota uma caixa a cada `step` gerações. Se None, é escolhido para
           resultar em no máximo cerca de `max_boxes` caixas.
    """
    df = pd.read_csv(csv_path)
    df = df[df.generation >= start]
    if end is not None:
        df = df[df.generation <= end]
    if df.empty:
        raise ValueError("Não há dados no intervalo de gerações pedido.")

    stats = df.groupby("generation").fitness.agg(["min", "std", "nunique"])

    fig, (ax_box, ax_div) = plt.subplots(
        2, 1, figsize=(14, 9), height_ratios=[3, 1], sharex=True)

    step = draw_boxes(ax_box, df, step, max_boxes)
    ax_box.set_ylabel("Aptidão (makespan, menor é melhor)")
    ax_box.set_title(title or "Aptidão da população ao longo das gerações")
    ax_box.grid(axis="y", alpha=0.3)
    ax_box.legend()

    ax_div.plot(stats.index, stats["std"], color="#2a5a9c")
    ax_div.set_ylabel("Desvio padrão", color="#2a5a9c")
    ax_div.set_xlabel("Geração")
    ax_div.grid(alpha=0.3)
    ax_unique = ax_div.twinx()
    ax_unique.plot(stats.index, stats["nunique"], color="#b9770e", alpha=0.7)
    ax_unique.set_ylabel("Valores distintos", color="#b9770e")

    ax_box.set_xlim(stats.index[0] - step, stats.index[-1] + step)

    fig.tight_layout()
    if output is None:
        output = os.path.splitext(csv_path)[0] + "_boxplot.png"
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("csv", help="CSV gerado por record_fitness.py")
    parser.add_argument("--output", help="Caminho da imagem")
    parser.add_argument("--step", type=int,
                        help="Uma caixa a cada N gerações (padrão: automático)")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int)
    args = parser.parse_args()
    if args.step is not None and args.step < 1:
        parser.error("--step deve ser maior ou igual a 1")

    path = plot_boxplot(args.csv, args.output, args.step, args.start, args.end)
    print(f"Gráfico salvo em {path}")


if __name__ == "__main__":
    main()
