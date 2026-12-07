"""Графики к лабораторной работе 4 по данным из results/time-vs-n.csv.

Запуск:  python3 plot.py
Результат: PNG-файлы в img/.
Зависимости: matplotlib (pip install matplotlib).
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
IMG = HERE / "img"

# Цвета серий (фиксированный порядок) и оформление осей — как в предыдущих лабораторных
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 10,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.frameon": False,
    "lines.linewidth": 2,
    "lines.markersize": 5,
})


def main():
    IMG.mkdir(exist_ok=True)
    with open(RESULTS / "time-vs-n.csv", newline="") as f:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    ns = [int(r["n"]) for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ax = axes[0]
    ax.plot(ns, [r["t_gauss_s"] for r in rows], "s-", color=ORANGE, label="метод Гаусса (лаб. 3)")
    ax.plot(ns, [r["t_ldlt_s"] for r in rows], "o-", color=BLUE, label="на основе LDLᵀ-разложения")
    ax.set_xlabel("порядок системы n")
    ax.set_ylabel("время, с")
    ax.set_title("Время решения")
    ax.set_xticks(ns)
    ax.legend(fontsize=9, loc="upper left")

    ax = axes[1]
    ax.plot(ns, [r["ratio"] for r in rows], "o-", color=BLUE, label="T(Гаусс) / T(LDLᵀ)")
    ax.axhline(2.0, color=MUTED, ls="--", lw=1.2, label="теоретическое отношение 2")
    ax.set_xlabel("порядок системы n")
    ax.set_ylabel("отношение времени")
    ax.set_title("Во сколько раз LDLᵀ быстрее")
    ax.set_xticks(ns)
    ratios = [r["ratio"] for r in rows]
    ax.set_ylim(0, max(ratios) * 1.15)
    i_max = ratios.index(max(ratios))
    ax.annotate("полная матрица уже не\nпомещается в L3 (4 МБ),\nнижний треугольник — ещё да",
                xy=(ns[i_max], ratios[i_max]), xytext=(ns[i_max] + 180, ratios[i_max] - 0.6),
                fontsize=8, color=MUTED, arrowprops=dict(arrowstyle="->", color=MUTED, lw=1))
    ax.legend(fontsize=9, loc="lower right")

    for a in axes:
        a.tick_params(axis="x", labelrotation=45)
    fig.tight_layout()
    fig.savefig(IMG / "time-vs-n.png")
    plt.close(fig)
    print("Графики сохранены в", IMG)


if __name__ == "__main__":
    main()
