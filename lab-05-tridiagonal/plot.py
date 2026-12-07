"""Графики к лабораторной работе 5 по данным из results/vs-size.csv.

Запуск:  python3 plot.py
Результат: PNG-файлы в img/.
Зависимости: matplotlib (pip install matplotlib).
"""

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
IMG = HERE / "img"

# Цвета серий (фиксированный порядок) и оформление осей — как в предыдущих лабораторных
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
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

EPS_FLOAT = 2.0 ** -24   # единица округления float
EPS_DOUBLE = 2.0 ** -53  # единица округления double


def main():
    IMG.mkdir(exist_ok=True)
    with open(RESULTS / "vs-size.csv", newline="") as f:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    sizes = [int(r["size"]) for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

    # Время
    ax = axes[0]
    ax.plot(sizes, [r["t_sweep_float_s"] for r in rows], "o-", color=BLUE, label="прогонка, float")
    ax.plot(sizes, [r["t_sweep_double_s"] for r in rows], "s-", color=AQUA, label="прогонка, double")
    g = [(s, r["t_gauss_float_s"]) for s, r in zip(sizes, rows) if not math.isnan(r["t_gauss_float_s"]) and s >= 100]
    ax.plot([s for s, _ in g], [t for _, t in g], "^-", color=ORANGE, label="метод Гаусса, float")
    # Опорные линии ~N и ~N^3 через точку N+1 = 1000
    i0 = sizes.index(1000)
    t0 = rows[i0]["t_sweep_float_s"]
    ax.plot(sizes, [t0 * s / 1000 for s in sizes], color=MUTED, ls="--", lw=1.1, label="∼ N")
    tg0 = dict(g)[1000]
    ax.plot([s for s, _ in g], [tg0 * (s / 1000) ** 3 for s, _ in g], color=MUTED, ls=":", lw=1.3, label="∼ N³")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("порядок матрицы N+1")
    ax.set_ylabel("время одного решения, с")
    ax.set_title("Время решения")
    ax.legend(fontsize=8, loc="upper left")

    # Погрешность
    ax = axes[1]
    ax.plot(sizes, [r["err2_float"] for r in rows], "o-", color=BLUE, label="прогонка, float")
    ax.plot(sizes, [r["err2_double"] for r in rows], "s-", color=AQUA, label="прогонка, double")
    ax.axhline(EPS_FLOAT, color=BLUE, ls="--", lw=1.1, label="2⁻²⁴ ≈ 6·10⁻⁸ (float)")
    ax.axhline(EPS_DOUBLE, color=AQUA, ls="--", lw=1.1, label="2⁻⁵³ ≈ 1,1·10⁻¹⁶ (double)")
    ax.axvline(2000, color=MUTED, ls=":", lw=1.2, label="N+1 = 2000 (основной расчёт)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("порядок матрицы N+1")
    ax.set_ylabel("||y − y*||₂ / ||y||₂")
    ax.set_title("Относительная погрешность")
    ax.legend(fontsize=8, loc="center right")

    fig.tight_layout()
    fig.savefig(IMG / "time-and-error-vs-size.png")
    plt.close(fig)
    print("Графики сохранены в", IMG)


if __name__ == "__main__":
    main()
