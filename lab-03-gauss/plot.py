"""Графики к лабораторной работе 3 по данным из results/*.csv.

Запуск:  python3 plot.py
Результат: PNG-файлы в img/.
Зависимости: matplotlib (pip install matplotlib).
"""

import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
IMG = HERE / "img"

# Цвета серий (фиксированный порядок) и оформление осей — как в лабораторных 1 и 2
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

METHODS = (
    ("no-pivoting", BLUE, "o", "без выбора ведущего элемента"),
    ("column-pivoting", ORANGE, "s", "с выбором по столбцу"),
)


def read(name):
    with open(RESULTS / name, newline="") as f:
        return list(csv.DictReader(f))


def plot_vs_n():
    """Погрешность и коэффициент роста в зависимости от n: медиана по 5 матрицам и все точки."""
    rows = read("errors-vs-n.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for key, ylabel, title, ax in (
        ("error_inf", "||x − x*||∞ / ||x||∞", "Относительная погрешность", axes[0]),
        ("growth", "g(A)", "Коэффициент роста элементов", axes[1]),
    ):
        for method, color, marker, label in METHODS:
            by_n = defaultdict(list)
            for r in rows:
                if r["method"] == method:
                    by_n[int(r["n"])].append(float(r[key]))
            ns = sorted(by_n)
            for n in ns:  # отдельные матрицы — бледные точки
                ax.scatter([n] * len(by_n[n]), by_n[n], color=color, alpha=0.25, s=12, linewidths=0)
            ax.plot(ns, [statistics.median(by_n[n]) for n in ns], marker=marker, color=color,
                    label=f"{label} (медиана)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("порядок системы n")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(IMG / "error-and-growth-vs-n.png")
    plt.close(fig)


def plot_small_pivot():
    """Погрешность при a_11 = delta."""
    rows = read("small-pivot.csv")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for method, color, marker, label in METHODS:
        pts = sorted((float(r["delta"]), float(r["error_inf"])) for r in rows if r["method"] == method)
        ax.plot([d for d, _ in pts], [e for _, e in pts], marker=marker, color=color, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("ведущий элемент первого шага a₁₁ = δ")
    ax.set_ylabel("||x − x*||∞ / ||x||∞")
    ax.set_title("Малый ведущий элемент, n = 2000")
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(IMG / "small-pivot.png")
    plt.close(fig)


def plot_time():
    """Время решения в зависимости от n (медиана по 5 матрицам) и опорная кривая ~ n^3."""
    rows = read("errors-vs-n.csv")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ref_n, ref_t = None, None
    for method, color, marker, label in METHODS:
        by_n = defaultdict(list)
        for r in rows:
            if r["method"] == method:
                by_n[int(r["n"])].append(float(r["time_s"]))
        ns = [n for n in sorted(by_n) if n >= 100]
        ts = [statistics.median(by_n[n]) for n in ns]
        ax.plot(ns, ts, marker=marker, color=color, label=label)
        if method == "no-pivoting":
            ref_n, ref_t = ns, ts
    # Кривая c·n^3, проходящая через точку n = 500: так растёт время, если оно определяется только числом операций
    i0 = ref_n.index(500)
    ax.plot(ref_n, [ref_t[i0] * (n / 500) ** 3 for n in ref_n], color=MUTED, ls="--", lw=1.2,
            label="∼ n³ (через точку n = 500)")
    ax.axvline(724, color=MUTED, ls=":", lw=1.2, label="матрица 4 МБ = объём L3 (n ≈ 724)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("порядок системы n")
    ax.set_ylabel("время, с")
    ax.set_title("Время решения")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(IMG / "time-vs-n.png")
    plt.close(fig)


def main():
    IMG.mkdir(exist_ok=True)
    plot_vs_n()
    plot_small_pivot()
    plot_time()
    print("Графики сохранены в", IMG)


if __name__ == "__main__":
    main()
