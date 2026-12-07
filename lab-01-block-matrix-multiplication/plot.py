"""Графики к лабораторной работе 1 по данным из results/*.csv.

Запуск:  python3 plot.py
Результат: PNG-файлы в img/.
Зависимости: matplotlib (pip install matplotlib).
"""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
IMG = HERE / "img"

# Цвета серий (фиксированный порядок) и оформление осей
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


def load(name):
    """Читает CSV: {(N, algorithm): [(r, median_s, gflops), ...]}, отсортировано по r."""
    data = defaultdict(list)
    with open(RESULTS / name, newline="") as f:
        for row in csv.DictReader(f):
            key = (int(row["N"]), row["algorithm"])
            data[key].append((int(row["r"]), float(row["time_median_s"]), float(row["gflops"])))
    for v in data.values():
        v.sort()
    return data


def log_r_axis(ax, rs):
    ax.set_xscale("log")
    ticks = [r for r in (1, 2, 5, 10, 20, 50, 100, 200, 500) if min(rs) <= r <= max(rs)]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("размер блока r")


def plot_time_vs_block(data):
    """Время от r: три панели (N=500/512, 1000/1024, 2000/2048)."""
    pairs = [(500, 512), (1000, 1024), (2000, 2048)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, (n, n2) in zip(axes, pairs):
        for size, color in ((n, BLUE), (n2, ORANGE)):
            blocked = data.get((size, "blocked"))
            point = data.get((size, "pointwise"))
            if not blocked:
                continue
            rs = [r for r, _, _ in blocked]
            ax.plot(rs, [t for _, t, _ in blocked], "o-", color=color, label=f"блочный, N = {size}")
            if point:
                ax.axhline(point[0][1], color=color, ls="--", lw=1.5, label=f"точечный, N = {size}")
        ax.set_yscale("log")
        ax.set_title(f"N = {n} и N = {n2}")
        ax.set_ylabel("время, с")
        log_r_axis(ax, rs)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(IMG / "time-vs-block-size.png")
    plt.close(fig)


def plot_speedup(data):
    """Ускорение блочного алгоритма относительно точечного: t_точечный / t_блочный."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    groups = [((500, 1000, 2000), "N не степень двойки"), ((512, 1024, 2048), "N — степень двойки")]
    for ax, (sizes, title) in zip(axes, groups):
        for size, color in zip(sizes, (BLUE, ORANGE, AQUA)):
            blocked = data.get((size, "blocked"))
            point = data.get((size, "pointwise"))
            if not blocked or not point:
                continue
            t0 = point[0][1]
            rs = [r for r, _, _ in blocked]
            ax.plot(rs, [t0 / t for _, t, _ in blocked], "o-", color=color, label=f"N = {size}")
        ax.axhline(1.0, color=MUTED, ls=":", lw=1.2)
        ax.text(1.05, 1.0, "точечный", color=MUTED, fontsize=8, va="bottom")
        ax.set_title(title)
        log_r_axis(ax, rs)
        ax.legend(fontsize=9)
    axes[0].set_ylabel("ускорение  t(1) / t(2)")
    fig.tight_layout()
    fig.savefig(IMG / "speedup-vs-block-size.png")
    plt.close(fig)


def plot_sweep():
    """Время на одну операцию умножения-сложения (нс) от N вблизи 512 и 1024."""
    path = RESULTS / "size-sweep.csv"
    if not path.exists():
        return
    rows = defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            n = int(row["N"])
            rows[row["algorithm"]].append((n, float(row["time_median_s"]) / n**3 * 1e9))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (lo, hi, mark) in zip(axes, ((470, 554, 512), (982, 1066, 1024))):
        for alg, color, label in (("pointwise", BLUE, "точечный (1)"), ("blocked", ORANGE, "блочный (2), r = 50")):
            pts = sorted(p for p in rows[alg] if lo <= p[0] <= hi)
            ax.plot([n for n, _ in pts], [v for _, v in pts], "o-", color=color, label=label)
        ax.axvline(mark, color=MUTED, ls=":", lw=1.2)
        ax.set_title(f"N вблизи {mark}")
        ax.set_xlabel("порядок матриц N")
        ax.legend(fontsize=9)
    axes[0].set_ylabel("время / N³, нс")
    fig.tight_layout()
    fig.savefig(IMG / "size-sweep.png")
    plt.close(fig)


def plot_ikj(data):
    """Производительность (GFLOP/s) блочного алгоритма (2) и варианта i-k-j при N = 2000."""
    n = 2000
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for alg, color, label in (("blocked", BLUE, "блочный (2), порядок i-j-k"),
                              ("blocked-ikj", ORANGE, "блочный, порядок i-k-j")):
        pts = data.get((n, alg))
        if not pts:
            continue
        rs = [r for r, _, _ in pts]
        ax.plot(rs, [g for _, _, g in pts], "o-", color=color, label=label)
    point = data.get((n, "pointwise"))
    if point:
        ax.axhline(point[0][2], color=MUTED, ls="--", lw=1.5, label="точечный (1)")
    ax.set_title(f"Производительность, N = {n}")
    ax.set_ylabel("GFLOP/s")
    log_r_axis(ax, rs)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(IMG / "ikj-gflops.png")
    plt.close(fig)


def main():
    IMG.mkdir(exist_ok=True)
    name = "block-sizes.csv" if (RESULTS / "block-sizes.csv").exists() else "block-sizes-quick.csv"
    data = load(name)
    plot_time_vs_block(data)
    plot_speedup(data)
    plot_sweep()
    plot_ikj(data)
    print("Графики сохранены в", IMG)


if __name__ == "__main__":
    main()
