"""Графики к лабораторной работе 2 по данным из results/threads-run*.csv (среднее по прогонам).

Запуск:  python3 plot.py
Результат: PNG-файлы в img/.
Зависимости: matplotlib (pip install matplotlib).
"""

import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
IMG = HERE / "img"

N = 2000
PHYSICAL_CORES = 6  # AMD Ryzen 5 5500U: 6 ядер, 12 логических потоков

# Цвета серий (фиксированный порядок) и оформление осей — как в лабораторной 1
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

LABELS = {
    "outer": "(3): dopar по igl",
    "collapse": "(4): dopar по igl и jgl",
    "collapse-ikj": "(4), порядок i-k-j",
}


def result_files():
    """Прогоны threads-run*.csv (если их нет — threads.csv или threads-quick.csv)."""
    runs = sorted(RESULTS.glob("threads-run*.csv"))
    if runs:
        return runs
    for name in ("threads.csv", "threads-quick.csv"):
        if (RESULTS / name).exists():
            return [RESULTS / name]
    raise FileNotFoundError("нет файлов результатов в results/")


def load():
    """Усредняет медианы времени по всем прогонам и пересчитывает ускорение.

    Возвращает {(r, variant): [(p, time_s, speedup, efficiency, gflops), ...]}, отсортировано по p.
    Ускорение (3) и (4) считается относительно однопоточного времени T1 при том же r.
    Последовательный алгоритм (2) и варианты (3), (4) при p = 1 выполняют один и тот же
    код на одном ядре, поэтому T1 — среднее всех этих замеров во всех прогонах (так
    меньше влияние случайного разброса одного замера). Ускорение варианта i-k-j —
    относительно него же при p = 1.
    """
    times = defaultdict(list)
    single = defaultdict(list)  # r -> все однопоточные замеры (2), (3), (4)
    for path in result_files():
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                r, variant, p = int(row["r"]), row["variant"], int(row["p"])
                t = float(row["time_median_s"])
                times[(r, variant, p)].append(t)
                if p == 1 and variant in ("sequential", "outer", "collapse"):
                    single[r].append(t)
    mean = {k: sum(v) / len(v) for k, v in times.items()}
    t1 = {r: sum(v) / len(v) for r, v in single.items()}

    data = defaultdict(list)
    for (r, variant, p), t in mean.items():
        base = mean[(r, "collapse-ikj", 1)] if variant == "collapse-ikj" else t1[r]
        s = base / t
        data[(r, variant)].append((p, t, s, s / p, 2 * N**3 / t / 1e9))
    for v in data.values():
        v.sort()
    return data


def write_summary(data):
    """Сводная таблица (средние по прогонам) — results/summary.csv, по ней заполнен отчёт."""
    with open(RESULTS / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["N", "r", "variant", "p", "time_mean_s", "speedup", "efficiency", "gflops"])
        for (r, variant), pts in sorted(data.items()):
            for p, t, s, e, g in pts:
                w.writerow([N, r, variant, p, f"{t:.4f}", f"{s:.3f}", f"{e:.3f}", f"{g:.2f}"])


def cores_marker(ax):
    """Вертикальная линия: граница между физическими ядрами и SMT-потоками."""
    ax.axvline(PHYSICAL_CORES, color=MUTED, ls=":", lw=1.2, label="p = 6 (число физических ядер)")


def threads_axis(ax, ps):
    ax.set_xticks(ps)
    ax.set_xlabel("число потоков p")


def imbalance_bound(q, ps):
    """Предельное ускорение при статическом делении Q итераций на p потоков: Q / ceil(Q/p)."""
    return [q / math.ceil(q / p) for p in ps]


def plot_time(data, r=50):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    seq = data[(r, "sequential")][0][1]
    ps = []
    for variant, color, marker in (("outer", BLUE, "o"), ("collapse", ORANGE, "s")):
        pts = data[(r, variant)]
        ps = [p for p, *_ in pts]
        ax.plot(ps, [t for _, t, *_ in pts], marker=marker, color=color, label=LABELS[variant])
    ax.axhline(seq, color=MUTED, ls="--", lw=1.5, label="последовательный (2)")
    ax.set_ylabel("время, с")
    ax.set_title(f"Время выполнения, N = {N}, r = {r}")
    threads_axis(ax, ps)
    ax.set_ylim(0, seq * 1.08)
    cores_marker(ax)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(IMG / "time-vs-threads.png")
    plt.close(fig)


def plot_speedup(data, r=50):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ps = [p for p, *_ in data[(r, "outer")]]
    ax.plot(ps, ps, color=MUTED, ls="--", lw=1.2, label="идеальное ускорение S = p")
    q = math.ceil(N / r)
    ax.plot(ps, imbalance_bound(q, ps), color=AQUA, ls="-", lw=1.5,
            label=f"предел для (3): Q / ⌈Q/p⌉, Q = {q}")
    for variant, color, marker in (("outer", BLUE, "o"), ("collapse", ORANGE, "s")):
        pts = data[(r, variant)]
        ax.plot([p for p, *_ in pts], [s for _, _, s, *_ in pts], marker=marker, color=color,
                label=LABELS[variant])
    ax.set_ylabel("ускорение  S = T(2) / T(p)")
    ax.set_title(f"Ускорение, N = {N}, r = {r}")
    threads_axis(ax, ps)
    ax.set_ylim(0, max(ps) + 0.5)
    cores_marker(ax)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(IMG / "speedup-vs-threads.png")
    plt.close(fig)


def plot_block_100(data):
    """r = 50 и r = 100: при Q = 20 неравномерность деления внешнего цикла заметнее."""
    if (100, "outer") not in data:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, r in zip(axes, (50, 100)):
        ps = [p for p, *_ in data[(r, "outer")]]
        q = math.ceil(N / r)
        ax.plot(ps, imbalance_bound(q, ps), color=AQUA, lw=1.5, label=f"предел для (3), Q = {q}")
        for variant, color, marker in (("outer", BLUE, "o"), ("collapse", ORANGE, "s")):
            pts = data[(r, variant)]
            ax.plot([p for p, *_ in pts], [s for _, _, s, *_ in pts], marker=marker, color=color,
                    label=LABELS[variant])
        ax.set_title(f"r = {r}, Q = {q}")
        threads_axis(ax, ps)
        ax.set_ylim(0, 8)
        cores_marker(ax)
        ax.legend(fontsize=8, loc="upper left")
    axes[0].set_ylabel("ускорение  S = T(2) / T(p)")
    fig.tight_layout()
    fig.savefig(IMG / "speedup-r50-vs-r100.png")
    plt.close(fig)


def plot_gflops(data, r=50):
    if (r, "collapse-ikj") not in data:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ps = []
    for variant, color, marker in (("collapse", ORANGE, "s"), ("collapse-ikj", AQUA, "o")):
        pts = data[(r, variant)]
        ps = [p for p, *_ in pts]
        ax.plot(ps, [g for *_, g in pts], marker=marker, color=color, label=LABELS[variant])
    ax.set_ylabel("GFLOP/s")
    ax.set_title(f"Производительность, N = {N}, r = {r}")
    threads_axis(ax, ps)
    ax.set_ylim(0, None)
    cores_marker(ax)
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(IMG / "gflops-ikj.png")
    plt.close(fig)


def main():
    IMG.mkdir(exist_ok=True)
    data = load()
    write_summary(data)
    plot_time(data)
    plot_speedup(data)
    plot_block_100(data)
    plot_gflops(data)
    print("Графики сохранены в", IMG)


if __name__ == "__main__":
    main()
