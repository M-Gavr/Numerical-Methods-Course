"""Графики и спектральный анализ к лабораторной работе 7.

Читает результаты из results/*.csv. Если есть build/matrix.bin (его пишет программа),
вычисляет все собственные значения матрицы (numpy) и сохраняет их в results/spectrum.csv;
иначе использует уже сохранённый results/spectrum.csv.

Запуск:  python3 plot.py
Зависимости: numpy, matplotlib (pip install numpy matplotlib).
"""

import csv
from pathlib import Path

import matplotlib
import numpy as np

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


def spectrum():
    """Все собственные значения A (по возрастанию)."""
    path = HERE / "build" / "matrix.bin"
    out = RESULTS / "spectrum.csv"
    if path.exists():
        raw = np.fromfile(path, dtype=np.uint64, count=1)
        n = int(raw[0])
        A = np.fromfile(path, dtype=np.float64, offset=8).reshape(n, n)
        lam = np.linalg.eigvalsh(A)
        np.savetxt(out, lam, fmt="%.10e", header="eigenvalue", comments="")
        return lam
    return np.loadtxt(out, skiprows=1)


def main():
    IMG.mkdir(exist_ok=True)

    # Спектр
    lam = spectrum()
    summary = {
        "lambda_1": lam[0], "lambda_2": lam[1], "lambda_n": lam[-1],
        "cond2": lam[-1] / lam[0], "cond2_without_lambda1": lam[-1] / lam[1],
    }
    with open(RESULTS / "spectrum-summary.txt", "w") as f:
        for k, v in summary.items():
            f.write(f"{k}={v:.6e}\n")
        f.write(f"share_in_[0.9e5,1.1e5]={np.mean((lam > 0.9e5) & (lam < 1.1e5)):.4f}\n")
    print("\n".join(f"{k} = {v:.6e}" for k, v in summary.items()))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    ax = axes[0]
    idx = np.arange(1, len(lam) + 1)
    ax.plot(idx[1:], lam[1:], color=BLUE, lw=2, label="λ₂ … λₙ")
    ax.plot([1], [lam[0]], "o", color=ORANGE, ms=7, label="λ₁ ≈ 1,05·10⁻³")
    ax.set_yscale("log")
    ax.set_xlabel("номер собственного значения i")
    ax.set_ylabel("λᵢ")
    ax.set_title("Все собственные значения (по возрастанию)")
    ax.legend(fontsize=9, loc="center right")
    ax = axes[1]
    ax.hist(lam[1:], bins=50, color=BLUE)
    ax.set_xlabel("λ")
    ax.set_ylabel("количество")
    ax.set_title(f"λ₂ … λₙ: от {lam[1]:.0f} до {lam[-1]:.0f}")
    fig.tight_layout()
    fig.savefig(IMG / "spectrum.png")
    plt.close(fig)

    # История сходимости
    with open(RESULTS / "history.csv", newline="") as f:
        h = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    l = [int(r["l"]) for r in h]
    with open(RESULTS / "main.csv", newline="") as f:
        main_rows = list(csv.DictReader(f))
    eps = float(next(r for r in main_rows if r["method"] == "ldlt")["residual_true"])
    it = int(next(r for r in main_rows if r["method"] == "cg-sequential")["iterations"])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    ax = axes[0]
    ax.plot(l, [r["residual_recursive"] for r in h], "o-", color=BLUE, ms=4, label="рекуррентная ||r_l||₂")
    ax.plot(l, [r["residual_true"] for r in h], "s--", color=ORANGE, ms=4, lw=1.5, label="истинная ||f − Ax_l||₂")
    ax.axhline(eps, color=MUTED, ls=":", lw=1.3, label="ε = ||f − Ax*_LDLᵀ||₂")
    ax.axvline(it, color=AQUA, ls=":", lw=1.3, label=f"остановка, l = {it}")
    ax.set_yscale("log")
    ax.set_xlabel("номер итерации l")
    ax.set_ylabel("норма невязки")
    ax.set_title("Невязка")
    ax.legend(fontsize=8, loc="upper right")

    ax = axes[1]
    ax.plot(l, [r["rel_error"] for r in h], "o-", color=BLUE, ms=4, label="||x − x_l||₂ / ||x||₂")
    ax.axvline(it, color=AQUA, ls=":", lw=1.3, label=f"остановка, l = {it}")
    ax.set_yscale("log")
    ax.set_xlabel("номер итерации l")
    ax.set_ylabel("относительная погрешность")
    ax.set_title("Погрешность решения")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(IMG / "cg-history.png")
    plt.close(fig)

    # OpenMP: время и ускорение
    with open(RESULTS / "threads.csv", newline="") as f:
        t = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    ps = [int(r["p"]) for r in t]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    axes[0].plot(ps, [r["time_s"] * 1e3 for r in t], "o-", color=BLUE)
    axes[0].set_ylabel("время решения, мс")
    axes[0].set_title("Время CG (OpenMP)")
    axes[0].set_ylim(0, None)
    axes[1].plot(ps, [r["speedup"] for r in t], "o-", color=BLUE, label="ускорение T(1) / T(p)")
    axes[1].plot(ps, ps, color=MUTED, ls="--", lw=1.2, label="идеальное S = p")
    axes[1].set_ylim(0, 6.5)
    axes[1].set_ylabel("ускорение")
    axes[1].set_title("Ускорение CG (OpenMP)")
    axes[1].legend(fontsize=8, loc="upper left")
    for ax in axes:
        ax.set_xticks(ps)
        ax.set_xlabel("число потоков p")
        ax.axvline(6, color=MUTED, ls=":", lw=1.1)
    fig.tight_layout()
    fig.savefig(IMG / "openmp-threads.png")
    plt.close(fig)
    print("Графики сохранены в", IMG)


if __name__ == "__main__":
    main()
