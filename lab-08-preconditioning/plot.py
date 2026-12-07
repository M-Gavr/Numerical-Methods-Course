"""Графики и спектральный анализ к лабораторной работе 8.

Если есть build/matrix.bin (его пишет программа), вычисляет собственные значения A и
D^{-1/2} A D^{-1/2} (D = diag(A)) с помощью numpy и сохраняет сводку в
results/spectrum-summary.csv; иначе использует уже сохранённую сводку.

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


def spectral_summary():
    """Крайние собственные значения A и D^{-1/2} A D^{-1/2}."""
    path = HERE / "build" / "matrix.bin"
    out = RESULTS / "spectrum-summary.csv"
    if path.exists():
        n = int(np.fromfile(path, dtype=np.uint64, count=1)[0])
        A = np.fromfile(path, dtype=np.float64, offset=8).reshape(n, n)
        d = np.sqrt(np.diag(A))
        P = A / d[:, None] / d[None, :]  # D^{-1/2} A D^{-1/2}
        rows = []
        for name, M in (("A", A), ("D^-1/2 A D^-1/2", P)):
            lam = np.linalg.eigvalsh(M)
            rows.append([name, lam[0], lam[1], lam[-1], lam[-1] / lam[0], lam[-1] / lam[1]])
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["matrix", "lambda_1", "lambda_2", "lambda_n", "cond2", "cond2_without_lambda1"])
            for r in rows:
                w.writerow([r[0]] + [f"{v:.6e}" for v in r[1:]])
    with open(out, newline="") as f:
        return list(csv.DictReader(f))


def main():
    IMG.mkdir(exist_ok=True)
    for r in spectral_summary():
        print(r)

    # 1. История сходимости: CG (||r||) и PCG (||r|| и ||z||)
    def read(name):
        with open(RESULTS / f"history-{name}.csv", newline="") as f:
            return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    hc, hp = read("cg"), read("pcg")
    with open(RESULTS / "main.csv", newline="") as f:
        main_rows = list(csv.DictReader(f))
    with open(RESULTS / "diagonal.csv", newline="") as f:
        eps = float(next(csv.DictReader(f))["eps"])
    it_cg = int(next(r for r in main_rows if r["method"] == "cg")["iterations"])
    it_pz = int(next(r for r in main_rows if r["method"] == "pcg-jacobi" and r["stop"] == "z")["iterations"])
    it_pr = int(next(r for r in main_rows if r["method"] == "pcg-jacobi" and r["stop"] == "r")["iterations"])

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    lim = 22
    ax.plot([r["l"] for r in hc], [r["r_norm"] for r in hc], "o-", color=BLUE, ms=4, label="CG: ||r_l||₂")
    hp_cut = [r for r in hp if r["l"] <= lim]
    ax.plot([r["l"] for r in hp_cut], [r["r_norm"] for r in hp_cut], "s-", color=ORANGE, ms=4, label="PCG: ||r_l||₂")
    ax.plot([r["l"] for r in hp_cut], [r["z_norm"] for r in hp_cut], "^--", color=AQUA, ms=4, lw=1.6,
            label="PCG: ||z_l||₂ = ||D⁻¹r_l||₂")
    ax.axhline(eps, color=MUTED, ls=":", lw=1.3, label="ε = 9,53·10⁻⁶")
    for it, color, txt in ((it_pz, AQUA, "остановка PCG по ||z|| < ε"), (it_pr, ORANGE, "остановка PCG по ||r|| < ε"),
                           (it_cg, BLUE, "остановка CG по ||r|| < ε")):
        ax.axvline(it, color=color, ls=":", lw=1.1, label=f"{txt}: l = {it}")
    ax.set_yscale("log")
    ax.set_xlim(-0.5, lim + 0.5)
    ax.set_xlabel("номер итерации l")
    ax.set_ylabel("норма")
    ax.set_title("Сходимость CG и PCG (предобусловливатель Якоби)")
    ax.legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(IMG / "cg-vs-pcg.png")
    plt.close(fig)

    # 2. Масштабированная матрица: число итераций в зависимости от разброса диагонали
    with open(RESULTS / "scaled.csv", newline="") as f:
        sc = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ratio = [r["diag_ratio"] for r in sc]
    ax = axes[0]
    ax.plot(ratio, [r["cg_iterations"] for r in sc], "o-", color=BLUE, label="CG")
    ax.plot(ratio, [r["pcg_iterations"] for r in sc], "s-", color=ORANGE, label="PCG, предобусловливатель Якоби")
    ax.axhline(2000, color=MUTED, ls=":", lw=1.1, label="l_max = 2000")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("max aᵢᵢ / min aᵢᵢ")
    ax.set_ylabel("число итераций")
    ax.set_title("Число итераций")
    ax.legend(fontsize=8, loc="center right")
    ax = axes[1]
    ax.plot(ratio, [r["cg_rel_error"] for r in sc], "o-", color=BLUE, label="CG")
    ax.plot(ratio, [r["pcg_rel_error"] for r in sc], "s-", color=ORANGE, label="PCG, предобусловливатель Якоби")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("max aᵢᵢ / min aᵢᵢ")
    ax.set_ylabel("||x − x*||₂ / ||x||₂")
    ax.set_title("Погрешность решения")
    ax.legend(fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(IMG / "scaled-matrix.png")
    plt.close(fig)
    print("Графики сохранены в", IMG)


if __name__ == "__main__":
    main()
