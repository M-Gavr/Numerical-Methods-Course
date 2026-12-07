"""Графики и спектральный анализ к лабораторной работе 6.

Читает матрицу (results/matrix.csv) и историю итераций (results/history-*.csv),
вычисляет спектральные радиусы матриц перехода методов Якоби и релаксации
(results/spectral.csv) и строит графики в img/.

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
EPS = 1e-4

# Цвета серий (фиксированный порядок) и оформление осей — как в предыдущих лабораторных
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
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
    ("jacobi", "метод Якоби", BLUE),
    ("relaxation-0.5", "релаксация, ω = 0,5", YELLOW),
    ("relaxation-1", "Гаусс–Зейдель (ω = 1)", AQUA),
    ("relaxation-1.5", "релаксация, ω = 1,5", ORANGE),
)


def load_matrix():
    rows = np.loadtxt(RESULTS / "matrix.csv", delimiter=",")
    return rows[:, :-1], rows[:, -1]


def rho_jacobi(A):
    """Спектральный радиус B = E − D⁻¹A (матрица перехода метода Якоби)."""
    D = np.diag(np.diag(A))
    B = np.eye(len(A)) - np.linalg.solve(D, A)
    return max(abs(np.linalg.eigvals(B)))


def rho_sor(A, w):
    """Спектральный радиус T = (D + ωL)⁻¹((1 − ω)D − ωU) (матрица перехода метода релаксации)."""
    D = np.diag(np.diag(A))
    L = np.tril(A, -1)
    U = np.triu(A, 1)
    T = np.linalg.solve(D + w * L, (1 - w) * D - w * U)
    return max(abs(np.linalg.eigvals(T)))


def read_history(name):
    with open(RESULTS / f"history-{name}.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    return ([int(r["k"]) for r in rows], [float(r["step_inf"]) for r in rows], [float(r["error_inf"]) for r in rows])


def iterations_needed(rho, x_inf=16.0):
    """Сколько итераций нужно, чтобы шаг ~ rho^k · x_inf стал меньше eps (грубая оценка)."""
    return int(np.ceil(np.log(EPS / x_inf) / np.log(rho))) if rho < 1 else None


def main():
    IMG.mkdir(exist_ok=True)
    A, _ = load_matrix()

    # Спектральные радиусы
    spectral = [("jacobi", float("nan"), rho_jacobi(A))]
    omegas = np.round(np.arange(0.05, 1.96, 0.05), 2)
    for w in omegas:
        spectral.append(("relaxation", float(w), rho_sor(A, w)))
    with open(RESULTS / "spectral.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["method", "omega", "spectral_radius"])
        for m, w, r in spectral:
            wr.writerow([m, w, f"{r:.6f}"])
    rho_j = spectral[0][2]
    print(f"rho(Якоби) = {rho_j:.6f}")
    for w in (0.5, 1.0, 1.5):
        print(f"rho(SOR, w={w}) = {rho_sor(A, w):.6f}")
    w_fine = np.linspace(0.02, 1.98, 197)
    r_fine = [rho_sor(A, w) for w in w_fine]
    w_opt = w_fine[int(np.argmin(r_fine))]
    print(f"оптимальный w ≈ {w_opt:.3f}, rho = {min(r_fine):.6f}")
    print(f"граница сходимости: rho < 1 при w < {w_fine[np.argmax(np.array(r_fine) >= 1)]:.3f}")
    with open(RESULTS / "spectral-summary.txt", "w") as f:
        f.write(f"rho_jacobi={rho_j:.6f}\n")
        for w in (0.5, 1.0, 1.5):
            f.write(f"rho_sor_{w}={rho_sor(A, w):.6f}\n")
        f.write(f"w_opt={w_opt:.3f}\nrho_opt={min(r_fine):.6f}\n")
        f.write(f"w_limit={w_fine[np.argmax(np.array(r_fine) >= 1)]:.3f}\n")

    # 1. История итераций: шаг (критерий остановки) и фактическая ошибка
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for name, label, color in METHODS:
        k, step, err = read_history(name)
        axes[0].plot(k, step, color=color, lw=1.6, label=label)
        axes[1].plot(k, err, color=color, lw=1.6, label=label)
    for ax, title, ylabel in ((axes[0], "Шаг max|xᵏ⁺¹ − xᵏ| (критерий остановки)", "max|xᵏ⁺¹ − xᵏ|"),
                              (axes[1], "Фактическая ошибка max|x − xᵏ|", None)):
        ax.axhline(EPS, color=MUTED, ls="--", lw=1.1, label="ε = 10⁻⁴")
        ax.set_yscale("log")
        ax.set_xlabel("номер итерации k")
        ax.set_title(title)
        if ylabel:
            ax.set_ylabel(ylabel)
        ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(IMG / "convergence-history.png")
    plt.close(fig)

    # 2. Число итераций и спектральный радиус в зависимости от ω (две панели, без двойной оси)
    with open(RESULTS / "iterations-vs-omega.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ok = [(float(r["omega"]), int(r["iterations"])) for r in rows if r["converged"] == "1"]
    slow = [float(r["omega"]) for r in rows if r["converged"] == "0" and r["diverged"] == "0"]
    div = [float(r["omega"]) for r in rows if r["diverged"] == "1"]
    ax.plot([w for w, _ in ok], [i for _, i in ok], "o-", color=BLUE, label="точность достигнута")
    ax.scatter(slow, [1000] * len(slow), marker="x", color=YELLOW, s=34, zorder=3,
               label="не сошёлся за k_max = 1000")
    ax.scatter(div, [1000] * len(div), marker="^", color=ORANGE, s=30, zorder=3, label="расходится")
    for w in (0.5, 1.0, 1.5):
        ax.axvline(w, color=GRID, lw=1)
    ax.set_xlabel("параметр релаксации ω")
    ax.set_ylabel("число итераций")
    ax.set_title("Число итераций метода релаксации")
    ax.set_ylim(0, 1080)
    ax.legend(fontsize=8, loc="lower left")

    ax = axes[1]
    ax.plot(w_fine, r_fine, color=BLUE, label="ρ матрицы перехода релаксации")
    ax.axhline(rho_j, color=YELLOW, ls="--", lw=1.4, label=f"ρ метода Якоби = {rho_j:.4f}".replace(".", ","))
    ax.axhline(1.0, color=MUTED, ls=":", lw=1.2, label="ρ = 1 (граница сходимости)")
    ax.axvline(w_opt, color=ORANGE, ls=":", lw=1.2, label=f"оптимальный ω ≈ {w_opt:.2f}".replace(".", ","))
    ax.set_xlabel("параметр релаксации ω")
    ax.set_ylabel("спектральный радиус ρ")
    ax.set_title("Спектральный радиус")
    ax.set_ylim(0.95, 1.02)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(IMG / "omega-dependence.png")
    plt.close(fig)
    print("Графики сохранены в", IMG)


if __name__ == "__main__":
    main()
