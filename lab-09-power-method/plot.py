"""Графики и спектральный анализ к лабораторной работе 9.

Если есть build/matrix.bin (его пишет программа), вычисляет с помощью numpy точные
собственные значения и коэффициенты разложения u^0 = (1, 0, ..., 0) по собственным
векторам и сохраняет их в results/eigen-summary.csv; иначе использует сохранённый файл.
Строит графики погрешности обеих формул в зависимости от номера итерации.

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


def eigen_summary():
    path = HERE / "build" / "matrix.bin"
    out = RESULTS / "eigen-summary.csv"
    if path.exists():
        n = int(np.fromfile(path, dtype=np.uint64, count=1)[0])
        A = np.fromfile(path, dtype=np.float64, offset=8).reshape(n, n)
        w, V = np.linalg.eigh(A)  # по возрастанию
        order = np.argsort(-np.abs(w))
        w, V = w[order], V[:, order]  # |lambda_1| >= |lambda_2| >= ...
        alpha = V[0, :]  # u^0 = e_1 => alpha_j = (x_j, e_1)
        x1 = V[:, 0] / V[np.argmax(np.abs(V[:, 0])), 0]  # x_1, нормированный в максимум-норме
        with open(out, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["j", "lambda", "alpha", "x1_component"])
            for j in range(10):
                wr.writerow([j + 1, f"{w[j]:.12e}", f"{alpha[j]:.6e}", f"{x1[j]:.12f}"])
            wr.writerow(["n", f"{w[-1]:.12e}", f"{alpha[-1]:.6e}", ""])
    with open(out, newline="") as f:
        return list(csv.DictReader(f))


def history(name):
    with open(RESULTS / f"history-{name}.csv", newline="") as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def main():
    IMG.mkdir(exist_ok=True)
    ev = eigen_summary()
    lam1, lam2 = float(ev[0]["lambda"]), float(ev[1]["lambda"])
    q = abs(lam2 / lam1)
    print(f"lambda_1 = {lam1:.10f}, lambda_2 = {lam2:.10f}, q = |lambda_2/lambda_1| = {q:.6f}")
    print(f"alpha_1 = {float(ev[0]['alpha']):.3e}, alpha_2 = {float(ev[1]['alpha']):.3e}")

    hm, he = history("max"), history("euclid")
    k = np.array([r["k"] for r in hm])
    err_m = np.array([abs(r["lambda"] - lam1) for r in hm])
    err_e = np.array([abs(r["lambda"] - lam1) for r in he])
    floor = 1e-15 * lam1  # нижняя граница для лог-шкалы (ниже уровня ошибок округления)

    with open(RESULTS / "errors.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["k", "lambda_max_norm", "err_max_norm", "lambda_euclid", "err_euclid"])
        for kk in (0, 10, 49, 50, 100, 200, 500, 1000, 1500, 2000, 2500, 3000, 4000, 5000, 7000, 10000):
            if kk < len(hm):
                wr.writerow([kk, f"{hm[kk]['lambda']:.10f}", f"{err_m[kk]:.3e}", f"{he[kk]['lambda']:.10f}",
                             f"{err_e[kk]:.3e}"])

    # 1. Погрешность |lambda^(k) - lambda_1| для обеих формул
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.plot(k, np.maximum(err_m, floor), color=BLUE, lw=1.6, label="максимум-норма: λ ≈ vᵢᵏ⁺¹·sign(uᵢᵏ)")
    ax.plot(k, np.maximum(err_e, floor), color=ORANGE, lw=1.6, label="евклидова норма: λ ≈ (vᵏ⁺¹, uᵏ)")
    # Опорные прямые C·q^k и C·q^{2k}, проведённые через точки на асимптотическом участке
    k0 = 3000
    km = np.arange(2000, 8001)
    ax.plot(km, err_m[k0] * q ** (km - k0), color=MUTED, ls="--", lw=1.1, label="∼ (λ₂/λ₁)ᵏ")
    ke = np.arange(2000, 4600)
    ax.plot(ke, err_e[k0] * q ** (2 * (ke - k0)), color=MUTED, ls=":", lw=1.4, label="∼ (λ₂/λ₁)²ᵏ")
    ax.axhline(lam1 - lam2, color=AQUA, ls="-.", lw=1.1, label=f"λ₁ − λ₂ = {lam1 - lam2:.0f}")
    ax.axvline(50, color=MUTED, ls=":", lw=1.0)
    ax.text(90, 1e-1, "k = 50", color=MUTED, fontsize=8)
    ax.set_yscale("log")
    ax.set_xlabel("номер итерации k")
    ax.set_ylabel("|λ⁽ᵏ⁾ − λ₁|")
    ax.set_title("Погрешность приближения λ₁")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(IMG / "lambda-error.png")
    plt.close(fig)

    # 2. Норма невязки ||v^{k+1} − λ u^k||_2 (относительно λ, чтобы нормировки были сравнимы)
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.plot(k, [r["res_2"] / lam1 for r in hm], color=BLUE, lw=1.4, label="максимум-норма (u нормирован по max)")
    ax.plot(k, [r["res_2"] / lam1 for r in he], color=ORANGE, lw=1.4, label="евклидова норма (||u||₂ = 1)")
    ax.set_yscale("log")
    ax.set_xlabel("номер итерации k")
    ax.set_ylabel("‖vᵏ⁺¹ − λuᵏ‖₂ / λ₁")
    ax.set_title("Невязка собственной пары")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(IMG / "residual.png")
    plt.close(fig)
    print("Графики сохранены в", IMG)


if __name__ == "__main__":
    main()
