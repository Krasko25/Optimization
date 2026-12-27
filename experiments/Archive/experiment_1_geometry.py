"""Геометрия F = 1/2 sum (a tanh(wx+b) - sin(pi x))².

Запуск из корня проекта: python experiments/experiment_1_geometry.py
Частный случай модели Yun et al. (ICLR 2019, раздел 2, arXiv:1802.03487).
Ширина 1, нулевое выходное смещение и выборка выбраны для эксперимента.
"""
import csv
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

X = np.linspace(-1, 1, 41)
Y = np.sin(np.pi * X)
BOX = np.array([12., 3., 1.6])
OUT = Path(__file__).parent / "results" / "experiment_1_geometry"


def coefficients(w, b):
    """2F = A a² - 2B a + C. Поддерживает сетки параметров."""
    t = np.tanh(np.asarray(w)[..., None] * X + np.asarray(b)[..., None])
    return np.sum(t*t, axis=-1), t @ Y, Y @ Y


def loss(w, b, a):
    A, B, C = coefficients(w, b)
    return (A*a*a - 2*B*a + C)/2


def derivatives(p):
    w, b, a = p
    t = np.tanh(w*X + b)
    u = 1 - t*t
    r = a*t - Y
    z = np.column_stack((X, np.ones_like(X)))
    J = np.column_stack((a*u*X, a*u, t))
    H = J.T @ J
    H[:2, :2] += z.T @ ((-2*a*r*t*u)[:, None]*z)
    H[:2, 2] += z.T @ (r*u)
    H[2, :2] = H[:2, 2]
    return J.T @ r, H


def stationary():
    """Поиск корней градиента методом Ньютона. Полнота поиска не гарантируется."""
    # При w=a=0 градиент равен нулю, так как sum(Y)=0.
    # Определитель блока (w,a) равен -(sech²(b) * X @ Y)² < 0.
    # Вся прямая седловая. В таблицу включаем пять представителей.
    points = [np.array([0., b, 0.]) for b in (-3, -1, 0, 1, 3)]
    for p in np.random.default_rng(42).uniform(-BOX, BOX, (500, 3)):
        for _ in range(60):
            g, H = derivatives(p)
            if np.linalg.norm(g) < 1e-10:
                if np.linalg.norm(p[[0, 2]]) > 1e-5 and all(
                    np.linalg.norm(q-p) > 1e-5 for q in points
                ):
                    points.append(p)
                break
            try:
                p = p - np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.abs(p) <= BOX):
                break
    return points


def classify(e):
    tol = 1e-8 * max(1., abs(e).max())
    if e[0] < -tol and e[-1] > tol:
        return "седло"
    if e[0] > tol:
        return "локальный минимум"
    if e[-1] < -tol:
        return "локальный максимум"
    return "нужен дополнительный анализ"


def surfaces():
    fig = Figure(figsize=(13, 5), layout="constrained")
    w, b = np.meshgrid(*(np.linspace(-v, v, 241) for v in BOX[:2]))
    A, B, C = coefficients(w, b)
    for i, level in enumerate((2.5, 5., 9.), 1):
        ax = fig.add_subplot(1, 3, i, projection="3d")
        D = B*B - A*(C-2*level)
        for sign in (-1, 1):
            a = (B + sign*np.sqrt(np.maximum(D, 0))) / np.where(A > 0, A, np.nan)
            a[(D < 0) | (abs(a) > BOX[2])] = np.nan
            ax.plot_surface(w, b, a, color="#308998", linewidth=0,
                            rstride=2, cstride=2, alpha=.85)
        ax.set(xlabel="w", ylabel="b", zlabel="a", title=f"F = {level:g}",
               xlim=(-12, 12), ylim=(-3, 3), zlim=(-1.6, 1.6))
        ax.view_init(24, -57)
    fig.savefig(OUT / "surfaces.png", dpi=160)


def sections(points):
    fig = Figure(figsize=(13, 4.5), layout="constrained")
    for ax, (i, j, k, fixed) in zip(fig.subplots(1, 3),
                                    [(0, 2, 1, 0.), (0, 1, 2, .8), (1, 2, 0, 5.)]):
        p = [fixed]*3
        p[i], p[j] = np.meshgrid(*(np.linspace(-BOX[h], BOX[h], 301) for h in (i, j)))
        f = loss(*p)
        levels = [2, 2.5, 3, 4, 5, 7, 9, 10, 12, 16, 24, 36, 55, 80, 120]
        ax.contourf(p[i], p[j], f, levels, cmap="viridis_r", extend="both")
        lines = ax.contour(p[i], p[j], f, levels, colors="white", linewidths=.7)
        ax.clabel(lines, fontsize=8, fmt="%g")
        for q in points:
            if abs(q[k]-fixed) < 1e-6:
                ax.scatter(q[i], q[j], c="crimson", edgecolors="white", zorder=5)
        ax.set(xlabel="wba"[i], ylabel="wba"[j], title=f"{'wba'[k]} = {fixed:g}")
    fig.suptitle("Линии уровня F   ·   Красные точки — стационарные точки полной функции")
    fig.savefig(OUT / "sections.png", dpi=160)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    points = stationary()
    with (OUT / "stationary.csv").open("w", newline="", encoding="utf-8-sig") as file:
        table = csv.writer(file)
        table.writerow(["w", "b", "a", "F", "norm_grad", "lambda1", "lambda2", "lambda3", "тип"])
        for p in points:
            g, H = derivatives(p)
            e = np.linalg.eigvalsh(H)
            table.writerow([*p, loss(*p), np.linalg.norm(g), *e, classify(e)])
            print(p, e, classify(e))
    # Нечётность tanh и замена x -> -x на симметричной выборке.
    sample = np.random.default_rng(17).uniform(-BOX, BOX, (1000, 3))
    report = ["Седловая прямая (0,b,0). В CSV приведены пять её точек.",
              "Максимальное |F(p)-F(Tp)| по 1000 точкам:"]
    for signs in [(-1, -1, -1), (1, -1, 1), (-1, 1, -1)]:
        error = abs(loss(*sample.T) - loss(*(sample*signs).T)).max()
        report.append(f"Знаки (w,b,a) {signs}   {error:.3e}")
        assert error < 1e-10
    (OUT / "symmetry.txt").write_text("\n".join(report), encoding="utf-8")
    surfaces()
    sections(points)


if __name__ == "__main__":
    main()
