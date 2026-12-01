"""Чаша, линия уровня и градиентный спуск для нормы вектора (u¹, 3u², 1)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


U2_SCALE = 3
LEVEL = 3
MAX_HEIGHT = 5
STEP = 0.21
STEPS = 8
AXIS_LABEL_SIZE = 17
CUT_COLOR = "#00796b"
POINT_COLOR = "#b7471c"


def f(u1, u2):
    return np.hypot(np.hypot(u1, U2_SCALE * u2), 1)


def main():
    theta = np.linspace(0, 2 * np.pi, 241)
    # Полуоси эллипса f(u¹, u²) = LEVEL.
    a = np.sqrt(LEVEL**2 - 1)
    b = a / U2_SCALE
    ellipse_x, ellipse_y = a * np.cos(theta), b * np.sin(theta)

    fig = plt.figure(figsize=(13.5, 6.8), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1.1, 1), wspace=0.14)
    bowl = fig.add_subplot(grid[:, 0], projection="3d", computed_zorder=False)
    section = fig.add_subplot(grid[0, 1])
    descent = fig.add_subplot(grid[1, 1])

    radius = np.linspace(0, np.sqrt(MAX_HEIGHT**2 - 1), 55)[:, None]
    u1 = radius * np.cos(theta)
    u2 = radius * np.sin(theta) / U2_SCALE
    z = f(u1, u2)
    bowl.plot_surface(u1, u2, z, color="#b4d2e3", alpha=0.38, linewidth=0, zorder=1)
    bowl.plot_wireframe(u1, u2, z, rstride=7, cstride=15, color="#47748e",
                        linewidth=0.65, alpha=0.65, zorder=2)
    plane_x, plane_y = np.meshgrid([-1.25 * a, 1.25 * a], [-1.4 * b, 1.4 * b])
    bowl.plot_surface(plane_x, plane_y, np.full_like(plane_x, LEVEL),
                      color=CUT_COLOR, alpha=0.16, shade=False, zorder=3)
    bowl.plot(ellipse_x, ellipse_y, np.full_like(theta, LEVEL),
              color=CUT_COLOR, linewidth=2.7, zorder=4)
    minimum_value = f(0, 0)
    bowl.scatter(0, 0, minimum_value, color="0.2", s=22, zorder=5)
    bowl.text(0.35, -0.15, minimum_value, r"$u^{*}$", ha="left", va="top",
              fontsize=12, zorder=6)
    bowl.set_zlim(minimum_value, MAX_HEIGHT)
    bowl.set_xlabel(r"$u^{1}$", fontsize=AXIS_LABEL_SIZE, labelpad=10)
    bowl.set_ylabel(r"$u^{2}$", fontsize=AXIS_LABEL_SIZE, labelpad=10)
    bowl.xaxis.set_rotate_label(False)
    bowl.yaxis.set_rotate_label(False)
    bowl.set_box_aspect((1.6, 0.85, 1.05))
    bowl.view_init(elev=24, azim=-59)
    bowl.annotate(r"$f(u^{1},u^{2})$", xy=(0.5, 1), xycoords=bowl.zaxis.line,
                  xytext=(0, 10), textcoords="offset points", ha="center",
                  va="bottom", fontsize=AXIS_LABEL_SIZE)
    bowl.set_title(f"а) Горизонтальный срез на высоте {LEVEL}", fontsize=13, y=0.985, pad=0)

    section.set(xlim=(-1.19 * a, 1.19 * a), ylim=(-1.42 * b, 1.58 * b))
    # Увеличиваем область вокруг минимума, чтобы были видны отдельные шаги.
    descent.set(xlim=(-0.56, 0.64), ylim=(-0.22, 0.25))
    for ax in (section, descent):
        ax.set_aspect("equal")
        ax.set_xlabel(r"$u^{1}$", fontsize=AXIS_LABEL_SIZE)
        ax.set_ylabel(r"$u^{2}$", fontsize=AXIS_LABEL_SIZE, rotation=0,
                      ha="right", va="center", labelpad=10)
        ax.axhline(0, color="0.76", linewidth=0.8, zorder=0)
        ax.axvline(0, color="0.76", linewidth=0.8, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)

    section.set_title("б) Два смещения на единицу от минимума", fontsize=13, pad=10)
    section.plot(ellipse_x, ellipse_y, color=CUT_COLOR, linewidth=2.3)
    section.plot(0, 0, "o", color="0.2", markersize=4)
    section.annotate(r"$u^{*}$", (0, 0), xytext=(-8, -8),
                     textcoords="offset points", ha="right", va="top", fontsize=12)
    for px, py, offset in [(1, 0, (8, -11)), (0, 1, (8, 12))]:
        section.annotate("", xy=(px, py), xytext=(0, 0),
                         arrowprops=dict(arrowstyle="-|>", color=POINT_COLOR,
                                         lw=2, shrinkA=0, shrinkB=0))
        value = f"{f(px, py):.2f}".replace(".", ",")
        section.annotate(f"f({px}, {py}) ≈ {value}", (px, py),
                         xytext=offset, textcoords="offset points", color=POINT_COLOR)

    # Градиент равен (u¹, U2_SCALE² * u²) / f(u¹, u²).
    path = np.empty((STEPS + 1, 2))
    path[0] = (0.45, 0.15)
    for k in range(STEPS):
        u1_k, u2_k = path[k]
        gradient = np.array([u1_k, U2_SCALE**2 * u2_k]) / f(u1_k, u2_k)
        path[k + 1] = path[k] - STEP * gradient

    gx, gy = np.meshgrid(np.linspace(*descent.get_xlim(), 350),
                         np.linspace(*descent.get_ylim(), 240))
    descent.contour(gx, gy, f(gx, gy), levels=[1.005, 1.015, 1.035, 1.07, 1.12, 1.19, 1.28],
                    colors="#8eb8bb", linewidths=0.9)
    descent.plot(*path.T, "-o", color=POINT_COLOR, linewidth=1.6, markersize=4)
    descent.plot(0, 0, "o", color="0.2", markersize=4)
    descent.annotate(r"$u^{*}$", (0, 0), xytext=(-6, -8), textcoords="offset points",
                     ha="right", va="center", fontsize=12)
    label_background = dict(facecolor="white", edgecolor="none", pad=1.5)
    descent.annotate("старт", path[0], xytext=(-7, 7), textcoords="offset points",
                     ha="right", va="bottom", color=POINT_COLOR, bbox=label_background)
    descent.annotate(f"шаг {STEPS}", path[-1], xytext=(-6, 6),
                     textcoords="offset points", ha="right", va="bottom",
                     color=POINT_COLOR, bbox=label_background)
    step_label = f"{STEP:g}".replace(".", ",")
    descent.set_title(f"в) Градиентный спуск с шагом {step_label}", fontsize=13, pad=10)

    output = Path(__file__).resolve().parent / "results" / "quadratic_bowl_demo.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()
