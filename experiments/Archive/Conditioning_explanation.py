"""Чаша, линия уровня и градиентный спуск для формы f(u) = ½uᵀAu."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

A = np.array([[5.5, -4.5],
              [-4.5, 5.5]])
LEVEL = 5
STEP = 0.18
STEPS = 8
AXIS_LABEL_SIZE = 22
POINT_LABEL_SIZE = 17
MINIMUM_LABEL_SIZE = 16
MINIMUM_LABEL = r"$𝑢_{\ast}$"
CUT_COLOR = "#00796b"
DESCENT_COLOR = "C0"


def f(u):
    return 0.5 * np.einsum("...i,ij,...j->...", u, A, u)


@plt.rc_context({
    "mathtext.fontset": "custom",
    "mathtext.default": "it",
    "mathtext.rm": "Cambria Math",
    "mathtext.it": "Cambria Math",
    "mathtext.fallback": None,
})
def main():
    font_manager.findfont("Cambria Math", fallback_to_default=False)
    theta = np.linspace(0, 2 * np.pi, 241)
    # В каждом направлении находим расстояние от минимума до линии уровня.
    directions = np.column_stack((np.cos(theta), np.sin(theta)))
    radius = np.sqrt(LEVEL / f(directions))
    ellipse = radius[:, None] * directions
    ellipse_x, ellipse_y = ellipse.T
    a, b = np.max(np.abs(ellipse), axis=0)

    fig = plt.figure(figsize=(11.8, 6.1), layout="constrained")
    # Верхний ряд оставляем пустым для отступа под формулой.
    grid = fig.add_gridspec(3, 2, height_ratios=(0.065, 1, 0.06), wspace=0.02, hspace=0.02)
    bowl = fig.add_subplot(grid[1, 0], projection="3d", computed_zorder=False)
    descent = fig.add_subplot(grid[1, 1])
    left_column = rf"\genfrac{{}}{{}}{{0}}{{}}{{{A[0, 0]:g}}}{{{A[1, 0]:g}}}"
    right_column = rf"\genfrac{{}}{{}}{{0}}{{}}{{{A[0, 1]:g}}}{{{A[1, 1]:g}}}"
    # Cambria Math хранит курсивные математические буквы в отдельных символах Unicode.
    fig.suptitle(rf"$𝑓(𝑢)=\frac{{1}}{{2}}𝑢^{{𝑇}} 𝐴 𝑢,\qquad "
                 rf"𝐴=\left({left_column}\quad{right_column}\right)$",
                 fontsize=27)

    # Строим чашу до высоты 2 * LEVEL и пересекаем её плоскостью.
    scale = np.linspace(0, np.sqrt(2), 55)[:, None]
    u1 = scale * ellipse_x
    u2 = scale * ellipse_y
    z = f(np.stack((u1, u2), axis=-1))
    bowl.plot_surface(u1, u2, z, rcount=u1.shape[0], ccount=u1.shape[1],
                      color="#b4d2e3", alpha=0.38, linewidth=0, zorder=1)
    for height in (LEVEL / 5, LEVEL / 2, 1.5 * LEVEL, 2 * LEVEL):
        scale = np.sqrt(height / LEVEL)
        bowl.plot(scale * ellipse_x, scale * ellipse_y, np.full_like(theta, height),
                  color="#47748e", linewidth=0.65, alpha=0.65, zorder=2)
    plane_x, plane_y = np.meshgrid([-1.25 * a, 1.25 * a], [-1.4 * b, 1.4 * b])
    bowl.plot_surface(plane_x, plane_y, np.full_like(plane_x, LEVEL),
                      color=CUT_COLOR, alpha=0.22, shade=False, zorder=3)
    bowl.plot(ellipse_x, ellipse_y, np.full_like(theta, LEVEL),
              color=CUT_COLOR, linewidth=2.7, zorder=4)
    bowl.scatter(0, 0, 0, color="0.2", s=22, zorder=5)
    bowl.text(0.35, -0.15, 0, MINIMUM_LABEL, ha="left", va="top",
              fontsize=MINIMUM_LABEL_SIZE, zorder=6)
    bowl.set_zlim(0, 2 * LEVEL)
    bowl.grid(True)
    u2_ticks = [-2, 0, 2]
    bowl.set_yticks(u2_ticks, labels=["", "", ""])
    bowl.set_xlabel(r"$𝑢₁$", fontsize=AXIS_LABEL_SIZE, labelpad=10)
    bowl.xaxis.set_rotate_label(False)
    bowl.set_box_aspect((1.6, 0.85, 1.25), zoom=1.18)
    bowl.view_init(elev=24, azim=-81)
    # Выравниваем подписи по делениям после проекции оси на плоскость рисунка.
    for value, tick in zip(u2_ticks, bowl.yaxis.get_major_ticks()):
        label = bowl.annotate(str(value).replace("-", "−"), xy=(0.5, 0.5),
                              xycoords=tick.tick1line, xytext=(13, 0),
                              textcoords="offset points", ha="center", va="center")
        label.set_in_layout(False)
    u2_label = bowl.annotate(r"$𝑢₂$", xy=(0.5, 0.5), xycoords=bowl.yaxis.line,
                             xytext=(29, 0), textcoords="offset points", ha="left",
                             va="center", fontsize=AXIS_LABEL_SIZE)
    u2_label.set_in_layout(False)
    bowl.annotate(r"$𝑓(𝑢)$", xy=(0.5, 1), xycoords=bowl.zaxis.line,
                  xytext=(0, 10), textcoords="offset points", ha="center",
                  va="bottom", fontsize=AXIS_LABEL_SIZE)

    contour_levels = [0.5, 1, 2, 3.5, LEVEL, 7, 9]
    outer_scale = np.sqrt(max(contour_levels) / LEVEL)
    x_limit, y_limit = 1.08 * outer_scale * np.array([a, b])
    descent.set(xlim=(-x_limit, x_limit), ylim=(-y_limit, y_limit), aspect="equal")
    descent.set_xlabel(r"$𝑢₁$", fontsize=AXIS_LABEL_SIZE)
    descent.set_ylabel(r"$𝑢₂$", fontsize=AXIS_LABEL_SIZE, rotation=0,
                       ha="right", va="center", labelpad=10)
    descent.axhline(0, color="0.76", linewidth=0.8, zorder=0)
    descent.axvline(0, color="0.76", linewidth=0.8, zorder=0)
    descent.spines[["top", "right"]].set_visible(False)

    path = np.empty((STEPS + 1, 2))
    path[0] = (2.6, 1.3)
    for k in range(STEPS):
        path[k + 1] = path[k] - STEP * (A @ path[k])

    gx, gy = np.meshgrid(np.linspace(-x_limit, x_limit, 350),
                         np.linspace(-y_limit, y_limit, 350))
    descent.contour(gx, gy, f(np.stack((gx, gy), axis=-1)), levels=contour_levels,
                    colors="#8eb8bb", linewidths=0.9)
    descent.plot(*path.T, "-o", color=DESCENT_COLOR, linewidth=1.6, markersize=4)
    descent.plot(0, 0, "o", color="0.2", markersize=4)
    label_background = dict(facecolor="white", edgecolor="none", pad=1.5)
    descent.annotate(MINIMUM_LABEL, (0, 0), xytext=(-6, -3), textcoords="offset points",
                     ha="right", va="center", fontsize=MINIMUM_LABEL_SIZE, bbox=label_background)
    descent.annotate(r"$𝑢^{0}$", path[0], xytext=(0, -8), textcoords="offset points",
                     ha="right", va="top", fontsize=POINT_LABEL_SIZE, bbox=label_background)

    captions = (f"а) Горизонтальный срез на высоте {LEVEL}", "б) Градиентный спуск")
    for column, caption in enumerate(captions):
        caption_ax = fig.add_subplot(grid[2, column])
        caption_ax.set_axis_off()
        caption_ax.text(0.5, 0.35, caption, transform=caption_ax.transAxes,
                        ha="center", va="baseline", fontsize=18, fontfamily="Times New Roman")

    output = Path(__file__).resolve().parent / "results" / "conditioning_explanation.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()

