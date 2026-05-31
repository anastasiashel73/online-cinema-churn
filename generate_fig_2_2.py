from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUT = Path(__file__).parent / "generated" / "vkr_figures"
OUT.mkdir(parents=True, exist_ok=True)


def add_box(ax, x, y, w, h, text, fc, fontsize=10, weight="normal", lw=1.2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.035,rounding_size=0.04",
        linewidth=lw,
        edgecolor="#333333",
        facecolor=fc,
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center",
        fontsize=fontsize,
        fontweight=weight,
        color="#222222",
        linespacing=1.18,
        zorder=3,
    )
    return patch


def add_arrow(ax, start, end, label=None, label_xy=None, rad=0.0):
    arrow = FancyArrowPatch(
        start, end,
        arrowstyle="-|>",
        mutation_scale=14,
        linewidth=1.35,
        color="#444444",
        connectionstyle=f"arc3,rad={rad}",
        zorder=1,
    )
    ax.add_patch(arrow)
    if label and label_xy:
        ax.text(
            label_xy[0], label_xy[1], label,
            ha="center", va="center",
            fontsize=8.5,
            color="#333333",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.95, pad=1.5),
            zorder=4,
        )


def main():
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")

    ax.text(
        8, 8.55,
        "Представление пользователя в виде табличных признаков и последовательности событий",
        ha="center", va="center",
        fontsize=15,
        fontweight="bold",
    )

    add_box(ax, 0.45, 4.15, 1.7, 1.15, "Пользователь\n$i$", "#F2F2F2", fontsize=11, weight="bold")

    add_box(
        ax, 3.0, 6.25, 4.0, 1.05,
        "Табличное представление\n$x_i^{tab} \\in \\mathbb{R}^{p}$",
        "#D9EAF7", fontsize=11, weight="bold",
    )

    add_box(ax, 2.8, 5.05, 1.8, 0.75, "Профиль\nвозраст, тариф,\nустройство", "#EFF6FC", fontsize=8.5)
    add_box(ax, 4.9, 5.05, 1.8, 0.75, "Агрегаты\nпросмотров", "#EFF6FC", fontsize=8.5)
    add_box(ax, 2.8, 4.05, 1.8, 0.75, "Агрегаты\nпоиска", "#EFF6FC", fontsize=8.5)
    add_box(ax, 4.9, 4.05, 1.8, 0.75, "Агрегаты\nрекомендаций", "#EFF6FC", fontsize=8.5)

    add_box(
        ax, 3.0, 1.95, 4.0, 1.05,
        "Последовательное представление\n$X_i^{seq}=(e_{i1},\\ldots,e_{iT})$",
        "#FFF2CC", fontsize=10.5, weight="bold",
    )

    event_y = 0.95
    event_w = 0.8
    events = [
        (2.65, "$e_{i1}$\nсобытие 1"),
        (3.75, "$e_{i2}$\nсобытие 2"),
        (4.85, "$\\ldots$"),
        (5.95, "$e_{iT}$\nпоследнее\nсобытие"),
    ]
    for x, label in events:
        add_box(ax, x, event_y, event_w, 0.58, label, "#FFF8DC", fontsize=7.4)
    for (x1, _), (x2, _) in zip(events[:-1], events[1:]):
        add_arrow(ax, (x1 + event_w, event_y + 0.29), (x2, event_y + 0.29))

    add_box(
        ax, 8.05, 2.1, 2.8, 1.05,
        "Кодирование\nпоследовательности\n$g_\\varphi(X_i^{seq})$",
        "#E2F0D9", fontsize=10.5, weight="bold",
    )
    add_box(
        ax, 11.45, 2.15, 2.1, 0.95,
        "Вектор поведения\n$z_i \\in \\mathbb{R}^{r}$",
        "#E2F0D9", fontsize=10,
    )

    add_box(
        ax, 8.95, 5.25, 3.35, 1.2,
        "Объединенное представление\n$h_i=[x_i^{tab}; z_i]$",
        "#FCE4D6", fontsize=11, weight="bold",
    )
    add_box(
        ax, 13.45, 5.35, 2.15, 1.0,
        "Прогноз оттока\n$\\hat{p}_i$",
        "#F4CCCC", fontsize=11.5, weight="bold",
    )

    add_arrow(ax, (2.15, 4.9), (3.0, 6.65), label="профиль\nи агрегаты", label_xy=(2.55, 5.78), rad=0.04)
    add_arrow(ax, (2.15, 4.45), (3.0, 2.45), label="история\nсобытий", label_xy=(2.45, 3.45), rad=-0.04)

    add_arrow(ax, (7.0, 6.78), (8.95, 5.98), label="$x_i^{tab}$", label_xy=(7.95, 6.55))
    add_arrow(ax, (7.0, 2.47), (8.05, 2.62), label="$X_i^{seq}$", label_xy=(7.55, 2.85))
    add_arrow(ax, (10.85, 2.62), (11.45, 2.62), label="$z_i$", label_xy=(11.15, 2.95))
    add_arrow(ax, (12.5, 3.1), (10.75, 5.25), label="$z_i$", label_xy=(11.85, 4.35), rad=-0.04)
    add_arrow(ax, (12.3, 5.85), (13.45, 5.85), label="$f_\\theta(h_i)$", label_xy=(12.85, 6.15))

    ax.text(
        8, 0.22,
        "Каждое событие $e_{it}$ описывается набором признаков: тип события, длительность, прогресс просмотра, "
        "клик по рекомендации, временной разрыв и календарные признаки.",
        ha="center",
        va="center",
        fontsize=9,
        color="#444444",
    )

    fig.savefig(OUT / "fig_2_2_tabular_sequence_representation.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(OUT / "fig_2_2_tabular_sequence_representation.png")


if __name__ == "__main__":
    main()
