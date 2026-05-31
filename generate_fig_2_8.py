from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUT = Path(__file__).parent / "generated" / "vkr_figures"
OUT.mkdir(parents=True, exist_ok=True)


def box(ax, x, y, w, h, text, fc, fontsize=9.5, weight="normal"):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.035,rounding_size=0.06",
        linewidth=1.2,
        edgecolor="#333333",
        facecolor=fc,
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=weight,
        color="#222222",
        linespacing=1.18,
        zorder=3,
    )


def arrow(ax, start, end):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=13,
            linewidth=1.25,
            color="#444444",
            connectionstyle="arc3,rad=0.0",
            zorder=1,
        )
    )


def main():
    fig, ax = plt.subplots(figsize=(12.8, 7.0))
    ax.set_xlim(0, 12.8)
    ax.set_ylim(0, 7.0)
    ax.axis("off")

    ax.text(
        6.4,
        6.55,
        "Связь метрик качества с бизнес-задачами удержания пользователей",
        ha="center",
        va="center",
        fontsize=14.2,
        fontweight="bold",
    )

    box(
        ax,
        0.55,
        2.75,
        2.0,
        1.15,
        "Модель\nпрогнозирования\nоттока",
        "#F2F2F2",
        fontsize=10.0,
        weight="bold",
    )

    box(
        ax,
        3.25,
        2.82,
        2.0,
        1.0,
        "Вероятность\nоттока\np̂ᵢ",
        "#D9EAF7",
        fontsize=10.2,
        weight="bold",
    )

    box(
        ax,
        6.0,
        4.95,
        2.15,
        0.86,
        "Recall",
        "#F4CCCC",
        fontsize=11,
        weight="bold",
    )
    box(
        ax,
        8.85,
        4.95,
        2.75,
        0.86,
        "Максимальный охват\nпользователей риска",
        "#FCE4D6",
        fontsize=9.4,
        weight="bold",
    )

    box(
        ax,
        6.0,
        3.58,
        2.15,
        0.86,
        "Precision",
        "#FFF2CC",
        fontsize=11,
        weight="bold",
    )
    box(
        ax,
        8.85,
        3.58,
        2.75,
        0.86,
        "Эффективность бюджета\nкампании удержания",
        "#FFF8DC",
        fontsize=9.4,
        weight="bold",
    )

    box(
        ax,
        6.0,
        2.2,
        2.15,
        0.86,
        "ROC-AUC\nAverage Precision",
        "#E2F0D9",
        fontsize=9.7,
        weight="bold",
    )
    box(
        ax,
        8.85,
        2.2,
        2.75,
        0.86,
        "Сравнение моделей\nи ранжирование риска",
        "#F4FAEF",
        fontsize=9.4,
        weight="bold",
    )

    box(
        ax,
        6.0,
        0.82,
        2.15,
        0.86,
        "LogLoss\nBrier score",
        "#EADCF8",
        fontsize=9.7,
        weight="bold",
    )
    box(
        ax,
        8.85,
        0.82,
        2.75,
        0.86,
        "Контроль качества\nвероятностного прогноза",
        "#F4ECFA",
        fontsize=9.4,
        weight="bold",
    )

    arrow(ax, (2.55, 3.32), (3.25, 3.32))
    for y in [5.38, 4.01, 2.63, 1.25]:
        arrow(ax, (5.25, 3.32), (6.0, y))
    for y in [5.38, 4.01, 2.63, 1.25]:
        arrow(ax, (8.15, y), (8.85, y))

    ax.text(
        6.35,
        0.27,
        "Метрики интерпретируются не изолированно, а через цель применения модели в маркетинговом и продуктовом управлении.",
        ha="center",
        va="center",
        fontsize=9,
        color="#444444",
    )

    fig.savefig(OUT / "fig_2_8_metrics_business_tasks.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(OUT / "fig_2_8_metrics_business_tasks.png")


if __name__ == "__main__":
    main()
