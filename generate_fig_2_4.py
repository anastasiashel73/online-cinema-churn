from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUT = Path(__file__).parent / "generated" / "vkr_figures"
OUT.mkdir(parents=True, exist_ok=True)


def box(ax, x, y, w, h, text, fc, fontsize=10, weight="normal", lw=1.2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.035,rounding_size=0.06",
        linewidth=lw,
        edgecolor="#333333",
        facecolor=fc,
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=weight,
        color="#222222",
        linespacing=1.18,
        zorder=3,
    )


def arrow(ax, start, end, rad=0.0, lw=1.25):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=13,
            linewidth=lw,
            color="#444444",
            connectionstyle=f"arc3,rad={rad}",
            zorder=1,
        )
    )


def main():
    fig, ax = plt.subplots(figsize=(12.5, 7.2))
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    ax.text(
        6.25,
        6.75,
        "Применение механизма внимания к последовательности событий пользователя",
        ha="center",
        va="center",
        fontsize=14.5,
        fontweight="bold",
    )

    box(
        ax,
        0.45,
        3.05,
        1.45,
        0.95,
        "Входная\nпоследовательность\nXᵢˢᵉᵠ",
        "#F2F2F2",
        fontsize=8.8,
        weight="bold",
    )

    event_x = [2.45, 3.65, 4.85, 6.05]
    event_labels = [
        "eᵢ₁\nпросмотр",
        "eᵢ₂\nпоиск",
        "...",
        "eᵢT\nпоследнее\nсобытие",
    ]
    for x, label in zip(event_x, event_labels):
        box(ax, x, 3.2, 0.85, 0.68, label, "#FFF2CC", fontsize=8.0, weight="bold")

    for x1, x2 in zip(event_x[:-1], event_x[1:]):
        arrow(ax, (x1 + 0.85, 3.54), (x2, 3.54), lw=1.05)

    arrow(ax, (1.9, 3.52), (2.45, 3.52), lw=1.05)

    box(
        ax,
        7.55,
        3.0,
        1.85,
        1.1,
        "Блок\nself-attention",
        "#D9EAF7",
        fontsize=10.0,
        weight="bold",
    )

    for x in event_x:
        arrow(ax, (x + 0.42, 3.88), (7.55, 3.85), rad=0.06, lw=1.05)

    box(
        ax,
        10.25,
        3.03,
        1.55,
        1.05,
        "Итоговый\nвектор\nzᵢ",
        "#E2F0D9",
        fontsize=10.0,
        weight="bold",
    )
    arrow(ax, (9.4, 3.55), (10.25, 3.55))

    box(
        ax,
        7.15,
        1.35,
        2.7,
        0.72,
        "Веса внимания: αᵢ₁, αᵢ₂, ..., αᵢT",
        "#FCE4D6",
        fontsize=9.4,
        weight="bold",
    )
    arrow(ax, (8.48, 3.0), (8.48, 2.07), lw=1.05)

    ax.text(
        8.5,
        2.45,
        "оценка значимости\nкаждого события",
        ha="center",
        va="center",
        fontsize=8.6,
        color="#444444",
        linespacing=1.15,
    )

    box(
        ax,
        4.0,
        0.65,
        4.45,
        0.55,
        "Модель выделяет события, наиболее важные для прогноза риска оттока",
        "#F7F7F7",
        fontsize=8.9,
    )

    for idx, x in enumerate(event_x):
        y0 = 3.2
        y1 = 2.07
        weight_label = ["αᵢ₁", "αᵢ₂", "", "αᵢT"][idx]
        arrow(ax, (x + 0.42, y0), (8.25 + 0.16 * idx, y1), rad=-0.15, lw=0.95)
        if weight_label:
            ax.text(
                (x + 0.42 + 8.25 + 0.16 * idx) / 2,
                2.55,
                weight_label,
                ha="center",
                va="center",
                fontsize=8.4,
                color="#333333",
            )

    fig.savefig(OUT / "fig_2_4_attention_sequence.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(OUT / "fig_2_4_attention_sequence.png")


if __name__ == "__main__":
    main()
