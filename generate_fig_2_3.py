from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUT = Path(__file__).parent / "generated" / "vkr_figures"
OUT.mkdir(parents=True, exist_ok=True)


def box(ax, x, y, w, h, text, fc, fontsize=10, weight="normal"):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.035,rounding_size=0.05",
        linewidth=1.2,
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


def arrow(ax, start, end):
    ax.add_patch(
        FancyArrowPatch(
            start, end,
            arrowstyle="-|>",
            mutation_scale=13,
            linewidth=1.25,
            color="#444444",
            connectionstyle="arc3,rad=0.0",
            zorder=1,
        )
    )


def main():
    fig, ax = plt.subplots(figsize=(11.5, 8))
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 8)
    ax.axis("off")

    ax.text(
        5.75, 7.55,
        "Группы архитектур моделей прогнозирования оттока пользователей",
        ha="center", va="center",
        fontsize=15,
        fontweight="bold",
    )

    box(ax, 0.65, 3.25, 2.1, 1.1, "Исходные данные\nонлайн-кинотеатра", "#F2F2F2", fontsize=10.5, weight="bold")

    box(ax, 3.55, 5.25, 2.65, 1.0, "Табличные признаки\nпрофиль и агрегаты\nповедения", "#D9EAF7", fontsize=9.5, weight="bold")
    box(ax, 3.55, 1.85, 2.65, 1.0, "Последовательность\nсобытий\nпросмотры, поиск,\nрекомендации, отзывы", "#FFF2CC", fontsize=9.2, weight="bold")

    box(ax, 7.0, 5.25, 2.8, 1.0, "Модели для\nтабличных данных", "#D9EAF7", fontsize=10.5, weight="bold")
    box(ax, 7.05, 4.62, 0.78, 0.43, "LightGBM", "#EFF6FC", fontsize=7.8)
    box(ax, 8.0, 4.62, 0.78, 0.43, "CatBoost", "#EFF6FC", fontsize=7.8)
    box(ax, 8.95, 4.62, 0.58, 0.43, "MLP", "#EFF6FC", fontsize=7.8)

    box(ax, 7.0, 1.85, 2.8, 1.0, "Модели для\nпоследовательностей", "#FFF2CC", fontsize=10.2, weight="bold")
    box(ax, 7.35, 1.22, 0.9, 0.43, "BiLSTM", "#FFF8DC", fontsize=7.8)
    box(ax, 8.55, 1.22, 1.05, 0.43, "Transformer", "#FFF8DC", fontsize=7.5)

    box(ax, 7.0, 3.35, 2.8, 1.0, "Гибридные\nархитектуры", "#E2F0D9", fontsize=10.5, weight="bold")
    box(ax, 6.85, 2.78, 0.95, 0.4, "MLP+\nBiLSTM", "#F4FAEF", fontsize=7.2)
    box(ax, 7.95, 2.78, 1.05, 0.4, "MLP+\nTransformer", "#F4FAEF", fontsize=6.8)
    box(ax, 9.15, 2.78, 1.0, 0.4, "Embedding+\nboosting", "#F4FAEF", fontsize=6.8)

    arrow(ax, (2.75, 3.95), (3.55, 5.75))
    arrow(ax, (2.75, 3.55), (3.55, 2.35))

    arrow(ax, (6.2, 5.75), (7.0, 5.75))
    arrow(ax, (6.2, 2.35), (7.0, 2.35))

    arrow(ax, (6.2, 5.25), (7.0, 3.95))
    arrow(ax, (6.2, 2.85), (7.0, 3.75))

    ax.text(
        5.75, 0.45,
        "Окончательный выбор архитектуры выполняется по результатам экспериментального сравнения моделей.",
        ha="center", va="center",
        fontsize=9,
        color="#444444",
    )

    fig.savefig(OUT / "fig_2_3_architecture_groups.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(OUT / "fig_2_3_architecture_groups.png")


if __name__ == "__main__":
    main()
