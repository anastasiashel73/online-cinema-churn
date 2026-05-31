from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


OUT = Path(__file__).parent / "generated" / "vkr_figures"
OUT.mkdir(parents=True, exist_ok=True)


def cell(ax, x, y, w, h, title, subtitle, color):
    ax.add_patch(
        Rectangle(
            (x, y),
            w,
            h,
            linewidth=1.4,
            edgecolor="#333333",
            facecolor=color,
            zorder=2,
        )
    )
    ax.text(
        x + w / 2,
        y + h * 0.62,
        title,
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
        color="#222222",
        zorder=3,
    )
    ax.text(
        x + w / 2,
        y + h * 0.34,
        subtitle,
        ha="center",
        va="center",
        fontsize=9.2,
        color="#333333",
        linespacing=1.18,
        zorder=3,
    )


def main():
    fig, ax = plt.subplots(figsize=(10.8, 6.8))
    ax.set_xlim(0, 10.8)
    ax.set_ylim(0, 6.8)
    ax.axis("off")

    ax.text(
        5.4,
        6.35,
        "Матрица ошибок бинарной классификации для задачи прогнозирования оттока",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
    )

    x0, y0 = 3.05, 1.45
    w, h = 2.25, 1.55

    ax.text(5.3, 5.25, "Прогноз модели", ha="center", va="center", fontsize=11.5, fontweight="bold")
    ax.text(1.12, 3.0, "Истинный\nкласс", ha="center", va="center", fontsize=11.5, fontweight="bold", rotation=90)

    ax.text(x0 + w / 2, 4.72, "Отток\nŷ = 1", ha="center", va="center", fontsize=10.5, fontweight="bold")
    ax.text(x0 + 1.5 * w, 4.72, "Активный\nŷ = 0", ha="center", va="center", fontsize=10.5, fontweight="bold")

    ax.text(2.35, y0 + 1.5 * h, "Отток\ny = 1", ha="center", va="center", fontsize=10.5, fontweight="bold")
    ax.text(2.35, y0 + h / 2, "Активный\ny = 0", ha="center", va="center", fontsize=10.5, fontweight="bold")

    cell(
        ax,
        x0,
        y0 + h,
        w,
        h,
        "TP",
        "пользователь с оттоком\nкорректно найден",
        "#D9EAD3",
    )
    cell(
        ax,
        x0 + w,
        y0 + h,
        w,
        h,
        "FN",
        "пользователь с оттоком\nне был выявлен",
        "#F4CCCC",
    )
    cell(
        ax,
        x0,
        y0,
        w,
        h,
        "FP",
        "активный пользователь\nошибочно отнесен к риску",
        "#FCE4D6",
    )
    cell(
        ax,
        x0 + w,
        y0,
        w,
        h,
        "TN",
        "активный пользователь\nкорректно распознан",
        "#D9EAF7",
    )

    ax.text(
        5.3,
        0.6,
        "Положительный класс соответствует пользователям с оттоком.",
        ha="center",
        va="center",
        fontsize=9.5,
        color="#444444",
    )

    fig.savefig(OUT / "fig_2_6_confusion_matrix.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(OUT / "fig_2_6_confusion_matrix.png")


if __name__ == "__main__":
    main()
