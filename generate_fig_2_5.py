from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUT = Path(__file__).parent / "generated" / "vkr_figures"
OUT.mkdir(parents=True, exist_ok=True)


def box(ax, x, y, w, h, text, fc, fontsize=9.0, weight="normal", lw=1.15):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.035,rounding_size=0.055",
        linewidth=lw,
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
        linespacing=1.16,
        zorder=3,
    )


def arrow(ax, start, end, rad=0.0, lw=1.2):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=lw,
            color="#444444",
            connectionstyle=f"arc3,rad={rad}",
            zorder=1,
        )
    )


def main():
    fig, ax = plt.subplots(figsize=(8.4, 11.8))
    ax.set_xlim(0, 8.4)
    ax.set_ylim(0, 11.8)
    ax.axis("off")

    ax.text(
        4.2,
        11.35,
        "Обобщенная схема гибридной архитектуры прогнозирования оттока пользователей",
        ha="center",
        va="center",
        fontsize=13.2,
        fontweight="bold",
    )

    box(
        ax,
        2.25,
        10.05,
        3.9,
        0.78,
        "Исходные данные онлайн-кинотеатра\nusers, watch_history, search_logs,\nrecommendation_logs, reviews",
        "#F2F2F2",
        fontsize=8.3,
        weight="bold",
    )

    box(
        ax,
        0.65,
        8.55,
        3.0,
        0.9,
        "Табличное представление\nxᵢᵗᵃᵇ ∈ Rᵖ\nпрофиль и агрегаты поведения",
        "#D9EAF7",
        fontsize=8.5,
        weight="bold",
    )
    box(
        ax,
        4.75,
        8.55,
        3.0,
        0.9,
        "Последовательное представление\nXᵢˢᵉᵠ = (eᵢ₁, ..., eᵢT)\nистория событий",
        "#FFF2CC",
        fontsize=8.5,
        weight="bold",
    )

    box(
        ax,
        0.8,
        7.15,
        2.7,
        0.78,
        "Табличный блок\nMLP / boosting\nzᵢᵗᵃᵇ = gₜₐᵦ(xᵢᵗᵃᵇ)",
        "#EAF3FB",
        fontsize=8.2,
        weight="bold",
    )
    box(
        ax,
        4.9,
        7.15,
        2.7,
        0.78,
        "Последовательный блок\nBiLSTM / Transformer\nzᵢˢᵉᵠ = gₛₑq(Xᵢˢᵉᵠ)",
        "#FFF8DC",
        fontsize=8.2,
        weight="bold",
    )

    box(
        ax,
        1.15,
        6.05,
        2.0,
        0.55,
        "zᵢᵗᵃᵇ",
        "#EAF3FB",
        fontsize=10,
        weight="bold",
    )
    box(
        ax,
        5.25,
        6.05,
        2.0,
        0.55,
        "zᵢˢᵉᵠ",
        "#FFF8DC",
        fontsize=10,
        weight="bold",
    )

    box(
        ax,
        2.35,
        4.8,
        3.7,
        0.86,
        "Объединение представлений\nhᵢ = [zᵢᵗᵃᵇ; zᵢˢᵉᵠ]",
        "#E2F0D9",
        fontsize=9.0,
        weight="bold",
    )

    box(
        ax,
        2.55,
        3.45,
        3.3,
        0.82,
        "Итоговый классификатор\nc(hᵢ)",
        "#FCE4D6",
        fontsize=9.2,
        weight="bold",
    )

    box(
        ax,
        2.65,
        2.15,
        3.1,
        0.78,
        "Вероятность оттока\np̂ᵢ = P(yᵢ = 1 | xᵢᵗᵃᵇ, Xᵢˢᵉᵠ)",
        "#F4CCCC",
        fontsize=8.7,
        weight="bold",
    )

    box(
        ax,
        2.85,
        0.95,
        2.7,
        0.68,
        "Решение по порогу τ\np̂ᵢ ≥ τ → риск оттока",
        "#F7F7F7",
        fontsize=8.7,
        weight="bold",
    )

    arrow(ax, (4.2, 10.05), (2.15, 9.45), rad=0.05)
    arrow(ax, (4.2, 10.05), (6.25, 9.45), rad=-0.05)

    arrow(ax, (2.15, 8.55), (2.15, 7.93))
    arrow(ax, (6.25, 8.55), (6.25, 7.93))

    arrow(ax, (2.15, 7.15), (2.15, 6.6))
    arrow(ax, (6.25, 7.15), (6.25, 6.6))

    arrow(ax, (2.15, 6.05), (3.45, 5.66), rad=-0.05)
    arrow(ax, (6.25, 6.05), (4.95, 5.66), rad=0.05)

    arrow(ax, (4.2, 4.8), (4.2, 4.27))
    arrow(ax, (4.2, 3.45), (4.2, 2.93))
    arrow(ax, (4.2, 2.15), (4.2, 1.63))

    ax.text(
        4.2,
        0.33,
        "Гибридная архитектура объединяет устойчивые агрегированные признаки и динамику последних пользовательских событий.",
        ha="center",
        va="center",
        fontsize=8.4,
        color="#444444",
    )

    fig.savefig(OUT / "fig_2_5_hybrid_architecture_vertical.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(OUT / "fig_2_5_hybrid_architecture_vertical.png")


if __name__ == "__main__":
    main()
