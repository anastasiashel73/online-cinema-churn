from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT = Path(__file__).parent / "generated" / "vkr_figures"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.8))
    fig.suptitle(
        "Сравнение ROC-кривой и Precision-Recall-кривой при оценке модели оттока",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    fpr = np.linspace(0, 1, 200)
    tpr = 1 - (1 - fpr) ** 3.2

    recall = np.linspace(0, 1, 200)
    precision = 0.92 - 0.48 * recall ** 1.55 + 0.04 * np.sin(2.5 * np.pi * recall)
    precision = np.clip(precision, 0.28, 0.96)

    ax = axes[0]
    ax.plot(fpr, tpr, color="#2F75B5", linewidth=2.6, label="ROC-кривая")
    ax.plot([0, 1], [0, 1], color="#888888", linestyle="--", linewidth=1.4, label="случайная модель")
    ax.fill_between(fpr, tpr, fpr, color="#D9EAF7", alpha=0.9)
    ax.set_title("ROC-кривая", fontsize=12, fontweight="bold")
    ax.set_xlabel("FPR: доля ложноположительных срабатываний", fontsize=9.5)
    ax.set_ylabel("TPR: полнота положительного класса", fontsize=9.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, color="#E6E6E6", linewidth=0.8)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax.text(
        0.62,
        0.18,
        "ROC-AUC\nоценивает общую\nранжирующую способность",
        ha="center",
        va="center",
        fontsize=8.6,
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.35", fc="#FFFFFF", ec="#BBBBBB"),
    )

    ax = axes[1]
    ax.plot(recall, precision, color="#70AD47", linewidth=2.6, label="PR-кривая")
    ax.axhline(0.21, color="#888888", linestyle="--", linewidth=1.4, label="доля оттока в выборке")
    ax.fill_between(recall, precision, 0.21, where=precision >= 0.21, color="#E2F0D9", alpha=0.9)
    ax.set_title("Precision-Recall-кривая", fontsize=12, fontweight="bold")
    ax.set_xlabel("Recall: доля найденных пользователей с оттоком", fontsize=9.5)
    ax.set_ylabel("Precision: точность отбора группы риска", fontsize=9.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, color="#E6E6E6", linewidth=0.8)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax.text(
        0.48,
        0.43,
        "Average Precision\nважна при дисбалансе\nи фокусе на классе оттока",
        ha="center",
        va="center",
        fontsize=8.6,
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.35", fc="#FFFFFF", ec="#BBBBBB"),
    )

    for ax in axes:
        for spine in ax.spines.values():
            spine.set_color("#444444")
            spine.set_linewidth(1.0)

    fig.text(
        0.5,
        0.02,
        "Кривые приведены схематически и показывают различие логики оценки качества модели.",
        ha="center",
        fontsize=9,
        color="#444444",
    )

    fig.tight_layout(rect=[0, 0.05, 1, 0.92])
    fig.savefig(OUT / "fig_2_7_roc_pr_curves.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(OUT / "fig_2_7_roc_pr_curves.png")


if __name__ == "__main__":
    main()
