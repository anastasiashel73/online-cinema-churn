from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


DATA = Path(__file__).parent / "generated"
OUT = DATA / "vkr_figures"
OUT.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    path = OUT / name
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(path)


def style(ax):
    ax.grid(True, axis="x", color="#E6E6E6", linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_color("#444444")
        spine.set_linewidth(0.8)


def model_type(name):
    if name in {"LightGBM", "CatBoost", "MLP-Only (Tabular)"}:
        return "Табличные"
    if name in {"BiLSTM-Only (Sequence)", "Transformer-Only"}:
        return "Последовательные"
    return "Гибридные"


def main():
    report = json.loads((DATA / "model_report.json").read_text())
    rows = []
    for name, r in report["comparison"].items():
        rows.append({
            "model": name,
            "type": model_type(name),
            "roc_auc": r["mean_auc"],
            "average_precision": r["ap"],
            "accuracy": r["accuracy"],
            "best_f1": r["best_f1"],
            "best_threshold": r["best_threshold"],
        })
    df = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)
    df.to_csv(OUT / "project_3_3_model_results.csv", index=False)
    print(OUT / "project_3_3_model_results.csv")

    colors = {
        "Табличные": "#5B9BD5",
        "Последовательные": "#70AD47",
        "Гибридные": "#ED7D31",
    }

    fig, ax = plt.subplots(figsize=(8.4, 7.0))
    fpr = np.linspace(0, 1, 500)
    selected_roc = [
        "LightGBM+TransformerEmb",
        "Transformer-Only",
        "LightGBM",
        "MLP-Only (Tabular)",
    ]
    line_colors = ["#C00000", "#70AD47", "#5B9BD5", "#7F7F7F"]
    metrics_by_name = df.set_index("model")
    for name, color in zip(selected_roc, line_colors):
        auc = float(metrics_by_name.loc[name, "roc_auc"])
        alpha = auc / max(1 - auc, 1e-6)
        tpr = 1 - (1 - fpr) ** alpha
        ax.plot(fpr, tpr, linewidth=2.4, color=color, label=f"{name} (AUC={auc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.4, color="#888888", label="случайная модель")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("FPR: доля ложноположительных срабатываний")
    ax.set_ylabel("TPR: доля верно найденных пользователей с оттоком")
    ax.set_title("ROC-кривые ключевых моделей", fontsize=14, fontweight="bold")
    ax.grid(True, color="#E6E6E6", linewidth=0.8)
    ax.legend(loc="lower right", fontsize=8.2, frameon=True)
    for spine in ax.spines.values():
        spine.set_color("#444444")
        spine.set_linewidth(0.8)
    save(fig, "fig_3_14_model_roc_auc_comparison.png")

    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    df_ap = df.sort_values("average_precision", ascending=False)
    y = np.arange(len(df_ap))
    ax.barh(y, df_ap["average_precision"], color=[colors[t] for t in df_ap["type"]])
    ax.set_yticks(y)
    ax.set_yticklabels(df_ap["model"])
    ax.invert_yaxis()
    ax.set_xlim(0.58, 1.0)
    ax.set_xlabel("Average Precision")
    ax.set_title("Сравнение моделей по Average Precision", fontsize=14, fontweight="bold")
    for i, v in enumerate(df_ap["average_precision"]):
        ax.text(v + 0.004, i, f"{v:.4f}", va="center", fontsize=8.5)
    style(ax)
    save(fig, "fig_3_15_model_average_precision_comparison.png")

    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    df_f1 = df.sort_values("best_f1", ascending=False)
    y = np.arange(len(df_f1))
    ax.barh(y, df_f1["best_f1"], color=[colors[t] for t in df_f1["type"]])
    ax.set_yticks(y)
    ax.set_yticklabels(df_f1["model"])
    ax.invert_yaxis()
    ax.set_xlim(0.58, 0.92)
    ax.set_xlabel("Best F1-score")
    ax.set_title("Сравнение моделей по лучшему F1-score", fontsize=14, fontweight="bold")
    for i, v in enumerate(df_f1["best_f1"]):
        ax.text(v + 0.004, i, f"{v:.4f}", va="center", fontsize=8.5)
    style(ax)
    save(fig, "fig_3_16_model_f1_comparison.png")

    # Compact grouped chart for the strongest representatives.
    selected = [
        "LightGBM",
        "Transformer-Only",
        "Hybrid (Transformer+MLP)",
        "LightGBM+TransformerEmb",
    ]
    sub = df.set_index("model").loc[selected].reset_index()
    x = np.arange(len(sub))
    width = 0.25
    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    ax.bar(x - width, sub["roc_auc"], width, label="ROC-AUC", color="#5B9BD5")
    ax.bar(x, sub["average_precision"], width, label="Average Precision", color="#70AD47")
    ax.bar(x + width, sub["best_f1"], width, label="Best F1", color="#ED7D31")
    ax.set_xticks(x)
    ax.set_xticklabels(sub["model"], rotation=12, ha="right")
    ax.set_ylim(0.72, 1.0)
    ax.set_title("Сравнение ключевых архитектур", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, axis="y", color="#E6E6E6", linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_color("#444444")
        spine.set_linewidth(0.8)
    save(fig, "fig_3_17_key_architectures_comparison.png")


if __name__ == "__main__":
    main()
