import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from data import RESULTS, CLASSES, DATA


MODELS = ["frida", "qwen"]
MODES = ["short", "detailed"]
ORDERS = ["original", "reversed", "shuffled"]

LABELS = list(range(11))


def evaluate(n):
    folder = RESULTS / f"n{n}"

    sample = pd.read_csv(DATA / f"sample_{n}.csv")

    metrics = []
    errors = []
    stability = []

    for model in MODELS:
        for mode in MODES:
            predictions = []

            for order in ORDERS:
                path = folder / f"{model}_{mode}_{order}.csv"

                df = pd.read_csv(
                    path,
                    keep_default_na=False,
                ).set_index("id")

                assert df.index.is_unique
                assert set(df.index) == set(sample["id"])

                df = df.loc[sample["id"]]

                true = df["true"]
                pred = df["pred"]

                assert np.array_equal(
                    true.to_numpy(),
                    sample["labels"].to_numpy(),
                )

                predictions.append(pred.to_numpy())

                metrics.append({
                    "model": model,
                    "mode": mode,
                    "order": order,
                    "accuracy": accuracy_score(true, pred),
                    "precision": precision_score(
                        true, pred,
                        labels=LABELS,
                        average="macro",
                        zero_division=0,
                    ),
                    "recall": recall_score(
                        true, pred,
                        labels=LABELS,
                        average="macro",
                        zero_division=0,
                    ),
                    "f1": f1_score(
                        true, pred,
                        labels=LABELS,
                        average="macro",
                        zero_division=0,
                    ),
                    "latency_ms": df["time_ms"].mean(),
                    "median_ms": df["time_ms"].median(),
                    "p95_ms": df["time_ms"].quantile(0.95),
                    "invalid": int((pred == -1).sum()),
                    "changed": np.mean(
                        predictions[0] != predictions[-1]
                    ),
                })

                wrong = df[df["true"] != df["pred"]].copy()

                wrong["model"] = model
                wrong["mode"] = mode
                wrong["order"] = order

                wrong["expected"] = wrong["true"].map(
                    dict(enumerate(CLASSES))
                )

                wrong["predicted"] = wrong["pred"].map(
                    dict(enumerate(CLASSES))
                ).fillna("Некорректный ответ")

                errors.append(wrong.reset_index())

            a, b, c = predictions

            stability.append({
                "model": model,
                "mode": mode,
                "stability": np.mean((a == b) & (a == c)),
            })

    summary = pd.DataFrame(metrics)
    stable = pd.DataFrame(stability)
    all_errors = pd.concat(errors, ignore_index=True)

    summary.to_csv(folder / "metrics.csv", index=False)
    stable.to_csv(folder / "stability.csv", index=False)
    all_errors.to_csv(folder / "errors.csv", index=False)

    comparison = (
        summary.groupby(["model", "mode"])[
            ["accuracy", "precision", "recall", "f1", "latency_ms"]
        ]
        .mean()
        .reset_index()
        .merge(stable, on=["model", "mode"])
    )

    comparison.to_csv(folder / "comparison.csv", index=False)

    print("\nРезультаты всех экспериментов:")
    print(summary.round(4).to_string(index=False))

    print("\nСредние результаты:")
    print(comparison.round(4).to_string(index=False))

    common_errors = (
        all_errors.groupby(
            ["model", "expected", "predicted"]
        )
        .size()
        .sort_values(ascending=False)
        .reset_index(name="count")
    )

    common_errors.to_csv(
        folder / "common_errors.csv",
        index=False,
    )

    plot_comparison(summary, folder)
    plot_stability(stable, folder)
    plot_matrices(folder)

    print("\nГотово:", folder)


def plot_comparison(df, folder):
    for metric, title in [
        ("accuracy", "Точность классификации"),
        ("f1", "Macro F1-score"),
        ("latency_ms", "Среднее время обработки, мс"),
    ]:
        table = df.pivot(
            index=["model", "mode"],
            columns="order",
            values=metric,
        )

        table = table.reindex(columns=ORDERS)

        ax = table.plot.bar(
            figsize=(10, 5),
            rot=0,
        )

        ax.set_title(title)
        ax.set_xlabel("Модель и описание классов")
        ax.set_ylabel(metric)
        plt.tight_layout()
        plt.savefig(folder / f"{metric}.png", dpi=180)
        plt.close()


def plot_stability(df, folder):
    table = df.pivot(
        index="model",
        columns="mode",
        values="stability",
    )

    ax = table.plot.bar(figsize=(8, 5), rot=0)

    ax.set_ylim(0, 1)
    ax.set_ylabel("Доля неизменившихся ответов")
    ax.set_title("Устойчивость классификации")

    plt.tight_layout()
    plt.savefig(folder / "stability.png", dpi=180)
    plt.close()


def plot_matrices(folder):
    fig, axes = plt.subplots(
        2, 2,
        figsize=(15, 11),
    )

    for model, row_axes in zip(MODELS, axes):
        for mode, ax in zip(MODES, row_axes):
            df = pd.read_csv(
                folder / f"{model}_{mode}_original.csv"
            )

            matrix = confusion_matrix(
                df["true"],
                df["pred"],
                labels=LABELS + [-1],
            )[:11, :]

            ax.imshow(matrix, cmap="Blues")

            ax.set_title(f"{model} — {mode}")

            ax.set_xticks(
                range(12),
                CLASSES + ["Ошибка"],
                rotation=70,
                ha="right",
                fontsize=8,
            )

            ax.set_yticks(
                range(11),
                CLASSES,
                fontsize=8,
            )

            ax.set_xlabel("Предсказанный класс")
            ax.set_ylabel("Истинный класс")

            for i, j in np.ndindex(matrix.shape):
                ax.text(
                    j, i,
                    str(matrix[i, j]),
                    ha="center",
                    va="center",
                    fontsize=8,
                )

    plt.tight_layout()
    plt.savefig(folder / "confusion_matrices.png", dpi=180)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=30)
    args = parser.parse_args()

    evaluate(args.n)
