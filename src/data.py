import argparse
import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from huggingface_hub import hf_hub_download


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"

DATASET = "data-silence/rus_news_classifier"
SEED = 42
MAX_CHARS = 1000

CLASSES = [
    "Климат",
    "Конфликты",
    "Культура",
    "Экономика",
    "Светская жизнь",
    "Здоровье",
    "Политика",
    "Наука",
    "Общество",
    "Спорт",
    "Путешествия",
]

DESCRIPTIONS = [
    "Погода, природные катаклизмы, экология и изменение климата",
    "Вооружённые конфликты, военные операции и терроризм",
    "Кино, литература, музыка, театр и искусство",
    "Финансы, бизнес, торговля, цены и валютные курсы",
    "Знаменитости, шоу-бизнес, мода, красота и личная жизнь звёзд",
    "Медицина, заболевания, лечение и профилактика",
    "Государственная власть, выборы, дипломатия и политические события",
    "Научные исследования, открытия, космос и технологии",
    "Социальные проблемы, образование и повседневная жизнь людей",
    "Спортивные соревнования, спортсмены, команды и результаты матчей",
    "Туризм, отдых, отели, достопримечательности и поездки",
]


def load_dataset():
    parts = []

    for split in ["train", "test"]:
        path = hf_hub_download(
            repo_id=DATASET,
            repo_type="dataset",
            filename=f"data/{split}-00000-of-00001.parquet",
        )

        df = pd.read_parquet(path)
        df["split"] = split

        parts.append(df)

    df = pd.concat(parts, ignore_index=True)

    df["text"] = (
        df["news"]
        .fillna("")
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    df["length"] = df["text"].str.len()
    df["words"] = df["text"].str.count(r"\S+")
    df["class"] = df["labels"].map(dict(enumerate(CLASSES)))

    return df


def analyze_dataset(df):
    RESULTS.mkdir(exist_ok=True)

    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]

    counts = pd.crosstab(df["class"], df["split"])
    counts = counts.reindex(CLASSES)

    stats = {
        "total": len(df),
        "train": len(train),
        "test": len(test),
        "classes": len(CLASSES),
        "empty_texts": int((df["length"] == 0).sum()),
        "duplicates": int(df["text"].duplicated().sum()),
        "test_train_overlap": int(
            test["text"].isin(train["text"]).sum()
        ),
        "mean_length": float(df["length"].mean()),
        "median_length": float(df["length"].median()),
        "median_words": float(df["words"].median()),
        "p95_length": float(df["length"].quantile(0.95)),
        "texts_with_digits": int(
            df["text"].str.contains(r"\d").sum()
        ),
    }

    print("\nРаспределение классов:")
    print(counts)

    print("\nСтатистика:")
    print(json.dumps(stats, ensure_ascii=False, indent=4))

    counts.to_csv(RESULTS / "class_counts.csv")

    with open(RESULTS / "eda.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=4)

    ax = counts.plot.barh(figsize=(10, 6))

    ax.set_xlabel("Количество новостей")
    ax.set_ylabel("Класс")
    ax.set_title("Распределение классов")

    plt.tight_layout()
    plt.savefig(RESULTS / "class_distribution.png", dpi=180)
    plt.close()

    limit = df["length"].quantile(0.99)

    plt.figure(figsize=(9, 5))
    plt.hist(
        df["length"].clip(upper=limit),
        bins=50,
        color="steelblue",
    )

    plt.axvline(
        MAX_CHARS,
        color="red",
        linestyle="--",
        label="Граница усечения",
    )

    plt.xlabel("Длина текста в символах")
    plt.ylabel("Количество новостей")
    plt.title("Распределение длины текстов")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / "text_lengths.png", dpi=180)
    plt.close()


def prepare_sample(df, n):
    test = df[
        (df["split"] == "test")
        & (df["length"] > 0)
        & ~df["text"].duplicated(keep=False)
    ]

    parts = []

    for label in range(len(CLASSES)):
        group = test[test["labels"] == label]

        selected = group.sample(
            n=n,
            random_state=SEED,
        )

        parts.append(selected)

    sample = pd.concat(parts)
    sample = sample.sample(frac=1, random_state=SEED)

    sample["id"] = sample.index
    sample["input_text"] = sample["text"].str[:MAX_CHARS]

    DATA.mkdir(exist_ok=True)

    sample[
        ["id", "labels", "class", "length", "input_text"]
    ].to_csv(DATA / f"sample_{n}.csv", index=False)

    print(f"\nПодготовлено {len(sample)} новостей")
    print(sample["class"].value_counts())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=30)
    args = parser.parse_args()

    dataset = load_dataset()
    analyze_dataset(dataset)
    prepare_sample(dataset, args.n)
