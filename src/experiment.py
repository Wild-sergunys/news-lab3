import argparse
import gc
import re
import time

import numpy as np
import pandas as pd
import torch

from tqdm import tqdm
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, AutoModelForCausalLM
from frida_decisions import Judge

from data import DATA, RESULTS, CLASSES, DESCRIPTIONS, SEED


CODES = "ABCDEFGHIJK"

QUESTION = "К какой теме относится новость?"

ORDERS = {
    "original": list(range(11)),
    "reversed": list(range(10, -1, -1)),
    "shuffled": np.random.default_rng(SEED).permutation(11).tolist(),
}


def make_options(mode, order):
    options = {}

    for i in ORDERS[order]:
        description = CLASSES[i]

        if mode == "detailed":
            description += ". " + DESCRIPTIONS[i]

        options[CODES[i]] = description

    return options


class FridaClassifier:
    def __init__(self):
        path = snapshot_download(
            "ai-forever/FRIDA-Decisions",
            local_files_only=True,
        )

        self.judge = Judge.from_pretrained(
            path,
            device="cuda",
            state_max=512,
            state_cache_mb=0,
        )

    def predict(self, text, options):
        request = {
            "state": text,
            "questions": {
                "topic": {
                    "type": "choice",
                    "instructions": QUESTION,
                    "criteria": options,
                }
            },
        }

        response = self.judge.judge(request)

        return response["answers"]["topic"]["choice"]


class QwenClassifier:
    def __init__(self):
        path = "Qwen/Qwen3-1.7B"

        dtype = (
            torch.bfloat16
            if torch.cuda.is_bf16_supported()
            else torch.float16
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            path,
            local_files_only=True,
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            path,
            dtype=dtype,
            local_files_only=True,
        ).to("cuda").eval()

        self.answer_tokens = {}

        for code in CODES:
            for variant in [code, " " + code]:
                ids = self.tokenizer.encode(
                    variant,
                    add_special_tokens=False,
                )

                if len(ids) == 1:
                    self.answer_tokens[ids[0]] = code

        assert set(self.answer_tokens.values()) == set(CODES)

    def predict(self, text, options):
        variants = "\n".join(
            f"{key}. {value}"
            for key, value in options.items()
        )

        prompt = (
            "Определи основную тему следующей новости.\n\n"
            f"Новость:\n{text}\n\n"
            f"Варианты ответа:\n{variants}\n\n"
            "Выбери категорию, которая лучше всего "
            "соответствует главному событию новости. "
            "Верни букву выбранной категории."
        )

        messages = [
            {
                "role": "system",
                "content": "Ты классификатор русскоязычных новостей.",
            },
            {
                "role": "user",
                "content": prompt,
            },
        ]

        chat = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        chat += "Ответ:"

        inputs = self.tokenizer(
            chat,
            return_tensors="pt",
            add_special_tokens=False,
        ).to("cuda")

        output = self.model.generate(
            **inputs,
            max_new_tokens=1,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            prefix_allowed_tokens_fn=lambda batch_id, input_ids:
                list(self.answer_tokens),
        )

        token = output[0, -1].item()

        return self.answer_tokens[token]


def parse_prediction(answer):
    match = re.fullmatch(r"([A-K])\.?", answer.strip())

    if match is None:
        return -1

    return CODES.index(match.group(1))


@torch.inference_mode()
def run_experiment(model, name, sample, mode, order, path):
    options = make_options(mode, order)

    # Прогрев модели перед измерением времени.
    model.predict(
        "Состоялся матч чемпионата мира по футболу.",
        options,
    )

    records = []

    for row in tqdm(
        sample.itertuples(index=False),
        total=len(sample),
        desc=f"{name} | {mode} | {order}",
    ):
        torch.cuda.synchronize()
        start = time.perf_counter()

        answer = model.predict(row.input_text, options)

        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000

        prediction = parse_prediction(answer)

        records.append({
            "id": row.id,
            "true": row.labels,
            "pred": prediction,
            "answer": answer,
            "time_ms": elapsed,
            "text": row.input_text,
        })

    df = pd.DataFrame(records)

    df.to_csv(path, index=False)

    accuracy = (df["true"] == df["pred"]).mean()
    invalid = (df["pred"] == -1).sum()

    print(
        f"Accuracy: {accuracy:.2%} | "
        f"Latency: {df['time_ms'].mean():.1f} ms | "
        f"Invalid: {invalid}"
    )


def main(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна")

    print("Device:", torch.cuda.get_device_name(0))

    sample = pd.read_csv(
        DATA / f"sample_{args.n}.csv",
        keep_default_na=False,
    )

    folder = RESULTS / f"n{args.n}"
    folder.mkdir(parents=True, exist_ok=True)

    models = {
        "frida": FridaClassifier,
        "qwen": QwenClassifier,
    }

    if args.model != "both":
        models = {
            args.model: models[args.model]
        }

    for name, classifier in models.items():
        print(f"\nЗагрузка {name}...")
        model = classifier()

        if args.smoke:
            options = make_options("short", "original")

            with torch.inference_mode():
                for text in [
                    "Футбольная команда выиграла чемпионат.",
                    "Учёные исследовали поверхность Марса.",
                ]:
                    answer = model.predict(text, options)
                    pred = parse_prediction(answer)

                    print(
                        text,
                        "->",
                        CLASSES[pred] if pred >= 0 else answer,
                    )

        else:
            for mode in ["short", "detailed"]:
                for order in ORDERS:
                    path = folder / f"{name}_{mode}_{order}.csv"

                    if path.exists():
                        print("Пропуск:", path.name)
                        continue

                    torch.cuda.reset_peak_memory_stats()

                    run_experiment(
                        model,
                        name,
                        sample,
                        mode,
                        order,
                        path,
                    )

                    print(
                        "Peak VRAM:",
                        round(
                            torch.cuda.max_memory_allocated() / 1024**3,
                            2,
                        ),
                        "GiB",
                    )

        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--n", type=int, default=30)

    parser.add_argument(
        "--model",
        choices=["frida", "qwen", "both"],
        default="both",
    )

    parser.add_argument("--smoke", action="store_true")

    main(parser.parse_args())
