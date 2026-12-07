#!/usr/bin/env python3
"""Посчитать метрики MorphBase отдельно для каждого языка в CSV.

Положите скрипт в src/ рядом с morph_base.py и decode_bmes.py.
Передайте --top_k K для расчёта WordAccuracy@K по predicted_text_topk.
Тип X только в target_text допускает любой предсказанный тип морфемы.
Границы морфем и все остальные типы по-прежнему должны совпадать.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from morph_base import MorphBase


class XWildcardMorphBase(MorphBase):
    """Метрики MorphBase с неизвестным типом X в эталонной разметке."""

    @staticmethod
    def _f_measure(targets, predicted, SE):
        # Маскируем только тип в соответствующих позициях предсказания.
        # BMES сохраняется: неверная граница остаётся ошибкой. Не обрезаем
        # предсказание через zip, чтобы учитывать лишние символы.
        masked_predicted = []
        for target, prediction in zip(targets, predicted):
            masked_predicted.append([
                label.split("-", 1)[0] + "-X"
                if i < len(target) and target[i].partition("-")[2] == "X"
                else label
                for i, label in enumerate(prediction)
            ])
        return MorphBase._f_measure(targets, masked_predicted, SE)

    @staticmethod
    def _parsing_matches(target: str, prediction: str) -> bool:
        """Сравнить полные разборы, разрешая X только со стороны target."""
        if target == prediction:
            return True
        target_parts = target.split("/")
        predicted_parts = prediction.split("/")
        if len(target_parts) != len(predicted_parts):
            return False
        for gold, pred in zip(target_parts, predicted_parts):
            if ":" not in gold or ":" not in pred:
                return False
            gold_text, gold_type = gold.rsplit(":", 1)
            pred_text, pred_type = pred.rsplit(":", 1)
            if gold_text != pred_text or (gold_type != "X" and gold_type != pred_type):
                return False
        return True

    @staticmethod
    def word_accuracy_at_k(targets, predicted_topk, k):
        if not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer.")
        if len(targets) != len(predicted_topk):
            raise ValueError("targets and predicted_topk must have the same length.")
        correct = sum(
            any(XWildcardMorphBase._parsing_matches(target, candidate)
                for candidate in candidates[:k])
            for target, candidates in zip(targets, predicted_topk)
        )
        return correct / len(targets) if targets else 0.0


def calculate_metrics(frame: pd.DataFrame, top_k: int = 1) -> pd.DataFrame:
    if not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k должен быть целым числом >= 1.")

    prediction_column = "predicted_text_topk" if top_k > 1 else "predicted_text"
    required = {"language", "target_text", prediction_column}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"В CSV отсутствуют столбцы: {', '.join(sorted(missing))}")
    if frame.empty:
        raise ValueError("В CSV нет строк с предсказаниями.")
    for column in ("language", "target_text"):
        if frame[column].str.strip().eq("").any():
            raise ValueError(f"В столбце {column!r} есть пустые значения.")

    # Для оценки готового CSV достаточно задать режим расчёта метрик.
    evaluator = XWildcardMorphBase.__new__(XWildcardMorphBase)
    evaluator.top_k = top_k
    rows = []
    for language, group in frame.groupby("language", sort=True):
        predicted = group[prediction_column].tolist()
        if top_k > 1:
            predicted = [json.loads(value) for value in predicted]
            if any(
                not isinstance(candidates, list)
                or any(not isinstance(candidate, str) for candidate in candidates)
                for candidates in predicted
            ):
                raise ValueError(
                    f"Для языка {language!r} столбец {prediction_column} "
                    "должен содержать JSON-массивы строк."
                )
        metrics = evaluator._measure_quality(
            group["target_text"].tolist(),
            predicted,
        )
        rows.append({"language": language, "n_words": len(group), **metrics})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions_file", type=Path, help="CSV с готовыми предсказаниями")
    parser.add_argument("--out", type=Path, help="Выходной CSV с метриками по языкам")
    parser.add_argument(
        "--top_k", type=int, default=1,
        help="Число кандидатов для WordAccuracy@k из predicted_text_topk (по умолчанию 1).",
    )
    args = parser.parse_args()

    # Пустое предсказание остаётся строкой, а не превращается в NaN.
    frame = pd.read_csv(args.predictions_file, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    result = calculate_metrics(frame, top_k=args.top_k)
    output = args.out or args.predictions_file.with_name(
        args.predictions_file.stem + ".metrics_by_language.csv"
    )
    if output.resolve() == args.predictions_file.resolve():
        raise ValueError("Путь к результату должен отличаться от пути к исходному CSV.")
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False, encoding="utf-8")
    print(result.to_string(index=False, float_format="{:.6f}".format))
    print(f"\nРезультат сохранён: {output}")


if __name__ == "__main__":
    main()
