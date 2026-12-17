#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""评估 02_jmasa_predict_no_thinking_max512.py 或
02_v2_jmasa_predict_no_thinking_max512.py 生成的纯 pairs JSONL。

主指标与项目 pro_03 的学术口径一致：
1. Aspect：方面跨度完全一致才算 TP。
2. Joint JMASA：方面跨度和 sentiment 都完全一致才算 TP。
3. 在整个数据集累计 TP/FP/FN 后计算 micro Precision/Recall/F1。

不同点仅来自预测文件格式：新预测文件按 processed JSONL 的行顺序保存，
每行只有 {"pairs": [{"aspect": ..., "sentiment": ...}]}，没有 sample_id
和位置索引。因此本脚本采用项目既有 no-index 预测脚本的同一规则：一个方面字符串
在文本中只有一个精确 token 匹配时定位到该处；存在多个精确匹配时展开到全部匹配
位置，再与 gold_pairs 的严格 token 跨度比较。映射过程不查看 gold_pairs。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"
DEFAULT_PREDICTION_DIR = PROJECT_ROOT / "outputs" / "02_v2_jmasa_predictions_40shot_dev_no_thinking_max512"
DEFAULT_OUTPUT_DIR = DEFAULT_PREDICTION_DIR
DEFAULT_MODEL = "deepseek-flash"
ALLOWED_SENTIMENTS = {"positive", "neutral", "negative"}

METRIC_FIELDS = [
    "condition",
    "samples",
    "prediction_rows",
    "missing_prediction_rows",
    "invalid_predicted_pairs",
    "ambiguous_surface_predictions",
    "aspect_tp",
    "aspect_fp",
    "aspect_fn",
    "aspect_precision",
    "aspect_recall",
    "aspect_f1",
    "joint_tp",
    "joint_fp",
    "joint_fn",
    "joint_precision",
    "joint_recall",
    "joint_f1",
    "matched_aspects",
    "correct_matched_sentiments",
    "sentiment_accuracy_on_matched_aspects",
    "exact_samples",
    "exact_sample_accuracy",
]


def parse_args() -> argparse.Namespace:
    """读取评估命令行参数。"""

    parser = argparse.ArgumentParser(
        description="评估DeepSeek-Flash纯pairs预测的严格micro JMASA P/R/F1。"
    )
    parser.add_argument(
        "--dataset",
        choices=("twitter2015", "twitter2017", "all"),
        default="all",
    )
    parser.add_argument(
        "--split",
        choices=("train", "dev", "test"),
        default="test",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help=f"包含processed目录的数据根目录；默认：{DEFAULT_DATA_ROOT}",
    )
    parser.add_argument(
        "--prediction-dir",
        type=Path,
        default=DEFAULT_PREDICTION_DIR,
        help=f"预测JSONL目录；默认：{DEFAULT_PREDICTION_DIR}",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"指标输出目录；默认：{DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="仅调试时使用：允许预测行数少于gold，缺失行按空预测计分。",
    )
    return parser.parse_args()


def safe_model_name(model: str) -> str:
    """把模型名转换成适合文件名的形式。"""

    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """读取JSONL，并确保每个非空行都是JSON对象。"""

    if not path.is_file():
        raise FileNotFoundError(f"JSONL不存在：{path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                raise ValueError(f"第{line_number}行为空：{path}")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"第{line_number}行不是合法JSON：{path}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"第{line_number}行必须是JSON对象：{path}")
            rows.append(row)
    return rows


def ratio(numerator: int, denominator: int) -> float:
    """安全除法：分母为0时返回0。"""

    return numerator / denominator if denominator else 0.0


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """根据累计TP/FP/FN计算micro Precision、Recall和F1。"""

    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    f1 = ratio(2 * precision * recall, precision + recall)
    return precision, recall, f1


def exact_token_occurrences(tokens: list[str], aspect_tokens: list[str]) -> list[int]:
    """返回方面token序列在推文token序列中的全部精确起点。"""

    width = len(aspect_tokens)
    return [
        index
        for index in range(len(tokens) - width + 1)
        if tokens[index : index + width] == aspect_tokens
    ]


def gold_sets(
    sample: dict[str, Any],
) -> tuple[set[tuple[int, int]], set[tuple[int, int, str]]]:
    """从processed样本取得gold token跨度集合和联合三元组集合。"""

    text = sample.get("text")
    gold_pairs = sample.get("gold_pairs")
    if not isinstance(text, str) or not isinstance(gold_pairs, list):
        raise ValueError(f"gold样本结构错误：{sample.get('sample_id')}")

    aspects: set[tuple[int, int]] = set()
    pairs: set[tuple[int, int, str]] = set()
    for pair in gold_pairs:
        start = int(pair["token_start"])
        end = int(pair["token_end"])
        sentiment = str(pair["sentiment"])
        if sentiment not in ALLOWED_SENTIMENTS:
            raise ValueError(
                f"gold情感标签非法：{sample.get('sample_id')} | {sentiment!r}"
            )
        aspects.add((start, end))
        pairs.add((start, end, sentiment))
    return aspects, pairs


def prediction_sets(
    text: str,
    prediction: dict[str, Any] | None,
) -> tuple[
    set[tuple[int, int]],
    set[tuple[int, int, str]],
    int,
    int,
]:
    """按项目既有no-index规则将方面字符串展开为严格token跨度。

    返回：方面跨度集合、联合三元组集合、无效预测数、歧义表面形式预测数。
    若一个字符串有多个精确token匹配，则全部展开；不同情感若被映射到同一跨度，
    后出现者记为无效预测。这与 pro_02-1 的自动边界恢复规则一致。
    """

    if prediction is None:
        return set(), set(), 0, 0
    if set(prediction) != {"pairs"} or not isinstance(prediction["pairs"], list):
        raise ValueError('预测行必须且只能是 {"pairs": [...]}')

    aspects: set[tuple[int, int]] = set()
    pairs: set[tuple[int, int, str]] = set()
    tokens = text.split()
    seen: set[tuple[int, int, str]] = set()
    sentiment_by_span: dict[tuple[int, int], str] = {}
    invalid = 0
    ambiguous = 0

    for pair in prediction["pairs"]:
        if not isinstance(pair, dict) or set(pair) != {"aspect", "sentiment"}:
            invalid += 1
            continue
        raw_aspect = pair.get("aspect")
        sentiment = pair.get("sentiment")
        if (
            not isinstance(raw_aspect, str)
            or not raw_aspect.strip()
            or sentiment not in ALLOWED_SENTIMENTS
        ):
            invalid += 1
            continue

        aspect = " ".join(raw_aspect.split())
        aspect_tokens = aspect.split()
        occurrences = exact_token_occurrences(tokens, aspect_tokens)
        if len(occurrences) > 1:
            ambiguous += 1
        if not occurrences:
            invalid += 1
            continue
        for start in occurrences:
            end = start + len(aspect_tokens)
            key = (start, end, str(sentiment))
            if key in seen:
                continue
            span = (start, end)
            old_sentiment = sentiment_by_span.get(span)
            if old_sentiment is not None and old_sentiment != sentiment:
                invalid += 1
                continue
            seen.add(key)
            sentiment_by_span[span] = str(sentiment)
            aspects.add(span)
            pairs.add(key)

    return aspects, pairs, invalid, ambiguous


def new_counters() -> dict[str, int]:
    """建立尚未累计任何样本的计数器。"""

    return {
        "samples": 0,
        "prediction_rows": 0,
        "missing_prediction_rows": 0,
        "invalid_predicted_pairs": 0,
        "ambiguous_surface_predictions": 0,
        "aspect_tp": 0,
        "aspect_fp": 0,
        "aspect_fn": 0,
        "joint_tp": 0,
        "joint_fp": 0,
        "joint_fn": 0,
        "matched_aspects": 0,
        "correct_matched_sentiments": 0,
        "exact_samples": 0,
    }


def finalize_metrics(condition: str, counts: dict[str, int]) -> dict[str, Any]:
    """把累计计数转换成最终指标字典。"""

    aspect_p, aspect_r, aspect_f1 = prf(
        counts["aspect_tp"], counts["aspect_fp"], counts["aspect_fn"]
    )
    joint_p, joint_r, joint_f1 = prf(
        counts["joint_tp"], counts["joint_fp"], counts["joint_fn"]
    )
    return {
        "condition": condition,
        **counts,
        "aspect_precision": round(aspect_p, 6),
        "aspect_recall": round(aspect_r, 6),
        "aspect_f1": round(aspect_f1, 6),
        "joint_precision": round(joint_p, 6),
        "joint_recall": round(joint_r, 6),
        "joint_f1": round(joint_f1, 6),
        "sentiment_accuracy_on_matched_aspects": round(
            ratio(
                counts["correct_matched_sentiments"],
                counts["matched_aspects"],
            ),
            6,
        ),
        "exact_sample_accuracy": round(
            ratio(counts["exact_samples"], counts["samples"]), 6
        ),
    }


def evaluate_dataset(
    condition: str,
    gold_rows: list[dict[str, Any]],
    prediction_rows: list[dict[str, Any]],
    allow_incomplete: bool,
) -> tuple[dict[str, Any], dict[str, int]]:
    """逐样本严格匹配，并累计整个数据集的micro计数。"""

    if len(prediction_rows) > len(gold_rows):
        raise ValueError(
            f"预测有{len(prediction_rows)}行，但gold只有{len(gold_rows)}行；"
            "纯pairs预测依靠行号对齐，不能存在额外行。"
        )
    if len(prediction_rows) < len(gold_rows) and not allow_incomplete:
        raise RuntimeError(
            f"预测只有{len(prediction_rows)}行，gold有{len(gold_rows)}行。"
            "正式评估必须完成全部预测；仅调试可添加--allow-incomplete。"
        )

    counts = new_counters()
    counts["samples"] = len(gold_rows)
    counts["prediction_rows"] = len(prediction_rows)
    counts["missing_prediction_rows"] = len(gold_rows) - len(prediction_rows)

    for index, sample in enumerate(gold_rows):
        prediction = prediction_rows[index] if index < len(prediction_rows) else None
        text = sample.get("text")
        if not isinstance(text, str):
            raise ValueError(f"gold缺少text：第{index + 1}行")

        gold_aspects, gold_pairs = gold_sets(sample)
        pred_aspects, pred_pairs, invalid, ambiguous = prediction_sets(
            text, prediction
        )
        counts["invalid_predicted_pairs"] += invalid
        counts["ambiguous_surface_predictions"] += ambiguous

        counts["aspect_tp"] += len(gold_aspects & pred_aspects)
        counts["aspect_fp"] += len(pred_aspects - gold_aspects) + invalid
        counts["aspect_fn"] += len(gold_aspects - pred_aspects)
        counts["joint_tp"] += len(gold_pairs & pred_pairs)
        counts["joint_fp"] += len(pred_pairs - gold_pairs) + invalid
        counts["joint_fn"] += len(gold_pairs - pred_pairs)

        shared_spans = gold_aspects & pred_aspects
        counts["matched_aspects"] += len(shared_spans)
        gold_sentiments = {(s, e): sentiment for s, e, sentiment in gold_pairs}
        pred_sentiments = {(s, e): sentiment for s, e, sentiment in pred_pairs}
        counts["correct_matched_sentiments"] += sum(
            gold_sentiments[span] == pred_sentiments.get(span)
            for span in shared_spans
        )
        if prediction is not None and invalid == 0 and pred_pairs == gold_pairs:
            counts["exact_samples"] += 1

    return finalize_metrics(condition, counts), counts


def combine_counts(count_sets: list[dict[str, int]]) -> dict[str, int]:
    """合并多个数据集的原始计数，用于计算总体micro指标。"""

    combined = new_counters()
    for counts in count_sets:
        for key in combined:
            combined[key] += counts[key]
    return combined


def write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    """原子写入JSON，避免中途失败留下半个指标文件。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=path.parent,
        delete=False,
        suffix=".tmp",
    ) as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")
        temp_path = Path(file.name)
    os.replace(temp_path, path)


def write_csv_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    """原子写入指标CSV。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8-sig",
        newline="",
        dir=path.parent,
        delete=False,
        suffix=".tmp",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in METRIC_FIELDS})
        temp_path = Path(file.name)
    os.replace(temp_path, path)


def main() -> None:
    """读取gold与预测，输出分数据集及总体严格micro指标。"""

    args = parse_args()
    data_root = args.data_root.expanduser().resolve()
    prediction_dir = args.prediction_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    model_file_name = safe_model_name(args.model)
    datasets = (
        ["twitter2015", "twitter2017"]
        if args.dataset == "all"
        else [args.dataset]
    )

    metrics_rows: list[dict[str, Any]] = []
    all_counts: list[dict[str, int]] = []
    input_files: list[dict[str, str]] = []

    for dataset in datasets:
        gold_path = data_root / "processed" / dataset / f"{args.split}.jsonl"
        prediction_path = prediction_dir / (
            f"{dataset}_{args.split}_{args.model}_jmasa.jsonl"
        )
        gold_rows = read_jsonl(gold_path)
        prediction_rows = read_jsonl(prediction_path)
        condition = f"{dataset}_{args.split}_{args.model}"
        metrics, counts = evaluate_dataset(
            condition,
            gold_rows,
            prediction_rows,
            args.allow_incomplete,
        )
        metrics_rows.append(metrics)
        all_counts.append(counts)
        input_files.append(
            {"dataset": dataset, "gold": str(gold_path), "predictions": str(prediction_path)}
        )

    if len(all_counts) > 1:
        combined = combine_counts(all_counts)
        metrics_rows.append(
            finalize_metrics(f"all_{args.split}_{args.model}", combined)
        )

    result_kind = "incomplete_debug" if args.allow_incomplete else "strict_jmasa"
    stem = f"{args.dataset}_{args.split}_{model_file_name}_{result_kind}_metrics"
    json_path = output_dir / f"{stem}.json"
    csv_path = output_dir / f"{stem}.csv"
    write_csv_atomic(csv_path, metrics_rows)
    write_json_atomic(
        json_path,
        {
            "inputs": input_files,
            "evaluation_status": (
                "INCOMPLETE_DEBUG_ONLY"
                if args.allow_incomplete
                else "COMPLETE_FORMAL_EVALUATION"
            ),
            "metric_definition": (
                "Strict micro exact match. Aspect TP requires an exact token span; "
                "joint TP requires the exact token span and sentiment. Counts are "
                "accumulated over all samples before P/R/F1 are computed."
            ),
            "prediction_alignment": (
                "Prediction line N is aligned to processed gold line N. Following the "
                "project's existing no-index parser, every predicted surface form is expanded "
                "to all exact token-sequence matches without consulting gold_pairs."
            ),
            "metrics": metrics_rows,
        },
    )

    for metrics in metrics_rows:
        print(
            f"{metrics['condition']}: joint P/R/F1="
            f"{metrics['joint_precision']:.6f}/"
            f"{metrics['joint_recall']:.6f}/"
            f"{metrics['joint_f1']:.6f}; aspect P/R/F1="
            f"{metrics['aspect_precision']:.6f}/"
            f"{metrics['aspect_recall']:.6f}/"
            f"{metrics['aspect_f1']:.6f}"
        )
    print(f"CSV：{csv_path}")
    print(f"JSON：{json_path}")


if __name__ == "__main__":
    main()
