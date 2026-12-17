"""把原始四行制 MABSA 标注重建为可直接用于 JMASA 的样本。

原始 ``data/text/<dataset>/<split>.txt`` 中，每个方面词占四行：

1. 含 ``$T$`` 占位符的文本
2. 方面词
3. 情感标签（-1/0/1）
4. 图片文件名

同一条推文若有多个方面词，就会在原文件中重复出现多组四行记录。本脚本
恢复完整文本，并按图片文件名合并这些记录，最终一行 JSON 表示一条图文样本，
其中 ``gold_pairs`` 保存该样本的全部“方面词—情感极性”金标准。

本脚本只读取原始文本和检查图片路径，不修改原始 txt、tsv、图片或 Caption。
脚本已经内置所需配置和JSONL写入工具，不依赖config.py、prompts.py或utils.py。
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


# ---------------------------------------------------------------------------
# 本脚本自己的路径、数据集与标签配置
# ---------------------------------------------------------------------------

# 使用脚本文件所在目录作为项目根目录，因此无论从哪个工作目录启动都能

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "data"
TEXT_ROOT = DATA_ROOT / "text"
DEFAULT_OUTPUT_ROOT = DATA_ROOT / "processed"

DATASET_CONFIG = {
    "twitter2015": {
        "text_folder": "twitter2015",
        "image_folder": "twitter15",
    },
    "twitter2017": {
        "text_folder": "twitter2017",
        "image_folder": "twitter17",
    },
}
DATASETS = tuple(DATASET_CONFIG)
SPLITS = ("train", "dev", "test")
SENTIMENT_ID_TO_LABEL = {
    -1: "negative",
    0: "neutral",
    1: "positive",
}


def write_jsonl_atomic(
    path: Path,
    rows: Iterable[dict],
    overwrite: bool = True,
) -> None:
    """原子写入JSONL；写入失败时保留原文件，不留下半成品。"""

    if path.exists() and not overwrite:
        raise FileExistsError(
            f"输出已存在：{path}\n若确认需要重建，请在命令末尾添加 --overwrite。"
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(
            file_descriptor, "w", encoding="utf-8", newline="\n"
        ) as file:
            for row in rows:
                file.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
        os.replace(temporary_path, path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


@dataclass(frozen=True)
class RawAspectRecord:
    """原始四行标注经过校验和还原后的一条方面标注。"""

    source_record_number: int
    image_id: str
    text: str
    aspect: str
    sentiment: str
    sentiment_id: int
    token_start: int
    token_end: int
    char_start: int
    char_end: int


def normalize_spaces(value: str) -> str:
    """将连续空白统一为单个空格，避免仅因行尾空格而拆成两个样本。"""

    return " ".join(value.split())


def parse_raw_file(source_path: Path) -> list[RawAspectRecord]:
    """读取一个四行制 txt 文件，并恢复每条方面标注的完整文本和位置。"""

    if not source_path.is_file():
        raise FileNotFoundError(f"找不到原始标注文件：{source_path}")

    lines = source_path.read_text(encoding="utf-8").splitlines()
    if len(lines) % 4 != 0:
        raise ValueError(
            f"{source_path} 共 {len(lines)} 行，不能被 4 整除；"
            "原始四行制数据可能不完整。"
        )

    records: list[RawAspectRecord] = []
    for line_index in range(0, len(lines), 4):
        record_number = line_index // 4 + 1
        template_line, aspect_line, label_line, image_line = lines[line_index : line_index + 4]

        template_tokens = template_line.split()
        aspect = normalize_spaces(aspect_line)
        label = label_line.strip()
        image_id = image_line.strip()

        if template_tokens.count("$T$") != 1:
            raise ValueError(
                f"{source_path} 第 {record_number} 组记录中的 $T$ 数量不是 1："
                f"{template_line!r}"
            )
        if not aspect:
            raise ValueError(f"{source_path} 第 {record_number} 组记录的方面词为空。")
        try:
            sentiment_id = int(label)
        except ValueError as error:
            raise ValueError(
                f"{source_path} 第 {record_number} 组记录含未知情感标签：{label!r}"
            ) from error
        if sentiment_id not in SENTIMENT_ID_TO_LABEL:
            raise ValueError(
                f"{source_path} 第 {record_number} 组记录含未知情感标签：{label!r}"
            )
        if not image_id:
            raise ValueError(f"{source_path} 第 {record_number} 组记录的图片名为空。")

        placeholder_index = template_tokens.index("$T$")
        aspect_tokens = aspect.split()
        text_tokens = (
            template_tokens[:placeholder_index]
            + aspect_tokens
            + template_tokens[placeholder_index + 1 :]
        )
        text = " ".join(text_tokens)

        token_start = placeholder_index
        token_end = token_start + len(aspect_tokens)  # 左闭右开区间
        text_before_aspect = " ".join(text_tokens[:token_start])
        char_start = len(text_before_aspect) + (1 if text_before_aspect else 0)
        char_end = char_start + len(aspect)

        if text[char_start:char_end] != aspect:
            raise AssertionError(
                f"{source_path} 第 {record_number} 组记录的位置恢复失败："
                f"期望 {aspect!r}，实际 {text[char_start:char_end]!r}"
            )

        records.append(
            RawAspectRecord(
                source_record_number=record_number,
                image_id=image_id,
                text=text,
                aspect=aspect,
                sentiment=SENTIMENT_ID_TO_LABEL[sentiment_id],
                sentiment_id=sentiment_id,
                token_start=token_start,
                token_end=token_end,
                char_start=char_start,
                char_end=char_end,
            )
        )

    return records


def build_samples(
    records: Iterable[RawAspectRecord], dataset: str, split: str
) -> tuple[list[dict], int]:
    """按图片合并方面标注，返回 JMASA 样本和被去除的重复标注数。"""

    grouped: OrderedDict[str, list[RawAspectRecord]] = OrderedDict()
    for record in records:
        grouped.setdefault(record.image_id, []).append(record)

    samples: list[dict] = []
    duplicate_pair_count = 0
    image_subdir = DATASET_CONFIG[dataset]["image_folder"]

    for sample_number, (image_id, image_records) in enumerate(grouped.items(), start=1):
        texts = {record.text for record in image_records}
        if len(texts) != 1:
            examples = "\n".join(f"  - {text}" for text in sorted(texts))
            raise ValueError(
                f"{dataset}/{split} 的图片 {image_id!r} 对应多段不同文本，"
                f"不能安全合并：\n{examples}"
            )
        text = image_records[0].text

        gold_pairs: list[dict] = []
        seen_pairs: set[tuple] = set()
        polarity_by_span: dict[tuple, str] = {}

        for record in image_records:
            span_key = (record.aspect, record.token_start, record.token_end)
            old_polarity = polarity_by_span.get(span_key)
            if old_polarity is not None and old_polarity != record.sentiment:
                raise ValueError(
                    f"{dataset}/{split} 的图片 {image_id!r} 中，方面 {record.aspect!r} "
                    f"在同一位置同时标注为 {old_polarity!r} 和 {record.sentiment!r}。"
                )
            polarity_by_span[span_key] = record.sentiment

            pair_key = (
                record.aspect,
                record.sentiment,
                record.token_start,
                record.token_end,
                record.char_start,
                record.char_end,
            )
            if pair_key in seen_pairs:
                duplicate_pair_count += 1
                continue
            seen_pairs.add(pair_key)

            gold_pairs.append(
                {
                    "aspect": record.aspect,
                    "sentiment": record.sentiment,
                    "sentiment_id": record.sentiment_id,
                    "token_start": record.token_start,
                    "token_end": record.token_end,
                    "char_start": record.char_start,
                    "char_end": record.char_end,
                }
            )

        gold_pairs.sort(key=lambda item: (item["token_start"], item["token_end"], item["aspect"]))
        relative_image_path = (
            Path("data") / "Image" / image_subdir / split / image_id
        ).as_posix()

        samples.append(
            {
                "sample_id": f"{dataset}_{split}_{sample_number:06d}",
                "dataset": dataset,
                "split": split,
                "image_id": image_id,
                "image_path": relative_image_path,
                "text": text,
                "gold_pairs": gold_pairs,
                "pair_count": len(gold_pairs),
            }
        )

    return samples, duplicate_pair_count


def validate_image_paths(samples: Iterable[dict]) -> list[str]:
    """返回不存在的项目相对图片路径；不读取或修改图片内容。"""

    missing: list[str] = []
    for sample in samples:
        image_path = PROJECT_ROOT / Path(sample["image_path"])
        if not image_path.is_file():
            missing.append(sample["image_path"])
    return missing


def selected_values(requested: str, allowed: tuple[str, ...]) -> tuple[str, ...]:
    return allowed if requested == "all" else (requested,)


def process_one(
    dataset: str,
    split: str,
    output_root: Path,
    overwrite: bool,
    dry_run: bool,
) -> None:
    source_path = TEXT_ROOT / dataset / f"{split}.txt"
    output_path = output_root / dataset / f"{split}.jsonl"

    records = parse_raw_file(source_path)
    samples, duplicate_pair_count = build_samples(records, dataset, split)
    missing_images = validate_image_paths(samples)
    sentiment_counts = Counter(
        pair["sentiment"] for sample in samples for pair in sample["gold_pairs"]
    )
    multi_aspect_count = sum(sample["pair_count"] > 1 for sample in samples)

    print(f"\n[{dataset}/{split}]")
    print(f"  原始方面记录：{len(records)}")
    print(f"  重建图文样本：{len(samples)}")
    print(f"  多方面样本数：{multi_aspect_count}")
    print(
        "  情感标注数量："
        f"negative={sentiment_counts['negative']}, "
        f"neutral={sentiment_counts['neutral']}, "
        f"positive={sentiment_counts['positive']}"
    )
    print(f"  去除重复标注：{duplicate_pair_count}")
    print(f"  缺失图片数量：{len(missing_images)}")

    if missing_images:
        preview = "\n".join(f"    - {path}" for path in missing_images[:10])
        raise FileNotFoundError(
            f"{dataset}/{split} 有 {len(missing_images)} 张图片不存在。前 10 项：\n{preview}"
        )

    if dry_run:
        print(f"  只检查，不写文件：{output_path}")
    else:
        write_jsonl_atomic(output_path, samples, overwrite=overwrite)
        print(f"  已写入：{output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="将四行制 Twitter15/17 标注重建为按图文样本组织的 JMASA JSONL。"
    )
    parser.add_argument(
        "--dataset",
        choices=("all",) + DATASETS,
        default="all",
        help="要处理的数据集；默认 all。",
    )
    parser.add_argument(
        "--split",
        choices=("all",) + SPLITS,
        default="all",
        help="要处理的数据划分；默认 all。",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="输出根目录；默认 data/processed。",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="允许覆盖已经存在的重建 JSONL。",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只做完整校验并打印统计，不写出文件。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = args.output_dir
    if not output_root.is_absolute():
        output_root = PROJECT_ROOT / output_root

    datasets = selected_values(args.dataset, DATASETS)
    splits = selected_values(args.split, SPLITS)

    for dataset in datasets:
        for split in splits:
            process_one(
                dataset=dataset,
                split=split,
                output_root=output_root,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
            )

    print("\n全部处理完成。原始 txt、tsv、图片和 Caption 均未被修改。")


if __name__ == "__main__":
    main()
