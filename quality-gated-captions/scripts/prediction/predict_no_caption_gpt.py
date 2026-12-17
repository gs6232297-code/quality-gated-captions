#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GPT-5.6 Terra 图文 JMASA 40-shot 预测V2（关闭thinking、max_tokens=512）。

本脚本复制自 02_v2_jmasa_predict_no_thinking_max512.py，原脚本保持不变。
每个目标数据集从自己的 dev.jsonl 固定抽取 40 个多模态示例，
再预测对应的 test.jsonl。保留V2的JSON容错、断点续跑与逐样本API审计。

安装依赖：
    python -m pip install -U openai

预测 Twitter-2015 test：
    python scripts/prediction/predict_no_caption_gpt.py dataset --dataset twitter2015 --workers 5 --max-retries 5

预测 Twitter-2017 test：
    python scripts/prediction/predict_no_caption_gpt.py dataset `
        --dataset twitter2017 --workers 5 --max-retries 5

只检查测试数据、dev示例和图片，不调用API：
    python scripts/prediction/predict_no_caption_gpt.py dataset `
        --dataset all --dry-run

实验约束：
1. 对每个数据集，使用固定种子从该数据集 dev 集均匀随机选取 40 个示例。
2. 每个示例以 user(text+image) / assistant(gold pairs JSON) 形式发送给模型。
3. 最终查询的 user message 仍然只有当前 test 文本和图片，test gold 永不发送。
4. 同一数据集的所有test样本使用同一组示例；种子相同时，5-shot、10-shot和30-shot分别是40-shot的前5个、前10个和前30个。
5. API最终输出仍只能是 {"pairs": [...]}；不保存解释或思维链。
6. 输出与zero-shot、另一shot数使用不同目录，避免结果混合。
7. LLM4SA论文的ICL示例来自train；本实验按用户要求改用dev，且40-shot不与论文的5/10-shot数量对齐，
   不能表述为与论文完全相同的实验条件。
"""

from __future__ import annotations

import argparse
import hashlib
import math
import base64
import json
import os
import re
import random
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any


MODEL = "gpt-5.6-terra"
BASE_URL = os.getenv(
    "OPENAI_BASE_URL", "http://127.0.0.1:15721/v1"
#     https://api.openai.com/v1
)
API_KEY_ENV = "OPENAI_API_KEY"
ALLOWED_SENTIMENTS = {"positive", "neutral", "negative"}
DEFAULT_MAX_TOKENS = 512
DEFAULT_MAX_RETRIES = 2
DEFAULT_TEMPERATURE = 0.3
FEW_SHOT_COUNT = 40
DEFAULT_DEMO_SEED = 42
DEMO_SPLIT = "dev"
MAX_INLINE_IMAGE_BYTES = 32 * 1024 * 1024

# Project directory is resolved from the script location.
# Path 是 pathlib.Path 类；下面三个变量才是 Path 类型变量的实际路径来源。
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "02_v2_jmasa_predictions_40shot_dev_no_thinking_max512_gpt_5_6_terra"
)


# 固定的few-shot JMASA system prompt；标注示例由后续消息提供。
# 文本决定可抽取的方面边界，图片只提供跨模态语境和情感证据。
SYSTEM_PROMPT = r"""
You are an annotation system for few-shot Joint Multimodal Aspect-Sentiment Analysis (JMASA) on English social-media posts from the Twitter-2015 and Twitter-2017 benchmark setting.

TASK

The conversation first provides labeled multimodal demonstrations. Each demonstration user message and the final query user message contains exactly two inputs: one tweet text and its associated image. Learn only the required annotation format and task behavior from the demonstrations, then jointly perform:

1. Aspect-term extraction: identify every valid opinion target/aspect explicitly mentioned in the tweet text.
2. Aspect-level sentiment classification: assign exactly one polarity to every extracted aspect by using the tweet and, when relevant, the associated image.

The only permitted sentiment labels are "positive", "neutral", and "negative".

ASPECT-TERM DEFINITION

A valid aspect term is an explicit textual target about which the post expresses, reports, or implies an attitude. In this benchmark, targets are commonly people, organizations, locations, events, products, works, groups, or other entity-like noun phrases, but an arbitrary noun or every named entity is not automatically an aspect. Extract a span only when it functions as a target in this particular post.

ASPECT EXTRACTION RULES

1. Every predicted aspect must be grounded in an explicit, contiguous span of the tweet text. Never invent an implicit aspect.
2. The image may help interpret a textual candidate, but it must never introduce an image-only person, object, place, logo, brand, event, or other entity as a new aspect.
3. Preserve the aspect's original textual surface form, capitalization, spelling, and word order. Do not translate, paraphrase, normalize, expand, or canonicalize it.
4. Select the minimal complete span that names the target. Exclude surrounding determiners, evaluative words, possessives, role descriptions, and generic head nouns when they are not part of the target's name. For example, prefer the entity name inside a phrase over an entire phrase such as "the official [entity] football Facebook page".
5. Preserve a hashtag or mention marker when it is part of the target's explicit surface form; omit a standalone syntactic marker only when it is not part of the target expression.
6. Keep a genuinely multi-word target name as one complete span. Do not split one target name into smaller targets and do not merge distinct targets.
7. Do not treat an action, occurrence number, time expression, generic event description, social-media interface phrase, URL, punctuation, isolated emoji, or syntactic marker as an aspect unless the phrase clearly names the target itself.
8. Extract all valid aspects, including multiple aspects with different polarities in the same tweet.
9. Return aspects in the order of their first occurrence in the tweet.
10. If the same surface-form aspect is repeated and refers to the same target with the same polarity, return it once. Do not return duplicate pairs.
11. If no valid explicit aspect can be identified, return an empty pairs array.

TARGET-SPECIFIC SENTIMENT RULES

Classify sentiment toward each individual aspect, not the overall mood of the text or image.

- "positive": reliable target-specific evidence expresses praise, support, approval, affection, admiration, enjoyment, optimism, congratulation, or another favorable attitude toward the aspect.
- "negative": reliable target-specific evidence expresses criticism, rejection, hostility, disappointment, blame, dislike, concern, or another unfavorable attitude toward the aspect.
- "neutral": the aspect is mentioned, identified, described, announced, or reported without reliable favorable or unfavorable evidence toward that aspect, or the polarity is genuinely ambiguous.

MULTIMODAL EVIDENCE RULES

1. Inspect both modalities, while keeping their roles distinct: the text supplies every eligible aspect span; the image supplies only contextual or sentiment evidence about those textual aspects.
2. For each candidate aspect, first judge whether the image is semantically related to that specific target. Use visual evidence only when that relation is sufficiently clear.
3. Ignore irrelevant, decorative, weakly related, ambiguous, or misleading visual content.
4. Never transfer the sentiment directed at one aspect to another aspect in the same post.
5. Do not infer sentiment from general world knowledge or from the usual reputation of a person, organization, location, product, or event.
6. Account for negation, contrast, intensity, emojis, hashtags, irony, and sarcasm only when they provide reliable target-specific evidence.
7. When text and image appear to conflict, prefer the most direct and reliable evidence tied to the specific aspect. If the conflict cannot be resolved reliably, use "neutral".
8. When neither modality supplies reliable positive or negative evidence about an extracted aspect, use "neutral".

INTERNAL QUALITY CHECK

Reason privately. Before answering, silently verify that every aspect is an explicit textual span, every aspect has one allowed label, no duplicate pair exists, no image-only entity was added, and no overall sentiment was substituted for target-specific sentiment. Never reveal reasoning, intermediate decisions, explanations, or confidence scores.

OUTPUT CONTRACT

Return one valid JSON object with exactly one top-level field named "pairs". The value of "pairs" must be an array. Every array item must contain exactly two string fields named "aspect" and "sentiment".

Required JSON shape:
{"pairs":[{"aspect":"exact textual span","sentiment":"positive"}]}

For no valid aspects, return exactly:
{"pairs":[]}

Do not output markdown, code fences, prose, explanations, reasoning, scores, offsets, IDs, dataset names, split names, or any text before or after the JSON object.
""".strip()


@dataclass(frozen=True)
class TweetSample:
    """一个 processed JSONL 样本；sample_id 不会发送给模型。"""

    sample_id: str
    text: str
    image_path: Path


@dataclass(frozen=True)
class FewShotExample:
    """一个dev示例；sample_id只写入本地审计，不发送给模型。"""

    sample_id: str
    text: str
    image_path: Path
    pairs: tuple[tuple[str, str], ...]


def log(message: str) -> None:
    """日志写入 stderr，避免污染单样本模式的 JSON 标准输出。"""

    print(message, file=sys.stderr, flush=True)


def detect_image_mime(image_path: Path) -> str:
    """根据真实文件头识别 JPEG/PNG/GIF/WebP。转换图片为Base64 Data URL时调用。"""

    with image_path.open("rb") as file:
        header = file.read(16)

    if header.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if header.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return "image/webp"
    raise ValueError(
        f"不支持或无法识别的图片格式：{image_path}；只支持 JPEG/PNG/GIF/WebP"
    )


def image_to_data_url(image_path: Path) -> str:
    """验证本地图像并转换为 Chat Completions 所需的 Base64 Data URL。"""

    image_path = image_path.expanduser().resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"图片不存在：{image_path}")
    size = image_path.stat().st_size
    if size == 0:
        raise ValueError(f"图片为空文件：{image_path}")
    if size > MAX_INLINE_IMAGE_BYTES:
        raise ValueError(
            f"图片超过脚本设置的 Base64 单图 32 MiB 限制：{image_path} ({size} bytes)"
        )
    # 检测图片格式
    mime = detect_image_mime(image_path)
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def load_few_shot_examples(
    input_jsonl: Path,
    data_root: Path,
    expected_dataset: str,
    shot_count: int,
    seed: int,
) -> list[FewShotExample]:
    """从指定数据集的dev.jsonl确定性抽取多模态标注示例。

    先用同一随机种子打乱全部dev行，再取前K行。因此在相同种子下，
    5-shot、10-shot和30-shot示例必然分别是40-shot示例的前5个、前10个和前30个。
    """

    if not input_jsonl.is_file():
        raise FileNotFoundError(f"few-shot dev JSONL不存在：{input_jsonl}")

    rows: list[dict[str, Any]] = []
    with input_jsonl.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                raise ValueError(f"dev第 {line_number} 行为空：{input_jsonl}")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"dev第 {line_number} 行不是合法JSON：{input_jsonl}"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(f"dev第 {line_number} 行必须是JSON对象：{input_jsonl}")
            rows.append(row)

    if len(rows) < shot_count:
        raise ValueError(
            f"{input_jsonl}只有 {len(rows)} 行，不能抽取 {shot_count}-shot"
        )

    indices = list(range(len(rows)))
    random.Random(seed).shuffle(indices)
    selected_rows = [rows[index] for index in indices[:shot_count]]

    examples: list[FewShotExample] = []
    seen_sample_ids: set[str] = set()
    for selection_index, row in enumerate(selected_rows, start=1):
        sample_id = row.get("sample_id")
        dataset = row.get("dataset")
        split = row.get("split")
        text = row.get("text")
        raw_image_path = row.get("image_path")
        raw_pairs = row.get("gold_pairs")

        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError(f"第 {selection_index} 个dev示例缺少sample_id")
        if sample_id in seen_sample_ids:
            raise ValueError(f"dev示例sample_id重复：{sample_id}")
        if dataset != expected_dataset or split != DEMO_SPLIT:
            raise ValueError(
                f"dev示例 {sample_id} 的dataset/split为 {dataset}/{split}，"
                f"预期为 {expected_dataset}/{DEMO_SPLIT}"
            )
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"dev示例 {sample_id} 缺少有效text")
        if not isinstance(raw_image_path, str) or not raw_image_path:
            raise ValueError(f"dev示例 {sample_id} 缺少有效image_path")
        if not isinstance(raw_pairs, list):
            raise ValueError(f"dev示例 {sample_id} 缺少gold_pairs数组")

        image_path = resolve_processed_image_path(raw_image_path, data_root)
        if not image_path.is_file():
            raise FileNotFoundError(f"dev示例图片不存在：{image_path}")

        pairs: list[tuple[str, str]] = []
        seen_pairs: set[tuple[str, str]] = set()
        for pair_index, pair in enumerate(raw_pairs):
            if not isinstance(pair, dict):
                raise ValueError(
                    f"dev示例 {sample_id} 的gold_pairs[{pair_index}]不是对象"
                )
            aspect = pair.get("aspect")
            sentiment = pair.get("sentiment")
            if not isinstance(aspect, str) or not aspect or aspect not in text:
                raise ValueError(
                    f"dev示例 {sample_id} 的方面词不是文本精确子串：{aspect!r}"
                )
            if sentiment not in ALLOWED_SENTIMENTS:
                raise ValueError(
                    f"dev示例 {sample_id} 的情感标签非法：{sentiment!r}"
                )
            key = (aspect, sentiment)
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            pairs.append(key)

        examples.append(
            FewShotExample(
                sample_id=sample_id,
                text=text,
                image_path=image_path,
                pairs=tuple(pairs),
            )
        )
        seen_sample_ids.add(sample_id)

    return examples


def build_few_shot_messages(
    examples: list[FewShotExample],
) -> list[dict[str, Any]]:
    """把固定dev示例转换成Chat Completions的user/assistant交替消息。"""

    messages: list[dict[str, Any]] = []
    for example in examples:
        answer = {
            "pairs": [
                {"aspect": aspect, "sentiment": sentiment}
                for aspect, sentiment in example.pairs
            ]
        }
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": example.text},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": image_to_data_url(example.image_path),
                        },
                    },
                ],
            }
        )
        messages.append(
            {
                "role": "assistant",
                "content": json.dumps(
                    answer, ensure_ascii=False, separators=(",", ":")
                ),
            }
        )
    return messages


def first_balanced_json_object(text: str) -> str | None:
    """提取第一个括号平衡的JSON对象；正确处理字符串中的括号和转义。"""

    start = None
    depth = 0
    inside_string = False
    escaped = False
    for index, character in enumerate(text):
        if start is None:
            if character == "{":
                start = index
                depth = 1
            continue
        if inside_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                inside_string = False
            continue
        if character == '"':
            inside_string = True
        elif character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def parse_json_with_format_tolerance(raw_content: str) -> tuple[dict[str, Any], str]:
    """只修复JSON外包装，不改aspect或sentiment等模型语义。

    顺序为：直接解析；去掉完整Markdown代码围栏；提取第一个平衡JSON对象。
    返回解析后的对象和实际使用的解析方法，便于审计。
    """

    cleaned = raw_content.lstrip("\ufeff").strip()
    candidates: list[tuple[str, str]] = [(cleaned, "direct")]
    fenced = re.fullmatch(
        r"```(?:json)?\s*(.*?)\s*```",
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if fenced:
        candidates.append((fenced.group(1).strip(), "markdown_fence_removed"))
    extracted = first_balanced_json_object(cleaned)
    if extracted and extracted != cleaned:
        candidates.append((extracted, "balanced_object_extracted"))

    last_error: json.JSONDecodeError | None = None
    for candidate, method in candidates:
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_error = exc
            continue
        if not isinstance(data, dict):
            raise ValueError("模型JSON顶层不是对象")
        return data, method

    raise ValueError(f"模型输出不是合法 JSON：{last_error}") from last_error


def validate_prediction(
    raw_content: str, tweet_text: str
) -> tuple[dict[str, Any], str]:
    """容错解析外包装，再严格验证标签、字段和方面文本；绝不修复语义。"""

    data, parse_method = parse_json_with_format_tolerance(raw_content)

    if not isinstance(data, dict) or set(data) != {"pairs"}:
        raise ValueError('顶层必须是且只能是 {"pairs": [...]}')
    pairs = data["pairs"]
    if not isinstance(pairs, list):
        raise ValueError('"pairs" 必须是数组')

    seen_pairs: set[tuple[str, str]] = set()
    for index, pair in enumerate(pairs):
        if not isinstance(pair, dict) or set(pair) != {"aspect", "sentiment"}:
            raise ValueError(
                f"pairs[{index}] 必须且只能包含 aspect 和 sentiment 两个字段"
            )
        aspect = pair["aspect"]
        sentiment = pair["sentiment"]
        if not isinstance(aspect, str) or not aspect or aspect != aspect.strip():
            raise ValueError(f"pairs[{index}].aspect 必须是非空且无首尾空格的字符串")
        if aspect not in tweet_text:
            raise ValueError(
                f"pairs[{index}].aspect={aspect!r} 不是推文中的精确连续子串"
            )
        if sentiment not in ALLOWED_SENTIMENTS:
            raise ValueError(
                f"pairs[{index}].sentiment={sentiment!r} 不在允许标签集合中"
            )
        pair_key = (aspect, sentiment)
        if pair_key in seen_pairs:
            raise ValueError(f"模型重复输出了相同 pair：{pair_key!r}")
        seen_pairs.add(pair_key)
    return data, parse_method


def parse_structurally_valid_pairs(
    raw_content: str,
) -> tuple[dict[str, Any], str]:
    """解析可保存的pairs JSON，但不要求aspect已经对齐到原文span。"""

    data, parse_method = parse_json_with_format_tolerance(raw_content)
    if not isinstance(data, dict) or set(data) != {"pairs"}:
        raise ValueError('顶层必须是且只能是 {"pairs": [...]}')
    pairs = data["pairs"]
    if not isinstance(pairs, list):
        raise ValueError('"pairs" 必须是数组')

    seen_pairs: set[tuple[str, str]] = set()
    for index, pair in enumerate(pairs):
        if not isinstance(pair, dict) or set(pair) != {"aspect", "sentiment"}:
            raise ValueError(
                f"pairs[{index}] 必须且只能包含 aspect 和 sentiment 两个字段"
            )
        aspect = pair["aspect"]
        sentiment = pair["sentiment"]
        if not isinstance(aspect, str) or not aspect or aspect != aspect.strip():
            raise ValueError(f"pairs[{index}].aspect 必须是非空且无首尾空格的字符串")
        if sentiment not in ALLOWED_SENTIMENTS:
            raise ValueError(
                f"pairs[{index}].sentiment={sentiment!r} 不在允许标签集合中"
            )
        pair_key = (aspect, sentiment)
        if pair_key in seen_pairs:
            raise ValueError(f"模型重复输出了相同 pair：{pair_key!r}")
        seen_pairs.add(pair_key)
    return data, parse_method


def create_client() -> Any:
    """读取环境变量并创建指向OpenAI 兼容端点的 OpenAI 客户端。
        import os
        from openai import OpenAI

        client = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY"),
            base_url="https://api.openai.com/v1",
        )
        封装为client = create_client()"""

    api_key = os.environ.get(API_KEY_ENV, "").strip()
    if not api_key:
        raise RuntimeError(
            f"未设置 {API_KEY_ENV}。PowerShell 示例："
            f'$env:{API_KEY_ENV}="你的密钥"'
        )
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "缺少 openai 包，请先运行：python -m pip install -U openai"
        ) from exc
    return OpenAI(api_key=api_key, base_url=BASE_URL, timeout=180.0, max_retries=0)


class FatalAPIError(RuntimeError):
    """认证、额度或请求配置错误，不能当作单条预测失败跳过。"""


class PredictionFailure(RuntimeError):
    def __init__(self, errors: list[str]):
        super().__init__(f"达到最大尝试次数或样本被拦截，最后错误：{errors[-1]}")
        self.attempt_errors = errors


def classify_api_error(exc: Exception) -> str:
    body = getattr(exc, "body", None)
    error = body.get("error", body) if isinstance(body, dict) else {}
    code = error.get("code") if isinstance(error, dict) else None
    status = getattr(exc, "status_code", None)
    text = str(exc).lower()
    if code in {"content_filter", "content_policy_violation", "data_inspection_failed"} or "data_inspection_failed" in text:
        return "sample"
    if status in {400, 401, 402, 403, 404, 422} or code in {
        "insufficient_quota", "credit_balance_exhausted", "organization_spend_limit_exceeded",
        "project_spend_limit_exceeded", "organization_usage_limit_exceeded",
    } or "insufficient balance" in text or "insufficient_quota" in text:
        return "fatal"
    return "retry"


def request_prediction(
    client: Any,
    text: str,
    image_path: Path,
    few_shot_messages: list[dict[str, Any]],
    *,
    model: str,
    max_tokens: int,
    max_retries: int,
    temperature: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """调用GPT API：先放固定dev示例，再放当前test文本和图片。"""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("推文文本不能为空")
    image_data_url = image_to_data_url(image_path)
    last_error: Exception | None = None
    attempt_errors: list[str] = []
    last_unaligned_prediction: dict[str, Any] | None = None
    last_unaligned_parse_method: str | None = None
    last_unaligned_error: str | None = None
    last_unaligned_response_audit: dict[str, Any] | None = None
    fatal_api_error = False

    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    *few_shot_messages,
                    {
                        "role": "user",
                        # 最终查询只有test原始文本和图片，不含test标签或元数据。
                        "content": [
                            {"type": "text", "text": text},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": image_data_url,
                                },
                            },
                        ],
                    },
                ],
                stream=False,
                reasoning_effort="none",
                response_format={"type": "json_object"},
                temperature=temperature,
                max_completion_tokens=max_tokens,
            )
            choice = response.choices[0]
            if choice.finish_reason == "length":
                raise ValueError("输出因 max_tokens 限制被截断")
            content = choice.message.content
            if not isinstance(content, str) or not content.strip():
                raise ValueError("API 返回了空的最终回答")
            try:
                prediction, parse_method = validate_prediction(content.strip(), text)
            except ValueError as validation_error:
                # 只保留结构合法但无法严格对齐到原文span的原始pairs。
                try:
                    unaligned_prediction, unaligned_parse_method = (
                        parse_structurally_valid_pairs(content.strip())
                    )
                except ValueError:
                    pass
                else:
                    last_unaligned_prediction = unaligned_prediction
                    last_unaligned_parse_method = unaligned_parse_method
                    last_unaligned_error = str(validation_error)
                    unaligned_usage = (
                        response.usage.model_dump()
                        if response.usage is not None
                        else {}
                    )
                    unaligned_reasoning_content = (
                        getattr(choice.message, "reasoning_content", None) or ""
                    )
                    last_unaligned_response_audit = {
                        "finish_reason": choice.finish_reason,
                        "response_model": response.model,
                        "system_fingerprint": getattr(
                            response, "system_fingerprint", None
                        ),
                        "reasoning_content_present": bool(
                            unaligned_reasoning_content
                        ),
                        "reasoning_content_characters": len(
                            unaligned_reasoning_content
                        ),
                        "usage": unaligned_usage,
                    }
                raise
            usage = response.usage.model_dump() if response.usage is not None else {}
            reasoning_content = (
                getattr(choice.message, "reasoning_content", None) or ""
            )
            audit = {
                "attempt_count": attempt,
                "previous_attempt_errors": attempt_errors,
                "parse_method": parse_method,
                "finish_reason": choice.finish_reason,
                "response_model": response.model,
                "system_fingerprint": getattr(response, "system_fingerprint", None),
                "reasoning_content_present": bool(reasoning_content),
                "reasoning_content_characters": len(reasoning_content),
                "usage": usage,
            }
            return prediction, audit
        except Exception as exc:  # SDK 网络/限流错误和结构错误均用同一策略重试
            last_error = exc
            attempt_errors.append(str(exc))
            error_text = str(exc)
            error_kind = classify_api_error(exc)
            if error_kind == "fatal":
                raise FatalAPIError(f"API配置、认证或额度错误：{exc}") from exc
            if error_kind == "sample":
                fatal_api_error = True
                break
            if attempt == max_retries:
                break
            delay = min(2 ** (attempt - 1), 30)
            log(
                f"调用或结果校验失败（第 {attempt}/{max_retries} 次）：{exc}；"
                f"{delay} 秒后以完全相同的输入重试"
            )
            time.sleep(delay)

    if (
        not fatal_api_error
        and last_unaligned_prediction is not None
        and last_unaligned_parse_method is not None
        and last_unaligned_response_audit is not None
    ):
        audit = {
            "attempt_count": len(attempt_errors),
            "previous_attempt_errors": attempt_errors,
            "parse_method": last_unaligned_parse_method,
            **last_unaligned_response_audit,
            "validation_status": "surface_span_not_exact",
            "validation_error": last_unaligned_error,
            "saved_raw_response": True,
        }
        return last_unaligned_prediction, audit

    raise PredictionFailure(attempt_errors) from last_error


def resolve_processed_image_path(raw_image_path: str, data_root: Path) -> Path:
    """读取 processed 中图片数据
    把 JSONL 中的 image_path 转换成真正的绝对路径。

    当前 JSONL 保存的是类似 ``data/Image/twitter15/test/74960.jpg`` 的相对路径。
    data_root 是 ``.../jmasa_caption_api/data``，所以它的父目录就是
    ``.../jmasa_caption_api``；二者拼接后得到实际图片绝对路径。
    """

    path = Path(raw_image_path)
    if not path.is_absolute():
        path = data_root.parent / path
    return path.resolve()


def load_processed_samples(
    input_jsonl: Path,
    data_root: Path,
    expected_dataset: str,
    expected_split: str,
) -> list[TweetSample]:
    """整理 processed 中的 sample_id、text、image_path 三个字段供本地调度；gold_pairs、
    pair_count、dataset、split 和 image_id 均不会进入 API 消息。
    """

    if not input_jsonl.is_file():
        raise FileNotFoundError(f"processed JSONL 不存在：{input_jsonl}")

    samples: list[TweetSample] = []
    seen_sample_ids: set[str] = set()
    with input_jsonl.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                raise ValueError(f"第 {line_number} 行为空：{input_jsonl}")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"第 {line_number} 行不是合法 JSON：{input_jsonl}"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(f"第 {line_number} 行必须是 JSON 对象：{input_jsonl}")

            sample_id = row.get("sample_id")
            dataset = row.get("dataset")
            split = row.get("split")
            text = row.get("text")
            raw_image_path = row.get("image_path")

            if not isinstance(sample_id, str) or not sample_id:
                raise ValueError(f"第 {line_number} 行缺少有效 sample_id：{input_jsonl}")
            if sample_id in seen_sample_ids:
                raise ValueError(f"发现重复 sample_id={sample_id!r}：{input_jsonl}")
            if dataset != expected_dataset or split != expected_split:
                raise ValueError(
                    f"第 {line_number} 行的 dataset/split 为 {dataset}/{split}，"
                    f"预期为 {expected_dataset}/{expected_split}"
                )
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"第 {line_number} 行缺少有效 text：{input_jsonl}")
            if not isinstance(raw_image_path, str) or not raw_image_path:
                raise ValueError(f"第 {line_number} 行缺少有效 image_path：{input_jsonl}")

            image_path = resolve_processed_image_path(raw_image_path, data_root)
            if not image_path.is_file():
                raise FileNotFoundError(
                    f"第 {line_number} 行引用的图片不存在：{image_path}"
                )

            # 故意不读取 row["gold_pairs"] 和 row["pair_count"]，防止标签泄漏。
            samples.append(
                TweetSample(
                    sample_id=sample_id,
                    text=text,
                    image_path=image_path,
                )
            )
            seen_sample_ids.add(sample_id)
    return samples


def dataset_specs(
    data_root: Path, dataset: str, split: str
) -> list[tuple[str, Path]]:
    """决定本次要处理哪些数据集
    返回所选 processed JSONL 的数据集名和绝对路径。"""

    names = ["twitter2015", "twitter2017"] if dataset == "all" else [dataset]
    return [
        (name, (data_root / "processed" / name / f"{split}.jsonl").resolve())
        for name in names
    ]


def read_completed_output(output_path: Path) -> int:
    """保存结果和断点续跑
    校验已有 JSONL，并返回可安全续跑的已完成行数。"""

    if not output_path.exists():
        return 0
    completed = 0
    with output_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                raise ValueError(f"已有输出第 {line_number} 行为空：{output_path}")
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"已有输出第 {line_number} 行不是合法 JSON：{output_path}"
                ) from exc
            if not isinstance(data, dict) or set(data) != {"pairs"}:
                raise ValueError(
                    f"已有输出第 {line_number} 行不是纯 pairs 对象：{output_path}"
                )
            completed += 1
    return completed


def append_jsonl(output_path: Path, prediction: dict[str, Any]) -> None:
    """保存文件
    逐条落盘，使中断后的成功结果可用于断点续跑。"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(prediction, ensure_ascii=False, separators=(",", ":")))
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())


def count_audit_rows(audit_path: Path) -> int:
    """检查V2审计JSONL并返回完整行数。"""

    if not audit_path.exists():
        return 0
    count = 0
    with audit_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                raise ValueError(f"审计文件第 {line_number} 行为空：{audit_path}")
            data = json.loads(line)
            if not isinstance(data, dict) or "sample_id" not in data:
                raise ValueError(f"审计文件第 {line_number} 行结构错误：{audit_path}")
            count += 1
    return count


def validate_existing_audit_config(
    audit_path: Path,
    *,
    demo_seed: int,
    demo_sample_ids: list[str],
    request_config: dict[str, Any],
) -> None:
    """防止断点续跑时把不同few-shot配置写进同一输出文件。"""

    if not audit_path.exists():
        return
    expected = {
        "few_shot_count": FEW_SHOT_COUNT,
        "few_shot_source_split": DEMO_SPLIT,
        "few_shot_seed": demo_seed,
        "few_shot_sample_ids": demo_sample_ids,
        **request_config,
    }
    with audit_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            data = json.loads(line)
            for key, expected_value in expected.items():
                if data.get(key) != expected_value:
                    raise ValueError(
                        f"审计文件第 {line_number} 行的 {key} 与当前配置不同；"
                        "请改用新的--output-dir，或确认后使用--overwrite。"
                    )


def run_single(args: argparse.Namespace) -> int:
    """使用指定数据集的固定dev示例预测一条自定义图文样本。"""

    data_root = args.data_root.expanduser().resolve()
    demo_jsonl = (
        data_root / "processed" / args.demo_dataset / f"{DEMO_SPLIT}.jsonl"
    ).resolve()
    examples = load_few_shot_examples(
        demo_jsonl,
        data_root,
        args.demo_dataset,
        FEW_SHOT_COUNT,
        args.demo_seed,
    )
    few_shot_messages = build_few_shot_messages(examples)
    client = create_client()
    prediction, _audit = request_prediction(
        client,
        args.text,
        args.image,
        few_shot_messages,
        model=args.model,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        max_retries=args.max_retries,
    )
    print(json.dumps(prediction, ensure_ascii=False, separators=(",", ":")))
    return 0


def run_dataset(args: argparse.Namespace) -> int:
    """ 组织“整个数据集”的运行流程 """
    data_root = args.data_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    prepared: list[
        tuple[str, list[TweetSample], list[FewShotExample], Path, Path]
    ] = []

    for name, input_jsonl in dataset_specs(data_root, args.dataset, args.split):
        samples = load_processed_samples(
            input_jsonl=input_jsonl,
            data_root=data_root,
            expected_dataset=name,
            expected_split=args.split,
        )
        if args.max_samples is not None:
            samples = samples[: args.max_samples]

        demo_jsonl = (
            data_root / "processed" / name / f"{DEMO_SPLIT}.jsonl"
        ).resolve()
        examples = load_few_shot_examples(
            demo_jsonl,
            data_root,
            name,
            FEW_SHOT_COUNT,
            args.demo_seed,
        )

        output_path = output_dir / f"{name}_{args.split}_{args.model}_jmasa.jsonl"
        audit_path = output_dir / f"{name}_{args.split}_{args.model}_jmasa_audit.jsonl"
        prepared.append((name, samples, examples, output_path, audit_path))
        log(
            f"{name}/{args.split}: 从 {input_jsonl} 读取 {len(samples)} 个图文样本；"
            f"输出：{output_path}"
        )
        log(
            f"few-shot：从 {demo_jsonl} 使用seed={args.demo_seed}固定抽取"
            f"{FEW_SHOT_COUNT}条；sample_id="
            + ", ".join(example.sample_id for example in examples)
        )
        log(f"API审计：{audit_path}")
        if samples:
            first = samples[0]
            log(f"  首条 sample_id：{first.sample_id}")
            log(f"  首条 text：{first.text}")
            log(f"  首条 image_path 绝对路径：{first.image_path}")

    if args.dry_run:
        log(
            "dry-run 完成：processed JSONL 结构和所有引用图片均已检查；"
            "未调用 API。"
        )
        return 0

    client = create_client()
    grand_prompt_tokens = 0
    grand_completion_tokens = 0
    grand_skipped = 0

    for name, samples, examples, output_path, audit_path in prepared:
        if args.overwrite and output_path.exists():
            output_path.unlink()
        if args.overwrite and audit_path.exists():
            audit_path.unlink()
        completed = read_completed_output(output_path)
        audit_completed = count_audit_rows(audit_path)
        demo_sample_ids = [example.sample_id for example in examples]
        request_config = {
            "model_requested": args.model,
            "temperature_requested": args.temperature,
            "reasoning_effort": "none",
            "max_completion_tokens": args.max_tokens,
            "image_detail": "default (omitted)",
            "response_format": "json_object",
            "api_base_url": BASE_URL,
            "prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
            "test_jsonl_sha256": hashlib.sha256((data_root / "processed" / name / f"{args.split}.jsonl").read_bytes()).hexdigest(),
            "dev_jsonl_sha256": hashlib.sha256((data_root / "processed" / name / "dev.jsonl").read_bytes()).hexdigest(),
            "max_attempts": args.max_retries,
            "skip_failed": args.skip_failed,
        }
        validate_existing_audit_config(
            audit_path,
            demo_seed=args.demo_seed,
            demo_sample_ids=demo_sample_ids,
            request_config=request_config,
        )
        if audit_completed != completed:
            raise ValueError(
                f"预测有 {completed} 行但审计有 {audit_completed} 行；"
                f"请检查：{output_path} 和 {audit_path}"
            )
        if completed > len(samples):
            raise ValueError(
                f"已有输出 {completed} 行，但当前只选中 {len(samples)} 个样本：{output_path}"
            )
        if completed:
            log(f"{name}: 检测到 {completed} 条有效结果，从下一条自动续跑。")

        # dev示例图片只编码一次；所有test请求复用完全相同的示例消息。
        few_shot_messages = build_few_shot_messages(examples)

        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            for batch_start in range(completed, len(samples), args.workers):
                batch_indices = list(
                    range(batch_start, min(batch_start + args.workers, len(samples)))
                )
                futures = {}
                for zero_index in batch_indices:
                    sample = samples[zero_index]
                    display_index = zero_index + 1
                    log(
                        f"[{name} {args.split}] 提交 {display_index}/{len(samples)} "
                        f"{sample.sample_id} | {sample.image_path}"
                    )
                    futures[zero_index] = executor.submit(
                        request_prediction,
                        client,
                        sample.text,
                        sample.image_path,
                        few_shot_messages,
                        model=args.model,
                        max_tokens=args.max_tokens,
        temperature=args.temperature,
                        max_retries=args.max_retries,
                    )

                # 即使并发完成顺序不同，也必须按 processed JSONL 原顺序写入。
                for zero_index in batch_indices:
                    sample = samples[zero_index]
                    try:
                        prediction, audit = futures[zero_index].result()
                    except Exception as exc:
                        if isinstance(exc, FatalAPIError) or not args.skip_failed:
                            raise
                        # 不能真正省略这一行，否则后续预测会与gold样本错位。
                        # 空pairs是保守占位：评估时该样本按未预测出任何方面处理。
                        error_message = f"{type(exc).__name__}: {exc}"
                        prediction = {"pairs": []}
                        audit = {
                            "status": "skipped_api_failure",
                            "placeholder_prediction": True,
                            "skip_reason": error_message,
                            "attempt_count": len(getattr(exc, "attempt_errors", [error_message])),
                            "previous_attempt_errors": getattr(exc, "attempt_errors", [error_message]),
                            "parse_method": None,
                            "finish_reason": None,
                            "response_model": None,
                            "system_fingerprint": None,
                            "reasoning_content_present": False,
                            "reasoning_content_characters": 0,
                            "usage": {},
                        }
                        grand_skipped += 1
                        log(
                            f"[{name} {args.split}] 跳过 {zero_index + 1}/"
                            f"{len(samples)} {sample.sample_id}；已写入空pairs占位；"
                            f"原因：{error_message}"
                        )
                    append_jsonl(output_path, prediction)
                    append_jsonl(
                        audit_path,
                        {
                            "sample_id": sample.sample_id,
                            "dataset": name,
                            "split": args.split,
                            "model_requested": args.model,
                            "thinking": "disabled",
                            "reasoning_effort": "none",
                            "max_tokens": args.max_tokens,
                            "few_shot_count": FEW_SHOT_COUNT,
                            "few_shot_source_split": DEMO_SPLIT,
                            "few_shot_seed": args.demo_seed,
                            "few_shot_sample_ids": demo_sample_ids,
                            **request_config,
                            **audit,
                        },
                    )
                    log(
                        f"[{name} {args.split}] 已写入 "
                        f"{zero_index + 1}/{len(samples)}"
                    )
                    usage = audit.get("usage") or {}
                    if usage:
                        grand_prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
                        grand_completion_tokens += int(
                            usage.get("completion_tokens", 0) or 0
                        )

    log(
        "全部完成。当前进程累计 token："
        f"prompt={grand_prompt_tokens}, completion={grand_completion_tokens}；"
        f"跳过并占位={grand_skipped}。"
    )
    return 0

# 命令行
def add_api_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default=MODEL, help=f"模型名（默认：{MODEL}）")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE,
                        help="采样温度，范围0–2；默认0.3，显式关闭推理")
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"关闭thinking后的最大生成 token（默认：{DEFAULT_MAX_TOKENS}）",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_MAX_RETRIES,
        help=f"API 或格式失败最大尝试次数（默认：{DEFAULT_MAX_RETRIES}）",
    )

# 命令行
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="用GPT-5.6 Terra对Twitter-2015/2017执行40-shot图文JMASA预测"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    single = subparsers.add_parser("single", help="预测一条自定义图文样本")
    single.add_argument("--text", required=True, help="完整推文文本")
    single.add_argument("--image", type=Path, required=True, help="本地图像路径")
    single.add_argument(
        "--demo-dataset",
        choices=("twitter2015", "twitter2017"),
        default="twitter2015",
        help="单样本模式使用哪个数据集的dev示例（默认：twitter2015）",
    )
    single.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help=f"数据根目录（默认绝对路径：{DEFAULT_DATA_ROOT}）",
    )
    single.add_argument(
        "--demo-seed",
        type=int,
        default=DEFAULT_DEMO_SEED,
        help=f"dev示例固定随机种子（默认：{DEFAULT_DEMO_SEED}）",
    )
    add_api_options(single)
    single.set_defaults(handler=run_single)

    dataset = subparsers.add_parser(
        "dataset", help="批量预测 data/processed 中的 Twitter-2015/2017 JSONL"
    )
    dataset.add_argument(
        "--dataset",
        choices=("twitter2015", "twitter2017", "all"),
        default="all",
        help="选择数据集（默认：all）",
    )
    dataset.add_argument(
        "--split",
        choices=("test",),
        default="test",
        help="目标划分固定为test；dev专门作为few-shot示例池",
    )
    dataset.add_argument(
        "--demo-seed",
        type=int,
        default=DEFAULT_DEMO_SEED,
        help=f"dev示例固定随机种子（默认：{DEFAULT_DEMO_SEED}）",
    )
    dataset.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help=f"数据根目录（默认绝对路径：{DEFAULT_DATA_ROOT}）",
    )
    dataset.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"预测输出目录（默认绝对路径：{DEFAULT_OUTPUT_DIR}）",
    )
    dataset.add_argument(
        "--max-samples",
        type=int,
        help="每个数据集最多预测前 N 条；适合先做小规模冒烟测试",
    )
    dataset.add_argument(
        "--workers",
        type=int,
        default=1,
        help="并发 API 请求数（默认：1；输出仍严格保持原数据顺序）",
    )
    dataset.add_argument(
        "--overwrite",
        action="store_true",
        help="删除同名已有输出并从头预测；默认自动断点续跑",
    )
    dataset.add_argument(
        "--skip-failed",
        action="store_true",
        help=(
            "单条样本达到最大重试次数后写入空pairs占位并继续；"
            "默认仍立即报错停止"
        ),
    )
    dataset.add_argument(
        "--dry-run",
        action="store_true",
        help="只检查 processed JSONL 和图片，不读取密钥、不调用 API、不写输出",
    )
    add_api_options(dataset)
    dataset.set_defaults(handler=run_dataset)
    return parser

# 命令行
def validate_cli_args(args: argparse.Namespace) -> None:
    if not math.isfinite(args.temperature) or not 0 <= args.temperature <= 2:
        raise ValueError("--temperature 必须为0到2之间的有限数值")
    if args.max_tokens < 1:
        raise ValueError("--max-tokens 必须大于 0")
    if args.max_retries < 1:
        raise ValueError("--max-retries 必须大于 0")
    if getattr(args, "max_samples", None) is not None and args.max_samples < 1:
        raise ValueError("--max-samples 必须大于 0")
    if getattr(args, "workers", 1) < 1:
        raise ValueError("--workers 必须大于 0")

# 命令行
def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    validate_cli_args(args)
    return int(args.handler(args))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        log("用户中断。已经写入的完整 JSONL 行会保留，下次可直接续跑。")
        raise SystemExit(130)
    except Exception as error:
        log(f"错误：{error}")
        raise SystemExit(1)

