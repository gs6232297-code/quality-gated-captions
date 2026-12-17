# Quality-Gated Task-Oriented Captions for JMASA

Code for data preparation, task-oriented caption generation, quality gating and refinement, frozen-model prediction, and joint multimodal aspect–sentiment evaluation.

## Repository layout

```text
scripts/
  data/build_jmasa_samples.py
  captions/generate_qwen3vl_captions.py
  captions/quality_gate_and_refine.py
  prediction/predict_no_caption_deepseek.py
  prediction/predict_no_caption_qwen.py
  prediction/predict_no_caption_gpt.py
  prediction/predict_with_caption_deepseek.py
  prediction/predict_with_caption_qwen.py
  prediction/predict_with_caption_gpt.py
  evaluation/evaluate_jmasa.py
data/       # local datasets and images, excluded from Git
outputs/    # generated captions, predictions and metrics, excluded from Git
```

Run the commands below from the repository root. Default data and output paths are resolved relative to the repository root.

## Setup

Use Python 3.10 or newer and install the dependency.

```bash
python -m pip install -r requirements.txt
```

Set API keys in environment variables. Caption generation and Qwen prediction use `DASHSCOPE_API_KEY`, the gate uses `ZHIPU_API_KEY`, DeepSeek prediction uses `DEEPSEEK_API_KEY`, and GPT prediction uses `OPENAI_API_KEY`. Configure provider endpoints as described in each script. Never commit keys.

## Data layout

Obtain the Twitter2015 and Twitter2017 data under their applicable terms. Place the four-line annotation files in `data/text/twitter2015/{train,dev,test}.txt` and `data/text/twitter2017/{train,dev,test}.txt`. Place images in the expected split folders under `data/Image/twitter15/` and `data/Image/twitter17/`. The preparation script writes `data/processed/<dataset>/<split>.jsonl`. Image paths in these records are relative to the repository root.

## Workflow

Caption generation, gating and prediction call paid APIs. Check model access, paths and budget before running them.

### 1. Prepare data

```bash
python scripts/data/build_jmasa_samples.py --dataset all
```

### 2. Generate initial captions

```bash
python scripts/captions/generate_qwen3vl_captions.py --dataset all --split test
python scripts/captions/generate_qwen3vl_captions.py --dataset all --split dev
```

The second command generates captions for the full development split and can incur substantial cost. The prediction scripts select 40 development examples using seed 42 by default. Captions for those exact examples must be available. An existing curated 40-example CSV can also be supplied.

The generator produces Qwen captions. The reported run also used separately prepared fallback captions for a small number of failed cases. Fallback preparation scripts and experiment outputs are not included here. Use the original prepared CSVs when reproducing the reported inputs.

### 3. Assess and refine captions

The gate expects `<dataset>_<split>_initial_captions_repaired.csv`. These examples use the Qwen-only captions from step 2. To use the original prepared captions, replace `--caption-dir` with their directory. The default test input is `outputs/caption_qwen3vl_235b_instruct_v3+deepseek` and the default dev input is `outputs/caption_qwen3vl_235b_instruct_v3_dev_40shot_seed42`.

```bash
python scripts/captions/quality_gate_and_refine.py dataset --dataset all --split test --caption-dir outputs/caption_qwen3vl_235b_instruct_v3
python scripts/captions/quality_gate_and_refine.py dataset --dataset all --split dev --caption-dir outputs/caption_qwen3vl_235b_instruct_v3
```

Both commands write to `outputs/caption_qwen3vl_235b_v3_gated_glm46v_refined_qwen35_397b_v2_4` by default. Gate and refinement models can be configured with CLI options.

### 4. Predict and evaluate

The no-caption scripts use 40 development examples. The with-caption scripts accept separate test and development caption directories. Choose the appropriate files for the initial or gated condition and use a different output directory for each model and condition.

```bash
python scripts/prediction/predict_no_caption_deepseek.py dataset --dataset all --output-dir outputs/predictions/deepseek_no_caption
python scripts/prediction/predict_with_caption_deepseek.py dataset --dataset all --caption-dir outputs/caption_qwen3vl_235b_v3_gated_glm46v_refined_qwen35_397b_v2_4 --demo-caption-dir outputs/caption_qwen3vl_235b_v3_gated_glm46v_refined_qwen35_397b_v2_4 --output-dir outputs/predictions/deepseek_gated
python scripts/evaluation/evaluate_jmasa.py --dataset all --model deepseek-flash --prediction-dir outputs/predictions/deepseek_gated --output-dir outputs/evaluation/deepseek_gated
```

For initial-caption prediction, point both caption arguments to the appropriate initial-caption directories. Qwen and GPT variants are in `scripts/prediction/`. Pass the corresponding model name and prediction directory to the evaluator. Each script provides `--help` for additional options.

## Scope

Datasets, images, API responses, generated predictions and manual annotations are excluded from the repository. Exact reproduction requires the original prepared inputs, model access and the same settings. The examples show how to run the available scripts and may use different captions from the reported runs.
