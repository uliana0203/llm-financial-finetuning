# Fine-Tuning LLMs for Financial NLP

Comparing prompting strategies and fine-tuning methods (LoRA, QLoRA) on a 3-task financial classification benchmark. Local models are evaluated against cloud API baselines (DeepSeek, GPT-4o-mini).

## Tasks

| Task | Labels | Examples |
|------|--------|----------|
| `sentiment_analysis` | positive / negative / neutral / bullish / bearish | 44,209 |
| `topic_classification` | 20 categories (earnings, macro, M&A, ...) | 16,990 |
| `yes_no_question` | yes / no | 20,547 |

Dataset: [sujet-ai/Sujet-Finance-Instruct-177k](https://huggingface.co/datasets/sujet-ai/Sujet-Finance-Instruct-177k)

## Models Compared

| Model | Type | Strategy |
|-------|------|----------|
| Qwen2.5-1.5B-Instruct | Local | Zero-shot |
| Qwen2.5-1.5B-Instruct | Local | 3-shot |
| TinyLlama-1.1B-Chat | Local | Zero-shot |
| Qwen2.5-1.5B + LoRA | Local | Fine-tuned |
| Qwen2.5-1.5B + QLoRA | Local | Fine-tuned |
| DeepSeek-chat | API | Zero-shot |
| DeepSeek-chat | API | 3-shot |
| GPT-4o-mini | API | Zero-shot |
| GPT-4o-mini | API | 3-shot |

## Results

| Model | Accuracy | Macro F1 |
|-------|----------|----------|
| DeepSeek-0shot | **0.717** | **0.649** |
| DeepSeek-3shot | 0.712 | 0.630 |
| **LoRA** | **0.697** | 0.368 |
| GPT-0shot | 0.641 | 0.593 |
| GPT-3shot | 0.631 | 0.609 |
| QLoRA | 0.657 | 0.316 |
| Qwen-3shot | 0.535 | 0.363 |
| Qwen-Base | 0.475 | 0.281 |
| TinyLlama | 0.192 | 0.010 |

LoRA fine-tuning improved Qwen accuracy from **47.5% → 69.7%** (+22 pp) with 1,000 training examples and approaches DeepSeek-chat performance while running fully locally.

## Stack

- Python 3.11
- HuggingFace Transformers, Datasets
- PEFT (LoRA / QLoRA)
- TRL (SFTTrainer)
- bitsandbytes (4-bit NF4)
- scikit-learn
- OpenAI API, DeepSeek API

## Setup

```bash
git clone https://github.com/<your-username>/llm-financial-finetuning.git
cd llm-financial-finetuning
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in your API keys:

```
OPENAI_API_KEY=sk-proj-...
DEEPSEEK_API_KEY=sk-...
DEEPSEEK_BASE_URL=https://api.deepseek.com/v1
```

## Notebooks

| Notebook | Description |
|----------|-------------|
| `eda_sujet_finance.ipynb` | Exploratory data analysis - label distributions, token lengths, word frequencies |
| `finetuning_sujet_finance.ipynb` | Full fine-tuning pipeline — baselines, LoRA, QLoRA, evaluation |

## Precomputed Results

| File | Description |
|------|-------------|
| `results_df.csv` | Predictions from all 9 models on 198 inference examples |
| `latencies.json` | Average inference latency per model (seconds/query) |

These files allow reproducing the evaluation cells without re-running all models.

## Hardware

Tested on NVIDIA RTX 3050 4GB Laptop GPU. LoRA requires gradient checkpointing and batch size 1. QLoRA runs comfortably within 4 GB VRAM.
