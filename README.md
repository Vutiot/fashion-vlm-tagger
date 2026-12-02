# fashion-vlm-tagger

[![CI](https://github.com/Vutiot/fashion-vlm-tagger/actions/workflows/ci.yml/badge.svg)](https://github.com/Vutiot/fashion-vlm-tagger/actions/workflows/ci.yml)

The Python package is `article_tagging` (CLI `article-tagging`).

A reusable pipeline to fine-tune a small vision-language model (VLM) that extracts
structured attributes from product listings (title + image). It covers every step:
scrape or import listings, clean and split them, fine-tune with QLoRA, serve with
vLLM and guided JSON decoding, and evaluate with exact match.

The idea comes from leboncoin's article
[How 1 hour of fine-tuning beat 3 weeks of RAG engineering](https://medium.com/leboncoin-tech-blog/how-1-hour-of-fine-tuning-beat-3-weeks-of-rag-engineering-084dbecee49c)
(leboncoin tech, March 2026). This repo tests the same claim on a public dataset.

## Results

Task: predict 7 attributes (gender, masterCategory, subCategory, articleType,
baseColour, season, usage) for fashion products from the
[Kaggle Fashion Product Images](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small)
dataset. A prediction counts only if all 7 attributes are right (exact match).

All rows use the same 3,241 test examples. Brackets are 95% Wilson intervals.

| Model | Method | Exact match | Latency p50 |
|---|---|---:|---:|
| Qwen3-VL-2B | Prompt with the valid values (V0+) | 1.9% [1.4, 2.4] | 2.08 s |
| Mistral Small 4 (119B MoE, API) | Best hand-tuned prompt (combined) | 38.5% [36.8, 40.2] | 0.56 s |
| **Qwen3-VL-2B** | **QLoRA fine-tune (V2)** | **64.2% [62.6, 65.9]** | 1.55 s |
| **Qwen3-VL-8B** | **QLoRA fine-tune (V3)** | **68.2% [66.6, 69.8]** | 7.03 s |

- The fine-tuned 2B model beats the best Mistral prompt by **25.8 points** [23.8, 27.7].
  On a 500-example subset, Mistral with 1,000 training examples in the prompt reaches
  46.4%, still 16.6 points below V2, and costs about 36 times more than the combined
  prompt.
- The 8B fine-tune adds **3.9 points** over the 2B (paired bootstrap, [2.6, 5.2]),
  mostly on season, Apparel and Footwear. It is about 4.5 times slower here, partly
  because V3 runs on a 4-bit base while V2 runs merged in FP16.
- Removing the 348 test titles that also appear in train does not change the ranking
  (V2 67.1%, V3 71.6%).
- The image adds 7.9 points to V2 (56.4% without it).
- Local latency is measured on a Quadro RTX 5000, one example at a time, without vLLM
  or batching. API latency depends on the network and the provider's load.

Full details, the dataset split and every past run are in
[reports/EXPERIMENTS.md](reports/EXPERIMENTS.md) (Run 9 for these numbers). Per-attribute
and per-category tables are in [reports/full_comparison.md](reports/full_comparison.md)
and [reports/full_comparison_v2_v3.md](reports/full_comparison_v2_v3.md). Every
prediction is saved under `reports/full_*/predictions.jsonl`.

## Pipeline

```
Scrape / import  ->  Prepare  ->  Train (QLoRA)  ->  Serve (vLLM)  ->  Evaluate
 configs/sites/       clean,       Unsloth + TRL      guided_json      exact match,
 CSV importer         split,                          prefix cache     per attribute
                      chat format
```

| Package | Role |
|---|---|
| `article_tagging.scraping` | Static (httpx + BeautifulSoup) and dynamic (Playwright) scrapers driven by YAML, image download, CSV/JSON import |
| `article_tagging.dataset` | Cleaning, deduplication, train/val/test split, chat-format conversion, image preprocessing |
| `article_tagging.training` | Unsloth model loading in 4-bit, SFTTrainer loop, adapter export and merge |
| `article_tagging.inference` | vLLM launcher, guided JSON schema from the dataset schema, async client |
| `article_tagging.evaluation` | Exact match, per-attribute accuracy, Wilson intervals, paired bootstrap, reports |

## Quick start

Python 3.11 or later. Training needs a CUDA GPU; the 2B model trains in about 5 GB of
VRAM with 4-bit QLoRA.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[training,serving]"     # or ".[all]"

# 1. Get data: scrape a site described in YAML, or import a CSV (see reports/EXPERIMENTS.md)
article-tagging scrape --config configs/sites/books_toscrape.yaml

# 2. Clean, split and format into chat conversations
article-tagging prepare --config configs/dataset_fashion.yaml \
  --raw-data data/raw/fashion/listings.jsonl \
  --output-dir data/processed/fashion --image-dir data/raw/fashion/images

# 3. Fine-tune
article-tagging train --config configs/training_fashion.yaml --dataset data/processed/fashion

# 4. Serve with vLLM and guided JSON decoding
article-tagging serve --config configs/serving_fashion_adapter.yaml

# 5. Evaluate, or predict one listing
article-tagging evaluate --config configs/eval_v2_guided.yaml
article-tagging predict --schema configs/schemas/fashion.yaml --title "Nike Men Blue Tshirt"
```

The full-test numbers above come from `scripts/eval_full.py` and
`scripts/summarize_full.py`; the exact commands are at the end of Run 9 in
[reports/EXPERIMENTS.md](reports/EXPERIMENTS.md).

## Using another dataset

1. Describe the attributes in a schema, like
   [configs/schemas/fashion.yaml](configs/schemas/fashion.yaml): each attribute is an
   `enum` (with its values), a `string` or a `number`. The same schema drives
   cleaning, the system prompt and the guided JSON schema.
2. Describe the site in `configs/sites/` (see
   [configs/sites/_reference.yaml](configs/sites/_reference.yaml)), or import a CSV
   with `article_tagging.scraping.importers.import_csv`.
3. Point a dataset config at the schema and run the steps above.

## Development

```bash
pip install -e ".[dev]"
pytest
```

The tests cover metrics, confidence intervals, schema generation, cleaning and chat
formatting. They need no GPU and run in CI on every push.

## License

[MIT](LICENSE)
