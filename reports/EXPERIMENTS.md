# Experiment Log

## Project

**ArticleTagging** — Fine-tuning Qwen3-VL-2B for structured attribute extraction from fashion product listings (title + image).

Inspired by [How 1 hour of fine-tuning beat 3 weeks of RAG engineering](https://medium.com/leboncoin-tech-blog/how-1-hour-of-fine-tuning-beat-3-weeks-of-rag-engineering-084dbecee49c) (leboncoin tech, Mar 2026).

## Reproducing Results

### Prerequisites

```bash
# 1. Create venv and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[training]"
pip install qwen-vl-utils

# 2. Download dataset (requires Kaggle API key in ~/.kaggle/kaggle.json)
mkdir -p data/raw/fashion
kaggle datasets download paramaggarwal/fashion-product-images-small \
  -p data/raw/fashion/ --unzip

# 3. Import CSV to JSONL
python3 -c "
from pathlib import Path
from article_tagging.scraping.importers import import_csv, export_jsonl, ImportMapping

mapping = ImportMapping(
    title_field='productDisplayName',
    image_field='id',
    attribute_fields={
        'gender': 'gender', 'masterCategory': 'masterCategory',
        'subCategory': 'subCategory', 'articleType': 'articleType',
        'baseColour': 'baseColour', 'season': 'season', 'usage': 'usage',
    },
)
listings = import_csv(Path('data/raw/fashion/styles.csv'), mapping)
for l in listings:
    if l.image_urls:
        path = Path(f'data/raw/fashion/images/{l.image_urls[0]}.jpg')
        # 5 listings have no image file. They must be dropped here: keeping them
        # changes the seed-42 shuffle, so every split changes (see Run 9).
        l.image_urls = [str(path)] if path.exists() else []
export_jsonl(listings, Path('data/raw/fashion/listings.jsonl'))
"

# 4. Prepare dataset (clean, split, format)
article-tagging prepare \
  --config configs/dataset_fashion.yaml \
  --raw-data data/raw/fashion/listings.jsonl \
  --output-dir data/processed/fashion \
  --image-dir data/raw/fashion/images
```

### Run V0 and V0+ baselines

```bash
source .venv/bin/activate

# Both V0 and V0+ on 50 samples (default, ~5 min)
python scripts/eval_baseline.py

# Only V0+ on 100 samples
python scripts/eval_baseline.py --run v0+ --samples 100

# Full test set (3241 samples, ~3 hours)
python scripts/eval_baseline.py --samples 0

# Custom paths
python scripts/eval_baseline.py \
  --test-data data/processed/fashion/test.jsonl \
  --schema configs/schemas/fashion.yaml \
  --output-dir reports/ \
  --seed 42
```

Results are saved to `reports/v0_baseline/` and `reports/v0_plus_prompt/`.

---

## Dataset

**Source**: [Kaggle Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small)

| Metric | Value |
|--------|-------|
| Raw listings | 44,446 |
| After cleaning | 32,398 |
| Dropped (invalid attrs) | 843 |
| Dropped (duplicates) | 11,200 |
| Dropped (no image) | 5 |
| Train | 25,918 |
| Val | 3,239 |
| Test | 3,241 |

**Split method**: random 80/10/10 (seed 42). The config asks for a split stratified by
`masterCategory`, but `splitting.py` falls back to a random split because one
category has a single row. Deduplication only removes rows with the same title
*and* the same attributes, so 348 of the 3,241 test titles (10.7%, ignoring case)
also appear in train. Run 9 reports scores with and without them.

`sha256(test.jsonl)` = `86d99af412e89da9acb78cb9aa55c3c13c95d126f3f35d4db7397e7d11749b15`

### Attributes to extract (7)

| Attribute | Type | Unique values | Notes |
|-----------|------|--------------|-------|
| gender | enum | 5 | Men, Women, Boys, Girls, Unisex |
| masterCategory | enum | 7 | Apparel, Accessories, Footwear, Personal Care, ... |
| subCategory | enum | 43 | Topwear, Bottomwear, Watches, Shoes, ... |
| articleType | string | 143 | Tshirts (16%), Shirts (7%), Casual Shoes (6%), ... long tail |
| baseColour | enum | 41 | Black, White, Blue, Navy Blue, Grey, ... |
| season | enum | 4 | Summer, Winter, Fall, Spring |
| usage | enum | 8 | Casual, Sports, Formal, Ethnic, ... |

### articleType distribution (top 20 / 143)

| articleType | Count | % |
|-------------|------:|--:|
| Tshirts | 7,070 | 15.9% |
| Shirts | 3,217 | 7.2% |
| Casual Shoes | 2,846 | 6.4% |
| Watches | 2,542 | 5.7% |
| Sports Shoes | 2,036 | 4.6% |
| Kurtas | 1,844 | 4.1% |
| Tops | 1,762 | 4.0% |
| Handbags | 1,759 | 4.0% |
| Heels | 1,323 | 3.0% |
| Sunglasses | 1,073 | 2.4% |
| Wallets | 936 | 2.1% |
| Flip Flops | 916 | 2.1% |
| Sandals | 897 | 2.0% |
| Briefs | 849 | 1.9% |
| Belts | 813 | 1.8% |
| Backpacks | 724 | 1.6% |
| Socks | 686 | 1.5% |
| Formal Shoes | 637 | 1.4% |
| Perfume and Body Mist | 614 | 1.4% |
| Jeans | 609 | 1.4% |
| *... 123 more types* | | |

---

## Model

**Qwen3-VL-2B-Instruct** — 2B parameter Vision-Language Model

- Loaded in FP16 (~4 GB VRAM)
- GPU: NVIDIA RTX 4070 Laptop (8 GB VRAM)
- Inference: ~2-4s per sample (no batching, no vLLM)

---

## Experiments

### Run 1: V0 Baseline — Naive Prompt (no valid values)

**Date**: 2026-03-24
**Samples**: 50 (random from test set, seed=42)

**System prompt**:
```
You extract product attributes from the title and image.
Respond with valid JSON only.
Attributes to extract: gender, masterCategory, subCategory, articleType, baseColour, season, usage
```

**Hypothesis**: The base model can extract attributes from title + image without any guidance on valid values.

#### Results

| Attribute | Accuracy |
|-----------|----------|
| gender | 88.0% |
| baseColour | 76.0% |
| usage | 32.0% |
| articleType | 8.0% |
| masterCategory | 4.0% |
| season | 4.0% |
| subCategory | 2.0% |
| **Exact Match** | **0.0%** |

#### Per-category exact match

| Category | Exact Match |
|----------|-------------|
| Apparel | 0.0% |
| Accessories | 0.0% |
| Footwear | 0.0% |
| Personal Care | 0.0% |

#### Analysis

- **gender** (88%) and **baseColour** (76%): Model extracts these well from title text and image visual cues.
- **masterCategory** (4%), **subCategory** (2%): Model invents its own taxonomy (e.g., "Shirts" instead of "Apparel", "Plaid" instead of "Topwear").
- **articleType** (8%): Close but wrong format — "Shirt" instead of "Shirts", "Watch" instead of "Watches".
- **season** (4%): Model defaults to "All" — cannot infer season from image.
- **usage** (32%): Partially guessable from context.
- **Exact match 0%**: Not a single sample got all 7 attributes correct.

**Conclusion**: Without valid value constraints, the model understands the task but uses its own vocabulary. Matches the leboncoin article's V0 findings.

---

### Run 2: V0+ — Enum Values in Prompt

**Date**: 2026-03-24
**Samples**: 50 (same seed=42 for fair comparison)

**System prompt** (1,332 chars):
```
You extract product attributes from the title and image.
Respond with valid JSON only. Use ONLY values from the lists below.

gender (valid values): Men, Women, Boys, Girls, Unisex
masterCategory (valid values): Apparel, Accessories, Footwear, Personal Care, Free Items, Sporting Goods, Home
subCategory (valid values): Topwear, Bottomwear, Innerwear, Dress, ... (43 values)
articleType: free text string
baseColour (valid values): Black, White, Blue, Navy Blue, ... (41 values)
season (valid values): Summer, Winter, Fall, Spring
usage (valid values): Casual, Sports, Formal, Ethnic, Smart Casual, Travel, Party, Home
```

**Hypothesis**: Listing valid enum values in the prompt will force the model to use the correct taxonomy, dramatically improving category/type attributes.

#### Results

| Attribute | V0 | V0+ | Delta |
|-----------|------|------|-------|
| gender | 88.0% | 98.0% | +10.0% |
| masterCategory | 4.0% | 46.0% | **+42.0%** |
| subCategory | 2.0% | 82.0% | **+80.0%** |
| articleType | 8.0% | 10.0% | +2.0% |
| baseColour | 76.0% | 86.0% | +10.0% |
| season | 4.0% | 34.0% | **+30.0%** |
| usage | 32.0% | 84.0% | **+52.0%** |
| **Exact Match** | **0.0%** | **4.0%** | **+4.0%** |

#### Per-category exact match

| Category | V0 | V0+ | Delta |
|----------|-----|------|-------|
| Apparel | 0.0% | 9.1% | +9.1% |
| Accessories | 0.0% | 0.0% | +0.0% |
| Footwear | 0.0% | 0.0% | +0.0% |
| Personal Care | 0.0% | 0.0% | +0.0% |

#### Analysis

- **Massive improvements** on enum-constrained attributes: subCategory (+80%), usage (+52%), masterCategory (+42%), season (+30%).
- **articleType still at 10%**: Defined as free text (no enum), so no improvement. With 143 unique values, listing them all in the prompt would be impractical (leboncoin article's lesson: large label spaces overwhelm the model).
- **Exact match only 4%**: The articleType bottleneck drags down exact match since it's required for a full match.
- **gender near-perfect at 98%**: With valid values listed, the model almost never makes mistakes on simple attributes.

**Conclusion**: Enum constraints in the prompt give huge gains for structured attributes. But free-text / large-label-space attributes remain the bottleneck. This is exactly where fine-tuning should shine — the model learns the exact label vocabulary from thousands of examples.

#### Variance analysis (3 seeds x 50 samples)

To verify results are stable, V0+ was run with seeds 42, 123, and 7.

| Attribute | seed=42 | seed=123 | seed=7 | Mean | Std |
|-----------|---------|----------|--------|------|-----|
| gender | 98.0% | 100.0% | 98.0% | 98.7% | 1.2% |
| masterCategory | 46.0% | 60.0% | 54.0% | 53.3% | 7.0% |
| subCategory | 82.0% | 90.0% | 86.0% | 86.0% | 4.0% |
| articleType | 10.0% | 14.0% | 12.0% | 12.0% | 2.0% |
| baseColour | 86.0% | 82.0% | 84.0% | 84.0% | 2.0% |
| season | 34.0% | 38.0% | 30.0% | 34.0% | 4.0% |
| usage | 84.0% | 70.0% | 80.0% | 78.0% | 7.2% |
| **Exact Match** | 4.0% | 4.0% | 0.0% | 2.7% | 2.3% |
| **Avg per-attribute** | 62.9% | 64.9% | 63.4% | **63.7%** | **1.0%** |

Results are stable: average per-attribute accuracy is 63.7% +/-1.0% across seeds. The noisiest attributes are `masterCategory` and `usage` (+/-7%), which are more context-dependent. ~~50 samples is sufficient for reliable comparison.~~

> **Correction (Run 9):** 50 samples is not enough to compare methods on exact match.
> At 58%, the 95% interval is about 44% to 71%. Use the full-test results in Run 9.

---

## Next Steps

### Run 3: V2 — LoRA Fine-tuned

**Date**: 2026-03-25
**Samples**: 50 (same seed=42)

#### Training configuration

| Parameter | Value |
|-----------|-------|
| Base model | Qwen/Qwen3-VL-2B-Instruct |
| Quantization | 4-bit (bitsandbytes QLoRA) |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| Target modules | q,k,v,o,gate,up,down_proj |
| Gradient checkpointing | unsloth |
| Training samples | 25,918 |
| Validation samples | 3,239 |
| Epochs | 3 |
| Batch size | 1 (effective: 8 with grad_accum) |
| Learning rate | 2e-4 |
| Warmup steps | 50 |
| Total steps | 9,720 |
| Training time | ~7 hours |
| VRAM used | 4.7 GB / 8 GB |

#### Training loss curve

```
Step     Loss     Eval Loss    LR
──────   ──────   ─────────    ──────
10       3.011                  2.0e-4
50       0.330                  2.0e-4
100      0.210                  2.0e-4
200      0.196    0.215         2.0e-4
500      0.194    0.168         1.9e-4
1000     0.159    0.156         1.8e-4
2000     0.127    0.147         1.6e-4
3000     0.114    0.138         1.4e-4
4000     0.101    0.129         1.2e-4
5000     0.100    0.125         1.0e-4
6000     0.087    0.121         7.5e-5
6400     0.085    0.120 (best)  6.7e-5
7000     0.084    0.123         5.6e-5
```

Loss dropped 97% (3.01 → 0.08). Best eval loss at step 6400 (0.120). No overfitting — eval loss plateaued rather than increasing.

#### Results

| Attribute | V0 | V0+ | V2 (LoRA) | V0+→V2 |
|-----------|-----|------|-----------|--------|
| gender | 88.0% | 98.0% | 96.0% | -2.0% |
| masterCategory | 4.0% | 46.0% | **98.0%** | **+52.0%** |
| subCategory | 2.0% | 82.0% | **96.0%** | +14.0% |
| articleType | 8.0% | 10.0% | **98.0%** | **+88.0%** |
| baseColour | 76.0% | 86.0% | **92.0%** | +6.0% |
| season | 4.0% | 34.0% | **76.0%** | **+42.0%** |
| usage | 32.0% | 84.0% | **92.0%** | +8.0% |
| **Exact Match** | **0.0%** | **4.0%** | **58.0%** | **+54.0%** |

#### Per-category exact match

| Category | V0 | V0+ | V2 (LoRA) | V0+→V2 |
|----------|-----|------|-----------|--------|
| Accessories | 0.0% | 0.0% | 71.4% | +71.4% |
| Apparel | 0.0% | 9.1% | 45.5% | +36.4% |
| Footwear | 0.0% | 0.0% | 61.5% | +61.5% |
| Personal Care | 0.0% | 0.0% | 100.0% | +100.0% |

#### Sample predictions

```
"Hidekraft Women Black Clutch"
  + gender: Women | + masterCategory: Accessories | + subCategory: Bags
  + articleType: Clutches | + baseColour: Black | + season: Summer | + usage: Casual
  → 7/7 correct (exact match)

"Quiksilver Men Stripes Blue Caps"
  + gender: Men | + masterCategory: Accessories | + subCategory: Headwear
  + articleType: Caps | + baseColour: Blue | + season: Summer | + usage: Casual
  → 7/7 correct (exact match)

"Jockey MC Men Grey Rio Briefs 8033"
  + gender: Men | + masterCategory: Apparel | + subCategory: Innerwear
  + articleType: Briefs | - baseColour: Grey (exp: Grey Melange) | + season: Summer
  + usage: Casual
  → 6/7 (colour shade mismatch)

"Jealous 21 Women Blue Jegging"
  + gender: Women | + masterCategory: Apparel | + subCategory: Bottomwear
  + articleType: Jeans | + baseColour: Blue | - season: Summer (exp: Fall)
  + usage: Casual
  → 6/7 (season mismatch — hard to infer from image alone)
```

#### Analysis

- **articleType: 10% → 98%** — The biggest win. The model learned all 143 article types from examples. This was impossible with prompting alone (too many values to list).
- **masterCategory: 46% → 98%** — Fine-tuning taught the exact taxonomy. Near-perfect.
- **season: 34% → 76%** — The hardest attribute. Improved significantly but still the weakest — season is genuinely ambiguous from a product image.
- **Exact match: 4% → 58%** — From nearly zero to majority correct. Matches the leboncoin article's finding that fine-tuning dramatically outperforms prompt engineering.
- **Remaining errors**: mostly subtle colour shades ("Grey" vs "Grey Melange") and season prediction (inherently ambiguous).
- **0 JSON parsing errors** — the fine-tuned model always outputs valid JSON in the expected format.

**Conclusion**: Fine-tuning on 25k examples for 7 hours pushed exact match from 4% to 58%, confirming the article's thesis. The model learned the complete label vocabulary, inter-attribute dependencies, and output format — all implicitly from examples, with no complex RAG or cascade engineering.

---

### Run 4: V2 + Guided Decoding (vLLM `guided_json`)

> **Correction (Run 9):** the two V0-prompt runs (with and without guided decoding)
> did not use the product images. Text-only input reproduces all 50 saved
> predictions of both runs; input with the image reproduces 40 of 50. Their 58% is
> a text-only score. The V0+ prompt runs were not re-checked.
> `evaluator.py` still drops the image for chat-format test data, and the client
> adds a second `Title:` prefix. Neither is fixed yet, so do not use
> `article-tagging evaluate` on chat-format data to compare models.

**Date**: 2026-03-26
**Samples**: 50 (same seed=42)
**Decoding**: Greedy (temperature=0) via vLLM OpenAI-compatible API

The fine-tuned model was retrained from scratch (Qwen3-VL-2B-Instruct base) with the same config as Run 3. Training again early-stopped at **step 7000** with best eval loss **0.121** at step 6400 — nearly identical to the previous run (0.120).

The model was served with vLLM 0.18.0 using `--enable-lora` and evaluated with `guided_json` schema constraints that force the output to match the JSON Schema (enum values, required fields, no extra properties).

#### Hypothesis

Guided JSON decoding should eliminate remaining enum violations (e.g., "Grey" instead of "Grey Melange") and push exact match above 58%.

#### Configurations tested

All 4 combinations of prompt style × guided decoding were evaluated for a complete picture:

| Config | Prompt | Guided | EM | gender | master | sub | article | colour | season | usage |
|--------|--------|--------|-----|--------|--------|-----|---------|--------|--------|-------|
| V2 | V0 (short) | No | **58.0%** | 100% | 100% | 98% | 96% | 92% | 74% | 92% |
| V2 | V0 (short) | Yes | **58.0%** | 100% | 100% | 98% | 96% | 92% | 74% | 92% |
| V2 | V0+ (enums) | No | 52.0% | 94% | 98% | 100% | 96% | 92% | 68% | 92% |
| V2 | V0+ (enums) | Yes | 52.0% | 94% | 98% | 100% | 96% | 92% | 68% | 92% |

#### Per-category exact match (V0 prompt configs)

| Category | V2 (no guided) | V2 + Guided |
|----------|----------------|-------------|
| Accessories | 71.4% | 71.4% |
| Apparel | 40.9% | 40.9% |
| Footwear | 69.2% | 69.2% |
| Personal Care | 100.0% | 100.0% |

#### Analysis

**1. Guided decoding has zero impact on the fine-tuned model (58% = 58%)**

The fine-tuned model with the V0 prompt (matching training distribution) already produces **100% valid JSON** with correct enum values. The `guided_json` constraint had nothing to fix — every token the model generated was already consistent with the schema.

This means the remaining 42% errors are **semantic mistakes** (wrong attribute value, not wrong format), which guided decoding cannot address:
- **season (74%)**: Inherently ambiguous from image/title alone
- **baseColour (92%)**: Subtle shades ("Grey" vs "Grey Melange") where the model picks a valid but wrong value
- **subCategory (98%)**: Rare edge cases

**2. V0+ prompt hurts the fine-tuned model (58% → 52%)**

Switching from the short V0 prompt (used during training) to the longer V0+ prompt (with enum values) causes a **distribution shift**. The model was never trained with enum values in the prompt, so providing them at inference degrades performance:
- gender drops 100% → 94%
- season drops 74% → 68%
- Personal Care exact match drops 100% → 0%

**Lesson**: Always match the inference prompt to the training prompt. Prompt engineering and fine-tuning are complementary strategies — mixing them naively can hurt.

**3. Guided + V0+ are identical to non-guided equivalents**

With temperature=0 (greedy decoding), guided JSON had zero effect in all configurations. The model's greedy output was already valid JSON in every case, so the FSM constraints were never activated.

#### Conclusion

For this dataset and model, **guided JSON decoding provides no improvement** over the fine-tuned model alone. The 58% exact match ceiling is bounded by semantic difficulty (season ambiguity, colour shade distinctions), not by format or vocabulary errors. Future improvements should focus on: (a) more training data, (b) larger models, (c) better image features for ambiguous attributes, or (d) multi-label approaches for season.

---

### Run 5: V3 — Qwen3-VL-8B (Dense 8B VLM)

> **Correction (Run 9): these results cannot be compared with V2.**
> - **Different split:** the Kaggle notebook kept the 5 listings without an image
>   file, which changed the whole split. Repeating its steps reproduces all 50 saved
>   ground-truth rows, so this run was scored on different examples from V2. Of V2's
>   3,241 test products, 2,020 are in this run's training set. This checkpoint must
>   not be scored on V2's test set.
> - **Not interrupted:** training ended through early stopping (patience 3) at step
>   6,600. The best checkpoint is step 6,000. The comments below about an unfinished
>   run are wrong.
>
> The 8B model is being trained again from scratch on V2's split (see Run 9).

**Date**: 2026-03-29
**Samples**: 50 (same seed=42)
**Hardware**: Kaggle (NVIDIA T4, 16 GB VRAM)
**Model**: Qwen3-VL-8B-Instruct (dense 8B parameters)

#### Hypothesis

A 4x larger dense model (8B vs 2B) should improve on the hardest attributes (season, baseColour) where the 2B model plateaus at 58% exact match. The larger capacity should help with nuanced distinctions like colour shades and seasonal inference.

#### Training configuration

| Setting | V2 (2B) | V3 (8B) |
|---------|---------|---------|
| Model | Qwen3-VL-2B-Instruct | Qwen3-VL-8B-Instruct |
| Architecture | Dense 2B | Dense 8B |
| Quantization | 4-bit QLoRA | 4-bit QLoRA |
| LoRA rank | 16 | 16 |
| LoRA alpha | 32 | 32 |
| Target modules | q,k,v,o,gate,up,down_proj | q,k,v,o,gate,up,down_proj |
| Epochs | 3 (early stopping at step 7000) | ~2 (early stopping at step 6600/9720) |
| Batch size | 1 (effective: 8) | 1 (effective: 8) |
| Learning rate | 2e-4 | 2e-4 |
| Warmup steps | 50 | 50 |
| GPU | RTX 4070 (8 GB) | T4 (16 GB) |
| dtype | bf16 | fp16 (T4 lacks bf16) |

#### Training loss curve

```
Step     Loss     Eval Loss    LR
──────   ──────   ─────────    ──────
10       2.865                  2.0e-4
50       0.330                  2.0e-4
100      0.214                  2.0e-4
200      0.174    0.184         2.0e-4
500      0.158    0.152         1.9e-4
1000     0.134    0.138         1.8e-4
2000     0.109    0.124         1.6e-4
3000     0.095    0.119         1.4e-4
4000     0.085    0.118         1.2e-4
5000     0.078    0.118         1.0e-4
6000     0.075    0.118 (best)  7.5e-5
6600     0.075    0.121         6.2e-5
```

Loss dropped 97% (2.87 → 0.075). Best eval loss at step 6000 (0.118). Early stopping ended training at ~2 epochs (step 6600 of 9720). Eval loss plateaued from step 4000 onwards, suggesting the model had largely converged.

#### Results

| Attribute | V0 | V0+ | V2 (2B) | V3 (8B) | V2→V3 |
|-----------|-----|------|---------|---------|-------|
| gender | 88.0% | 98.0% | 96.0% | **100.0%** | +4.0% |
| masterCategory | 4.0% | 46.0% | 98.0% | **98.0%** | +0.0% |
| subCategory | 2.0% | 82.0% | 96.0% | **98.0%** | +2.0% |
| articleType | 8.0% | 10.0% | 98.0% | **86.0%** | -12.0% |
| baseColour | 76.0% | 86.0% | 92.0% | **88.0%** | -4.0% |
| season | 4.0% | 34.0% | 76.0% | **90.0%** | **+16.0%** |
| usage | 32.0% | 84.0% | 92.0% | **90.0%** | -2.0% |
| **Exact Match** | **0.0%** | **4.0%** | **58.0%** | **64.0%** | **+6.0%** |

#### Per-category exact match

| Category | V2 (2B) | V3 (8B) | Delta |
|----------|---------|---------|-------|
| Accessories | 71.4% | 69.2% | -2.2% |
| Apparel | 40.9% | **79.2%** | **+38.3%** |
| Footwear | 69.2% | 25.0% | -44.2% |
| Free Items | 0.0% | 0.0% | +0.0% |
| Personal Care | 100.0% | 50.0% | -50.0% |

#### Analysis

- **Exact match: 58% → 64%** — The 8B model improves overall, mostly driven by the large Apparel gain (+38.3%).
- **season: 76% → 90%** — The biggest per-attribute win. The larger model is significantly better at inferring season from visual/textual cues, confirming the hypothesis.
- **Apparel: 40.9% → 79.2%** — Massive improvement on the largest category, suggesting the 8B model better captures clothing-specific nuances.
- **articleType: 98% → 86%** — Unexpected regression. The 8B model may be undertrained (only ~2 epochs vs 3), or the higher LR (2e-4, aggressive for 8B) caused less precise learning of the 143-value long tail.
- **Footwear: 69.2% → 25.0%** and **Personal Care: 100% → 50%** — Notable per-category regressions, though small sample sizes (13 and 2 samples respectively) make these noisy.
- **baseColour: 92% → 88%** — Slight regression, possibly related to the same undertrained / LR issue.

**Key takeaway**: The 8B model shows promising improvements on the hardest attribute (season) and largest category (Apparel), pushing exact match from 58% to 64%. However, regressions on articleType and some categories suggest the model would benefit from: (a) completing the full 3 epochs, and (b) a lower learning rate (1e-4 recommended for 8B). The current results are from a partially trained model (~68% of planned steps).

---

### Run 6: V0++ Qwen3-VL-2B — Data-Driven Optimized Prompt

**Date**: 2026-03-31
**Samples**: 50 (same seed=42)
**Model**: Qwen/Qwen3-VL-2B-Instruct (FP16, same as V0/V0+)

#### Approach

A vocabulary study on the full 25,918 training samples (`scripts/vocab_study.py`) revealed exploitable patterns:
- **articleType normalization**: title words map deterministically to canonical types (e.g. "t-shirt"→Tshirts 98%, "kurta"→Kurtas 93%)
- **Season rules**: season is almost entirely determined by articleType (Watches→Winter 96%, Perfume→Spring 100%, Flip Flops→Summer 55%)
- **Usage rules**: Kurtas→Ethnic 100%, Sports Shoes→Sports 98%, most others→Casual
- **Hierarchical taxonomy**: complete masterCategory→subCategory→articleType tree with counts

Four prompt variants were tested, each addressing different V0+ weaknesses:

1. **taxonomy**: Category hierarchy tree + enum values
2. **rules**: Explicit parsing rules (title structure, season rules, usage rules, color mapping)
3. **fewshot**: 3 diverse examples + enum values
4. **combined**: Taxonomy + rules + examples (compact, ~3950 chars)

#### Results

| Attribute | V0+ | taxonomy | rules | fewshot | combined | V0+→best |
|-----------|------|----------|-------|---------|----------|----------|
| gender | 98.0% | 18.0% | 98.0% | 96.0% | **96.0%** | -2.0% |
| masterCategory | 48.0% | 92.0% | 88.0% | 78.0% | **98.0%** | **+50.0%** |
| subCategory | 82.0% | 76.0% | 0.0% | 80.0% | **78.0%** | -4.0% |
| articleType | 8.0% | 36.0% | 36.0% | 44.0% | **72.0%** | **+64.0%** |
| baseColour | 86.0% | 20.0% | 86.0% | 84.0% | **84.0%** | -2.0% |
| season | 32.0% | 4.0% | 32.0% | 30.0% | **40.0%** | +8.0% |
| usage | 84.0% | 20.0% | 76.0% | 84.0% | **84.0%** | +0.0% |
| **Exact Match** | **4.0%** | **0.0%** | **0.0%** | **8.0%** | **14.0%** | **+10.0%** |
| **Avg per-attr** | **62.6%** | **38.0%** | **59.4%** | **70.9%** | **78.9%** | **+16.3%** |

#### Per-category exact match (combined)

| Category | V0+ | combined |
|----------|-----|----------|
| Accessories | 0.0% | 14.3% |
| Apparel | 9.1% | 13.6% |
| Footwear | 0.0% | 15.4% |
| Personal Care | 0.0% | 0.0% |

#### Analysis

**1. Combined prompt wins (14% EM, up from 4%)**

Only the combined variant successfully balances all 7 attributes. Individual strategies excel on one dimension but catastrophically hurt others:
- **taxonomy alone** overwhelms the 2B model: gender drops 98%→18%, baseColour 86%→20%, usage 84%→20%. The model reads the long taxonomy and only outputs category fields (gender/colour/season/usage literally missing from predictions).
- **rules alone** has no subCategory values listed (0% accuracy) — the rules reference "see taxonomy" but there is no taxonomy in the rules prompt.
- **fewshot alone** provides modest gains (8% EM) but without the taxonomy, articleType stays at 44%.

**2. articleType: 8% → 72% (+64%)**

The combined prompt's taxonomy tree teaches the model the exact vocabulary of 143 article types. This was the V0+ bottleneck — too many values to list flat. The hierarchical grouping (subCategory→articleType) makes it digestible even for a 2B model.

**3. season: 32% → 40% (+8%)**

Modest improvement. The explicit season rules help, but the 2B model's limited reasoning capacity means it still struggles with this inference task. Season remains the hardest attribute.

**4. Small models need carefully balanced prompts**

The key lesson: for a 2B model, more information is not always better. The taxonomy prompt (2868 chars) degraded performance vs V0+ (1380 chars) on 4 of 7 attributes. Only the combined prompt (3952 chars), which anchors the taxonomy with examples and rules, achieves synergistic gains.

**Conclusion**: Data-driven prompt engineering improves Qwen 2B from 4% to 14% exact match — a 3.5x improvement. However, this is still far below fine-tuning (58% EM), confirming the article's thesis: prompt engineering has diminishing returns for complex extraction tasks with large label spaces.

---

### Run 7: Mistral Small 4 — NVIDIA Build API (Optimized Prompt)

**Date**: 2026-03-31
**Samples**: 50 (same seed=42)
**Model**: Mistral Small 4 (mistralai/mistral-small-4-119b-2603) — 119B MoE, 6.5B active parameters
**API**: NVIDIA Build (`https://integrate.api.nvidia.com/v1`)
**Decoding**: temperature=0.0 (greedy)

#### Hypothesis

A 60x larger model (119B vs 2B) with rich, data-driven prompts should significantly outperform Qwen 2B on pure prompting. Can it close the gap to fine-tuning (58% EM)?

#### Results

| Attribute | V0+ | taxonomy | rules | fewshot | combined | V0+→best |
|-----------|------|----------|-------|---------|----------|----------|
| gender | 96.0% | 96.0% | 94.0% | 94.0% | **94.0%** | -2.0% |
| masterCategory | 96.0% | 92.0% | 98.0% | 100.0% | **92.0%** | -4.0% |
| subCategory | 88.0% | 86.0% | 18.0% | 94.0% | **86.0%** | -2.0% |
| articleType | 16.0% | 74.0% | 16.0% | 46.0% | **86.0%** | **+70.0%** |
| baseColour | 90.0% | 86.0% | 88.0% | 86.0% | **82.0%** | -8.0% |
| season | 28.0% | 32.0% | 52.0% | 50.0% | **56.0%** | **+28.0%** |
| usage | 84.0% | 72.0% | 88.0% | 86.0% | **88.0%** | +4.0% |
| **Exact Match** | **4.0%** | **16.0%** | **0.0%** | **16.0%** | **30.0%** | **+26.0%** |
| **Avg per-attr** | **71.1%** | **76.9%** | **64.9%** | **79.4%** | **83.4%** | **+12.3%** |

#### Per-category exact match (combined)

| Category | V0+ | combined |
|----------|-----|----------|
| Accessories | 7.1% | 35.7% |
| Apparel | 0.0% | 36.4% |
| Footwear | 7.7% | 15.4% |
| Personal Care | 0.0% | 0.0% |

#### Cross-model comparison (combined prompt only)

| Attribute | Qwen 2B | Mistral 119B | Delta |
|-----------|---------|-------------|-------|
| gender | 96.0% | 94.0% | -2.0% |
| masterCategory | 98.0% | 92.0% | -6.0% |
| subCategory | 78.0% | 86.0% | +8.0% |
| articleType | 72.0% | **86.0%** | **+14.0%** |
| baseColour | 84.0% | 82.0% | -2.0% |
| season | 40.0% | **56.0%** | **+16.0%** |
| usage | 84.0% | 88.0% | +4.0% |
| **Exact Match** | **14.0%** | **30.0%** | **+16.0%** |

#### Analysis

**1. Mistral combined achieves 30% EM — 7.5x over naive V0+ (4%)**

The combined prompt with taxonomy, rules, and examples pushes Mistral Small 4 to 30% exact match, doubling Qwen 2B's 14% on the same prompt strategy. The larger model can leverage the richer prompt without being overwhelmed.

**2. articleType: 16% → 86% (+70%) — the largest single-attribute gain**

The taxonomy tree is even more effective on Mistral than Qwen (86% vs 72%). The larger model better maps title words to the 143-value articleType vocabulary when given the hierarchical grouping.

**3. season: 28% → 56% (+28%) — rules help significantly**

Mistral's stronger reasoning lets it apply the explicit season rules more consistently than Qwen (56% vs 40%). However, 56% is still well below the fine-tuned 2B model (76%), confirming that season prediction benefits from learning from thousands of examples.

**4. V0+ is surprisingly strong on simple attributes**

Mistral V0+ already achieves 96% on gender, masterCategory and 90% on baseColour — higher than Qwen V0+ on masterCategory (48%). The larger model's world knowledge helps on structured attributes even without the taxonomy.

**5. rules prompt alone fails on subCategory (18%)**

Same issue as Qwen: the rules prompt references a taxonomy that isn't included. The rules work best for season and usage but need the taxonomy for category-based attributes.

**6. Still falls short of fine-tuning**

| Method | EM | Avg | Model |
|--------|-----|-----|-------|
| V0+ prompt | 4% | 71% | Mistral 119B |
| V0++ combined | **30%** | **83%** | Mistral 119B |
| V2 LoRA fine-tuned | **58%** | **93%** | Qwen 2B |

Even with a 60x larger model and optimized prompts, prompt engineering achieves only ~52% of the fine-tuned 2B model's exact match. The remaining gap is in: colour shade distinctions (82% vs 92%), season inference (56% vs 76%), and the long tail of articleType (86% vs 98%). Fine-tuning on 25k examples teaches these nuances implicitly from data, which no prompt can fully replicate.

**Conclusion**: Mistral Small 4 with data-driven prompts reaches 30% exact match — a massive improvement over naive prompting (4%) but still roughly half the fine-tuned 2B result (58%). This reinforces the article's finding: for structured extraction with large label spaces, fine-tuning on a small model consistently outperforms prompting on a large model. The optimal strategy is likely combining both: fine-tuning Mistral-class models for even higher accuracy.

---

### Run 8: Many-Shot Mistral Small 4 — Training Examples as Prompt

**Date**: 2026-03-31
**Samples**: 50 (same seed=42)
**Model**: Mistral Small 4 (mistralai/mistral-small-4-119b-2603, 119B MoE, 256K context)
**API**: NVIDIA Build (`https://integrate.api.nvidia.com/v1`)

#### Hypothesis

Instead of crafting rules and taxonomy, dump as many labeled training examples as possible into Mistral's 256K context window and let the model learn patterns by demonstration. With ~60 tokens per example, the theoretical maximum is ~4200 examples — roughly 16% of the 25,918 training set.

#### Prompt structure

```
You extract 7 product attributes from a fashion product title and image.
Respond with valid JSON only. Each value must be a SINGLE string, not a list.

## {N} labeled examples:
Title: "Puma Men Sunbleach White T-shirt" → {"gender": "Men", ...}
Title: "Fossil Women Quartz Gold Analog Watch" → {"gender": "Women", ...}
... (N examples, shuffled with seed=42)

## Valid values
gender: Men, Women, Boys, Girls, Unisex
[enum lists for all 7 attributes]
```

Examples selected by shuffling all 25,918 training records (seed=42) and taking the first N — preserving the natural distribution across categories.

#### Results — Scaling Curve

| N examples | % of train set | Prompt tokens | Exact Match | Avg Per-Attr |
|------------|---------------|--------------|-------------|-------------|
| 100 | 0.4% | ~6K | 28.0% | 85.4% |
| 500 | 1.9% | ~33K | 46.0% | 89.4% |
| **1000** | **3.9%** | **~66K** | **48.0%** | **89.4%** |
| 2000 | 7.7% | ~132K | 44.0% | 88.9% |
| **3500** | **13.5%** | **~230K** | **48.0%** | **90.6%** |
| 4000 | 15.4% | ~265K | ❌ exceeds 262K limit | — |

#### Per-attribute accuracy by number of examples

| Attribute | N=100 | N=500 | N=1000 | N=2000 | N=3500 |
|-----------|-------|-------|--------|--------|--------|
| gender | 98.0% | 100.0% | 100.0% | 100.0% | 98.0% |
| masterCategory | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| subCategory | 94.0% | 98.0% | 98.0% | 94.0% | 98.0% |
| articleType | 86.0% | 92.0% | 92.0% | 94.0% | 94.0% |
| baseColour | 88.0% | 92.0% | 92.0% | 90.0% | 92.0% |
| season | 46.0% | 56.0% | 56.0% | 56.0% | **62.0%** |
| usage | 86.0% | 88.0% | 88.0% | 88.0% | **90.0%** |

#### Per-category exact match by number of examples

| Category | N=100 | N=500 | N=1000 | N=2000 | N=3500 |
|----------|-------|-------|--------|--------|--------|
| Accessories | 28.6% | 50.0% | 50.0% | 42.9% | **57.1%** |
| Apparel | 22.7% | 45.5% | 45.5% | 45.5% | **50.0%** |
| Footwear | 30.8% | 38.5% | 46.2% | 38.5% | 30.8% |
| Personal Care | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

#### Analysis

**1. Many-shot achieves 48% EM — 83% of the fine-tuned 2B result (58%)**

This is the best prompt-only result so far, nearly closing the gap to fine-tuning. 1000 examples in context does what our best V0++ combined prompt (30% EM) could not: it teaches the model the full articleType vocabulary, season patterns, and inter-attribute dependencies through sheer volume of demonstrations.

**2. Scaling curve plateaus around 500 examples (46% EM)**

The biggest jump is from 100→500 examples (+18% EM). After 500, gains are marginal:
- 500→1000: +2% EM (from 46% to 48%)
- 1000→3500: +0% EM (48% to 48%), but avg per-attribute improves (89.4%→90.6%)
- 2000 actually dips to 44% EM — a "lost in the middle" effect where the model struggles to attend to examples buried deep in a 132K-token prompt

**3. 3500 examples is the practical maximum**

At 3500 examples (~230K tokens), the prompt nearly fills the 262K context limit (adding the user message with base64 image pushes the total to ~232K). 4000 examples (265K tokens) exceeds the limit and fails. The 3500 result (48% EM, 90.6% avg) is the best average per-attribute accuracy across all scales, with season reaching 62% and usage 90%.

**4. season remains the bottleneck (max 62%)**

Even with 3500 training examples showing the correct season for each product type, the model still misclassifies 38% of seasons. The fine-tuned model achieves 76% on season — the 14% gap comes from the fine-tuned model having seen the other 22,418 training examples during weight updates, not just in context.

**5. Comparison with all methods**

| Method | EM | Avg | Model | Approach |
|--------|-----|-----|-------|----------|
| V0+ (enum prompt) | 4% | 71% | Mistral 119B | 10 lines of instructions |
| V0++ (data-driven prompt) | 30% | 83% | Mistral 119B | Taxonomy + rules + 5 examples |
| **Many-shot (1000 ex)** | **48%** | **89%** | **Mistral 119B** | **1000 training examples in context** |
| V2 LoRA fine-tuned | 58% | 93% | Qwen 2B | 25,918 examples, 7h training |
| V3 LoRA fine-tuned | 64% | 93% | Qwen 8B | 25,918 examples, Kaggle T4 |

**Conclusion**: Many-shot prompting with 1000 training examples reaches 48% exact match — remarkably close to the fine-tuned 2B model (58%) and far above any crafted prompt (30%). This demonstrates that for structured extraction tasks, raw examples beat hand-crafted rules. However, fine-tuning still wins because: (a) it sees all 25,918 examples across multiple epochs, (b) gradient updates permanently encode patterns into weights rather than relying on attention over a long context, and (c) the model doesn't face the "lost in the middle" attention degradation that limits many-shot scaling. The optimal strategy would be fine-tuning a Mistral-class model on the full training set.

---

### Run 9: Full Test Set with Confidence Intervals

**Date**: 2026-12-01
**Samples**: all 3,241 test examples, except many-shot (500 of them, random, seed 42)
**Hardware (local models)**: Quadro RTX 5000 (16 GB), FP16, Hugging Face `generate`, one request at a time
**API**: `mistral-small-2603` on Mistral's API, temperature 0. NVIDIA Build, used in Runs 7 and 8, retired this model on 2026-07-27.

Brackets are 95% Wilson intervals. Differences use a paired bootstrap on the same
examples. Every prediction, latency and token count is saved in
`reports/full_*/predictions.jsonl`.

#### Fine-tuned 2B vs Mistral Small 4 prompting

| 3,241 examples | V0+ (Qwen 2B) | Mistral Small 4, combined prompt | **V2 (QLoRA 2B)** |
|---|---:|---:|---:|
| **Exact match** | 1.9% [1.4, 2.4] | 38.5% [36.8, 40.2] | **64.2% [62.6, 65.9]** |
| Exact match, 2,893 examples with titles not in train | 1.9% [1.5, 2.5] | 40.1% [38.4, 41.9] | **67.1% [65.3, 68.7]** |
| articleType | 10.1% | 88.2% | 95.9% |
| season | 37.3% | 61.8% | 79.1% |
| Invalid JSON | 0 | 0 | 0 |
| Latency p50 / p95 | 2.08 / 2.31 s | 0.56 / 0.89 s | 1.55 / 1.64 s |
| API cost per 1,000 examples | n/a | $0.28 | n/a |

V2 beats the combined prompt by **25.8 points** [23.8, 27.7]. Removing the 348 test
titles that also appear in train does not close the gap: it is 26.9 points [24.9, 29.0].

| Same 500 examples | Mistral, combined | Mistral, many-shot (1,000) | **V2 (QLoRA 2B)** |
|---|---:|---:|---:|
| **Exact match** | 38.4% [34.2, 42.7] | 46.4% [42.1, 50.8] | **63.0% [58.7, 67.1]** |
| Latency p50 / p95 | 0.56 / 0.87 s | 0.84 / 2.79 s | 1.55 / 1.63 s |
| API cost per 1,000 examples | $0.28 | $10.03 | n/a |

Many-shot beats the combined prompt by 8.0 points [4.4, 11.8] and costs about 36
times as much without a cache discount. V2 beats many-shot by **16.6 points**
[11.4, 21.8].

Full tables with every attribute and category:
[all 3,241](full_comparison.md),
[titles not in train](full_comparison_unseen_titles.md),
[500 shared](full_comparison_500.md).
Free Items (8 examples) and Sporting Goods (3) are too small to interpret.

#### Does V2 use the image?

Almost all images are 60x80 px. Same 3,241 examples and model, with and without the image:

| | Without image | With image |
|---|---:|---:|
| **Exact match** | 56.4% [54.7, 58.1] | 64.2% [62.6, 65.9] |
| baseColour | 87.1% | 90.9% |
| articleType | 92.9% | 95.9% |
| Exact match, Personal Care (n=179) | 27.9% | 58.1% |

The image adds **7.9 points** [6.4, 9.3]. Most of the score comes from the title, but
the image still helps. V2 was trained with images, so 56.4% is not the score of a
model trained on text only.

V2 uses images at their original size, as in training. This was chosen on 300
validation examples, not on test: 64.7% at original size and 65.7% at 384x384
(+1.0 point [-0.7, +2.7], so no clear difference). V0+ keeps the 384x384 resize from
Run 2. Because the two models get different inputs, the gap between V0+ and V2 is
not the effect of fine-tuning alone.

#### Cost and latency: what can be compared

- **API cost** uses $0.15 (input) and $0.60 (output) per million tokens, with no
  cache discount. 96% (combined) and 93% (many-shot) of input tokens were served
  from cache, so the real bill may be lower. Both runs cost $5.92 in total at these
  prices.
- **API latency** covers the successful call only, without retry waits. It benefits
  from the warm cache and depends on the network and on Mistral's load.
- **Local latency** is for this GPU without batching, vLLM or quantization, so it is
  not what a production server would give. No cost is reported for V0+ and V2
  because it depends on the GPU price and on how busy the GPU is.

In this setup, V2 is the most accurate, while the combined prompt on the API has the
lowest latency. This run does not show which option is cheaper.

#### V3 (QLoRA 8B) vs V2 (QLoRA 2B)

V3 is Qwen3-VL-8B trained from scratch on V2's split, with the same LoRA settings and
learning rate (2e-4) as V2 and early stopping with patience 3. Validation ran on 500
validation examples (seed 42) every 200 steps, while V2 used all 3,239.

- Early stopping ended training at step 6,800 of 9,720 (about 2.1 epochs, 11.3 h on
  the Quadro RTX 5000). The best validation loss, 0.1116, was at step 6,200, and the
  saved adapter is identical to that checkpoint.
- V3 is scored on the same 3,241 test examples with the same prompt and original-size
  images as V2.

| 3,241 examples | V2 (QLoRA 2B) | **V3 (QLoRA 8B)** |
|---|---:|---:|
| **Exact match** | 64.2% [62.6, 65.9] | **68.2% [66.6, 69.8]** |
| Exact match, 2,893 examples with titles not in train | 67.1% [65.3, 68.7] | **71.6% [70.0, 73.2]** |
| articleType | 95.9% | 96.7% |
| baseColour | 90.9% | 91.3% |
| season | 79.1% | 82.1% |
| usage | 93.3% | 94.3% |
| Exact match, Apparel (n=1609) | 66.7% | 71.4% |
| Exact match, Footwear (n=712) | 56.6% | 62.1% |
| Exact match, Accessories (n=730) | 68.4% | 69.9% |
| Exact match, Personal Care (n=179) | 58.1% | 59.2% |
| Invalid JSON | 0 | 0 |
| Latency p50 / p95 | 1.55 / 1.64 s | 7.03 / 7.40 s |

V3 beats V2 by **3.9 points** [2.6, 5.2] (paired bootstrap), and by 4.6 points
[3.1, 6.0] without the titles also in train. It beats the Mistral combined prompt by
29.7 points. Most of the gain is on season and on Apparel and Footwear.

The latency gap is not only model size. V2 runs merged in FP16, while V3 runs with its
adapter on top of a 4-bit bitsandbytes base, which dequantizes weights at every step.
Both run one example at a time, without batching or vLLM. On this GPU, V3 is about 4.5
times slower for 4 points of exact match.

Full tables: [V2 vs V3](full_comparison_v2_v3.md). V3 is also in
[all 3,241](full_comparison.md) and [titles not in train](full_comparison_unseen_titles.md).

#### Reproducing

```bash
python scripts/eval_full.py hf --prompt v0+ --image-mode 384 --samples 0 \
  --output-dir reports/full_v0_plus
python scripts/eval_full.py hf --prompt record --image-mode native --samples 0 \
  --adapter models/fashion-qwen3vl-2b/adapter --output-dir reports/full_v2_native
python scripts/eval_full.py hf --prompt record --image-mode none --samples 0 \
  --adapter models/fashion-qwen3vl-2b/adapter --output-dir reports/full_v2_none
# V3 needs the training environment (Unsloth): .venv-train
python scripts/eval_full.py hf --prompt record --image-mode native --samples 0 \
  --load-in-4bit --base-model unsloth/qwen3-vl-8b-instruct-unsloth-bnb-4bit \
  --adapter models/fashion-qwen3vl-8b/adapter --output-dir reports/full_v3_8b

# Needs MISTRAL_API_KEY in the environment. Paid calls.
python scripts/eval_full.py api --provider mistral --prompt combined --samples 0 \
  --rpm 60 --output-dir reports/full_mistral_combined
python scripts/eval_full.py api --provider mistral --prompt manyshot-1000 \
  --samples 500 --seed 42 --output-dir reports/full_mistral_manyshot1000_500

python scripts/summarize_full.py reports/full_v0_plus reports/full_mistral_combined \
  reports/full_v2_native reports/full_v3_8b --baseline reports/full_mistral_combined \
  --price-in 0.15 --price-out 0.60 --output reports/full_comparison.md
```

Evaluations save each row as they go, so re-running a command resumes it. Add
`--unseen-titles` to drop the titles that also appear in train, or `--common` to
compare runs on the examples they share.

---

## Summary

> **Use Run 9 for conclusions.** The table and text below are the original 50-example
> results, kept for history. They are too small to rank methods. On the full test set,
> V3 (8B) reaches 68.2% and V2 (2B) 64.2%. The V2 and V3 rows below
> cannot be compared (see the Run 5 correction), and the V2+Guided row is a text-only
> score (see the Run 4 correction).

| Run | Method | Exact Match | Avg Per-Attr | Engineering effort |
|-----|--------|-------------|-------------|-------------------|
| V0 | Naive prompt | 0% | 31% | 5 min |
| V0+ | Enum values in prompt | 4% | 63% | 30 min |
| V0++ Qwen | Data-driven prompt (2B) | 14% | 79% | 2 hours (vocab study + prompts) |
| V0++ Mistral | Data-driven prompt (119B, NVIDIA API) | 30% | 83% | 2 hours + API |
| **Many-shot** | **1000 examples in context (119B)** | **48%** | **89%** | **No training, just data** |
| V2 | LoRA fine-tuning 2B (3 epochs) | 58% | 93% | 7 hours training |
| V2+Guided | V2 + vLLM guided_json | 58% | 93% | +10 min setup |
| **V3** | **LoRA fine-tuning 8B (~2 epochs)** | **64%** | **93%** | **Kaggle T4** |

The many-shot experiment reveals a clear scaling hierarchy: more examples in context matter more than prompt engineering. Hand-crafted rules with 5 examples (30% EM) lose to simply dumping 1000 raw examples (48% EM). But even 3500 examples in a 256K context (48% EM) cannot match fine-tuning on 25K examples (58-64% EM). The remaining gap comes from the difference between attending to examples in context vs encoding patterns into model weights via gradient descent.

~~The 8B model was only partially trained (~2/3 epochs). A full training run with a tuned learning rate (1e-4) is expected to close the regressions on articleType and push exact match higher.~~ It ended through early stopping, on a different split (see the Run 5 correction).

---

## Hardware

| Component | Spec |
|-----------|------|
| GPU | NVIDIA GeForce RTX 4070 Laptop, 8 GB VRAM |
| CUDA | 13.1 |
| PyTorch | 2.11.0+cu130 |
| Model | Qwen/Qwen3-VL-2B-Instruct (FP16, ~4 GB) |
| Training VRAM | 4.7 GB peak (4-bit QLoRA + gradient checkpointing) |

## Software

| Package | Version |
|---------|---------|
| unsloth | 2026.3.11 |
| trl | 0.23.0 |
| transformers | 4.57.2 |
| torch | 2.11.0+cu130 |
| peft | 0.18.1 |
| bitsandbytes | 0.49.2 |
| vllm | 0.18.0 |
