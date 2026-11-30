# LLM Prompt: Run ArticleTagging Qwen3-VL Experiments on Lightning AI

> **Usage**: Copy-paste this entire prompt into Claude Code (or any capable LLM with terminal access) running inside a Lightning AI Studio with an L4 GPU. The LLM will guide you through the full benchmark.

---

## SYSTEM CONTEXT

You are an expert ML engineer running fine-tuning experiments on a Lightning AI Studio. Your task is to benchmark **Qwen3-VL-30B-A3B-Instruct** (a 30B-parameter MoE Vision-Language Model with ~3B active params) on a fashion attribute extraction dataset, using the **ArticleTagging** pipeline.

The pipeline is already built and pushed to GitHub. You need to: set up the environment, get the data, train the model, evaluate accuracy, run latency benchmarks, and produce comparable reports.

---

## KEY FACTS & CONSTRAINTS

### Model
- **Model**: `unsloth/Qwen3-VL-30B-A3B-Instruct` (MoE VLM: 30B total, ~3B active per token)
- **Task**: Extract 7 structured attributes (gender, masterCategory, subCategory, articleType, baseColour, season, usage) from product title + image
- **Baseline**: Qwen3-VL-2B-Instruct achieves 58% exact match / 93% avg per-attribute accuracy after LoRA fine-tuning

### Hardware (Lightning AI Studio)
- **GPU**: NVIDIA L4 (24 GB VRAM)
- **Model footprint**: ~17 GB in 4-bit QLoRA → fits L4 with ~7 GB headroom
- **Training**: batch_size=1, gradient_accumulation=8 (effective batch=8), gradient checkpointing mandatory
- **Serving**: vLLM with gpu_memory_utilization=0.85

### Repository
- **Repo**: `https://github.com/Vutiot/ArticleTagging.git`
- **Branch**: `main`
- **Package**: `article-tagging` (pip installable with extras: `[training]`, `[serving]`)
- **CLI**: `article-tagging {scrape,prepare,train,serve,evaluate,predict}`

### Dataset
- **Source**: Kaggle Fashion Product Images (Small) — 44,446 listings
- **After cleaning**: 32,398 samples → 25,918 train / 3,239 val / 3,241 test
- **Test subset**: 50 samples (seed=42) for fast evaluation
- **Format**: JSONL with chat-format messages (system/user/assistant), images as local file paths
- **Schema**: 7 attributes (5 enum + 1 free string + 1 enum), defined in `configs/schemas/fashion.yaml`
- **Data is gitignored** — must be downloaded separately (see Phase 2 below)

### Existing Results (V2 baseline to beat)

| Metric | V2 (Qwen3-VL-2B, 8GB GPU) |
|--------|---------------------------|
| Exact Match | 58.0% |
| gender | 100% |
| masterCategory | 100% |
| subCategory | 98% |
| articleType | 96% |
| baseColour | 92% |
| season | 74% |
| usage | 92% |
| Training time | ~7 hours (RTX 4070) |
| VRAM | 4.7 GB peak |

---

## TASK INSTRUCTIONS

### Phase 1 — Environment Setup

```bash
# 1. Clone the repo
git clone https://github.com/Vutiot/ArticleTagging.git
cd ArticleTagging

# 2. Run the automated setup script
bash scripts/lightning_setup.sh
```

The setup script will:
- Check GPU availability (expect: NVIDIA L4, 24 GB)
- Install Unsloth (latest, with Triton kernels for MoE)
- Install the `article-tagging` package with `[training,serving]` extras
- Install Claude Code CLI
- Verify all Python imports work
- Check for required data files (will warn if missing — that's expected)

**If the setup script fails on Unsloth installation**, try:
```bash
pip install --upgrade --force-reinstall --no-cache-dir unsloth unsloth_zoo
pip install --upgrade torch torchvision
```

**Verify GPU**:
```python
import torch
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"VRAM: {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB")
# Expect: NVIDIA L4, 22.5 GB
```

### Phase 2 — Get the Dataset

The `data/` directory is gitignored. You need the Kaggle Fashion dataset:

**Option A — Download from Kaggle (requires API key)**:
```bash
pip install kaggle
# Ensure ~/.kaggle/kaggle.json exists with your API key

mkdir -p data/raw/fashion
kaggle datasets download paramaggarwal/fashion-product-images-small \
  -p data/raw/fashion/ --unzip

# Import CSV to JSONL format
python3 -c "
from pathlib import Path
from article_tagging.scraping.importers import import_csv, export_jsonl, ImportMapping

mapping = ImportMapping(
    title_column='productDisplayName',
    image_column='image',
    attribute_columns={
        'gender': 'gender',
        'masterCategory': 'masterCategory',
        'subCategory': 'subCategory',
        'articleType': 'articleType',
        'baseColour': 'baseColour',
        'season': 'season',
        'usage': 'usage',
    },
)
listings = import_csv(Path('data/raw/fashion/styles.csv'), mapping)
export_jsonl(listings, Path('data/raw/fashion/listings.jsonl'))
print(f'Exported {len(listings)} listings')
"

# Fix image paths to point to actual image files
python3 -c "
import json
from pathlib import Path

src = Path('data/raw/fashion/listings.jsonl')
records = [json.loads(line) for line in src.read_text().splitlines() if line.strip()]
for r in records:
    urls = r.get('image_urls', [])
    if urls:
        img_name = urls[0]
        r['image_urls'] = [f'data/raw/fashion/images/{img_name}']
src.write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in records) + '\n')
print(f'Fixed {len(records)} image paths')
"

# Prepare dataset (clean, split, format into chat conversations)
article-tagging prepare \
  --config configs/dataset_fashion.yaml \
  --raw-data data/raw/fashion/listings.jsonl \
  --output-dir data/processed/fashion \
  --image-dir data/raw/fashion/images

# Create the 50-sample test subset (same seed as V2 baseline)
python3 -c "
import json, random
from pathlib import Path

test = [json.loads(l) for l in Path('data/processed/fashion/test.jsonl').read_text().splitlines() if l.strip()]
random.seed(42)
subset = random.sample(test, 50)
Path('data/processed/fashion/test_50_seed42.jsonl').write_text(
    '\n'.join(json.dumps(r, ensure_ascii=False) for r in subset) + '\n'
)
print(f'Created test_50_seed42.jsonl with {len(subset)} samples')
"
```

**Option B — Upload from local machine** (if you already have prepared data):
```bash
# On your local machine, create a tarball:
tar czf fashion-data.tar.gz data/

# Upload to Lightning AI Studio (via UI or scp), then:
tar xzf fashion-data.tar.gz
```

**Verify data**:
```bash
wc -l data/processed/fashion/{train,val,test}.jsonl data/processed/fashion/test_50_seed42.jsonl
ls data/raw/fashion/images/ | head -5
# Expect: 25918 train, 3239 val, 3241 test, 50 test_50
```

### Phase 3 — Training

Run the full training (3 epochs on 25,918 samples):

```bash
python scripts/benchmark_qwen3vl_30b.py --phase train
```

**Or for a quick smoke test first** (10 steps, ~5 min):
```bash
python scripts/benchmark_qwen3vl_30b.py --phase train --max-steps 10
```

**Or use the CLI directly**:
```bash
article-tagging train \
  --config configs/training_fashion_qwen3vl_30b.yaml \
  --dataset data/processed/fashion
```

**What to expect**:
- Model download: ~15 GB (first run only, cached after)
- Triton kernel compilation: ~5 min on first run (MoE-specific, cached after)
- Training: loss should drop from ~3.0 to ~0.1 over 3 epochs
- VRAM usage: ~17-20 GB peak
- Time estimate: depends on L4 throughput (expect longer than 7h on 2B)
- Output: `models/fashion-qwen3vl-30b-a3b/adapter/` (LoRA weights)

**Monitor training**:
```bash
tail -f models/fashion-qwen3vl-30b-a3b/training.log
```

**If OOM**: Reduce `max_seq_length` in `configs/training_fashion_qwen3vl_30b.yaml` from default to 1024, or reduce `gradient_accumulation_steps` to 4.

### Phase 4 — Evaluation (Accuracy)

Run direct model.generate() evaluation on the 50-sample test set:

```bash
python scripts/benchmark_qwen3vl_30b.py --phase eval
```

**Or with a specific adapter path**:
```bash
python scripts/benchmark_qwen3vl_30b.py --phase eval --adapter models/fashion-qwen3vl-30b-a3b/adapter
```

**What it does**:
1. Loads the fine-tuned model (base + LoRA adapter) in 4-bit
2. For each test sample: builds chat prompt with image + title, generates response, parses JSON
3. Computes exact match, per-attribute accuracy, per-category breakdown
4. Compares against V2 (Qwen3-VL-2B) results if available
5. Saves reports to `reports/v3_qwen3vl_30b/`

**Output files**:
- `reports/v3_qwen3vl_30b/eval_result.json` — metrics (same format as V2)
- `reports/v3_qwen3vl_30b/predictions.jsonl` — per-sample predictions vs ground truth
- `reports/v3_qwen3vl_30b/comparison_v2_v3.md` — side-by-side comparison table

### Phase 5 — Latency Benchmark (vLLM)

Run the vLLM serving performance benchmark:

```bash
python scripts/benchmark_qwen3vl_30b.py --phase latency
```

This will:
1. Start a vLLM server with the LoRA adapter
2. Wait for server readiness (up to 120s)
3. Run the latency benchmark: cold cache, warm sequential, batch scaling (4/8/16 concurrent)
4. Shut down the server
5. Save results to `reports/v3_qwen3vl_30b/latency_benchmark.{json,md}`

**Or run manually** (e.g., to test with guided JSON):
```bash
# Terminal 1: Start server
article-tagging serve --config configs/serving_fashion_qwen3vl_30b.yaml

# Terminal 2: Run benchmark
python scripts/bench_latency.py \
  --server-url http://localhost:8000 \
  --model-name adapter \
  --output-dir reports/v3_qwen3vl_30b \
  --guided  # optional: test guided JSON decoding overhead
```

### Phase 6 — Run Everything at Once

```bash
python scripts/benchmark_qwen3vl_30b.py --phase all
```

This runs Phase 3 → 4 → 5 sequentially. Results are saved after each phase, so if it crashes mid-way you can resume from the failed phase.

---

## REPORT FORMAT REFERENCE

The evaluation must produce files compatible with the existing V2 reports:

**`eval_result.json`**:
```json
{
  "exact_match": 0.58,
  "per_attribute": {
    "gender": 1.0,
    "masterCategory": 1.0,
    "subCategory": 0.98,
    "articleType": 0.96,
    "baseColour": 0.92,
    "season": 0.74,
    "usage": 0.92
  },
  "category_breakdown": {
    "Accessories": 0.714,
    "Apparel": 0.409,
    "Footwear": 0.692,
    "Personal Care": 1.0
  },
  "total_samples": 50,
  "timestamp": "2026-03-28T..."
}
```

**`predictions.jsonl`** (one JSON object per line):
```json
{"prediction": {"gender": "Women", "masterCategory": "Accessories", ...}, "ground_truth": {"gender": "Women", "masterCategory": "Accessories", ...}}
```

---

## TROUBLESHOOTING

| Issue | Solution |
|-------|----------|
| OOM during training | Reduce `max_seq_length` to 1024 in training config. If still OOM, set `gradient_accumulation_steps: 4` (halves effective batch) |
| OOM during vLLM serving | Reduce `gpu_memory_utilization` to 0.75 in serving config, or reduce `max_model_len` to 2048 |
| Slow Triton compilation | Normal for MoE models on first run (~5 min). Cached in `unsloth_compiled_cache/` for subsequent runs |
| `qwen_vl_utils` not found | `pip install qwen-vl-utils` (needed for direct inference evaluation) |
| Server doesn't start in 120s | MoE model loading is slow; increase timeout in `benchmark_qwen3vl_30b.py` or start server manually |
| NumPy 2.x breaks Unsloth | `pip install --force-reinstall "numpy<2"` |
| Images not found during training | Check `data/raw/fashion/images/` exists and image paths in JSONL match actual filenames |
| `</think>` tags in output | Normal for Qwen3 — the `parse_response()` function strips thinking blocks automatically |
| Low exact match after training | Check training loss converged (<0.15). If not, increase epochs or reduce learning rate |

---

## QUICK REFERENCE

```bash
# Full pipeline (clone → setup → data → train → eval → latency)
git clone https://github.com/Vutiot/ArticleTagging.git && cd ArticleTagging
bash scripts/lightning_setup.sh
# ... get data (see Phase 2) ...
python scripts/benchmark_qwen3vl_30b.py --phase all

# Individual phases
python scripts/benchmark_qwen3vl_30b.py --phase train
python scripts/benchmark_qwen3vl_30b.py --phase eval
python scripts/benchmark_qwen3vl_30b.py --phase latency

# Quick smoke test
python scripts/benchmark_qwen3vl_30b.py --phase train --max-steps 10
python scripts/benchmark_qwen3vl_30b.py --phase eval

# CLI equivalents
article-tagging train --config configs/training_fashion_qwen3vl_30b.yaml --dataset data/processed/fashion
article-tagging serve --config configs/serving_fashion_qwen3vl_30b.yaml
article-tagging evaluate --config configs/eval_v3_qwen3vl_30b.yaml

# Check results
cat reports/v3_qwen3vl_30b/eval_result.json | python -m json.tool
cat reports/v3_qwen3vl_30b/comparison_v2_v3.md
```

---

## AFTER THE BENCHMARK

Once the experiments complete:

1. **Update EXPERIMENTS.md** — Fill in the Run 5 (V3) results section with actual numbers from `eval_result.json`
2. **Commit results** — `git add reports/v3_qwen3vl_30b/ && git commit -m "Add V3 Qwen3-VL-30B-A3B results"`
3. **Download adapter** (optional) — `tar czf adapter-30b.tar.gz models/fashion-qwen3vl-30b-a3b/adapter/` for local serving
4. **Compare** — Key questions to answer:
   - Does the 30B MoE model beat the 2B dense model on exact match?
   - Which attributes improved most? (expect: season, baseColour)
   - What's the training time / VRAM tradeoff vs the 2B model?
   - How does vLLM latency compare (MoE should have similar inference cost)?
