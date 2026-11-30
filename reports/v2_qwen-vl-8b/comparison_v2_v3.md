# Evaluation Comparison Report

## Exact Match

| Run | Exact Match | Samples |
|-----|------------|---------|
| V2 (Qwen3-VL-2B) | 58.0% | 50 |
| V3 (Qwen3-VL-8B) | 64.0% | 50 |

## Per-Attribute Accuracy

| Attribute | V2 (Qwen3-VL-2B) | V3 (Qwen3-VL-8B) |
|-----------|----------|----------|
| gender | 100.0% | 100.0% |
| masterCategory | 100.0% | 98.0% |
| subCategory | 98.0% | 98.0% |
| articleType | 96.0% | 86.0% |
| baseColour | 92.0% | 88.0% |
| season | 74.0% | 90.0% |
| usage | 92.0% | 90.0% |

## Per-Category Exact Match

| Category | V2 (Qwen3-VL-2B) | V3 (Qwen3-VL-8B) |
|----------|----------|----------|
| Accessories | 71.4% | 69.2% |
| Apparel | 40.9% | 79.2% |
| Footwear | 69.2% | 25.0% |
| Free Items | 0.0% | 0.0% |
| Personal Care | 100.0% | 50.0% |
