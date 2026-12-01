All runs use the same 2,893 test examples whose titles are not in train. Brackets are 95% Wilson intervals.

| Metric | full_v0_plus | full_mistral_combined | full_v2_native |
|---|---:|---:|---:|
| **Exact match** | 1.9% [1.5%, 2.5%] | 40.1% [38.4%, 41.9%] | 67.1% [65.3%, 68.7%] |
| gender | 97.6% [97.0%, 98.1%] | 95.0% [94.2%, 95.8%] | 99.6% [99.3%, 99.8%] |
| masterCategory | 53.0% [51.1%, 54.8%] | 98.7% [98.2%, 99.0%] | 99.9% [99.6%, 99.9%] |
| subCategory | 83.1% [81.7%, 84.4%] | 95.2% [94.4%, 95.9%] | 98.7% [98.2%, 99.0%] |
| articleType | 10.4% [9.3%, 11.5%] | 89.0% [87.8%, 90.1%] | 96.3% [95.6%, 96.9%] |
| baseColour | 87.5% [86.3%, 88.7%] | 87.6% [86.3%, 88.7%] | 91.9% [90.8%, 92.8%] |
| season | 38.4% [36.6%, 40.2%] | 63.2% [61.4%, 64.9%] | 80.7% [79.2%, 82.1%] |
| usage | 83.7% [82.3%, 85.0%] | 87.8% [86.6%, 88.9%] | 93.7% [92.8%, 94.6%] |
| Exact match, Accessories (n=647) | 0.0% [0.0%, 0.6%] | 48.2% [44.4%, 52.1%] | 72.0% [68.4%, 75.3%] |
| Exact match, Apparel (n=1434) | 3.9% [3.0%, 5.0%] | 43.2% [40.7%, 45.8%] | 69.5% [67.0%, 71.8%] |
| Exact match, Footwear (n=639) | 0.0% [0.0%, 0.6%] | 31.3% [27.8%, 35.0%] | 59.2% [55.3%, 62.9%] |
| Exact match, Free Items (n=4) | 0.0% [0.0%, 49.0%] | 0.0% [0.0%, 49.0%] | 0.0% [0.0%, 49.0%] |
| Exact match, Personal Care (n=166) | 0.0% [0.0%, 2.3%] | 16.9% [11.9%, 23.3%] | 58.4% [50.8%, 65.7%] |
| Exact match, Sporting Goods (n=3) | 0.0% [0.0%, 56.1%] | 33.3% [6.1%, 79.2%] | 100.0% [43.9%, 100.0%] |
| Invalid JSON | 0 | 0 | 0 |
| Latency p50 / p95 (s) | 2.09 / 2.32 | 0.56 / 0.88 | 1.55 / 1.64 |
| Input tokens per example | 525 | 1,611 | 135 |
| Output tokens per example | 64 | 63 | 52 |
| Cost per 1,000 examples | n/a | $0.280 | n/a |

Exact-match difference from full_mistral_combined (paired bootstrap, 95% interval):

- full_v0_plus: -38.2 points [-40.1, -36.3]
- full_v2_native: +26.9 points [+24.9, +29.0]
