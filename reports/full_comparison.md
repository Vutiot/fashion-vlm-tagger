All runs use the same 3,241 test examples. Brackets are 95% Wilson intervals.

| Metric | full_v0_plus | full_mistral_combined | full_v2_native |
|---|---:|---:|---:|
| **Exact match** | 1.9% [1.4%, 2.4%] | 38.5% [36.8%, 40.2%] | 64.2% [62.6%, 65.9%] |
| gender | 97.9% [97.3%, 98.3%] | 95.4% [94.6%, 96.0%] | 99.7% [99.4%, 99.8%] |
| masterCategory | 53.0% [51.3%, 54.7%] | 98.3% [97.8%, 98.7%] | 99.8% [99.5%, 99.9%] |
| subCategory | 82.5% [81.2%, 83.8%] | 95.1% [94.3%, 95.8%] | 98.7% [98.2%, 99.0%] |
| articleType | 10.1% [9.1%, 11.2%] | 88.2% [87.0%, 89.2%] | 95.9% [95.2%, 96.6%] |
| baseColour | 86.6% [85.4%, 87.8%] | 86.5% [85.3%, 87.6%] | 90.9% [89.9%, 91.9%] |
| season | 37.3% [35.6%, 39.0%] | 61.8% [60.1%, 63.5%] | 79.1% [77.6%, 80.4%] |
| usage | 83.4% [82.1%, 84.6%] | 87.9% [86.7%, 89.0%] | 93.3% [92.4%, 94.1%] |
| Exact match, Accessories (n=730) | 0.0% [0.0%, 0.5%] | 46.2% [42.6%, 49.8%] | 68.4% [64.9%, 71.6%] |
| Exact match, Apparel (n=1609) | 3.7% [2.9%, 4.8%] | 41.1% [38.8%, 43.6%] | 66.7% [64.3%, 68.9%] |
| Exact match, Footwear (n=712) | 0.0% [0.0%, 0.5%] | 30.3% [27.1%, 33.8%] | 56.6% [52.9%, 60.2%] |
| Exact match, Free Items (n=8) | 0.0% [0.0%, 32.4%] | 0.0% [0.0%, 32.4%] | 0.0% [0.0%, 32.4%] |
| Exact match, Personal Care (n=179) | 0.0% [0.0%, 2.1%] | 17.3% [12.5%, 23.5%] | 58.1% [50.8%, 65.1%] |
| Exact match, Sporting Goods (n=3) | 0.0% [0.0%, 56.1%] | 33.3% [6.1%, 79.2%] | 100.0% [43.9%, 100.0%] |
| Invalid JSON | 0 | 0 | 0 |
| Latency p50 / p95 (s) | 2.08 / 2.31 | 0.56 / 0.89 | 1.55 / 1.64 |
| Input tokens per example | 525 | 1,611 | 135 |
| Output tokens per example | 64 | 63 | 52 |
| Cost per 1,000 examples | n/a | $0.280 | n/a |

Exact-match difference from full_mistral_combined (paired bootstrap, 95% interval):

- full_v0_plus: -36.6 points [-38.4, -34.9]
- full_v2_native: +25.8 points [+23.8, +27.7]
