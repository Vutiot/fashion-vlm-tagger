All runs use the same 3,241 test examples. Brackets are 95% Wilson intervals.

| Metric | full_v2_native | full_v3_8b |
|---|---:|---:|
| **Exact match** | 64.2% [62.6%, 65.9%] | 68.2% [66.6%, 69.8%] |
| gender | 99.7% [99.4%, 99.8%] | 99.8% [99.5%, 99.9%] |
| masterCategory | 99.8% [99.5%, 99.9%] | 99.8% [99.6%, 99.9%] |
| subCategory | 98.7% [98.2%, 99.0%] | 99.2% [98.8%, 99.5%] |
| articleType | 95.9% [95.2%, 96.6%] | 96.7% [96.0%, 97.2%] |
| baseColour | 90.9% [89.9%, 91.9%] | 91.3% [90.3%, 92.2%] |
| season | 79.1% [77.6%, 80.4%] | 82.1% [80.7%, 83.4%] |
| usage | 93.3% [92.4%, 94.1%] | 94.3% [93.4%, 95.0%] |
| Exact match, Accessories (n=730) | 68.4% [64.9%, 71.6%] | 69.9% [66.4%, 73.1%] |
| Exact match, Apparel (n=1609) | 66.7% [64.3%, 68.9%] | 71.4% [69.2%, 73.6%] |
| Exact match, Footwear (n=712) | 56.6% [52.9%, 60.2%] | 62.1% [58.5%, 65.6%] |
| Exact match, Free Items (n=8) | 0.0% [0.0%, 32.4%] | 12.5% [2.2%, 47.1%] |
| Exact match, Personal Care (n=179) | 58.1% [50.8%, 65.1%] | 59.2% [51.9%, 66.1%] |
| Exact match, Sporting Goods (n=3) | 100.0% [43.9%, 100.0%] | 66.7% [20.8%, 93.9%] |
| Invalid JSON | 0 | 0 |
| Latency p50 / p95 (s) | 1.55 / 1.64 | 7.03 / 7.40 |
| Input tokens per example | 135 | 135 |
| Output tokens per example | 52 | 52 |
| Cost per 1,000 examples | n/a | n/a |

Exact-match difference from full_v2_native (paired bootstrap, 95% interval):

- full_v3_8b: +3.9 points [+2.6, +5.2]
