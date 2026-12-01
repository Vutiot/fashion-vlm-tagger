All runs use the same 500 test examples. Brackets are 95% Wilson intervals.

| Metric | full_mistral_manyshot1000_500 | full_mistral_combined | full_v2_native |
|---|---:|---:|---:|
| **Exact match** | 46.4% [42.1%, 50.8%] | 38.4% [34.2%, 42.7%] | 63.0% [58.7%, 67.1%] |
| gender | 99.0% [97.7%, 99.6%] | 94.6% [92.3%, 96.3%] | 99.8% [98.9%, 100.0%] |
| masterCategory | 99.8% [98.9%, 100.0%] | 99.4% [98.3%, 99.8%] | 99.8% [98.9%, 100.0%] |
| subCategory | 98.2% [96.6%, 99.1%] | 94.0% [91.6%, 95.8%] | 99.2% [98.0%, 99.7%] |
| articleType | 92.8% [90.2%, 94.8%] | 87.0% [83.8%, 89.7%] | 96.8% [94.9%, 98.0%] |
| baseColour | 89.4% [86.4%, 91.8%] | 87.8% [84.6%, 90.4%] | 92.0% [89.3%, 94.1%] |
| season | 62.4% [58.1%, 66.5%] | 61.0% [56.7%, 65.2%] | 77.2% [73.3%, 80.7%] |
| usage | 90.4% [87.5%, 92.7%] | 87.8% [84.6%, 90.4%] | 91.6% [88.8%, 93.7%] |
| Exact match, Accessories (n=111) | 46.8% [37.8%, 56.1%] | 45.9% [37.0%, 55.2%] | 70.3% [61.2%, 78.0%] |
| Exact match, Apparel (n=260) | 50.8% [44.7%, 56.8%] | 44.2% [38.3%, 50.3%] | 62.3% [56.3%, 68.0%] |
| Exact match, Footwear (n=99) | 32.3% [23.9%, 42.0%] | 22.2% [15.2%, 31.4%] | 60.6% [50.8%, 69.7%] |
| Exact match, Free Items (n=1) | 0.0% [0.0%, 79.3%] | 0.0% [0.0%, 79.3%] | 0.0% [0.0%, 79.3%] |
| Exact match, Personal Care (n=29) | 55.2% [37.5%, 71.6%] | 13.8% [5.5%, 30.6%] | 51.7% [34.4%, 68.6%] |
| Invalid JSON | 0 | 0 | 0 |
| Latency p50 / p95 (s) | 0.84 / 2.79 | 0.56 / 0.87 | 1.55 / 1.63 |
| Input tokens per example | 66,677 | 1,610 | 135 |
| Output tokens per example | 55 | 63 | 52 |
| Cost per 1,000 examples | $10.034 | $0.280 | n/a |

Exact-match difference from full_mistral_manyshot1000_500 (paired bootstrap, 95% interval):

- full_mistral_combined: -8.0 points [-11.8, -4.4]
- full_v2_native: +16.6 points [+11.4, +21.8]
