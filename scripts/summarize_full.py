"""Summarise eval_full.py runs: accuracy with 95% CIs, latency and cost.

Recomputes everything from ``predictions.jsonl`` and writes ``summary.json`` and
``eval_result.json`` in each run directory. Refuses incomplete runs.

Usage:
    python scripts/summarize_full.py reports/full_v0_plus reports/full_v2 \
        --baseline reports/full_v0_plus --output reports/full_comparison.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from article_tagging.evaluation.confidence import paired_bootstrap_diff, wilson_interval
from article_tagging.evaluation.metrics import (
    EvalResult,
    compute_metrics,
    exact_match,
    save_eval_result,
)

ATTRS = [
    "gender",
    "masterCategory",
    "subCategory",
    "articleType",
    "baseColour",
    "season",
    "usage",
]


def load_run(path: Path) -> tuple[dict, dict[int, dict]]:
    config = json.loads((path / "run_config.json").read_text())
    rows: dict[int, dict] = {}
    for line in (path / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["index"] in rows:
            raise SystemExit(f"{path}: sample {row['index']} appears twice")
        rows[row["index"]] = row
    if len(rows) != config["samples"]:
        raise SystemExit(f"{path}: {len(rows)} of {config['samples']} samples done")
    return config, rows


def record_title(record: dict) -> str:
    """Title as compared for train/test overlap (case and spacing ignored)."""
    content = record["messages"][1]["content"]
    if not isinstance(content, str):
        content = next(b["text"] for b in content if b["type"] == "text")
    return " ".join(content.lower().split())


def unseen_title_indices(test_path: Path, train_path: Path) -> set[int]:
    """Positions of test rows whose title does not appear in the training set."""

    def titles(path: Path) -> list[str]:
        with path.open(encoding="utf-8") as fh:
            return [record_title(json.loads(line)) for line in fh if line.strip()]

    seen = set(titles(train_path))
    return {i for i, title in enumerate(titles(test_path)) if title not in seen}


def proportion(rate: float, total: int) -> dict:
    hits = round(rate * total)
    low, high = wilson_interval(hits, total)
    return {"value": rate, "ci95": [low, high], "correct": hits, "n": total}


def summarise(
    config: dict, rows: dict[int, dict], args: argparse.Namespace
) -> tuple[dict, EvalResult]:
    ordered = [rows[i] for i in sorted(rows)]
    preds = [r["prediction"] for r in ordered]
    truths = [r["ground_truth"] for r in ordered]
    result = compute_metrics(preds, truths, ATTRS, category_field="masterCategory")
    n = len(ordered)
    sizes: dict[str, int] = {}
    for truth in truths:
        cat = str(truth.get("masterCategory", "unknown"))
        sizes[cat] = sizes.get(cat, 0) + 1

    latency = sorted(r["latency_s"] for r in ordered)
    tokens_in = sum(r["prompt_tokens"] for r in ordered)
    tokens_out = sum(r["completion_tokens"] for r in ordered)
    cached = sum(r.get("cached_tokens", 0) for r in ordered)
    cost = None
    if config["backend"] == "api" and args.price_in is not None and args.price_out is not None:
        # Cached tokens are billed at the full input price unless a price is given.
        price_cached = args.price_in if args.price_cached is None else args.price_cached
        cost = (
            (tokens_in - cached) * args.price_in
            + cached * price_cached
            + tokens_out * args.price_out
        ) / 1e6
    elif config["backend"] == "hf" and args.gpu_hourly is not None:
        cost = sum(latency) / 3600 * args.gpu_hourly

    summary = {
        "config": config,
        "exact_match": proportion(result.exact_match, n),
        "per_attribute": {a: proportion(result.per_attribute[a], n) for a in ATTRS},
        "mean_attribute_accuracy": statistics.mean(result.per_attribute.values()),
        "per_category_exact_match": {
            c: proportion(v, sizes[c]) for c, v in (result.category_breakdown or {}).items()
        },
        "parse_errors": sum(r["parse_error"] for r in ordered),
        "latency_s": {
            "mean": statistics.mean(latency),
            "p50": latency[n // 2],
            "p95": latency[min(n - 1, int(0.95 * n))],
            "total": sum(latency),
        },
        "tokens": {"input": tokens_in, "output": tokens_out, "cached_input": cached},
        "cost_usd": cost,
        "cost_usd_per_1000": None if cost is None else cost / n * 1000,
        "prices": {
            "input_per_m": args.price_in,
            "cached_per_m": args.price_cached,
            "output_per_m": args.price_out,
            "gpu_hourly": args.gpu_hourly,
        },
    }
    return summary, result


def cell(p: dict) -> str:
    low, high = p["ci95"]
    return f"{p['value']:.1%} [{low:.1%}, {high:.1%}]"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--baseline", type=Path, help="Run to compare the others with")
    parser.add_argument("--price-in", type=float, help="USD per 1M input tokens")
    parser.add_argument("--price-out", type=float, help="USD per 1M output tokens")
    parser.add_argument("--price-cached", type=float, help="USD per 1M cached input tokens")
    parser.add_argument("--gpu-hourly", type=float, help="USD per GPU hour for local runs")
    parser.add_argument("--output", type=Path, help="Write the Markdown tables here")
    parser.add_argument(
        "--common",
        action="store_true",
        help="Compare only the samples present in every run; per-run files are not written",
    )
    parser.add_argument(
        "--unseen-titles",
        action="store_true",
        help="Drop test rows whose title is also in train; per-run files are not written",
    )
    data = Path("data/processed/fashion")
    parser.add_argument("--test-data", type=Path, default=data / "test.jsonl")
    parser.add_argument("--train-data", type=Path, default=data / "train.jsonl")
    args = parser.parse_args()

    loaded = {path: load_run(path) for path in args.runs}
    if args.baseline and args.baseline not in loaded:
        raise SystemExit("--baseline must be one of the runs")
    if args.common:
        shared = set.intersection(*(set(rows) for _, rows in loaded.values()))
        if not shared:
            raise SystemExit("the runs have no samples in common")
        loaded = {
            path: (config, {i: rows[i] for i in shared})
            for path, (config, rows) in loaded.items()
        }
    if args.unseen_titles:
        test_hash = hashlib.sha256(args.test_data.read_bytes()).hexdigest()
        if any(config["test_sha256"] != test_hash for config, _ in loaded.values()):
            raise SystemExit(f"the runs were not evaluated on {args.test_data}")
        keep = unseen_title_indices(args.test_data, args.train_data)
        loaded = {
            path: (config, {i: row for i, row in rows.items() if i in keep})
            for path, (config, rows) in loaded.items()
        }
    first_config, first_rows = next(iter(loaded.values()))
    if not first_rows:
        raise SystemExit("no samples left to summarise")
    for path, (config, rows) in loaded.items():
        if config["test_sha256"] != first_config["test_sha256"] or rows.keys() != first_rows.keys():
            raise SystemExit(f"{path} was evaluated on different samples")

    summaries = {}
    for path, (config, rows) in loaded.items():
        summary, result = summarise(config, rows, args)
        if not (args.common or args.unseen_titles):
            (path / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            save_eval_result(result, path / "eval_result.json")
        summaries[path] = summary

    names = [p.name for p in summaries]
    values = list(summaries.values())
    n = len(first_rows)
    scope = " whose titles are not in train" if args.unseen_titles else ""
    lines = [
        f"All runs use the same {n:,} test examples{scope}. Brackets are 95% Wilson intervals.",
        "",
        "| Metric | " + " | ".join(names) + " |",
        "|---|" + "---:|" * len(names),
        "| **Exact match** | " + " | ".join(cell(s["exact_match"]) for s in values) + " |",
    ]
    for attr in ATTRS:
        cells = " | ".join(cell(s["per_attribute"][attr]) for s in values)
        lines.append(f"| {attr} | {cells} |")
    for cat, info in values[0]["per_category_exact_match"].items():
        cells = " | ".join(cell(s["per_category_exact_match"][cat]) for s in values)
        lines.append(f"| Exact match, {cat} (n={info['n']}) | {cells} |")

    def row(label: str, fmt) -> str:
        return f"| {label} | " + " | ".join(fmt(s) for s in values) + " |"

    def money(value: float | None) -> str:
        return "n/a" if value is None else f"${value:.3f}"

    lines += [
        row("Invalid JSON", lambda s: str(s["parse_errors"])),
        row("Latency p50 / p95 (s)", lambda s: "{p50:.2f} / {p95:.2f}".format(**s["latency_s"])),
        row("Input tokens per example", lambda s: f"{s['tokens']['input'] / n:,.0f}"),
        row("Output tokens per example", lambda s: f"{s['tokens']['output'] / n:,.0f}"),
        row("Cost per 1,000 examples", lambda s: money(s["cost_usd_per_1000"])),
    ]

    if args.baseline:

        def correct(rows: dict[int, dict]) -> list[bool]:
            return [
                exact_match([rows[i]["prediction"]], [rows[i]["ground_truth"]]) == 1.0
                for i in sorted(rows)
            ]

        base = correct(loaded[args.baseline][1])
        lines += [
            "",
            f"Exact-match difference from {args.baseline.name} "
            "(paired bootstrap, 95% interval):",
            "",
        ]
        for path, (_, rows) in loaded.items():
            if path == args.baseline:
                continue
            diff, low, high = paired_bootstrap_diff(base, correct(rows))
            lines.append(
                f"- {path.name}: {diff * 100:+.1f} points [{low * 100:+.1f}, {high * 100:+.1f}]"
            )

    report = "\n".join(lines) + "\n"
    print(report)
    if args.output:
        args.output.write_text(report)


if __name__ == "__main__":
    main()
