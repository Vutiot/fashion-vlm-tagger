"""Many-shot evaluation: stuff training examples into Mistral Small 4 context.

Usage:
    # Test specific example count
    python scripts/eval_manyshot.py --examples 1000 --samples 50

    # Run all scales (100, 500, 1000, 2000, 4000)
    python scripts/eval_manyshot.py --examples all --samples 50

    # Quick smoke test
    python scripts/eval_manyshot.py --examples 100 --samples 3
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import random
import re
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

SCALES = [100, 500, 1000, 2000, 4000]

ENUM_BLOCK = """## Valid values
gender: Men, Women, Boys, Girls, Unisex
masterCategory: Apparel, Accessories, Footwear, Personal Care, Free Items, Sporting Goods, Home
subCategory: Topwear, Bottomwear, Innerwear, Dress, Loungewear and Nightwear, Saree, Flip Flops, Shoes, Sandal, Watches, Bags, Belts, Wallets, Eyewear, Socks, Ties, Headwear, Scarves, Jewellery, Fragrance, Lips, Nails, Skin Care, Skin, Hair, Eyes, Accessories, Cufflinks, Sports Equipment, Stoles, Apparel Set, Mufflers, Free Gifts, Perfumes, Umbrellas, Vouchers, Water Bottle, Gloves, Sport Accessories, Home Furnishing, Bath and Body, Sports Accessories, Shoe Accessories
articleType: free text (use exact name from examples, e.g. Tshirts not T-shirt)
baseColour: Black, White, Blue, Navy Blue, Grey, Red, Green, Brown, Pink, Purple, Yellow, Orange, Beige, Maroon, Cream, Gold, Silver, Olive, Khaki, Multi, Teal, Peach, Lavender, Burgundy, Magenta, Turquoise Blue, Charcoal, Mauve, Tan, Nude, Off White, Rust, Copper, Grey Melange, Taupe, Lime Green, Fluorescent Green, Sea Green, Metallic, Rose, Mushroom Brown, Steel
season: Summer, Winter, Fall, Spring
usage: Casual, Sports, Formal, Ethnic, Smart Casual, Travel, Party, Home"""


def load_training_examples(train_path: Path, n: int, seed: int = 42) -> list[dict]:
    """Load n shuffled training examples."""
    records = []
    with train_path.open() as f:
        for line in f:
            rec = json.loads(line.strip())
            msgs = rec["messages"]
            user_content = msgs[1]["content"]
            title = ""
            if isinstance(user_content, list):
                for block in user_content:
                    if block.get("type") == "text":
                        title = block["text"]
            else:
                title = user_content
            m = re.match(r'^Title:\s*"(.+)"$', title)
            if m:
                title = m.group(1)
            attrs = json.loads(msgs[2]["content"])
            records.append({"title": title, "attrs": attrs})

    rng = random.Random(seed)
    rng.shuffle(records)
    return records[:n]


def build_manyshot_prompt(examples: list[dict]) -> str:
    """Build a prompt with N labeled examples."""
    lines = [
        "You extract 7 product attributes from a fashion product title and image.",
        "Respond with valid JSON only. Each value must be a SINGLE string, not a list.",
        "",
        f"## {len(examples)} labeled examples:",
    ]
    for ex in examples:
        lines.append(f'Title: "{ex["title"]}" → {json.dumps(ex["attrs"], ensure_ascii=False)}')

    lines.append("")
    lines.append(ENUM_BLOCK)
    return "\n".join(lines)


def parse_response(response: str) -> dict:
    """Extract JSON dict from model response."""
    resp = response.strip()
    if "</think>" in resp:
        resp = resp.split("</think>")[-1].strip()
    if "```json" in resp:
        resp = resp.split("```json")[1].split("```")[0].strip()
    elif "```" in resp:
        resp = resp.split("```")[1].split("```")[0].strip()
    start = resp.find("{")
    end = resp.rfind("}") + 1
    if start >= 0 and end > start:
        resp = resp[start:end]
    result = json.loads(resp)
    for k, v in result.items():
        if isinstance(v, list) and v:
            result[k] = v[0]
    return result


def run_eval(
    samples: list[dict],
    system_prompt: str,
    attr_names: list[str],
    label: str,
) -> tuple:
    """Run evaluation on Mistral Small 4 via NVIDIA Build API."""
    from openai import OpenAI
    from PIL import Image

    from article_tagging.evaluation.metrics import compute_metrics

    api_key = os.environ.get("NVIDIA_API_KEY")
    if not api_key:
        raise RuntimeError("NVIDIA_API_KEY environment variable not set")

    client = OpenAI(
        base_url="https://integrate.api.nvidia.com/v1",
        api_key=api_key,
    )

    predictions = []
    ground_truths = []
    errors = 0
    total_time = 0.0

    for i, record in enumerate(samples):
        msgs = record["messages"]
        gt = json.loads(msgs[2]["content"])
        ground_truths.append(gt)

        user_content = msgs[1]["content"]
        title = ""
        img_path = None
        if isinstance(user_content, list):
            for block in user_content:
                if block.get("type") == "text":
                    title = block["text"]
                elif block.get("type") == "image":
                    img_path = block.get("image")
        else:
            title = user_content

        user_blocks = []
        if img_path and Path(img_path).exists():
            img = Image.open(img_path).convert("RGB")
            w, h = img.size
            longest = max(w, h)
            if longest > 512:
                scale = 512 / longest
                img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            user_blocks.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            })
        user_blocks.append({"type": "text", "text": title})

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_blocks},
        ]

        pred = {}
        for attempt in range(3):
            try:
                t0 = time.time()
                response = client.chat.completions.create(
                    model="mistralai/mistral-small-4-119b-2603",
                    messages=messages,
                    temperature=0.0,
                    max_tokens=200,
                )
                total_time += time.time() - t0
                raw = response.choices[0].message.content or "{}"
                pred = parse_response(raw)
                break
            except json.JSONDecodeError:
                pred = {}
                errors += 1
                break
            except Exception as e:
                if attempt < 2:
                    wait = 2 ** (attempt + 1)
                    print(f"  [{label}] Retry {attempt + 1}/3 ({e}), waiting {wait}s...")
                    time.sleep(wait)
                else:
                    print(f"  [{label}] FAILED after 3 attempts: {e}")
                    pred = {}
                    errors += 1

        predictions.append(pred)

        if (i + 1) % 10 == 0:
            avg = total_time / (i + 1)
            print(f"  [{label}] {i + 1}/{len(samples)} done... (avg {avg:.1f}s/sample)")

        time.sleep(0.3)

    result = compute_metrics(predictions, ground_truths, attr_names, category_field="masterCategory")
    n_ok = max(1, len(samples) - errors)
    print(f"  [{label}] Errors: {errors}/{len(samples)}, Avg: {total_time / n_ok:.1f}s/sample")
    return result, predictions


def main():
    parser = argparse.ArgumentParser(description="Many-shot evaluation on Mistral Small 4")
    parser.add_argument(
        "--examples",
        default="all",
        help="Number of examples or 'all' for all scales (default: all)",
    )
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-data", type=Path, default=Path("data/processed/fashion/test.jsonl"))
    parser.add_argument("--train-data", type=Path, default=Path("data/processed/fashion/train.jsonl"))
    parser.add_argument("--schema", type=Path, default=Path("configs/schemas/fashion.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()

    from article_tagging.evaluation.metrics import save_eval_result
    from article_tagging.inference.schema_generator import load_schema

    schema = load_schema(args.schema)
    attr_names = [a.name for a in schema.attributes]

    # Load test data
    print(f"Loading test data from {args.test_data}...")
    records = []
    with args.test_data.open() as f:
        for line in f:
            records.append(json.loads(line.strip()))

    if args.samples > 0:
        random.seed(args.seed)
        test_samples = random.sample(records, min(args.samples, len(records)))
    else:
        test_samples = records
    print(f"Using {len(test_samples)} test samples (seed={args.seed})\n")

    # Determine scales to test
    if args.examples == "all":
        scales = SCALES
    else:
        scales = [int(args.examples)]

    all_results = {}

    for n_examples in scales:
        label = f"manyshot-{n_examples}"
        print(f"{'=' * 60}")
        print(f"Loading {n_examples} training examples...")
        examples = load_training_examples(args.train_data, n_examples, seed=args.seed)
        prompt = build_manyshot_prompt(examples)
        est_tokens = len(prompt) / 3.5
        print(f"Prompt: {len(prompt):,} chars ≈ {est_tokens:,.0f} tokens")
        print(f"--- Running {label} ---")

        try:
            result, preds = run_eval(test_samples, prompt, attr_names, label)
        except Exception as e:
            print(f"  [{label}] FAILED: {e}")
            print(f"  Skipping this scale and trying smaller...")
            continue

        # Save results
        out_dir = args.output_dir / f"manyshot_mistral_{n_examples}"
        save_eval_result(result, out_dir / "eval_result.json")
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "predictions.jsonl").open("w") as f:
            for p in preds:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        (out_dir / "system_prompt_size.txt").write_text(
            f"{n_examples} examples, {len(prompt)} chars, ~{est_tokens:.0f} tokens\n"
        )

        all_results[label] = result
        print()

    # Print comparison
    if all_results:
        print_comparison(all_results, attr_names, len(test_samples), args.seed)


def print_comparison(results: dict, attr_names: list[str], n_samples: int, seed: int):
    """Print side-by-side comparison."""
    from rich.console import Console
    from rich.table import Table

    console = Console()
    table = Table(title=f"Many-Shot Results ({n_samples} samples, seed={seed})")
    table.add_column("Metric", style="bold")
    for name in results:
        table.add_column(name, justify="right")

    vals = list(results.values())
    table.add_row("Exact Match", *[f"{r.exact_match:.1%}" for r in vals])
    table.add_section()

    for attr in attr_names:
        row = [f"  {attr}"]
        for r in vals:
            row.append(f"{r.per_attribute.get(attr, 0):.1%}")
        table.add_row(*row)

    if vals and vals[0].category_breakdown:
        table.add_section()
        all_cats = set()
        for r in vals:
            if r.category_breakdown:
                all_cats.update(r.category_breakdown.keys())
        for cat in sorted(all_cats):
            row = [f"  [{cat}]"]
            for r in vals:
                em = r.category_breakdown.get(cat, 0) if r.category_breakdown else 0
                row.append(f"{em:.1%}")
            table.add_row(*row)

    console.print(table)


if __name__ == "__main__":
    main()
