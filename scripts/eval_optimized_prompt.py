"""Evaluate optimized prompts on Qwen3-VL-2B (local) and Mistral Small 4 (NVIDIA API).

Usage:
    # Run all prompt variants on Qwen 2B (local)
    python scripts/eval_optimized_prompt.py --model qwen

    # Run all prompt variants on Mistral Small 4 (NVIDIA API)
    python scripts/eval_optimized_prompt.py --model mistral

    # Run specific prompt variant
    python scripts/eval_optimized_prompt.py --model qwen --prompt taxonomy

    # Run both models
    python scripts/eval_optimized_prompt.py --model both
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import random
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

ENUM_VALUES = {
    "gender": "Men, Women, Boys, Girls, Unisex",
    "baseColour": (
        "Black, White, Blue, Navy Blue, Grey, Red, Green, Brown, Pink, Purple, "
        "Yellow, Orange, Beige, Maroon, Cream, Gold, Silver, Olive, Khaki, Multi, "
        "Teal, Peach, Lavender, Burgundy, Magenta, Turquoise Blue, Charcoal, Mauve, "
        "Tan, Nude, Off White, Rust, Copper, Grey Melange, Taupe, Lime Green, "
        "Fluorescent Green, Sea Green, Metallic, Rose, Mushroom Brown, Steel"
    ),
    "season": "Summer, Winter, Fall, Spring",
    "usage": "Casual, Sports, Formal, Ethnic, Smart Casual, Travel, Party, Home",
}


def build_v0_plus_prompt(schema) -> str:
    """V0+ baseline (existing)."""
    lines = [
        "You extract product attributes from the title and image.",
        "Respond with valid JSON only. Each value must be a SINGLE string, not a list.",
        "Use ONLY values from the lists below.",
        "",
    ]
    for attr in schema.attributes:
        if attr.type == "enum" and attr.values:
            lines.append(f"{attr.name} (valid values): {', '.join(attr.values)}")
        else:
            lines.append(f"{attr.name}: free text string")
    return "\n".join(lines)


def build_taxonomy_prompt(vocab: dict, *, compact: bool = False) -> str:
    """Taxonomy prompt: hierarchical category tree + enum values."""
    hierarchy = vocab["hierarchy"]

    lines = [
        "You extract product attributes from the title and image.",
        "Respond with valid JSON only. Each value must be a SINGLE string, not a list.",
        "",
        "## Category Taxonomy (masterCategory > subCategory > articleType)",
    ]

    for mc in sorted(hierarchy.keys()):
        lines.append(f"{mc}:")
        for sc in sorted(hierarchy[mc].keys()):
            types = hierarchy[mc][sc]
            sorted_types = sorted(types.items(), key=lambda x: -x[1])
            if compact:
                sorted_types = sorted_types[:8]
            type_names = ", ".join(t for t, _ in sorted_types)
            lines.append(f"  {sc}: {type_names}")

    lines.append("")
    lines.append("## Attribute Values")
    lines.append(f"gender: {ENUM_VALUES['gender']}")
    lines.append(f"baseColour: {ENUM_VALUES['baseColour']}")
    lines.append(f"season: {ENUM_VALUES['season']}")
    lines.append(f"usage: {ENUM_VALUES['usage']}")
    return "\n".join(lines)


def build_rules_prompt(vocab: dict, *, compact: bool = False) -> str:
    """Rules prompt: explicit parsing rules from vocab study patterns."""
    season_data = vocab["season_patterns"]["season_by_articleType"]
    usage_data = vocab["usage_patterns"]

    # Group season rules
    season_groups: dict[str, list[str]] = {}
    for at, data in season_data.items():
        if data["confidence"] >= 0.70 and data["total"] >= 20:
            season_groups.setdefault(data["dominant"], []).append(at)

    # Group usage rules
    usage_groups: dict[str, list[str]] = {}
    for at, data in usage_data.items():
        if data["confidence"] >= 0.90 and data["total"] >= 20 and data["dominant"] != "Casual":
            usage_groups.setdefault(data["dominant"], []).append(at)

    lines = [
        "You extract 7 product attributes from a fashion product title and image.",
        "Respond with valid JSON only. Each value must be a SINGLE string, not a list.",
        "",
        "## Parsing Rules",
        "1. TITLE STRUCTURE: Usually 'Brand Gender [Descriptors] [Color] ArticleType'",
        "2. gender: Look for Men/Women/Boys/Girls/Unisex in the title (usually 2nd word)",
        "3. articleType: Usually the last word(s). Key normalizations:",
        "   T-shirt/Tee → Tshirts, Polo → Tshirts, Shirt → Shirts, Shoe → Casual Shoes/Sports Shoes/Formal Shoes",
        "   Kurta → Kurtas, Saree → Sarees, Sandal → Sandals, Watch → Watches",
        "   Flip Flop → Flip Flops, Sunglass → Sunglasses, Wallet → Wallets",
        "4. masterCategory + subCategory: Determined by articleType (see taxonomy)",
        "5. baseColour: Look for color words. Map: Navy→Navy Blue, Off-white→Off White,",
        "   Charcoal→Charcoal, Grey Melange=melange grey, Turquoise→Turquoise Blue",
        "6. SEASON rules (by articleType):",
    ]

    for season in ["Summer", "Fall", "Winter", "Spring"]:
        items = season_groups.get(season, [])
        if items:
            subset = items[:10] if compact else items
            lines.append(f"   {season}: {', '.join(subset)}")

    lines.append("   Default: Summer for most apparel, Fall for formal/layered items")
    lines.append("7. USAGE rules:")

    for usage in ["Ethnic", "Sports", "Formal"]:
        items = usage_groups.get(usage, [])
        if items:
            lines.append(f"   {usage}: {', '.join(items)}")

    lines.append("   Default: Casual for everything else")
    lines.append("")
    lines.append("## Valid Values")
    lines.append(f"gender: {ENUM_VALUES['gender']}")
    lines.append(f"masterCategory: Apparel, Accessories, Footwear, Personal Care, Free Items, Sporting Goods, Home")
    lines.append(f"baseColour: {ENUM_VALUES['baseColour']}")
    lines.append(f"season: {ENUM_VALUES['season']}")
    lines.append(f"usage: {ENUM_VALUES['usage']}")

    return "\n".join(lines)


def build_fewshot_prompt(train_path: Path, *, n_shots: int = 5) -> str:
    """Few-shot prompt: diverse examples covering different categories."""
    examples = _pick_examples(train_path, n_shots)

    lines = [
        "You extract product attributes from the title and image.",
        "Respond with valid JSON only. Each value must be a SINGLE string, not a list.",
        "Use ONLY values from the valid lists.",
        "",
        "## Examples",
    ]

    for ex in examples:
        lines.append(f'Title: "{ex["title"]}"')
        lines.append(f"→ {json.dumps(ex['attrs'], ensure_ascii=False)}")
        lines.append("")

    lines.append("## Valid Values")
    lines.append(f"gender: {ENUM_VALUES['gender']}")
    lines.append(f"masterCategory: Apparel, Accessories, Footwear, Personal Care, Free Items, Sporting Goods, Home")

    # subCategory: list all
    lines.append(
        "subCategory: Topwear, Bottomwear, Innerwear, Dress, Loungewear and Nightwear, Saree, "
        "Flip Flops, Shoes, Sandal, Watches, Bags, Belts, Wallets, Eyewear, Socks, Ties, "
        "Headwear, Scarves, Jewellery, Fragrance, Lips, Nails, Skin Care, Skin, Hair, Eyes, "
        "Accessories, Cufflinks, Sports Equipment, Stoles, Apparel Set, Mufflers, Free Gifts, "
        "Perfumes, Umbrellas, Vouchers, Water Bottle, Gloves, Sport Accessories, "
        "Home Furnishing, Bath and Body, Sports Accessories, Shoe Accessories"
    )
    lines.append("articleType: free text (use exact product type name, e.g. Tshirts not T-shirt)")
    lines.append(f"baseColour: {ENUM_VALUES['baseColour']}")
    lines.append(f"season: {ENUM_VALUES['season']}")
    lines.append(f"usage: {ENUM_VALUES['usage']}")

    return "\n".join(lines)


def build_combined_prompt(vocab: dict, train_path: Path, *, compact: bool = False) -> str:
    """Combined prompt: taxonomy + rules + examples."""
    hierarchy = vocab["hierarchy"]
    season_data = vocab["season_patterns"]["season_by_articleType"]
    usage_data = vocab["usage_patterns"]

    # Compact hierarchy
    lines = [
        "You extract 7 product attributes from a fashion product title and image.",
        "Respond with valid JSON only. Each value must be a SINGLE string, not a list.",
        "",
        "## Category Taxonomy (masterCategory > subCategory > articleType)",
    ]
    for mc in sorted(hierarchy.keys()):
        lines.append(f"{mc}:")
        for sc in sorted(hierarchy[mc].keys()):
            types = hierarchy[mc][sc]
            sorted_types = sorted(types.items(), key=lambda x: -x[1])
            if compact:
                sorted_types = sorted_types[:6]
            type_names = ", ".join(t for t, _ in sorted_types)
            lines.append(f"  {sc}: {type_names}")

    # Season rules (compact)
    season_groups: dict[str, list[str]] = {}
    for at, data in season_data.items():
        if data["confidence"] >= 0.75 and data["total"] >= 20:
            season_groups.setdefault(data["dominant"], []).append(at)

    lines.append("")
    lines.append("## Rules")
    lines.append("Title structure: Brand Gender [Color] [Descriptors] ArticleType")
    lines.append("articleType: use the EXACT name from taxonomy (e.g. Tshirts not T-shirt)")
    lines.append("Season defaults:")
    for season in ["Summer", "Fall", "Winter", "Spring"]:
        items = season_groups.get(season, [])
        if items:
            subset = items[:8] if compact else items
            lines.append(f"  {season}: {', '.join(subset)}")
    lines.append("  Default: Summer")

    # Usage rules
    lines.append("Usage: Ethnic for Kurtas/Sarees/Salwar/Dupatta/Churidar, Sports for Sports Shoes, "
                 "Formal for Formal Shoes, Casual for most others")

    # Examples
    n_shots = 3 if compact else 5
    examples = _pick_examples(train_path, n_shots)
    if examples:
        lines.append("")
        lines.append("## Examples")
        for ex in examples:
            lines.append(f'Title: "{ex["title"]}" → {json.dumps(ex["attrs"], ensure_ascii=False)}')

    lines.append("")
    lines.append("## Valid Values")
    lines.append(f"gender: {ENUM_VALUES['gender']}")
    lines.append(f"baseColour: {ENUM_VALUES['baseColour']}")
    lines.append(f"season: {ENUM_VALUES['season']}")
    lines.append(f"usage: {ENUM_VALUES['usage']}")

    return "\n".join(lines)


def _pick_examples(train_path: Path, n: int) -> list[dict]:
    """Pick diverse training examples deterministically."""
    import re
    targets = [
        ("Apparel", "Topwear"),
        ("Accessories", "Watches"),
        ("Footwear", "Shoes"),
        ("Personal Care", "Fragrance"),
        ("Apparel", "Bottomwear"),
    ][:n]

    examples = []
    with train_path.open() as f:
        records = [json.loads(line.strip()) for line in f]

    for mc, sc in targets:
        for rec in records:
            gt = json.loads(rec["messages"][2]["content"])
            if gt.get("masterCategory") == mc and gt.get("subCategory") == sc:
                user_content = rec["messages"][1]["content"]
                title = ""
                if isinstance(user_content, list):
                    for block in user_content:
                        if block.get("type") == "text":
                            title = block["text"]
                m = re.match(r'^Title:\s*"(.+)"$', title)
                if m:
                    title = m.group(1)
                examples.append({"title": title, "attrs": gt})
                break
    return examples


def get_all_prompts(
    schema, vocab: dict, train_path: Path, *, model: str = "qwen"
) -> dict[str, str]:
    """Return all prompt variants for a given model."""
    compact = model == "qwen"
    prompts = {
        "v0+": build_v0_plus_prompt(schema),
        "taxonomy": build_taxonomy_prompt(vocab, compact=compact),
        "rules": build_rules_prompt(vocab, compact=compact),
        "fewshot": build_fewshot_prompt(train_path, n_shots=3 if compact else 5),
        "combined": build_combined_prompt(vocab, train_path, compact=compact),
    }
    return prompts


# ---------------------------------------------------------------------------
# Response parsing (same as eval_baseline.py)
# ---------------------------------------------------------------------------

def parse_response(response: str) -> dict:
    """Extract JSON dict from model response, handling thinking tags and markdown."""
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
    # Normalize: flatten arrays to first element (Mistral sometimes returns lists)
    for k, v in result.items():
        if isinstance(v, list) and v:
            result[k] = v[0]
    return result


# ---------------------------------------------------------------------------
# Qwen evaluation (local model)
# ---------------------------------------------------------------------------

def run_qwen_eval(
    model,
    processor,
    samples: list[dict],
    system_prompt: str,
    attr_names: list[str],
    label: str,
) -> dict:
    """Run evaluation on Qwen3-VL-2B (local)."""
    import torch
    from PIL import Image
    from qwen_vl_utils import process_vision_info

    from article_tagging.evaluation.metrics import compute_metrics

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

        inf_messages = [{"role": "system", "content": system_prompt}]
        user_blocks = []
        if img_path and Path(img_path).exists():
            img = Image.open(img_path).convert("RGB").resize((384, 384))
            user_blocks.append({"type": "image", "image": img})
        user_blocks.append({"type": "text", "text": title})
        inf_messages.append({"role": "user", "content": user_blocks})

        text = processor.apply_chat_template(
            inf_messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(inf_messages)
        inputs = processor(
            text=[text], images=image_inputs, videos=video_inputs, return_tensors="pt"
        ).to(model.device)

        try:
            t0 = time.time()
            with torch.no_grad():
                output_ids = model.generate(**inputs, max_new_tokens=200, do_sample=False)
            total_time += time.time() - t0

            generated = output_ids[0][inputs.input_ids.shape[1]:]
            response = processor.decode(generated, skip_special_tokens=True)
            pred = parse_response(response)
            predictions.append(pred)
        except Exception:
            predictions.append({})
            errors += 1

        if (i + 1) % 10 == 0:
            print(f"  [{label}] {i + 1}/{len(samples)} done...")

        del inputs, output_ids
        torch.cuda.empty_cache()

    result = compute_metrics(predictions, ground_truths, attr_names, category_field="masterCategory")
    print(f"  [{label}] Errors: {errors}/{len(samples)}, Avg: {total_time / len(samples):.1f}s/sample")
    return result, predictions


# ---------------------------------------------------------------------------
# Mistral evaluation (NVIDIA Build API)
# ---------------------------------------------------------------------------

def run_mistral_eval(
    samples: list[dict],
    system_prompt: str,
    attr_names: list[str],
    label: str,
) -> dict:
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

        # Build user message with base64 image
        user_blocks = []
        if img_path and Path(img_path).exists():
            img = Image.open(img_path).convert("RGB")
            # Resize for API (keep reasonable size)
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

        # Retry with backoff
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
                    pred = {}
                    errors += 1

        predictions.append(pred)

        if (i + 1) % 10 == 0:
            avg = total_time / (i + 1)
            print(f"  [{label}] {i + 1}/{len(samples)} done... (avg {avg:.1f}s/sample)")

        # Rate limiting
        time.sleep(0.3)

    result = compute_metrics(predictions, ground_truths, attr_names, category_field="masterCategory")
    print(f"  [{label}] Errors: {errors}/{len(samples)}, Avg: {total_time / max(1, len(samples) - errors):.1f}s/sample")
    return result, predictions


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Evaluate optimized prompts")
    parser.add_argument(
        "--model",
        choices=["qwen", "mistral", "both"],
        required=True,
        help="Model to evaluate",
    )
    parser.add_argument(
        "--prompt",
        choices=["v0+", "taxonomy", "rules", "fewshot", "combined", "all"],
        default="all",
        help="Prompt variant (default: all)",
    )
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-data", type=Path, default=Path("data/processed/fashion/test.jsonl"))
    parser.add_argument("--schema", type=Path, default=Path("configs/schemas/fashion.yaml"))
    parser.add_argument("--vocab-study", type=Path, default=Path("reports/vocab_study.json"))
    parser.add_argument("--train-data", type=Path, default=Path("data/processed/fashion/train.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()

    from article_tagging.evaluation.metrics import save_eval_result
    from article_tagging.inference.schema_generator import load_schema

    schema = load_schema(args.schema)
    attr_names = [a.name for a in schema.attributes]

    # Load vocab study
    vocab = json.loads(args.vocab_study.read_text())

    # Load test data
    print(f"Loading test data from {args.test_data}...")
    records = []
    with args.test_data.open() as f:
        for line in f:
            records.append(json.loads(line.strip()))

    if args.samples > 0:
        random.seed(args.seed)
        samples = random.sample(records, min(args.samples, len(records)))
    else:
        samples = records
    print(f"Using {len(samples)} samples (seed={args.seed})\n")

    models_to_run = []
    if args.model in ("qwen", "both"):
        models_to_run.append("qwen")
    if args.model in ("mistral", "both"):
        models_to_run.append("mistral")

    all_results: dict[str, dict[str, object]] = {}

    for model_name in models_to_run:
        prompts = get_all_prompts(schema, vocab, args.train_data, model=model_name)

        if args.prompt != "all":
            prompts = {args.prompt: prompts[args.prompt]}

        # Print prompt sizes
        print(f"{'=' * 60}")
        print(f"Model: {model_name.upper()}")
        for name, prompt in prompts.items():
            print(f"  Prompt '{name}': {len(prompt)} chars")
        print()

        # Load Qwen model once
        qwen_model = None
        qwen_processor = None
        if model_name == "qwen":
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor

            print("Loading Qwen3-VL-2B (FP16)...")
            qwen_model = AutoModelForImageTextToText.from_pretrained(
                "Qwen/Qwen3-VL-2B-Instruct",
                dtype=torch.float16,
                device_map="auto",
            )
            qwen_processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-2B-Instruct")
            print(f"VRAM: {torch.cuda.memory_allocated() / 1024**3:.1f} GB\n")

        for variant_name, prompt in prompts.items():
            label = f"{model_name}/{variant_name}"
            print(f"--- Running {label} ---")

            if model_name == "qwen":
                result, preds = run_qwen_eval(
                    qwen_model, qwen_processor, samples, prompt, attr_names, label
                )
            else:
                result, preds = run_mistral_eval(samples, prompt, attr_names, label)

            # Save results
            out_dir = args.output_dir / f"v0pp_{model_name}_{variant_name}"
            save_eval_result(result, out_dir / "eval_result.json")

            # Save predictions
            out_dir.mkdir(parents=True, exist_ok=True)
            with (out_dir / "predictions.jsonl").open("w") as f:
                for p in preds:
                    f.write(json.dumps(p, ensure_ascii=False) + "\n")

            # Save the prompt used
            (out_dir / "system_prompt.txt").write_text(prompt)

            all_results[label] = result
            print()

        # Cleanup
        if qwen_model is not None:
            import torch
            del qwen_model, qwen_processor
            torch.cuda.empty_cache()

    # Print comparison table
    print_comparison(all_results, attr_names, len(samples), args.seed)


def print_comparison(results: dict, attr_names: list[str], n_samples: int, seed: int):
    """Print side-by-side comparison of all results."""
    from rich.console import Console
    from rich.table import Table

    console = Console()
    table = Table(title=f"Optimized Prompt Results ({n_samples} samples, seed={seed})")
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
