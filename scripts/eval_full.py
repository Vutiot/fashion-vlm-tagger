"""Resumable evaluation with per-sample predictions, latency and token counts.

Every sample is appended to ``<output-dir>/predictions.jsonl`` as it finishes;
re-running the same command resumes. Failed API calls are not recorded, so a
re-run retries them. Use ``summarize_full.py`` to compute metrics.

Usage:
    # V0+: base model, allowed values in the prompt (same as eval_baseline.py)
    python scripts/eval_full.py hf --prompt v0+ --image-mode 384 \
        --samples 0 --output-dir reports/full_v0_plus

    # V2: LoRA adapter, training prompt and training image preprocessing
    python scripts/eval_full.py hf --prompt record --image-mode native \
        --adapter models/fashion-qwen3vl-2b/adapter \
        --samples 0 --output-dir reports/full_v2

    # V3: 8B adapter, on the pre-quantized 4-bit base it was trained on. FP16 does
    # not fit in 16 GB. Needs bitsandbytes (training environment).
    python scripts/eval_full.py hf --prompt record --image-mode native --load-in-4bit \
        --base-model unsloth/qwen3-vl-8b-instruct-unsloth-bnb-4bit \
        --adapter models/fashion-qwen3vl-8b/adapter \
        --samples 0 --output-dir reports/full_v3_8b

    # Mistral Small 4 (MISTRAL_API_KEY or NVIDIA_API_KEY in the environment)
    python scripts/eval_full.py api --provider mistral --prompt combined \
        --samples 0 --output-dir reports/full_mistral_combined
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

BASE_MODEL = "Qwen/Qwen3-VL-2B-Instruct"
PROVIDERS = {
    "mistral": ("https://api.mistral.ai/v1", "MISTRAL_API_KEY", "mistral-small-2603"),
    "nvidia": (
        "https://integrate.api.nvidia.com/v1",
        "NVIDIA_API_KEY",
        "mistralai/mistral-small-4-119b-2603",
    ),
}


def split_record(record: dict) -> tuple[str, str, Path | None, dict]:
    """Return (system prompt, user text, image path, ground truth)."""
    system, user, assistant = record["messages"]
    content = user["content"]
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]
    text = next(b["text"] for b in content if b["type"] == "text")
    image = next((b["image"] for b in content if b["type"] == "image"), None)
    return system["content"], text, Path(image) if image else None, json.loads(
        assistant["content"]
    )


def load_image(path: Path, mode: str):
    """Load an image: ``384`` = fixed resize (baselines), ``native`` = as in training."""
    from article_tagging.dataset.image_processing import preprocess_image

    if mode == "384":
        from PIL import Image

        return Image.open(path).convert("RGB").resize((384, 384))
    return preprocess_image(path)


def build_prompt(args: argparse.Namespace) -> str | None:
    """Build the system prompt; None means use the one stored in each record."""
    from article_tagging.inference.schema_generator import load_schema

    if args.prompt == "record":
        return None
    if args.prompt.startswith("manyshot-"):
        from eval_manyshot import build_manyshot_prompt, load_training_examples

        n = int(args.prompt.removeprefix("manyshot-"))
        return build_manyshot_prompt(load_training_examples(args.train_data, n, seed=42))
    schema = load_schema(args.schema)
    if args.backend == "hf" and args.prompt == "v0+":
        from eval_baseline import build_v0_plus_prompt

        return build_v0_plus_prompt(schema)
    from eval_optimized_prompt import get_all_prompts

    vocab = json.loads(args.vocab_study.read_text())
    family = "qwen" if args.backend == "hf" else "mistral"
    return get_all_prompts(schema, vocab, args.train_data, model=family)[args.prompt]


def make_hf(args: argparse.Namespace):
    """Return a predict(system, text, image_path) function for a local model."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    load_args: dict = {"dtype": torch.float16, "device_map": {"": 0}}
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig

        # Transformers ignores this for a pre-quantized base, which keeps its own config.
        load_args["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    processor = AutoProcessor.from_pretrained(args.base_model)
    model = AutoModelForImageTextToText.from_pretrained(args.base_model, **load_args)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
        if not args.load_in_4bit:
            # Merging into 4-bit weights would round the adapter, so keep it separate.
            model = model.merge_and_unload()
    model.eval()

    def predict(system: str, text: str, image_path: Path | None) -> dict:
        t0 = time.perf_counter()
        blocks: list[dict] = []
        images = None
        if image_path:
            images = [load_image(image_path, args.image_mode)]
            blocks.append({"type": "image", "image": images[0]})
        blocks.append({"type": "text", "text": text})
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": blocks},
        ]
        chat = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(text=[chat], images=images, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=200, do_sample=False)
        n_in = inputs.input_ids.shape[1]
        raw = processor.decode(out[0][n_in:], skip_special_tokens=True)
        return {
            "raw": raw,
            "latency_s": time.perf_counter() - t0,
            "prompt_tokens": n_in,
            "completion_tokens": out.shape[1] - n_in,
        }

    return predict


def make_api(args: argparse.Namespace):
    """Return a predict(system, text, image_path) function for a hosted model."""
    import base64
    import io

    from openai import APIConnectionError, APIStatusError, OpenAI

    base_url, key_name, model = PROVIDERS[args.provider]
    key = os.environ.get(key_name)
    if not key:
        raise SystemExit(f"{key_name} is not set")
    client = OpenAI(base_url=base_url, api_key=key, max_retries=0, timeout=120)
    last_start = 0.0

    def predict(system: str, text: str, image_path: Path | None) -> dict:
        nonlocal last_start
        blocks: list[dict] = []
        if image_path:
            # These images are far below the 512 px cap of the earlier API scripts.
            buf = io.BytesIO()
            load_image(image_path, "native").save(buf, format="JPEG", quality=85)
            url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
            blocks.append({"type": "image_url", "image_url": {"url": url}})
        blocks.append({"type": "text", "text": text})
        for attempt in range(6):
            time.sleep(max(0.0, last_start + 60 / args.rpm - time.monotonic()))
            last_start = time.monotonic()
            t0 = time.perf_counter()
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": blocks},
                    ],
                    temperature=0.0,
                    max_tokens=200,
                )
                break
            except (APIConnectionError, APIStatusError) as exc:
                status = getattr(exc, "status_code", None)
                if (status and status != 429 and status < 500) or attempt == 5:
                    raise
                wait = min(60, 2 ** (attempt + 1))
                print(f"  retry {attempt + 1} (status={status}), waiting {wait}s", flush=True)
                time.sleep(wait)
        # Latency of the successful call only: excludes pacing and backoff.
        latency = time.perf_counter() - t0
        usage = resp.usage
        details = getattr(usage, "prompt_tokens_details", None)
        return {
            "raw": resp.choices[0].message.content or "",
            "latency_s": latency,
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "cached_tokens": getattr(details, "cached_tokens", None) or 0,
            "served_model": resp.model,
        }

    return predict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("backend", choices=["hf", "api"])
    parser.add_argument(
        "--prompt",
        required=True,
        help="record, v0+, taxonomy, rules, fewshot, combined or manyshot-N",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--base-model", default=BASE_MODEL, help="Base model for hf runs")
    parser.add_argument(
        "--load-in-4bit", action="store_true", help="Load the base model in 4-bit (NF4)"
    )
    parser.add_argument("--image-mode", choices=["native", "384", "none"], default="native")
    parser.add_argument("--provider", choices=list(PROVIDERS), default="mistral")
    parser.add_argument("--rpm", type=float, default=30, help="API requests per minute")
    parser.add_argument("--samples", type=int, default=50, help="0 = full file")
    parser.add_argument("--seed", type=int, default=42)
    data = Path("data/processed/fashion")
    parser.add_argument("--test-data", type=Path, default=data / "test.jsonl")
    parser.add_argument("--train-data", type=Path, default=data / "train.jsonl")
    parser.add_argument("--schema", type=Path, default=Path("configs/schemas/fashion.yaml"))
    parser.add_argument("--vocab-study", type=Path, default=Path("reports/vocab_study.json"))
    args = parser.parse_args()
    if args.adapter and not (args.adapter / "adapter_config.json").exists():
        raise SystemExit(f"no adapter_config.json in {args.adapter}")

    from eval_optimized_prompt import parse_response

    with args.test_data.open(encoding="utf-8") as fh:
        records = list(enumerate(json.loads(line) for line in fh if line.strip()))
    if args.samples > 0:
        # random.sample draws by position, so this picks the same rows as the old scripts.
        random.seed(args.seed)
        records = random.sample(records, min(args.samples, len(records)))

    missing = [
        str(p) for _, r in records if (p := split_record(r)[2]) is None or not p.exists()
    ]
    if missing and args.image_mode != "none":
        raise SystemExit(f"{len(missing)} records have no image file, e.g. {missing[0]}")

    prompt = build_prompt(args)
    config = {
        "backend": args.backend,
        "model": args.base_model if args.backend == "hf" else PROVIDERS[args.provider][2],
        "provider": args.provider if args.backend == "api" else "local",
        "adapter": str(args.adapter) if args.adapter else None,
        "prompt": args.prompt,
        "prompt_sha256": hashlib.sha256((prompt or "").encode()).hexdigest(),
        "image_mode": args.image_mode,
        "test_sha256": hashlib.sha256(args.test_data.read_bytes()).hexdigest(),
        "samples": len(records),
        "seed": args.seed if args.samples > 0 else None,
    }
    if args.load_in_4bit:
        config["load_in_4bit"] = True
    if args.backend == "hf":
        import torch

        config["device"] = torch.cuda.get_device_name(0)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_path = args.output_dir / "run_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise SystemExit(f"{config_path} belongs to a different run; use another --output-dir")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    if prompt and len(prompt) < 20_000:
        (args.output_dir / "system_prompt.txt").write_text(prompt)

    out_path = args.output_dir / "predictions.jsonl"
    done: set[int] = set()
    if out_path.exists():
        done = {json.loads(line)["index"] for line in out_path.read_text().splitlines()}
    todo = [(i, r) for i, r in records if i not in done]
    print(f"{len(done)} done, {len(todo)} to run", flush=True)
    if not todo:
        return

    predict = make_hf(args) if args.backend == "hf" else make_api(args)
    failures = 0
    with out_path.open("a", encoding="utf-8") as out:
        for n, (index, record) in enumerate(todo, 1):
            system, text, image_path, truth = split_record(record)
            if args.image_mode == "none":
                image_path = None
            try:
                row = predict(prompt or system, text, image_path)
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"  sample {index} failed: {type(exc).__name__}: {exc}", flush=True)
                if failures >= 10:
                    raise SystemExit("10 failed samples, stopping; re-run to resume") from exc
                continue
            try:
                pred = parse_response(row["raw"])
                parse_error = False
            except (ValueError, AttributeError, IndexError):
                pred, parse_error = {}, True
            row = {
                "index": index,
                "prediction": pred,
                "ground_truth": truth,
                "parse_error": parse_error,
                **row,
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            if n % 100 == 0:
                print(f"  {n}/{len(todo)}", flush=True)
    print(f"finished, {failures} failed samples", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
