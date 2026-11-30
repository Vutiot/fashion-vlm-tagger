"""Vocabulary study: analyze training set to find title→attribute patterns.

Usage:
    python scripts/vocab_study.py
    python scripts/vocab_study.py --train-data data/processed/fashion/train.jsonl
    python scripts/vocab_study.py --output reports/vocab_study.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def load_training_data(path: Path) -> list[dict]:
    """Load training data, returning list of {title, attrs} dicts."""
    records = []
    with path.open() as f:
        for line in f:
            rec = json.loads(line.strip())
            msgs = rec["messages"]

            # Parse title from user message
            user_content = msgs[1]["content"]
            title = ""
            if isinstance(user_content, list):
                for block in user_content:
                    if block.get("type") == "text":
                        title = block["text"]
            else:
                title = user_content
            # Strip 'Title: "..."' wrapper
            m = re.match(r'^Title:\s*"(.+)"$', title)
            if m:
                title = m.group(1)

            # Parse ground truth
            attrs = json.loads(msgs[2]["content"])
            records.append({"title": title, "attrs": attrs})
    return records


def analyze_title_structure(records: list[dict]) -> dict:
    """Word count stats and positional patterns."""
    lengths = [len(r["title"].split()) for r in records]
    counter = Counter(lengths)
    avg = sum(lengths) / len(lengths)
    return {
        "avg_words": round(avg, 1),
        "min_words": min(lengths),
        "max_words": max(lengths),
        "word_count_distribution": {str(k): v for k, v in sorted(counter.items())},
        "total_records": len(records),
    }


def build_hierarchy(records: list[dict]) -> dict:
    """Build masterCategory → subCategory → articleType tree with counts."""
    tree: dict[str, dict[str, dict[str, int]]] = {}
    for r in records:
        a = r["attrs"]
        mc = a.get("masterCategory", "")
        sc = a.get("subCategory", "")
        at = a.get("articleType", "")
        if mc not in tree:
            tree[mc] = {}
        if sc not in tree[mc]:
            tree[mc][sc] = {}
        tree[mc][sc][at] = tree[mc][sc].get(at, 0) + 1
    return tree


def analyze_season_patterns(records: list[dict]) -> dict:
    """Cross-tabulate season with articleType and masterCategory."""
    # P(season | articleType)
    at_season: dict[str, Counter] = defaultdict(Counter)
    mc_season: dict[str, Counter] = defaultdict(Counter)
    usage_season: dict[str, Counter] = defaultdict(Counter)

    for r in records:
        a = r["attrs"]
        season = a.get("season", "")
        at = a.get("articleType", "")
        mc = a.get("masterCategory", "")
        usage = a.get("usage", "")
        if season:
            at_season[at][season] += 1
            mc_season[mc][season] += 1
            usage_season[usage][season] += 1

    def dominant(counter_dict: dict[str, Counter], min_count: int = 20) -> dict:
        result = {}
        for key, counts in sorted(counter_dict.items(), key=lambda x: -sum(x[1].values())):
            total = sum(counts.values())
            if total < min_count:
                continue
            dominant_season = counts.most_common(1)[0]
            result[key] = {
                "dominant": dominant_season[0],
                "confidence": round(dominant_season[1] / total, 2),
                "total": total,
                "distribution": dict(counts.most_common()),
            }
        return result

    return {
        "season_by_articleType": dominant(at_season),
        "season_by_masterCategory": dominant(mc_season, min_count=50),
        "season_by_usage": dominant(usage_season, min_count=50),
    }


def analyze_color_patterns(records: list[dict]) -> dict:
    """Map title words to baseColour enum values."""
    # Build: for each baseColour value, what words appear in title
    color_title_words: dict[str, Counter] = defaultdict(Counter)
    multi_word_colors = set()

    for r in records:
        color = r["attrs"].get("baseColour", "")
        if not color:
            continue
        title_lower = r["title"].lower()
        color_lower = color.lower()
        # Check if the exact color string appears in title
        if " " in color_lower:
            multi_word_colors.add(color)
        # Tokenize title
        words = r["title"].lower().split()
        for w in words:
            color_title_words[color][w] += 1

    # Build normalization map: title word → most likely baseColour
    word_to_color: dict[str, dict] = {}
    all_colors = set(r["attrs"].get("baseColour", "") for r in records if r["attrs"].get("baseColour"))

    for r in records:
        color = r["attrs"].get("baseColour", "")
        if not color:
            continue
        title_lower = r["title"].lower()
        # Check if color name (or part of it) appears in title
        color_parts = color.lower().split()
        for part in color_parts:
            if part in title_lower.split():
                if part not in word_to_color:
                    word_to_color[part] = Counter()
                word_to_color[part][color] += 1

    # Simplify: keep only the dominant mapping for each word
    simple_map = {}
    for word, counts in word_to_color.items():
        top = counts.most_common(1)[0]
        if top[1] >= 5:  # minimum support
            simple_map[word] = {
                "baseColour": top[0],
                "confidence": round(top[1] / sum(counts.values()), 2),
                "count": top[1],
            }

    return {
        "title_word_to_baseColour": simple_map,
        "multi_word_colors": sorted(multi_word_colors),
        "unique_colors": sorted(all_colors),
    }


def analyze_articletype_map(records: list[dict]) -> dict:
    """Map title surface forms to canonical articleType values."""
    # For each articleType, find most common title words (excluding brand/gender/color)
    gender_words = {"men", "women", "boys", "girls", "unisex", "men's", "women's", "boy's", "girl's"}
    # Get all known color words
    color_words = set()
    for r in records:
        c = r["attrs"].get("baseColour", "").lower()
        for w in c.split():
            color_words.add(w)

    at_title_words: dict[str, Counter] = defaultdict(Counter)
    at_counts: Counter = Counter()
    for r in records:
        at = r["attrs"].get("articleType", "")
        if not at:
            continue
        at_counts[at] += 1
        words = r["title"].lower().split()
        for w in words:
            if w not in gender_words and w not in color_words and len(w) > 2:
                at_title_words[at][w] += 1

    # Build reverse map: title word → articleType (when highly correlated)
    word_to_at: dict[str, Counter] = defaultdict(Counter)
    for at, words in at_title_words.items():
        for w, count in words.items():
            word_to_at[w][at] += count

    normalization = {}
    for word, at_counts_local in word_to_at.items():
        total = sum(at_counts_local.values())
        if total < 10:
            continue
        top = at_counts_local.most_common(1)[0]
        confidence = top[1] / total
        if confidence >= 0.7:
            normalization[word] = {
                "articleType": top[0],
                "confidence": round(confidence, 2),
                "count": top[1],
            }

    return {
        "normalization_map": normalization,
        "articleType_counts": dict(at_counts.most_common()),
    }


def analyze_usage_patterns(records: list[dict]) -> dict:
    """Map articleType to dominant usage."""
    at_usage: dict[str, Counter] = defaultdict(Counter)
    for r in records:
        at = r["attrs"].get("articleType", "")
        usage = r["attrs"].get("usage", "")
        if at and usage:
            at_usage[at][usage] += 1

    result = {}
    for at, counts in sorted(at_usage.items(), key=lambda x: -sum(x[1].values())):
        total = sum(counts.values())
        if total < 10:
            continue
        top = counts.most_common(1)[0]
        result[at] = {
            "dominant": top[0],
            "confidence": round(top[1] / total, 2),
            "total": total,
        }
    return result


def print_results(results: dict) -> None:
    """Print analysis results as rich tables."""
    from rich.console import Console
    from rich.table import Table

    console = Console()

    # Title structure
    ts = results["title_structure"]
    console.print(f"\n[bold]Title Structure[/bold]: avg {ts['avg_words']} words "
                  f"(min {ts['min_words']}, max {ts['max_words']}), {ts['total_records']} records")

    # Hierarchy (compact)
    console.print("\n[bold]Category Hierarchy[/bold] (top articleTypes per subCategory):")
    hierarchy = results["hierarchy"]
    for mc in sorted(hierarchy.keys()):
        console.print(f"  [green]{mc}[/green]:")
        for sc in sorted(hierarchy[mc].keys()):
            types = hierarchy[mc][sc]
            top_types = sorted(types.items(), key=lambda x: -x[1])[:5]
            type_str = ", ".join(f"{t}({c})" for t, c in top_types)
            total = sum(types.values())
            console.print(f"    {sc} [{total}]: {type_str}")

    # Season patterns
    console.print("\n[bold]Season by articleType[/bold] (top 20):")
    table = Table()
    table.add_column("articleType")
    table.add_column("Dominant Season")
    table.add_column("Confidence")
    table.add_column("Total")
    sp = results["season_patterns"]["season_by_articleType"]
    for at, data in list(sp.items())[:20]:
        table.add_row(at, data["dominant"], f"{data['confidence']:.0%}", str(data["total"]))
    console.print(table)

    # articleType normalization (top 20)
    console.print("\n[bold]Title Word → articleType[/bold] (top 20 by count):")
    table = Table()
    table.add_column("Title Word")
    table.add_column("articleType")
    table.add_column("Confidence")
    table.add_column("Count")
    norm = results["articletype_map"]["normalization_map"]
    top_norms = sorted(norm.items(), key=lambda x: -x[1]["count"])[:20]
    for word, data in top_norms:
        table.add_row(word, data["articleType"], f"{data['confidence']:.0%}", str(data["count"]))
    console.print(table)

    # Usage patterns (top 15)
    console.print("\n[bold]articleType → Usage[/bold] (top 15):")
    table = Table()
    table.add_column("articleType")
    table.add_column("Dominant Usage")
    table.add_column("Confidence")
    up = results["usage_patterns"]
    for at, data in list(up.items())[:15]:
        table.add_row(at, data["dominant"], f"{data['confidence']:.0%}")
    console.print(table)


def main():
    parser = argparse.ArgumentParser(description="Vocabulary study on training data")
    parser.add_argument(
        "--train-data",
        type=Path,
        default=Path("data/processed/fashion/train.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/vocab_study.json"),
    )
    args = parser.parse_args()

    print(f"Loading training data from {args.train_data}...")
    records = load_training_data(args.train_data)
    print(f"Loaded {len(records)} records\n")

    results = {}
    results["title_structure"] = analyze_title_structure(records)
    results["hierarchy"] = build_hierarchy(records)
    results["season_patterns"] = analyze_season_patterns(records)
    results["color_patterns"] = analyze_color_patterns(records)
    results["articletype_map"] = analyze_articletype_map(records)
    results["usage_patterns"] = analyze_usage_patterns(records)

    print_results(results)

    # Save JSON
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
