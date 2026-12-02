"""Tests for chat-format conversion and title handling in evaluation."""

import json

from article_tagging.dataset.formatter import build_system_prompt, format_dataset
from article_tagging.evaluation.evaluator import unwrap_title

RECORD = {
    "title": "Nike Men Blue Tshirt",
    "image_urls": [],
    "attributes": {"masterCategory": "Apparel", "articleType": "Tshirts", "brand": "Nike"},
}


def test_system_prompt_lists_attributes(schema):
    prompt = build_system_prompt(schema, "Extract attributes.")
    assert (
        prompt == "Extract attributes.\nAttributes to extract: masterCategory, articleType, season"
    )


def test_format_dataset_builds_three_turns(schema):
    [conv] = format_dataset([RECORD], schema, "Extract attributes.", text_only=True)
    system, user, assistant = conv["messages"]
    assert [m["role"] for m in conv["messages"]] == ["system", "user", "assistant"]
    assert system["content"].startswith("Extract attributes.")
    assert user["content"] == 'Title: "Nike Men Blue Tshirt"'
    # Only schema attributes go in the target, "brand" is dropped.
    assert json.loads(assistant["content"]) == {
        "masterCategory": "Apparel",
        "articleType": "Tshirts",
    }


def test_unwrap_title_round_trip(schema):
    [conv] = format_dataset([RECORD], schema, "x", text_only=True)
    assert unwrap_title(conv["messages"][1]["content"]) == RECORD["title"]


def test_unwrap_title_leaves_plain_titles():
    assert unwrap_title("Nike Men Blue Tshirt") == "Nike Men Blue Tshirt"
    assert unwrap_title('Puma "Speed" shoes') == 'Puma "Speed" shoes'
    assert unwrap_title('Title: "Puma "Speed" shoes"') == 'Puma "Speed" shoes'
