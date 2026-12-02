"""Tests for the guided-decoding JSON schema."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from article_tagging.inference.schema_generator import (
    AttributeDefinition,
    generate_json_schema,
    load_schema,
)

ROOT = Path(__file__).resolve().parent.parent


def test_generate_json_schema(schema):
    js = generate_json_schema(schema)
    assert js["type"] == "object"
    assert js["additionalProperties"] is False
    assert js["properties"]["masterCategory"] == {"type": "string", "enum": ["Apparel", "Footwear"]}
    assert js["properties"]["articleType"] == {"type": "string"}
    assert js["required"] == ["masterCategory", "articleType"]


def test_enum_without_values_is_rejected():
    with pytest.raises(ValidationError):
        AttributeDefinition(name="colour", type="enum")


def test_repo_schemas_load():
    for name in ("fashion", "example_books", "example_phones"):
        loaded = load_schema(ROOT / "configs" / "schemas" / f"{name}.yaml")
        assert loaded.attributes
        assert generate_json_schema(loaded)["properties"]
