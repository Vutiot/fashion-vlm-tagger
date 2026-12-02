"""Shared fixtures."""

import pytest

from article_tagging.inference.schema_generator import DatasetSchema


@pytest.fixture
def schema() -> DatasetSchema:
    """A small fashion-like schema with one enum, one free-text and one optional field."""
    return DatasetSchema.model_validate(
        {
            "name": "mini",
            "category_field": "masterCategory",
            "attributes": [
                {"name": "masterCategory", "type": "enum", "values": ["Apparel", "Footwear"]},
                {"name": "articleType", "type": "string"},
                {
                    "name": "season",
                    "type": "enum",
                    "values": ["Summer", "Winter"],
                    "required": False,
                },
            ],
        }
    )
