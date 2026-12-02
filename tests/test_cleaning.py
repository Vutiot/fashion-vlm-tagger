"""Tests for listing cleaning and validation."""

from article_tagging.dataset.cleaning import clean_listings


def _listing(title, category="Apparel", **extra):
    return {
        "title": title,
        "attributes": {"masterCategory": category, "articleType": "Tshirts"},
        **extra,
    }


def test_clean_listings_drops_bad_rows(schema):
    listings = [
        _listing("  Nike   Men  Tshirt "),
        _listing("Nike Men Tshirt"),  # duplicate after normalisation
        _listing(""),  # empty title
        _listing("Bag", category="Bags"),  # not an allowed enum value
        _listing("Adidas Tshirt", image_urls=[]),
    ]
    cleaned, stats = clean_listings(listings, schema)
    assert [r["title"] for r in cleaned] == ["Nike Men Tshirt", "Adidas Tshirt"]
    assert stats.dropped_duplicates == 1
    assert stats.dropped_empty_title == 1
    assert stats.dropped_invalid_attrs == 1
    assert stats.kept == 2


def test_enum_check_is_case_insensitive(schema):
    cleaned, _ = clean_listings([_listing("Shoe", category="footwear")], schema)
    assert len(cleaned) == 1


def test_require_images(schema):
    listings = [_listing("A", image_urls=["a.jpg"]), _listing("B", image_urls=[])]
    cleaned, stats = clean_listings(listings, schema, require_images=True)
    assert [r["title"] for r in cleaned] == ["A"]
    assert stats.dropped_missing_images == 1
