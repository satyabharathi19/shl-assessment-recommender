import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from catalog.build_catalog import build, normalize_row, _lenient_json_loads  # noqa: E402

SAMPLE_ROWS = [
    {
        "entity_id": "3827",
        "name": ".NET Framework 4.5",
        "link": "https://www.shl.com/products/product-catalog/view/net-framework-4-5/",
        "job_levels": ["Professional Individual Contributor", "Mid-Professional"],
        "job_levels_raw": "Professional Individual Contributor, Mid-Professional,",
        "languages": ["English (USA)"],
        "languages_raw": "English (USA),",
        "duration": "30 minutes",
        "duration_raw": "Approximate Completion Time in minutes = 30",
        "status": "ok",
        "remote": "yes",
        "adaptive": "yes",
        "description": "The .NET Framework 4.5 test measures knowledge of .NET environment.",
        "keys": ["Knowledge & Skills"],
    },
    {
        "entity_id": "4094",
        "name": ".NET MVC (New)",
        "link": "https://www.shl.com/products/product-catalog/view/net-mvc-new/",
        "job_levels": ["Mid-Professional", "Professional Individual Contributor"],
        "languages": ["English (USA)"],
        "duration": "17 minutes",
        "duration_raw": "Approximate Completion Time in minutes = 17",
        "status": "ok",
        "remote": "yes",
        "adaptive": "no",
        "description": "Multi-choice test that measures the knowledge of MVC architecture.",
        "keys": ["Knowledge & Skills"],
    },
    # duplicate URL should be deduped
    {
        "entity_id": "4094-dup",
        "name": ".NET MVC (New) duplicate",
        "link": "https://www.shl.com/products/product-catalog/view/net-mvc-new/",
        "keys": ["Knowledge & Skills"],
    },
    # missing name/url should be dropped
    {"entity_id": "bad", "name": "", "link": "", "keys": []},
]


def test_normalize_row_maps_fields_correctly():
    item = normalize_row(SAMPLE_ROWS[0])
    assert item["name"] == ".NET Framework 4.5"
    assert item["url"].startswith("https://www.shl.com/")
    assert item["test_type"] == ["K"]
    assert item["remote_testing"] is True
    assert item["adaptive_irt"] is True
    assert item["duration_minutes"] == 30.0


def test_build_dedupes_and_drops_invalid_rows():
    items = build(SAMPLE_ROWS)
    urls = [i["url"] for i in items]
    assert len(urls) == len(set(urls))  # no duplicate URLs
    assert len(items) == 2  # dup and empty row dropped


def test_build_exclude_pattern():
    rows = SAMPLE_ROWS + [{
        "entity_id": "999", "name": "Entry Level Sales Solution",
        "link": "https://www.shl.com/products/product-catalog/view/entry-level-sales-solution/",
        "keys": ["Knowledge & Skills"],
    }]
    items = build(rows, exclude_name_pattern="Solution$")
    names = [i["name"] for i in items]
    assert "Entry Level Sales Solution" not in names


def test_lenient_json_loads_tolerates_raw_newline_in_string():
    # The live feed contains literal control characters (e.g. raw newlines) inside
    # JSON string values, which json.loads() rejects in strict mode by default.
    broken = (
        '[{"name": "Test", "description": "Line one.\nLine two.", "link": "https://x"}]'
    )
    import json
    try:
        json.loads(broken)
        raised = False
    except json.JSONDecodeError:
        raised = True
    assert raised, "fixture should reproduce the strict-mode failure"

    data = _lenient_json_loads(broken)
    assert data[0]["name"] == "Test"
    assert "Line one." in data[0]["description"]
