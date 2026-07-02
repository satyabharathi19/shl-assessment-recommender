"""
Build catalog.json from SHL's own pre-scraped catalog feed.

Source of truth (discovered by inspecting the assignment's catalog link):

    https://tcp-us-prod-rnd.shl.com/voiceRater/shl-ai-hiring/shl_product_catalog.json

This is a JSON array where each row already looks like:
    {
      "entity_id": "3827",
      "name": ".NET Framework 4.5",
      "link": "https://www.shl.com/products/product-catalog/view/net-framework-4-5/",
      "job_levels": [...], "job_levels_raw": "...",
      "languages": [...], "languages_raw": "...",
      "duration": "30 minutes", "duration_raw": "Approximate Completion Time in minutes = 30",
      "status": "ok",
      "remote": "yes", "adaptive": "yes",
      "description": "...",
      "keys": ["Knowledge & Skills"]   # one or more full test-type labels
    }

This is far more reliable than scraping the paginated HTML listing (see
scraper.py, kept as a fallback for if this feed ever disappears), so it's
now the primary path.

The `shl-ai-hiring` path segment strongly suggests SHL built this feed
specifically for this assignment, already scoped appropriately — we do not
apply any further Individual-vs-Job-Solution filtering here. If you notice
job-solution bundles in the output (names like "<Role> Solution" bundling
many test types under `keys`), pass --exclude-name-pattern to drop them, e.g.:

    python catalog/build_catalog.py --exclude-name-pattern "Solution$"

Network note: this sandbox's outbound allowlist doesn't include
tcp-us-prod-rnd.shl.com, so this script was authored and unit-tested against
a fixture of real sample rows (see tests/test_build_catalog.py) but not run
against the live feed from this environment. Run it yourself:

    python catalog/build_catalog.py --out catalog/catalog.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import requests

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

FEED_URL = "https://tcp-us-prod-rnd.shl.com/voiceRater/shl-ai-hiring/shl_product_catalog.json"

LABEL_TO_LETTER = {
    "Ability & Aptitude": "A",
    "Biodata & Situational Judgment": "B",
    "Biodata & Situational Judgement": "B",
    "Competencies": "C",
    "Development & 360": "D",
    "Assessment Exercises": "E",
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Personality & Behaviour": "P",
    "Simulations": "S",
}


def _to_bool(val: str | None) -> bool | None:
    if val is None:
        return None
    v = val.strip().lower()
    if v == "yes":
        return True
    if v == "no":
        return False
    return None


def _parse_duration_minutes(duration: str | None, duration_raw: str | None) -> float | None:
    for text in (duration, duration_raw):
        if not text:
            continue
        m = re.search(r"(\d+(?:\.\d+)?)", text)
        if m:
            return float(m.group(1))
    return None


def normalize_row(row: dict) -> dict:
    keys = row.get("keys") or []
    letters = sorted({LABEL_TO_LETTER.get(k, "") for k in keys} - {""})
    labels = [k for k in keys]

    return {
        "name": (row.get("name") or "").strip(),
        "url": (row.get("link") or "").strip(),
        "test_type": letters,
        "test_type_label": labels,
        "description": (row.get("description") or "").strip(),
        "job_levels": row.get("job_levels") or [],
        "languages": row.get("languages") or [],
        "remote_testing": _to_bool(row.get("remote")),
        "adaptive_irt": _to_bool(row.get("adaptive")),
        "duration_minutes": _parse_duration_minutes(row.get("duration"), row.get("duration_raw")),
    }


def build(rows: list[dict], exclude_name_pattern: str | None = None) -> list[dict]:
    items = []
    seen_urls = set()
    pattern = re.compile(exclude_name_pattern, re.IGNORECASE) if exclude_name_pattern else None

    for row in rows:
        item = normalize_row(row)
        if not item["name"] or not item["url"]:
            continue
        if item["url"] in seen_urls:
            continue
        if pattern and pattern.search(item["name"]):
            continue
        seen_urls.add(item["url"])
        items.append(item)

    return items


def fetch_feed(url: str = FEED_URL, timeout: float = 60.0) -> list[dict]:
    resp = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
    resp.raise_for_status()
    data = _lenient_json_loads(resp.text)
    if isinstance(data, dict):
        # some feeds wrap the array, e.g. {"items": [...]}
        for key in ("items", "data", "results", "catalog"):
            if key in data and isinstance(data[key], list):
                return data[key]
        raise ValueError("Unexpected JSON shape: top-level object with no recognizable list field")
    return data


def _lenient_json_loads(text: str):
    """The feed contains raw control characters (literal newlines/tabs) inside JSON
    string values, which the strict parser rejects. Try strict first (fast path),
    then fall back to strict=False (accepts control chars in strings), then to a
    manual scrub of the most common offenders as a last resort."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    try:
        return json.loads(text, strict=False)
    except json.JSONDecodeError:
        pass

    # Last resort: escape stray control characters that occur *inside* string
    # literals. We can't perfectly parse without a real tokenizer, so we do a
    # conservative pass that replaces literal CR/LF/TAB with their escaped form
    # only when not already escaped.
    scrubbed = re.sub(r"(?<!\\)[\r\n\t]+", lambda m: "\\n" if "\n" in m.group() else " ", text)
    return json.loads(scrubbed, strict=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default=FEED_URL)
    ap.add_argument("--out", default="catalog/catalog.json")
    ap.add_argument("--exclude-name-pattern", default=None,
                     help='regex; rows whose name matches are dropped, e.g. "Solution$"')
    ap.add_argument("--from-file", default=None,
                     help="load raw JSON from a local file instead of hitting --url "
                          "(useful if you downloaded it manually because your machine, "
                          "not this script, has network access to the feed)")
    args = ap.parse_args()

    if args.from_file:
        rows = _lenient_json_loads(Path(args.from_file).read_text(encoding="utf-8", errors="replace"))
    else:
        print(f"Fetching {args.url} ...", file=sys.stderr)
        rows = fetch_feed(args.url)

    print(f"Fetched {len(rows)} raw rows.", file=sys.stderr)
    items = build(rows, exclude_name_pattern=args.exclude_name_pattern)
    print(f"Normalized to {len(items)} catalog items after dedup/filtering.", file=sys.stderr)

    Path(args.out).write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
