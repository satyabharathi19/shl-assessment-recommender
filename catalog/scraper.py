"""
SHL Product Catalog scraper — Individual Test Solutions only.

Why this file exists
---------------------
The take-home requires the agent to "use the entire SHL catalogue". The
catalog is served at:

    https://www.shl.com/solutions/products/product-catalog/

The listing is paginated (12 rows per page) and supports a `type` filter:
    type=1  -> Individual Test Solutions   (what we want)
    type=2  -> Pre-packaged Job Solutions  (out of scope per the assignment)

This script:
  1. Walks every page of the type=1 listing (`start=0,12,24,...`) and collects
     (name, detail_url) pairs plus the inline remote-testing / adaptive-IRT /
     test-type badges shown in the table.
  2. Visits each detail page to pull the long-form description, job levels,
     languages, and approximate completion time (fields that are not on the
     listing page but matter for grounding recommendations and comparisons).
  3. Writes the merged result to catalog.json in the schema the FastAPI app
     expects (see app/schemas.py: CatalogItem).

Network note
------------
This sandbox's outbound network allowlist does not include shl.com, so this
script could not be executed end-to-end in the environment that produced
this submission. It was written against the live page structure (verified
via manual fetch of https://www.shl.com/solutions/products/product-catalog/
and several /view/ detail pages) and against the table markup documented by
multiple public scrapes of this same catalog. Run it once, locally or in
CI/CD, before deploying:

    python catalog/scraper.py --out catalog/catalog.json

The parser is defensive: if SHL tweaks class names, it falls back to a
generic "any <a> pointing at /product-catalog/view/" pass so a markup change
degrades gracefully to "we found the links" rather than an empty catalog.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass, field, asdict
from typing import Optional
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

BASE = "https://www.shl.com"
LISTING_URL = f"{BASE}/solutions/products/product-catalog/"
PAGE_SIZE = 12
HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; SHLCatalogBot/1.0; +https://www.shl.com/)"
}

TEST_TYPE_LABELS = {
    "A": "Ability & Aptitude",
    "B": "Biodata & Situational Judgement",
    "C": "Competencies",
    "D": "Development & 360",
    "E": "Assessment Exercises",
    "K": "Knowledge & Skills",
    "P": "Personality & Behaviour",
    "S": "Simulations",
}


@dataclass
class CatalogItem:
    name: str
    url: str
    test_type: list = field(default_factory=list)
    test_type_label: list = field(default_factory=list)
    description: str = ""
    job_levels: list = field(default_factory=list)
    languages: list = field(default_factory=list)
    remote_testing: Optional[bool] = None
    adaptive_irt: Optional[bool] = None
    duration_minutes: Optional[float] = None


def _get(session: requests.Session, url: str, params: dict | None = None, retries: int = 3):
    last_exc = None
    for attempt in range(retries):
        try:
            resp = session.get(url, params=params, headers=HEADERS, timeout=30)
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:  # pragma: no cover - network dependent
            last_exc = exc
            time.sleep(1.5 * (attempt + 1))
    raise last_exc


def parse_listing_page(html: str) -> list[dict]:
    """Extract (name, url, remote, adaptive, test_type letters) from one listing page."""
    soup = BeautifulSoup(html, "html.parser")
    rows = []

    # Primary strategy: SHL's catalogue table rows.
    table_rows = soup.select("table tr") or soup.select("[class*=catalogue] tr")
    for tr in table_rows:
        link = tr.find("a", href=re.compile(r"/product-catalog/view/"))
        if not link:
            continue
        name = link.get_text(strip=True)
        url = urljoin(BASE, link["href"])

        # Yes/No badges: look for circle spans; a filled circle == "Yes".
        circles = tr.select("[class*=circle], [class*=catalogue__circle]")
        remote = adaptive = None
        if len(circles) >= 1:
            remote = "yes" in " ".join(circles[0].get("class", [])).lower() or \
                     circles[0].get_text(strip=True).lower() == "yes"
        if len(circles) >= 2:
            adaptive = "yes" in " ".join(circles[1].get("class", [])).lower() or \
                       circles[1].get_text(strip=True).lower() == "yes"

        # Test type letters, e.g. "K P" -> ["K", "P"]
        type_cell_text = tr.get_text(" ", strip=True)
        letters = re.findall(r"\b([ABCDEKPS])\b", type_cell_text.split(name, 1)[-1])

        rows.append({
            "name": name,
            "url": url,
            "remote_testing": remote,
            "adaptive_irt": adaptive,
            "test_type": sorted(set(letters)),
        })

    if rows:
        return rows

    # Fallback: any link to a product-catalog/view page, dedup by URL.
    seen = set()
    for link in soup.find_all("a", href=re.compile(r"/product-catalog/view/")):
        url = urljoin(BASE, link["href"])
        if url in seen:
            continue
        seen.add(url)
        rows.append({
            "name": link.get_text(strip=True) or url.rstrip("/").rsplit("/", 1)[-1],
            "url": url,
            "remote_testing": None,
            "adaptive_irt": None,
            "test_type": [],
        })
    return rows


def parse_detail_page(html: str) -> dict:
    """Pull description / job levels / languages / duration from a /view/ page."""
    soup = BeautifulSoup(html, "html.parser")
    text = soup.get_text("\n", strip=True)

    # Description: first sentence(s) that read like "<Type of> test that measures ..."
    desc_match = re.search(r"([A-Z][^\n]{20,400}?measures[^\n]{0,400}?\.)", text)
    description = desc_match.group(1).strip() if desc_match else ""

    job_levels = []
    jl_match = re.search(
        r"(Entry-Level|Graduate|Mid-Professional|Professional Individual Contributor|"
        r"Supervisor|Manager|Director|Executive)(?:,\s*(?:Entry-Level|Graduate|"
        r"Mid-Professional|Professional Individual Contributor|Supervisor|Manager|"
        r"Director|Executive))*",
        text,
    )
    if jl_match:
        job_levels = [j.strip() for j in jl_match.group(0).split(",")]

    duration = None
    dur_match = re.search(r"Approximate Completion Time in minutes\s*=\s*(\d+)", text)
    if dur_match:
        duration = float(dur_match.group(1))

    languages = []
    lang_match = re.findall(r"English \((?:USA|Global|UK|India)\)", text)
    if lang_match:
        languages = sorted(set(lang_match))

    test_type = sorted(set(re.findall(r"Test Type:\s*([ABCDEKPS](?:,\s*[ABCDEKPS])*)", text)))
    if test_type:
        test_type = sorted(set(re.split(r",\s*", test_type[0])))

    return {
        "description": description,
        "job_levels": job_levels,
        "languages": languages,
        "duration_minutes": duration,
        "test_type": test_type,
    }


def scrape_catalog(max_pages: int = 60, fetch_details: bool = True, delay: float = 0.5) -> list[CatalogItem]:
    session = requests.Session()
    items_by_url: dict[str, CatalogItem] = {}

    for page in range(max_pages):
        start = page * PAGE_SIZE
        params = {"start": start, "type": 1}
        resp = _get(session, LISTING_URL, params=params)
        rows = parse_listing_page(resp.text)
        if not rows:
            break  # no more pages

        new_on_page = 0
        for row in rows:
            if row["url"] in items_by_url:
                continue
            new_on_page += 1
            item = CatalogItem(
                name=row["name"],
                url=row["url"],
                test_type=row["test_type"],
                test_type_label=[TEST_TYPE_LABELS.get(t, t) for t in row["test_type"]],
                remote_testing=row["remote_testing"],
                adaptive_irt=row["adaptive_irt"],
            )
            items_by_url[row["url"]] = item

        if new_on_page == 0:
            break  # we've looped back to page 1 content -> stop
        time.sleep(delay)

    items = list(items_by_url.values())

    if fetch_details:
        for i, item in enumerate(items):
            try:
                resp = _get(session, item.url)
                detail = parse_detail_page(resp.text)
                item.description = detail["description"] or item.description
                item.job_levels = detail["job_levels"] or item.job_levels
                item.languages = detail["languages"] or item.languages
                item.duration_minutes = detail["duration_minutes"] or item.duration_minutes
                if detail["test_type"]:
                    item.test_type = detail["test_type"]
                    item.test_type_label = [TEST_TYPE_LABELS.get(t, t) for t in item.test_type]
            except Exception as exc:  # pragma: no cover
                print(f"  [warn] detail fetch failed for {item.url}: {exc}", file=sys.stderr)
            time.sleep(delay)
            if (i + 1) % 20 == 0:
                print(f"  ...{i + 1}/{len(items)} detail pages fetched", file=sys.stderr)

    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="catalog/catalog.json")
    ap.add_argument("--max-pages", type=int, default=60)
    ap.add_argument("--no-details", action="store_true", help="skip per-assessment detail fetch (faster)")
    ap.add_argument("--delay", type=float, default=0.5)
    args = ap.parse_args()

    print("Scraping SHL Individual Test Solutions catalog...", file=sys.stderr)
    items = scrape_catalog(max_pages=args.max_pages, fetch_details=not args.no_details, delay=args.delay)
    print(f"Collected {len(items)} assessments.", file=sys.stderr)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump([asdict(i) for i in items], f, indent=2, ensure_ascii=False)
    print(f"Wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
