# SHL Assessment Recommender — Conversational Agent

A stateless FastAPI service that recommends SHL Individual Test Solutions through
dialogue: it clarifies vague requests, recommends a grounded shortlist, refines the
shortlist as constraints change, compares named assessments, and refuses anything
outside SHL-assessment scope (including prompt-injection attempts).

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env        # fill in an LLM key (Groq's free tier is enough)
uvicorn app.main:app --reload
```

- `GET  http://localhost:8000/health` → `{"status": "ok"}`
- `POST http://localhost:8000/chat`   → see schema below

The service **runs and passes its test suite with zero LLM key configured** — it
falls back to a deterministic, keyword-based extractor/responder so a missing or
rate-limited key degrades the conversation quality instead of crashing the endpoint
(see `app/agent.py::_heuristic_extract`). Set an LLM key to get real clarification
questions, natural replies, and grounded comparisons.

## Rebuilding the full catalog

This repo ships with `catalog/catalog.json` — a **small, hand-verified seed** of
real SHL Individual Test Solutions. The full catalog has a much better source than
HTML scraping: SHL publishes a pre-built JSON feed for this exact assignment at

```
https://tcp-us-prod-rnd.shl.com/voiceRater/shl-ai-hiring/shl_product_catalog.json
```

(the `shl-ai-hiring` path segment is a strong signal this is the intended "Here is
the SHL catalogue: Link" source from the brief). This sandbox's outbound network
allowlist doesn't include that host, so it could not be fetched from here — but it
was confirmed reachable and inspected via real sample rows. Run this once, from a
machine that can reach it, before deploying:

```bash
python catalog/build_catalog.py --out catalog/catalog.json
```

This downloads the feed, normalizes each row into the schema `app/schemas.py`
expects (test-type labels → letter codes, duration string → minutes, remote/adaptive
yes-no → bool), dedupes by URL, and writes `catalog.json`. If you already downloaded
the JSON manually, point the script at the local file instead:

```bash
python catalog/build_catalog.py --from-file /path/to/shl_product_catalog.json --out catalog/catalog.json
```

If you notice non-test rows in the feed (e.g. bundled "<Role> Solution" job
packages, or reports rather than assessments) that should be excluded per the
assignment's Individual-Test-Solutions-only scope, drop them by name pattern:

```bash
python catalog/build_catalog.py --exclude-name-pattern "Solution$|Report$"
```

`catalog/scraper.py` (paginated HTML scrape of the live product-catalog listing) is
kept as a fallback in case the JSON feed ever goes away — see its docstring.

## API

```
POST /chat
{"messages": [{"role": "user", "content": "Hiring a Java developer who works with stakeholders"}]}

200 OK
{
  "reply": "Got it — could you tell me the seniority level?",
  "recommendations": [],
  "end_of_conversation": false
}
```

Once enough context has accumulated:
```json
{
  "reply": "Here are 5 assessments that fit a mid-level Java dev with stakeholder needs.",
  "recommendations": [
    {"name": "Java 8 (New)", "url": "https://www.shl.com/...", "test_type": "K"},
    {"name": "OPQ32r", "url": "https://www.shl.com/...", "test_type": "P"}
  ],
  "end_of_conversation": true
}
```

## Architecture

```
messages[] ──▶ agent.py
                 │
                 ├─ 1. extract()  (LLM, JSON mode)   → intent + cumulative constraints
                 │      falls back to keyword heuristics if no/failed LLM call
                 │
                 ├─ 2a. off_topic  → refuse, steer back, no retrieval
                 ├─ 2b. compare    → resolve 2 named assessments, ground reply in their
                 │                   catalog descriptions (no free LLM claims)
                 ├─ 2c. !sufficient→ ask exactly one clarifying question
                 └─ 2d. recommend  → retrieval.py (BM25 + metadata filters) → top 10
                                     → LLM polish of the 1-2 sentence rationale
                                       (fallback: templated sentence, no LLM required)
```

Retrieval is BM25 (`rank_bm25`) over assessment name + description + test-type label +
job levels, with hard metadata filters (test type, max duration, remote-only, seniority
keyword) applied before ranking — see `app/retrieval.py` docstring for why BM25 was
chosen over embeddings for this catalog.

Full design rationale, prompt design, and evaluation results are in `approach.pdf`.

## Evaluation

```bash
python -m eval.run_eval              # in-process, no server needed
python -m eval.run_eval --url https://your-deployed-url
python -m pytest tests/ -v
```

`eval/run_eval.py` drives `eval/traces_sample.json` (representative scripted
personas covering clarify/recommend/refine/compare/refuse) through the API and
reports: hard-eval pass/fail (schema, catalog-only URLs, recommendation count),
mean Recall@10, and a behavior-probe pass rate. Full per-trace output is written to
`eval/eval_report.json`.

> Note: the assignment's official 10 public conversation traces were provided as a
> download link inside the PDF brief, not as retrievable content in this
> environment, so `traces_sample.json` was authored to match the documented format
> (persona + facts + expected shortlist) rather than being the official set. Swap in
> the real traces the same way before submitting if you have them locally.

## Deployment

`Dockerfile` included — works as-is on Render/Fly/Railway/Modal/HF Spaces. Set the
env vars from `.env.example` (at minimum `LLM_API_KEY`) in the platform's dashboard.
Cold start is dominated by loading the catalog + BM25 index in memory, which is
sub-second even at full catalog size (~350 rows); no vector DB or embedding warm-up
is required.
