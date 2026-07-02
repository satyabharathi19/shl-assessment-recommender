from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # populate os.environ from .env before anything below reads env vars

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.agent import ShlAssessmentAgent
from app.llm import LLMClient
from app.retrieval import CatalogIndex
from app.schemas import ChatRequest, ChatResponse, HealthResponse

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("shl_agent.main")

CATALOG_PATH = os.getenv("CATALOG_PATH", str(Path(__file__).resolve().parent.parent / "catalog" / "catalog.json"))
MAX_TURNS = int(os.getenv("MAX_TURNS", "8"))
REQUEST_TIMEOUT_S = float(os.getenv("REQUEST_TIMEOUT_S", "28"))  # stay under the 30s eval cap

_index: CatalogIndex | None = None
_agent: ShlAssessmentAgent | None = None


def _load_resources():
    global _index, _agent
    _index = CatalogIndex(CATALOG_PATH)
    llm = LLMClient()
    _agent = ShlAssessmentAgent(index=_index, llm=llm)
    logger.info(
        "Loaded %d catalog items from %s. LLM configured: %s (provider=%s, model=%s)",
        len(_index), CATALOG_PATH, llm.configured, llm.provider, llm.model,
    )
    if len(_index) < 20:
        logger.warning(
            "Catalog has only %d items — this looks like the seed dataset, not the full "
            "scrape. Run `python catalog/scraper.py` before relying on this for grading.",
            len(_index),
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_resources()
    yield


app = FastAPI(title="SHL Assessment Recommender", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok")


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if _agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized yet")
    if not req.messages:
        raise HTTPException(status_code=400, detail="messages must be non-empty")
    if len(req.messages) > MAX_TURNS:
        # Don't error — the assignment caps turns; just work off the tail so we still
        # respond within schema instead of failing a valid-but-long conversation.
        req.messages = req.messages[-MAX_TURNS:]

    start = time.monotonic()
    try:
        response = _agent.handle(req.messages)
    except Exception as exc:  # noqa: BLE001 — never let an unhandled error break schema compliance
        logger.exception("Agent failed unexpectedly")
        response = ChatResponse(
            reply="Sorry, something went wrong on my end processing that. Could you rephrase your request?",
            recommendations=[],
            end_of_conversation=False,
        )
    elapsed = time.monotonic() - start
    if elapsed > REQUEST_TIMEOUT_S:
        logger.warning("Chat handling took %.2fs, close to the eval timeout budget", elapsed)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")), reload=False)
