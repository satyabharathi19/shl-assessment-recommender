from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[Message] = Field(..., min_length=1)


class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str  # letter code(s), e.g. "K" or "K,P"


class ChatResponse(BaseModel):
    reply: str
    recommendations: list[Recommendation] = Field(default_factory=list)
    end_of_conversation: bool = False


class HealthResponse(BaseModel):
    status: str = "ok"


# ---- internal catalog schema (not exposed on the API) ----
class CatalogItem(BaseModel):
    name: str
    url: str
    test_type: list[str] = Field(default_factory=list)
    test_type_label: list[str] = Field(default_factory=list)
    description: str = ""
    job_levels: list[str] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=list)
    remote_testing: Optional[bool] = None
    adaptive_irt: Optional[bool] = None
    duration_minutes: Optional[float] = None
