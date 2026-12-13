from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.config import get_settings
from app.generation.context import MAX_QUESTION_LENGTH, clean_question
from app.storage import conversations

router = APIRouter()


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=MAX_QUESTION_LENGTH)
    k: int = Field(default=3, ge=1, le=20, strict=True)
    conversation_id: UUID | None = None

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        return clean_question(value)


class SourceMetadata(BaseModel):
    document_id: str
    source: str
    page: int
    version: int
    chunk_index: int


class Source(BaseModel):
    id: str
    text: str
    metadata: SourceMetadata
    score: float


class Metrics(BaseModel):
    retrieval_ms: float
    inference_ms: float
    total_ms: float


class Turn(BaseModel):
    number: int
    question: str
    answer: str
    status: Literal["answered", "abstained"]
    sources: list[Source]
    reason: str | None = None
    metrics: Metrics | None = None


class QueryResponse(Turn):
    conversation_id: UUID


class HistoryResponse(BaseModel):
    conversation_id: UUID
    turns: list[Turn]
    next_before: int | None


@router.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    try:
        return conversations.query(
            get_settings().document_tenant_id,
            request.question,
            request.k,
            str(request.conversation_id) if request.conversation_id else None,
        )
    except conversations.ConversationNotFound as exc:
        raise HTTPException(status_code=404, detail="Conversation not found") from exc


@router.get("/conversations/{conversation_id}", response_model=HistoryResponse)
def history(
    conversation_id: UUID,
    limit: Annotated[int, Query(ge=1, le=50)] = 20,
    before: Annotated[int | None, Query(ge=1)] = None,
):
    try:
        return conversations.history(
            get_settings().document_tenant_id,
            str(conversation_id),
            limit,
            before,
        )
    except conversations.ConversationNotFound as exc:
        raise HTTPException(status_code=404, detail="Conversation not found") from exc
