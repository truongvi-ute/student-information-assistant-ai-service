from fastapi import APIRouter, HTTPException

from app.core.exceptions import (
    EmbeddingError,
    EmbeddingTimeoutError,
    LLMGenerationError,
    LLMTimeoutError,
    RetrievalError,
)
from app.schemas.request import ChatRequest, SearchRequest
from app.schemas.response import ChatResponse, SearchResponse
from app.services.inference.generator import rag_generator
from app.services.inference.retriever import vector_retriever

router = APIRouter()


@router.post("/search", response_model=SearchResponse)
def search_documents(payload: SearchRequest):
    """Truy xuất top-k đoạn văn bản liên quan nhất từ Qdrant."""
    try:
        chunks = vector_retriever.retrieve(
            query=payload.query,
            top_k=payload.top_k,
            allowed_document_ids=payload.allowed_document_ids,
        )
        return SearchResponse(
            query=payload.query,
            total_found=len(chunks),
            results=chunks,
        )
    except EmbeddingTimeoutError as e:
        raise HTTPException(status_code=504, detail=e.message) from e
    except (RetrievalError, EmbeddingError) as e:
        raise HTTPException(status_code=502, detail=e.message) from e


@router.post("/chat", response_model=ChatResponse)
def chat_with_rag(payload: ChatRequest):
    """Hỏi đáp RAG dựa trên tài liệu học vụ kèm lịch sử hội thoại và trích dẫn nguồn."""
    try:
        return rag_generator.answer_question(
            question=payload.question,
            top_k=payload.top_k,
            history=payload.history,
            allowed_document_ids=payload.allowed_document_ids,
        )
    except (LLMTimeoutError, EmbeddingTimeoutError) as e:
        raise HTTPException(status_code=504, detail=e.message) from e
    except (LLMGenerationError, RetrievalError, EmbeddingError) as e:
        raise HTTPException(status_code=502, detail=e.message) from e

