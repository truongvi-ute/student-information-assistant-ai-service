from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.core.config import settings

MAX_QUERY_LENGTH = 2000


def _normalize_allowed_document_ids(v: list[str] | None) -> list[str] | None:
    """Chuẩn hóa danh sách document_id hợp lệ, giữ nguyên phân biệt None và []."""
    if v is None:
        return None
    return list(dict.fromkeys(cleaned for item in v if (cleaned := item.strip())))


class ChatHistoryMessage(BaseModel):
    """Một lượt tin nhắn trong lịch sử hội thoại trước đó."""

    role: Literal["user", "assistant"] = Field(
        ..., description="Vai trò người gửi: 'user' (sinh viên) hoặc 'assistant' (AI)"
    )
    content: str = Field(..., min_length=1, description="Nội dung tin nhắn")

    @field_validator("content")
    @classmethod
    def validate_content_not_blank(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Nội dung tin nhắn lịch sử không được rỗng")
        return cleaned


class SearchRequest(BaseModel):
    """Yêu cầu truy xuất các đoạn tài liệu liên quan từ Vector DB."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=MAX_QUERY_LENGTH,
        description="Câu hỏi hoặc từ khóa cần tìm kiếm",
    )
    top_k: int = Field(default=5, ge=1, le=20, description="Số lượng đoạn văn bản tối đa cần lấy (1-20)")
    allowed_document_ids: list[str] | None = Field(
        default=None,
        description="Danh sách document_id hợp lệ được phép truy xuất; None = không lọc, [] = không có tài liệu hợp lệ",
    )

    @field_validator("query")
    @classmethod
    def validate_query_not_blank(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Câu truy vấn không được chỉ chứa khoảng trắng")
        return cleaned

    @field_validator("allowed_document_ids")
    @classmethod
    def validate_allowed_document_ids(cls, v: list[str] | None) -> list[str] | None:
        return _normalize_allowed_document_ids(v)


class ChatRequest(BaseModel):
    """Yêu cầu hỏi đáp RAG dành cho sinh viên."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=MAX_QUERY_LENGTH,
        description="Câu hỏi của sinh viên",
    )
    history: list[ChatHistoryMessage] = Field(
        default_factory=list,
        max_length=settings.MAX_CHAT_HISTORY_MESSAGES,
        description="Danh sách các tin nhắn gần nhất trong cuộc hội thoại (cũ trước, mới sau)",
    )
    top_k: int = Field(default=5, ge=1, le=20, description="Số lượng đoạn ngữ cảnh truy xuất (1-20)")
    allowed_document_ids: list[str] | None = Field(
        default=None,
        description="Danh sách document_id hợp lệ được phép truy xuất; None = không lọc, [] = không có tài liệu hợp lệ",
    )

    @field_validator("question")
    @classmethod
    def validate_question_not_blank(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Câu hỏi không được chỉ chứa khoảng trắng")
        return cleaned

    @field_validator("allowed_document_ids")
    @classmethod
    def validate_allowed_document_ids(cls, v: list[str] | None) -> list[str] | None:
        return _normalize_allowed_document_ids(v)
