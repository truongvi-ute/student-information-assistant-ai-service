import re
from typing import Any

from pydantic import BaseModel, Field, field_validator

_SAFE_DOCUMENT_ID_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}$")


def validate_safe_document_id(value: str) -> str:
    """Chuẩn hóa và kiểm tra document_id an toàn (chống path traversal trên Storage/URL)."""
    cleaned = (value or "").strip()
    if not cleaned:
        raise ValueError("document_id không được để trống")
    if (
        cleaned in {".", ".."}
        or ".." in cleaned
        or cleaned.endswith(".")
        or not _SAFE_DOCUMENT_ID_RE.fullmatch(cleaned)
    ):
        raise ValueError("document_id chứa ký tự không hợp lệ")
    return cleaned


class ExtractedDocument(BaseModel):
    """Đoạn/trang tài liệu thô được trích xuất từ nguồn (file .txt, .md hoặc từng trang .pdf)."""

    content: str = Field(..., description="Nội dung văn bản trích xuất")
    # default_factory=dict giúp mỗi object có dict độc lập trong bộ nhớ
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Metadata đi kèm (source, page_number, filename...)",
    )


class Chunk(BaseModel):
    """Đoạn văn bản nhỏ sau khi cắt từ ExtractedDocument, sẵn sàng cho embedding."""

    content: str = Field(..., description="Nội dung đoạn văn bản đã chia nhỏ")
    chunk_index: int = Field(
        ...,
        description="Số thứ tự của chunk trong tài liệu gốc (bắt đầu từ 0)",
    )
    char_start: int | None = Field(
        default=None,
        description="Vị trí ký tự bắt đầu của chunk trên văn bản Markdown chuẩn hóa",
    )
    char_end: int | None = Field(
        default=None,
        description="Vị trí ký tự kết thúc của chunk trên văn bản Markdown chuẩn hóa",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Metadata kế thừa từ tài liệu gốc và thông tin bổ sung của chunk",
    )


class IngestionResult(BaseModel):
    """Báo cáo kết quả sau khi chạy pipeline nạp tài liệu vào Qdrant."""

    total_files: int = Field(default=0, description="Tổng số file quét được")
    total_chunks: int = Field(default=0, description="Tổng số chunk được tạo ra")
    successful_chunks: int = Field(default=0, description="Số chunk nạp thành công vào Qdrant")
    failed_files: list[str] = Field(
        default_factory=list,
        description="Danh sách tên file gặp lỗi trong quá trình xử lý",
    )
    status: str = Field(
        default="success",
        description="Trạng thái thực thi (success, empty, no_chunks, superseded, failed...)",
    )


class CollectionStatsResponse(BaseModel):
    """Thông tin thống kê collection vector hiện tại trong Qdrant."""

    collection_name: str = Field(..., description="Tên collection (sia_documents)")
    points_count: int = Field(..., description="Tổng số vector points (chunks) hiện có")
    vector_size: int = Field(..., description="Số chiều của mỗi vector (768)")
    status: str = Field(..., description="Trạng thái hoạt động của collection")


class IngestFromStorageRequest(BaseModel):
    """Yêu cầu nạp tài liệu từ RustFS/S3 vào Qdrant thông qua StorageAdapter."""

    document_id: str = Field(..., min_length=1, description="UUID tài liệu ở Backend")
    file_key: str = Field(..., min_length=1, description="Object key của file gốc trên RustFS/S3")
    filename: str = Field(..., min_length=1, description="Tên file gốc kèm phần mở rộng")
    callback_url: str | None = Field(
        default=None,
        description="URL callback nội bộ của Backend để cập nhật trạng thái READY/FAILED",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Metadata nghiệp vụ bổ sung lưu kèm vào Qdrant payload",
    )

    @field_validator("document_id")
    @classmethod
    def validate_document_id(cls, v: str) -> str:
        return validate_safe_document_id(v)

    @field_validator("file_key", "filename")
    @classmethod
    def validate_not_blank(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Trường bắt buộc không được chỉ chứa khoảng trắng")
        return cleaned


class IngestFromStorageResponse(BaseModel):
    """Phản hồi chấp nhận xử lý ngầm khi Backend kích hoạt nạp từ Storage."""

    status: str = Field(default="processing", description="Trạng thái tiếp nhận")
    document_id: str = Field(..., description="UUID tài liệu đang xử lý")
    message: str = Field(..., description="Thông báo trạng thái")


class DeleteDocumentResponse(BaseModel):
    """Phản hồi sau khi xóa toàn bộ vector của một tài liệu khỏi Qdrant."""

    status: str = Field(default="deleted", description="Trạng thái thực thi")
    document_id: str = Field(..., description="UUID tài liệu đã xóa vector")
    message: str = Field(..., description="Thông báo kết quả")
