import secrets

from fastapi import Header, HTTPException

from app.core.config import settings


def parse_cors_origins(raw_origins: str) -> list[str]:
    """Tách danh sách CORS origins từ chuỗi phân tách dấu phẩy và loại bỏ mục rỗng."""
    return [origin.strip() for origin in raw_origins.split(",") if origin.strip()]


async def verify_internal_api_key(
    x_internal_api_key: str | None = Header(default=None, alias="X-Internal-Api-Key"),
) -> None:
    """Xác thực header X-Internal-Api-Key theo constant-time khi REQUIRE_INTERNAL_API_KEY=True."""
    if not settings.REQUIRE_INTERNAL_API_KEY:
        return

    expected_key = settings.INTERNAL_API_KEY.strip()
    if not expected_key:
        raise HTTPException(
            status_code=503,
            detail="INTERNAL_API_KEY chưa được cấu hình trên máy chủ.",
        )

    provided_key = (x_internal_api_key or "").strip()
    if not provided_key or not secrets.compare_digest(
        provided_key.encode("utf-8"),
        expected_key.encode("utf-8"),
    ):
        raise HTTPException(
            status_code=401,
            detail="X-Internal-Api-Key không hợp lệ hoặc bị thiếu.",
        )
