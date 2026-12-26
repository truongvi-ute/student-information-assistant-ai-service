from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Cùng đơn vị MB thập phân với Backend và Web.
MAX_UPLOAD_FILE_SIZE_MB = 50
MAX_UPLOAD_FILE_SIZE_BYTES = MAX_UPLOAD_FILE_SIZE_MB * 1_000_000
UPLOAD_READ_CHUNK_SIZE_BYTES = 1024 * 1024
UPLOAD_SIZE_ERROR = f"Kích thước file tải lên không được vượt quá {MAX_UPLOAD_FILE_SIZE_MB} MB."


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    APP_NAME: str = "sia-ai-service"
    APP_ENV: str = "development"
    APP_HOST: str = "0.0.0.0"
    APP_PORT: int = 8000
    DEBUG: bool = True
    LOG_LEVEL: str = "INFO"

    # Gemini API
    GEMINI_API_KEY: str = Field(default="", description="Google Gemini API key")
    EMBEDDING_MODEL: str = "models/gemini-embedding-001"
    EMBEDDING_RPM_LIMIT: int = 50  # Đặt 0 nếu dùng gói trả phí để tắt giới hạn chờ mỗi phút
    EMBEDDING_TPM_LIMIT: int = 20000  # Giới hạn token/phút (Free Tier Gemini là 30,000 TPM)
    EMBEDDING_BATCH_SIZE: int = Field(
        default=20,
        ge=1,
        le=100,
        description="Số chunk tối đa mỗi batch embedding",
    )
    CHAT_MODEL: str = "gemini-2.5-flash"
    GEMINI_TIMEOUT_SECONDS: float = 30.0

    # Vector DB (Qdrant)
    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333
    QDRANT_API_KEY: str | None = None
    QDRANT_COLLECTION: str = "sia_documents"

    # models/gemini-embedding-001 cấu hình output_dimensionality = 768 chiều
    QDRANT_VECTOR_SIZE: int = 768
    RETRIEVAL_SCORE_THRESHOLD: float = 0.45

    # Chunker Settings
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 150

    # Chat / RAG Settings
    MAX_CHAT_HISTORY_MESSAGES: int = Field(
        default=6,
        ge=0,
        description="Số lượng tin nhắn lịch sử hội thoại tối đa gửi kèm",
    )

    # Storage Settings (RustFS Dev / S3 Prod)
    STORAGE_ENDPOINT_URL: str = "http://localhost:9000"
    STORAGE_ACCESS_KEY: str = Field(default="", description="S3/RustFS access key")
    STORAGE_SECRET_KEY: str = Field(default="", description="S3/RustFS secret key")
    STORAGE_BUCKET_NAME: str = "sia-documents"
    STORAGE_REGION: str = "us-east-1"

    # Internal Backend Callback
    BACKEND_INTERNAL_URL: str = "http://localhost:8080"
    INTERNAL_API_KEY: str = Field(default="", description="Internal API key for backend callbacks")
    REQUIRE_INTERNAL_API_KEY: bool = Field(
        default=False,
        description="Bật yêu cầu header X-Internal-Api-Key cho toàn bộ router /v1/**",
    )
    CORS_ALLOWED_ORIGINS: str = Field(
        default="http://localhost:3000,http://localhost:8080",
        description="Danh sách origin được phép gọi CORS, phân tách bằng dấu phẩy",
    )


settings = Settings()
