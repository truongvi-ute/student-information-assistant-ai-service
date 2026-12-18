from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.routers import chat, documents
from app.core.config import settings
from app.core.logging import logger
from app.core.security import parse_cors_origins, verify_internal_api_key
from app.db.qdrant import get_qdrant_client, init_collection


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Khởi động: Kiểm tra hoặc tạo collection trên Qdrant
    logger.info("Đang khởi động %s...", settings.APP_NAME)
    try:
        init_collection()
    except Exception as e:
        logger.warning("Cảnh báo: Chưa kết nối được Qdrant lúc khởi động (%s)", e)
    yield
    logger.info("Đang tắt %s...", settings.APP_NAME)


app = FastAPI(
    title=settings.APP_NAME,
    description="Student Information Assistant AI & RAG Service",
    version="0.1.0",
    lifespan=lifespan,
)

cors_origins = parse_cors_origins(settings.CORS_ALLOWED_ORIGINS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials="*" not in cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

v1_dependencies = [Depends(verify_internal_api_key)]
app.include_router(
    documents.router,
    prefix="/v1/documents",
    tags=["documents"],
    dependencies=v1_dependencies,
)
app.include_router(
    chat.router,
    prefix="/v1",
    tags=["rag-inference"],
    dependencies=v1_dependencies,
)


@app.get("/")
async def root():
    return {
        "service": settings.APP_NAME,
        "status": "online",
        "version": "0.1.0",
    }


@app.get("/health")
def health_check():
    try:
        collection_ready = bool(
            get_qdrant_client().collection_exists(settings.QDRANT_COLLECTION)
        )
        return {
            "status": "ok",
            "qdrant": "connected",
            "collection_ready": collection_ready,
        }
    except Exception as e:
        logger.warning("Health check không kết nối được Qdrant: %s", str(e))
        return {
            "status": "degraded",
            "qdrant": "unreachable",
            "collection_ready": False,
        }

@app.head("/ready", include_in_schema=False)
@app.get("/ready")
def readiness():
    state = health_check()
    if state.get("status") != "ok" or state.get("collection_ready") is not True:
        raise HTTPException(status_code=503, detail="not_ready")
    return {"status": "ok", "collection_ready": True}
