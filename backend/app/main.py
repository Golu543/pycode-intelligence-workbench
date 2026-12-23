from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.core.body_size_limit import RequestBodySizeLimitMiddleware
from app.core.config import settings
from app.db.database import engine, Base
from app.api.routes import analyze, history, health, projects
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: verify database connection
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            logger.info("Database connection established successfully.")
            # If using sqlite fallback, create tables automatically for convenience
            if settings.DATABASE_URL.startswith("sqlite"):
                Base.metadata.create_all(bind=engine)
                logger.info("SQLite local schema verified.")
    except Exception as e:
        logger.warning(f"Could not connect to database on startup: {e}")
    yield
    # Shutdown
    engine.dispose()
    logger.info("Database engine disposed.")


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Deterministic Python Static Code Complexity Analyzer Engine",
    lifespan=lifespan,
)


def _sanitize_for_json_response(value):
    """Replace characters that cannot be encoded as UTF-8 (e.g. lone
    surrogates) so error payloads echoing user input stay renderable."""
    if isinstance(value, str):
        return value.encode("utf-8", errors="replace").decode("utf-8")
    if isinstance(value, list):
        return [_sanitize_for_json_response(item) for item in value]
    if isinstance(value, dict):
        return {key: _sanitize_for_json_response(item) for key, item in value.items()}
    return value


@app.exception_handler(RequestValidationError)
async def request_validation_exception_handler(
    request: Request, exc: RequestValidationError
):
    # Mirror FastAPI's default 422 shape, but sanitize echoed input first:
    # a lone surrogate in the request body would otherwise crash response
    # rendering (UnicodeEncodeError) and surface as a generic HTTP 500.
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content={"detail": jsonable_encoder(_sanitize_for_json_response(exc.errors()))},
    )

# Request body size limit. Registered before CORS so CORSMiddleware wraps it
# and 413 responses still carry CORS headers for the browser client.
app.add_middleware(
    RequestBodySizeLimitMiddleware,
    max_body_bytes=settings.MAX_REQUEST_BODY_BYTES,
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

# Include Routers
app.include_router(analyze.router, prefix=settings.API_V1_PREFIX)
app.include_router(history.router, prefix=settings.API_V1_PREFIX)
app.include_router(health.router, prefix=settings.API_V1_PREFIX)
app.include_router(projects.router, prefix=settings.API_V1_PREFIX)


@app.get("/", tags=["Root"])
def root():
    return {
        "app": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "docs_url": "/docs",
        "api_v1_prefix": settings.API_V1_PREFIX
    }
