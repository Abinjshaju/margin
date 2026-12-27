import os

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from margin.routes.chat import router as chat_router
from margin.routes.documents import router as documents_router

load_dotenv()


def _cors_origins() -> list[str]:
    configured = os.getenv("MARGIN_CORS_ORIGINS", "http://localhost:3000,http://localhost:5173")
    return [origin.strip() for origin in configured.split(",") if origin.strip()]


app = FastAPI(
    title="Margin",
    description=(
        "High-Performance Grounded Hybrid RAG Engine with "
        "Layout-Aware Ingestion, RRF Fusion & Cross-Encoder Reranking"
    ),
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


app.include_router(documents_router)
app.include_router(chat_router)


def main() -> None:
    import uvicorn

    uvicorn.run("margin.main:app", host="0.0.0.0", port=8000, reload=True)
