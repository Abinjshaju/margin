"""Build the HTTP application: middleware, routes and startup."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from margin.api import answers, documents, health, jobs, libraries, search
from margin.api.errors import ERROR_RESPONSES, CatchUnexpected, install_handlers
from margin.api.limits import Slots
from margin.api.middleware import REQUEST_ID_HEADER, PlainStartupFailure, RequestId
from margin.services import query_vectors
from margin.services.query_vectors import remembered
from margin.services.search.collections import ALIAS_NAME
from margin.settings import Settings
from margin.startup import open_engine

# Model settings are read from the environment when a model is called.
load_dotenv()


def _lifespan(
    settings: Settings, alias_name: str
) -> Callable[[FastAPI], AbstractAsyncContextManager[None]]:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with open_engine(settings, alias_name=alias_name) as engine:
            app.state.engine = engine
            remembered.resize(query_vectors.API_MEMORY)
            yield

    return lifespan


def _add_middleware(app: FastAPI, settings: Settings) -> None:
    """The last one added is the outermost."""
    app.add_middleware(CatchUnexpected)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Authorization", "Content-Type", "Idempotency-Key", REQUEST_ID_HEADER],
        expose_headers=[REQUEST_ID_HEADER, "Retry-After"],
    )
    app.add_middleware(RequestId)
    app.add_middleware(PlainStartupFailure)


def create_app(settings: Settings | None = None, *, alias_name: str = ALIAS_NAME) -> FastAPI:
    settings = settings or Settings.from_env()
    app = FastAPI(
        title="Margin",
        description="Cited answers and search over separate document libraries.",
        version="0.3.0",
        lifespan=_lifespan(settings, alias_name),
        responses=ERROR_RESPONSES,
    )
    app.state.answer_slots = Slots(settings.max_concurrent_answers)
    app.state.search_slots = Slots(settings.max_concurrent_searches)
    install_handlers(app)
    _add_middleware(app, settings)
    for module in (health, libraries, documents, jobs, search, answers):
        app.include_router(module.router)
    return app


app = create_app()


def main() -> None:
    import uvicorn

    settings = Settings.from_env()
    uvicorn.run("margin.main:app", host=settings.host, port=settings.port, reload=True)
