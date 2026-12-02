"""Ponto de entrada da API FastAPI."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.ask import router as ask_router
from app.api.diagnose import router as diagnose_router
from app.api.health import router as health_router
from app.config import get_settings
from app.rag.service import try_load_rag_service
from app.vision.service import try_load_vision_service


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Corre uma vez no arranque: carrega o modelo de visão e o RAG para a memória."""
    settings = get_settings()
    app.state.vision = try_load_vision_service(settings)
    app.state.rag = try_load_rag_service(settings)
    yield


def create_app() -> FastAPI:
    """Cria a aplicação FastAPI e regista os routers."""
    settings = get_settings()
    logging.basicConfig(level=settings.log_level)
    app = FastAPI(
        title=settings.app_name,
        description="Assistente agrícola com IA para pequenos produtores de Moçambique.",
        version="0.3.0",
        lifespan=lifespan,
    )
    app.include_router(health_router)
    app.include_router(diagnose_router)
    app.include_router(ask_router)
    return app


app = create_app()
