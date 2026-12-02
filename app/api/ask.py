"""Endpoint POST /ask: perguntas sobre os manuais (RAG)."""

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

from app.rag.service import RagService

router = APIRouter(tags=["perguntas"])


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500, description="Pergunta do agricultor")

    @field_validator("question")
    @classmethod
    def strip(cls, value: str) -> str:
        value = value.strip()
        if len(value) < 3:
            raise ValueError("A pergunta é demasiado curta.")
        return value


class SourceOut(BaseModel):
    file: str
    title: str
    page: int
    similarity: float
    excerpt: str


class AskResponse(BaseModel):
    answer: str                    # texto para o agricultor
    mode: str                      # extractivo, openai_compat (...), claude (...), extractivo (recurso: ...)
    forward_to_technician: bool
    safety_warning: bool           # foi acrescentado o aviso sobre pesticidas/doses
    max_similarity: float | None   # semelhança do melhor excerto encontrado (mesmo abaixo do limite)
    sources: list[SourceOut]


def get_rag_service(request: Request) -> RagService:
    service = getattr(request.app.state, "rag", None)
    if service is None:
        raise HTTPException(status_code=503, detail="As perguntas sobre os manuais não estão disponíveis "
                                                    "(base vectorial vazia ou modelo de embeddings em falta).")
    return service


@router.post("/ask", response_model=AskResponse)
def ask(body: AskRequest, service: RagService = Depends(get_rag_service)) -> AskResponse:
    """Responde com base nos manuais, indicando sempre a fonte; se não encontrar, encaminha para o técnico."""
    result = service.ask(body.question)
    return AskResponse(
        answer=result.answer, mode=result.mode, forward_to_technician=result.forward_to_technician,
        safety_warning=result.safety_warning,
        max_similarity=None if result.max_similarity is None else round(result.max_similarity, 4),
        sources=[SourceOut(file=p.source_file, title=p.title, page=p.page, similarity=round(p.similarity, 4),
                           excerpt=p.text) for p in result.sources],
    )
