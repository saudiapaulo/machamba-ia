"""Peças comuns aos "respondedores": excertos dos manuais, resposta e interface."""

from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class Passage:
    """Um excerto (chunk) de um manual, encontrado pela pesquisa."""

    text: str
    source_file: str
    title: str
    page: int
    similarity: float
    language: str = "pt"

    @property
    def citation(self) -> str:
        """Ex.: 'Manual do Caju, página 12'."""
        return f"{self.title}, página {self.page}"


@dataclass(frozen=True)
class LLMAnswer:
    """Resposta pronta a mostrar, com os excertos em que se baseia."""

    text: str
    mode: str                                  # ex.: "extractivo", "openai_compat", "extractivo (recurso: 429)"
    passages: list[Passage] = field(default_factory=list)


class LLMClient(Protocol):
    """Qualquer objecto que responde a uma pergunta usando SÓ os excertos dados."""

    def answer(self, question: str, passages: list[Passage]) -> LLMAnswer:
        ...


class LLMError(Exception):
    """Falha de um modelo de linguagem (rede, 429, timeout, resposta inválida...)."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason  # curto, aparece no modo: "extractivo (recurso: <reason>)"
