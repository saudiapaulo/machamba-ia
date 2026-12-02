"""Respondedores para o RAG: extractivo (por omissão), Claude ou compatível com OpenAI.

build_answerer() escolhe o modo a partir do .env e falha com segurança: se o modelo
de linguagem não estiver configurado ou falhar, a resposta é a extractiva.
"""

import logging
from typing import Protocol

from app.config import Settings
from app.llm.base import LLMAnswer, LLMClient, LLMError, Passage
from app.llm.extractive import ExtractiveAnswerer, SentenceRanker
from app.llm.prompt import add_sources, has_citation

logger = logging.getLogger(__name__)


class TextGenerator(Protocol):
    def generate(self, question: str, passages: list[Passage]) -> str:
        ...


class GenerativeAnswerer:
    """Usa um modelo de linguagem; se falhar ou não citar fontes, devolve a resposta extractiva."""

    def __init__(self, generator: TextGenerator, extractive: ExtractiveAnswerer, mode: str) -> None:
        self.generator = generator
        self.extractive = extractive
        self.mode = mode

    def _fallback(self, question: str, passages: list[Passage], reason: str) -> LLMAnswer:
        answer = self.extractive.answer(question, passages)
        return LLMAnswer(answer.text, f"extractivo (recurso: {reason})", answer.passages)

    def answer(self, question: str, passages: list[Passage]) -> LLMAnswer:
        chosen = self.extractive.select_passages(passages)
        try:
            text = self.generator.generate(question, chosen)
        except LLMError as error:
            logger.warning("LLM (%s) falhou: %s — uso o modo extractivo.", self.mode, error.reason)
            return self._fallback(question, passages, error.reason)
        if not has_citation(text):
            logger.warning("LLM (%s) respondeu SEM citar nenhum excerto — resposta descartada, uso o modo "
                           "extractivo. Resposta descartada: %r", self.mode, text[:200])
            return self._fallback(question, passages, "sem citação")
        return LLMAnswer(add_sources(text, chosen), self.mode, chosen)


def build_answerer(settings: Settings, rank_sentences: SentenceRanker) -> LLMClient:
    """Escolhe o modo de resposta pelo LLM_PROVIDER. Configuração em falta → extractivo + aviso."""
    extractive = ExtractiveAnswerer(rank_sentences)
    provider = settings.llm_provider
    if provider == "extractivo":
        return extractive

    if provider == "openai_compat":
        missing = [name for name, value in [("LLM_BASE_URL", settings.llm_base_url), ("LLM_MODEL", settings.llm_model),
                                            ("LLM_API_KEY", settings.llm_api_key)] if not value]
        if missing:
            logger.warning("LLM_PROVIDER=openai_compat mas faltam %s — uso o modo extractivo.", ", ".join(missing))
            return ExtractiveAnswerer(rank_sentences, mode=f"extractivo (recurso: falta {', '.join(missing)})")
        from app.llm.openai_compat import OpenAICompatibleClient

        generator = OpenAICompatibleClient(settings.llm_base_url, settings.llm_api_key.get_secret_value(),
                                           settings.llm_model, settings.llm_timeout_seconds)
        return GenerativeAnswerer(generator, extractive, f"openai_compat ({settings.llm_model})")

    # provider == "claude"
    if not settings.anthropic_api_key:
        logger.warning("LLM_PROVIDER=claude mas falta ANTHROPIC_API_KEY — uso o modo extractivo.")
        return ExtractiveAnswerer(rank_sentences, mode="extractivo (recurso: falta ANTHROPIC_API_KEY)")
    try:
        from app.llm.claude import ClaudeClient

        generator = ClaudeClient(settings.anthropic_api_key.get_secret_value(), settings.claude_model,
                                 settings.llm_timeout_seconds)
    except Exception as error:  # ex.: SDK não instalado
        logger.warning("Não consegui preparar o cliente Claude (%s) — uso o modo extractivo.", error)
        return ExtractiveAnswerer(rank_sentences, mode="extractivo (recurso: cliente Claude indisponível)")
    return GenerativeAnswerer(generator, extractive, f"claude ({settings.claude_model})")


__all__ = ["ExtractiveAnswerer", "GenerativeAnswerer", "LLMAnswer", "LLMClient", "LLMError", "Passage",
           "build_answerer"]
