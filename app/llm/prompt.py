"""Prompt anti-invenção, partilhado pelo ClaudeClient e pelo OpenAICompatibleClient."""

import re

from app.llm.base import Passage

SYSTEM_PROMPT = """És um assistente agrícola para pequenos agricultores de Moçambique.

Regras obrigatórias:
1. Responde APENAS com informação que está nos excertos dos manuais dados pelo utilizador. Não uses o que sabes de outras fontes e não inventes nada.
2. Cada informação que deres tem de terminar com o número do excerto de onde veio, entre parênteses rectos, por exemplo [1] ou [2].
3. Se a resposta não estiver nos excertos, responde só: "Não encontrei esta informação nos manuais." e mais nada.
4. Escreve em português simples de Moçambique: frases curtas, palavras do dia-a-dia, sem jargão técnico. No máximo 6 frases.
5. Nunca indiques doses de produtos químicos que não estejam escritas nos excertos."""

CITATION_RE = re.compile(r"\[\d+\]")


def build_user_message(question: str, passages: list[Passage]) -> str:
    """Pergunta + excertos numerados [1], [2], ... com a fonte de cada um."""
    blocks = [f"[{i}] ({p.citation})\n{p.text}" for i, p in enumerate(passages, start=1)]
    return "Excertos dos manuais:\n\n" + "\n\n".join(blocks) + f"\n\nPergunta do agricultor: {question}"


def has_citation(text: str) -> bool:
    """True se a resposta cita pelo menos um excerto ([1], [2], ...)."""
    return bool(CITATION_RE.search(text))


def add_sources(text: str, passages: list[Passage]) -> str:
    """Acrescenta a lista de fontes no fim, para o agricultor saber de onde veio cada [n]."""
    sources = "\n".join(f"[{i}] {p.citation}" for i, p in enumerate(passages, start=1))
    return f"{text.strip()}\n\nFontes:\n{sources}"
