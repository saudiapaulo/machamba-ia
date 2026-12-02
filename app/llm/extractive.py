"""Modo extractivo (por omissão, gratuito): não gera texto, mostra excertos dos manuais."""

import re
from collections.abc import Callable

from app.llm.base import LLMAnswer, Passage

# Recebe a pergunta e uma lista de frases; devolve a semelhança de cada frase com a pergunta.
SentenceRanker = Callable[[str, list[str]], list[float]]

_SENTENCE_END = re.compile(r"(?<=[.!?;:])\s+(?=[A-ZÁÉÍÓÚÂÊÔÃÕÇ0-9•\-–(])")


def split_sentences(text: str) -> list[str]:
    """Divide um texto em frases (simples, mas chega para manuais)."""
    return [s.strip() for s in _SENTENCE_END.split(text) if len(s.strip()) > 1]


def word_overlap(a: str, b: str) -> float:
    """Quanto dois textos partilham palavras (0 a 1). Serve para tirar excertos repetidos."""
    wa, wb = set(a.lower().split()), set(b.lower().split())
    return len(wa & wb) / max(1, min(len(wa), len(wb)))


class ExtractiveAnswerer:
    """Mostra as 2–3 frases mais relevantes de cada um dos 1–3 melhores excertos, com a fonte."""

    def __init__(self, rank_sentences: SentenceRanker, max_passages: int = 3,
                 sentences_per_passage: int = 3, mode: str = "extractivo") -> None:
        self.rank_sentences = rank_sentences
        self.max_passages = max_passages
        self.sentences_per_passage = sentences_per_passage
        self.mode = mode

    def select_passages(self, passages: list[Passage]) -> list[Passage]:
        """Os melhores excertos, sem quase-repetições (a sobreposição dos chunks cria-as)."""
        chosen: list[Passage] = []
        for p in sorted(passages, key=lambda p: p.similarity, reverse=True):
            if any(word_overlap(p.text, c.text) > 0.6 for c in chosen):
                continue
            chosen.append(p)
            if len(chosen) == self.max_passages:
                break
        return chosen

    def focus(self, question: str, passage: Passage) -> str:
        """As frases mais parecidas com a pergunta, pela ordem em que aparecem no manual."""
        sentences = split_sentences(passage.text)
        if len(sentences) <= self.sentences_per_passage:
            return " ".join(sentences)
        scores = self.rank_sentences(question, sentences)
        best = sorted(sorted(range(len(sentences)), key=lambda i: scores[i], reverse=True)[: self.sentences_per_passage])
        parts, previous = [], None
        for i in best:
            if previous is not None and i != previous + 1:
                parts.append("(…)")  # mostra que saltámos frases
            parts.append(sentences[i])
            previous = i
        return " ".join(parts)

    def answer(self, question: str, passages: list[Passage]) -> LLMAnswer:
        chosen = self.select_passages(passages)
        lines = ["Encontrei isto nos manuais:"]
        for i, p in enumerate(chosen, start=1):
            lines.append(f"\n{i}. «{self.focus(question, p)}»\n   Fonte: {p.citation}")
        return LLMAnswer("\n".join(lines), self.mode, chosen)
