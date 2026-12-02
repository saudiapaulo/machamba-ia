"""Limpeza do texto dos PDFs e divisão em chunks (pedaços) com sobreposição."""

import re
from collections import Counter

from app.llm.extractive import split_sentences

_PAGE_NUMBER = re.compile(r"^\s*(p[áa]g(ina)?\.?\s*)?\d{1,4}(\s*(de|/)\s*\d{1,4})?\s*$", re.IGNORECASE)

PT_WORDS = {"de", "da", "do", "das", "dos", "que", "não", "para", "com", "uma", "os", "as", "na", "no", "em",
            "é", "são", "pela", "pelo", "mais", "também", "ou", "se", "ao", "à", "planta", "plantas"}
EN_WORDS = {"the", "of", "and", "to", "in", "is", "are", "for", "with", "that", "this", "be", "by", "on",
            "as", "it", "from", "plants", "plant", "which", "can", "these"}


def _normalize_line(line: str) -> str:
    """Linha sem números nem espaços extra, para reconhecer cabeçalhos repetidos ('Página 3' ≈ 'Página 4')."""
    return re.sub(r"\d+", "#", line.strip().lower())


def find_repeated_lines(pages: list[str], edge_lines: int = 2, min_share: float = 0.5,
                        max_length: int = 100) -> set[str]:
    """Linhas curtas do topo/fundo da página que se repetem em muitas páginas (cabeçalhos e rodapés)."""
    if len(pages) < 3:
        return set()
    counts: Counter[str] = Counter()
    for page in pages:
        lines = [l for l in page.splitlines() if l.strip()]
        edges = {_normalize_line(l) for l in lines[:edge_lines] + lines[-edge_lines:] if len(l.strip()) <= max_length}
        counts.update(e for e in edges if e)
    return {line for line, n in counts.items() if n >= max(3, min_share * len(pages))}


_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_BULLET_AS_QUESTION_MARK = re.compile(r"^\s*\?\s+")       # marcador de lista que o PDF entrega como "?"
_PHOTO_CREDIT = re.compile(r"\s*\bFotos?\s*:.*$", re.IGNORECASE)  # "Foto: Nome do fotógrafo" até ao fim da linha


def fix_line(line: str) -> str:
    """Corrige uma linha: tira caracteres de controlo e créditos de foto; '? ' no início vira '• '."""
    line = _CONTROL_CHARS.sub("", line)
    line = _BULLET_AS_QUESTION_MARK.sub("• ", line)
    return _PHOTO_CREDIT.sub("", line)


def clean_page(text: str, repeated: set[str]) -> str:
    """Tira cabeçalhos/rodapés e números de página, junta palavras partidas e linhas do mesmo parágrafo."""
    lines = [fix_line(l) for l in text.splitlines()
             if _normalize_line(l) not in repeated and not _PAGE_NUMBER.match(l)]
    text = "\n".join(lines)  # as linhas em branco ficam: marcam os fins de parágrafo
    text = text.replace("­", "")                        # hífen invisível (soft hyphen)
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)        # "protec-\nção" → "protecção"
    text = re.sub(r"\n\s*\n+", " ", text)                # marca os fins de parágrafo
    text = re.sub(r"\s*\n\s*", " ", text)                     # junta as linhas do mesmo parágrafo
    text = re.sub(r"[ \t]+", " ", text)
    return "\n\n".join(p.strip() for p in text.split(" ") if p.strip())


def clean_pages(pages: list[str]) -> list[str]:
    """Limpa todas as páginas de um PDF (os cabeçalhos repetidos detectam-se olhando para todas)."""
    repeated = find_repeated_lines(pages)
    return [clean_page(p, repeated) for p in pages]


def chunk_text(text: str, size_words: int = 200, overlap_words: int = 40) -> list[str]:
    """Divide em pedaços de ~size_words palavras, respeitando as frases, com ~overlap_words em comum."""
    sentences = []
    for sentence in split_sentences(text):
        words = sentence.split()
        if len(words) > size_words:  # frase enorme (ex.: tabela): corta à força
            sentences += [" ".join(words[i:i + size_words]) for i in range(0, len(words), size_words)]
        else:
            sentences.append(sentence)

    chunks: list[str] = []
    current: list[str] = []
    for sentence in sentences:
        if current and sum(len(s.split()) for s in current) + len(sentence.split()) > size_words:
            chunks.append(" ".join(current))
            # Sobreposição: as últimas frases do pedaço anterior começam o seguinte
            overlap: list[str] = []
            while current and sum(len(s.split()) for s in overlap) < overlap_words:
                overlap.insert(0, current.pop())
            current = overlap if sum(len(s.split()) for s in overlap) < size_words else []
        current.append(sentence)
    if current:
        chunks.append(" ".join(current))
    return [c for c in chunks if c.strip()]


_SENTENCE_END_MARK = re.compile(r"[.!?…](\s|$)")


def is_title_like(chunk: str, min_words: int = 25) -> bool:
    """True para pedaços curtos SEM nenhuma frase completa: capas, títulos, legendas, listas de medidas.

    Ex.: "Lagarta do funil do milho em África: UM GUIA PARA O MANEJO INTEGRADO DE PRAGAS Primeira edição".
    Um pedaço curto que tenha pelo menos uma frase terminada em . ! ? fica (pode ser um conselho útil).
    """
    return len(chunk.split()) < min_words and not _SENTENCE_END_MARK.search(chunk)


def detect_language(text: str) -> str:
    """'pt', 'en' ou '?' — contando palavras muito frequentes de cada língua."""
    words = re.findall(r"[a-záéíóúâêôãõçà]+", text.lower())
    pt = sum(w in PT_WORDS for w in words)
    en = sum(w in EN_WORDS for w in words)
    if pt + en < 5:
        return "?"
    return "pt" if pt >= en else "en"
