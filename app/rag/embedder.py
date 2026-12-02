"""Embeddings: texto → vector de significado, com o multilingual-e5-small (corre localmente)."""

from pathlib import Path
from typing import Protocol


class Embedder(Protocol):
    """Os testes usam um embedder falso com esta interface."""

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        ...


class E5Embedder:
    """intfloat/multilingual-e5-small. ATENÇÃO aos prefixos: o e5 foi treinado com eles.

    - textos dos manuais: "passage: ..."
    - perguntas:          "query: ..."
    Sem os prefixos, as semelhanças ficam piores.
    """

    def __init__(self, model_name: str, cache_dir: Path) -> None:
        from sentence_transformers import SentenceTransformer  # importado aqui: pesado

        self.model = SentenceTransformer(model_name, cache_folder=str(cache_dir), device="cpu")

    def _encode(self, texts: list[str]) -> list[list[float]]:
        # normalize_embeddings=True: vectores de comprimento 1 → o produto escalar é o coseno
        return self.model.encode(texts, normalize_embeddings=True, batch_size=32,
                                 show_progress_bar=False).tolist()

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return self._encode([f"passage: {t}" for t in texts])

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return self._encode([f"query: {t}" for t in texts])


def cosine(a: list[float], b: list[float]) -> float:
    """Semelhança de coseno (os vectores do e5 já vêm normalizados, mas não assumimos)."""
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


def make_sentence_ranker(embedder: Embedder):
    """Função que diz quão parecida cada frase é com a pergunta (usada no modo extractivo)."""

    def rank(question: str, sentences: list[str]) -> list[float]:
        q = embedder.embed_queries([question])[0]
        return [cosine(q, s) for s in embedder.embed_passages(sentences)]

    return rank
