"""Base vectorial: ChromaDB guardado em disco (data/chroma/)."""

from pathlib import Path

from app.llm.base import Passage


class ChromaStore:
    """Guarda os chunks com o vector e os metadados (ficheiro, página, título, língua, hash do PDF)."""

    def __init__(self, path: Path, collection: str) -> None:
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        path.mkdir(parents=True, exist_ok=True)
        # anonymized_telemetry=False: o Chroma não envia estatísticas de uso para fora
        self.client = chromadb.PersistentClient(path=str(path), settings=ChromaSettings(anonymized_telemetry=False))
        # hnsw:space=cosine → a "distância" devolvida é 1 − coseno
        self.collection = self.client.get_or_create_collection(
            collection, metadata={"hnsw:space": "cosine"}, embedding_function=None)

    def count(self) -> int:
        return self.collection.count()

    def file_hashes(self) -> dict[str, str]:
        """{ficheiro: 'SHA-1 do PDF|versão do processamento'} dos manuais já guardados."""
        metadatas = self.collection.get(include=["metadatas"])["metadatas"] or []
        return {m["source_file"]: f"{m['file_sha1']}|{m.get('pipeline', '1')}" for m in metadatas}

    def delete_file(self, source_file: str) -> None:
        self.collection.delete(where={"source_file": source_file})

    def add(self, ids: list[str], embeddings: list[list[float]], documents: list[str], metadatas: list[dict]) -> None:
        # upsert: se o ID já existir, substitui (nunca duplica)
        self.collection.upsert(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)

    def query(self, embedding: list[float], k: int) -> list[Passage]:
        if self.count() == 0:
            return []
        result = self.collection.query(query_embeddings=[embedding], n_results=min(k, self.count()),
                                       include=["documents", "metadatas", "distances"])
        passages = []
        for doc, meta, dist in zip(result["documents"][0], result["metadatas"][0], result["distances"][0]):
            passages.append(Passage(text=doc, source_file=meta["source_file"], title=meta["title"],
                                    page=int(meta["page"]), similarity=1.0 - float(dist),
                                    language=meta.get("language", "?")))
        return passages
