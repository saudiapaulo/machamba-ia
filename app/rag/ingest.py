"""Ingestão dos manuais: PDF → texto limpo → chunks → embeddings → ChromaDB.

Uso (na pasta do projecto, com o ambiente virtual activo):
    python -m app.rag.ingest

Pode correr várias vezes: um PDF que não mudou é saltado; um PDF alterado tem os
chunks antigos apagados e substituídos; um PDF removido da pasta é retirado da base.
"""

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path

from app.config import Settings
from app.rag.embedder import Embedder
from app.rag.store import ChromaStore
from app.rag.text import chunk_text, clean_pages, detect_language, is_title_like

logger = logging.getLogger(__name__)
MIN_CHARS_PER_PAGE = 40  # menos do que isto = página sem texto (provavelmente digitalizada como imagem)
# Muda este número sempre que a limpeza ou o corte do texto mudarem: obriga a processar
# de novo os PDFs que já estavam na base (o PDF não mudou, mas o resultado muda).
PIPELINE_VERSION = "2"


@dataclass
class FileReport:
    file: str
    title: str
    pages: int = 0
    empty_pages: int = 0
    chunks: int = 0
    discarded: list[str] = field(default_factory=list)  # pedaços descartados (títulos, legendas, ...)
    language: str = "?"
    status: str = ""


def read_pdf(path: Path) -> tuple[str, list[str]]:
    """(título, texto de cada página). O título vem dos metadados do PDF, ou do nome do ficheiro."""
    import pymupdf

    with pymupdf.open(path) as doc:
        title = (doc.metadata or {}).get("title") or ""
        pages = [page.get_text("text") for page in doc]
    title = title.strip() if len(title.strip()) > 3 else path.stem.replace("-", " ").replace("_", " ")
    return title, pages


def chunk_id(file_sha1: str, page: int, index: int) -> str:
    """ID fixo de um chunk: o mesmo PDF gera sempre os mesmos IDs."""
    return f"{file_sha1[:12]}-p{page:04d}-c{index:03d}"


def ingest_file(path: Path, store: ChromaStore, embedder: Embedder, settings: Settings,
                titles: dict[str, str] | None = None) -> FileReport:
    data = path.read_bytes()
    sha = hashlib.sha1(data).hexdigest()
    title, raw_pages = read_pdf(path)
    title = (titles or {}).get(path.name, title)
    report = FileReport(path.name, title, pages=len(raw_pages))
    report.empty_pages = sum(len(p.strip()) < MIN_CHARS_PER_PAGE for p in raw_pages)
    pages = clean_pages(raw_pages)
    report.language = detect_language(" ".join(pages))

    fingerprint = f"{sha}|{PIPELINE_VERSION}"
    if store.file_hashes().get(path.name) == fingerprint:
        report.status = "sem alterações (saltado)"
        return report
    store.delete_file(path.name)  # PDF novo, alterado, ou processamento novo: começa do zero

    ids, docs, metas = [], [], []
    for page_number, text in enumerate(pages, start=1):
        chunks = chunk_text(text, settings.rag_chunk_words, settings.rag_chunk_overlap_words)
        for i, chunk in enumerate(chunks):
            if is_title_like(chunk):
                report.discarded.append(f"p{page_number}: {chunk}")
                continue
            ids.append(chunk_id(sha, page_number, i))
            docs.append(chunk)
            metas.append({"source_file": path.name, "title": title, "page": page_number, "file_sha1": sha,
                          "pipeline": PIPELINE_VERSION, "language": report.language})
    for start in range(0, len(docs), 64):  # aos bocados, para não gastar memória demais
        store.add(ids[start:start + 64], embedder.embed_passages(docs[start:start + 64]),
                  docs[start:start + 64], metas[start:start + 64])
    report.chunks = len(docs)
    report.status = "indexado"
    return report


def ingest_folder(folder: Path, store: ChromaStore, embedder: Embedder, settings: Settings,
                  titles: dict[str, str] | None = None) -> list[FileReport]:
    pdfs = sorted(folder.glob("*.pdf"))
    for gone in set(store.file_hashes()) - {p.name for p in pdfs}:
        store.delete_file(gone)
        logger.info("Removido da base (já não está na pasta): %s", gone)
    return [ingest_file(p, store, embedder, settings, titles) for p in pdfs]


def read_titles(sources_md: Path) -> dict[str, str]:
    """Títulos do FONTES.md (linhas de tabela '| ficheiro.pdf | Título | ...'), se existir."""
    if not sources_md.exists():
        return {}
    titles = {}
    for line in sources_md.read_text(encoding="utf-8").splitlines():
        cells = [c.strip().strip("`") for c in line.strip().strip("|").split("|")]
        if len(cells) >= 2 and cells[0].lower().endswith(".pdf"):
            titles[cells[0]] = cells[1]
    return titles


def main() -> None:
    from app.config import get_settings
    from app.rag.embedder import E5Embedder

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("httpx", "httpcore", "huggingface_hub", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)  # sem uma linha por cada pedido HTTP
    settings = get_settings()
    print(f"A carregar o modelo de embeddings {settings.embedding_model} (a 1.ª vez descarrega ~470 MB)...")
    embedder = E5Embedder(settings.embedding_model, settings.embedding_cache_dir)
    store = ChromaStore(settings.chroma_dir, settings.rag_collection)
    titles = read_titles(settings.manuals_dir / "FONTES.md")
    reports = ingest_folder(settings.manuals_dir, store, embedder, settings, titles)

    print(f"\n{'ficheiro':38s} {'língua':>6} {'páginas':>7} {'sem texto':>9} {'chunks':>6} {'descart.':>8}  estado")
    for r in reports:
        print(f"{r.file:38s} {r.language:>6} {r.pages:7d} {r.empty_pages:9d} {r.chunks:6d} "
              f"{len(r.discarded):8d}  {r.status}")
    print(f"\nTotal na base: {store.count()} chunks em {settings.chroma_dir}")
    discarded = [(r.file, d) for r in reports for d in r.discarded]
    if discarded:
        print(f"\nPedaços descartados ({len(discarded)}): menos de 25 palavras e nenhuma frase completa")
        for file, text in discarded:
            print(f"   {file[:24]:24s} {text[:110]}")
    for r in reports:
        if r.empty_pages:
            print(f"⚠️  {r.file}: {r.empty_pages} de {r.pages} páginas sem texto (imagens digitalizadas?). "
                  "Essas páginas não entram na pesquisa (OCR fica fora desta fase).")


if __name__ == "__main__":
    main()
