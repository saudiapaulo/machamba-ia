"""Testes do RAG: limpeza do texto, chunks, ingestão (ChromaDB em pasta temporária), serviço e /ask.

Sem rede: embeddings falsos (vectores a partir das palavras) e respondedores falsos.
"""

import hashlib
import math
import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.ask import get_rag_service
from app.config import Settings
from app.llm.base import LLMAnswer, Passage
from app.llm.extractive import ExtractiveAnswerer, split_sentences
from app.main import app
from app.rag.service import NOT_FOUND, SAFETY_WARNING, RagService, mentions_pesticide
from app.rag.text import chunk_text, clean_pages, detect_language

DIM = 64


class FakeEmbedder:
    """Vector = contagem das palavras espalhadas por 64 posições (normalizado). Determinístico, sem rede."""

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * DIM
        for w in re.findall(r"\w+", text.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]


def word_ranker(question: str, sentences: list[str]) -> list[float]:
    """Ranker falso: frases com mais palavras da pergunta pontuam mais."""
    q = set(re.findall(r"\w+", question.lower()))
    return [len(q & set(re.findall(r"\w+", s.lower()))) for s in sentences]


def passage(text: str, similarity: float = 0.9, language: str = "pt", page: int = 3) -> Passage:
    return Passage(text=text, source_file="m.pdf", title="Manual do Milho", page=page,
                   similarity=similarity, language=language)


# ---------------------------------------------------------------- limpeza e chunks

def test_clean_pages_removes_repeated_headers_page_numbers_and_hyphens() -> None:
    topics = ["a poda", "o oídio", "a colheita", "a rega", "o armazém"]
    pages = [f"Manual do Caju\nAqui falamos de {t}.\nÉ importante a protec-\nção das plantas.\nMais texto.\n{i}"
             for i, t in enumerate(topics, start=1)]
    cleaned = clean_pages(pages)
    assert "Manual do Caju" not in cleaned[0]          # cabeçalho repetido
    assert "protecção" in cleaned[0]                   # palavra partida juntada
    assert not cleaned[0].rstrip().endswith("1")       # número de página removido


def test_clean_page_joins_lines_but_keeps_paragraphs() -> None:
    cleaned = clean_pages(["Primeira linha\ncontinua aqui.\n\nNovo parágrafo."])[0]
    assert cleaned == "Primeira linha continua aqui.\n\nNovo parágrafo."


def test_chunks_respect_size_and_overlap() -> None:
    text = " ".join(f"Frase número {i} com algumas palavras para encher." for i in range(60))
    chunks = chunk_text(text, size_words=50, overlap_words=10)
    assert len(chunks) > 3
    assert all(len(c.split()) <= 60 for c in chunks)
    # Sobreposição: o chunk seguinte começa com frases que já estavam no fim do anterior
    assert split_sentences(chunks[0])[-1] in chunks[1]
    assert split_sentences(chunks[1])[0] in chunks[0]


def test_detect_language() -> None:
    assert detect_language("A lagarta do funil ataca as plantas de milho e é preciso fazer a monda.") == "pt"
    assert detect_language("The fall armyworm is a pest of maize and it can damage the plants.") == "en"


# ---------------------------------------------------------------- ingestão (ChromaDB real em pasta temporária)

def make_pdf(path: Path, pages: list[str]) -> None:
    import pymupdf

    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=10)
    doc.save(path)


@pytest.fixture
def rag_settings(tmp_path: Path) -> Settings:
    return Settings(_env_file=None, manuals_dir=tmp_path / "manuais", chroma_dir=tmp_path / "chroma",
                    rag_chunk_words=40, rag_chunk_overlap_words=10)


PAGE = ("A lagarta do funil come as folhas novas do milho. Para controlar a praga, faça a monda e "
        "observe as plantas todas as semanas. Retire as lagartas à mão quando são poucas. ") * 3


def test_ingest_is_idempotent_and_replaces_changed_files(rag_settings: Settings) -> None:
    from app.rag.ingest import ingest_folder
    from app.rag.store import ChromaStore

    rag_settings.manuals_dir.mkdir()
    pdf = rag_settings.manuals_dir / "milho.pdf"
    make_pdf(pdf, [PAGE, PAGE.replace("milho", "maçaroca"), ""])
    store = ChromaStore(rag_settings.chroma_dir, "teste")
    embedder = FakeEmbedder()

    first = ingest_folder(rag_settings.manuals_dir, store, embedder, rag_settings)
    n = store.count()
    assert n > 0 and first[0].pages == 3 and first[0].empty_pages == 1 and first[0].language == "pt"

    second = ingest_folder(rag_settings.manuals_dir, store, embedder, rag_settings)
    assert store.count() == n and second[0].status.startswith("sem alterações")   # não duplica

    make_pdf(pdf, [PAGE])                                                          # PDF alterado
    ingest_folder(rag_settings.manuals_dir, store, embedder, rag_settings)
    assert 0 < store.count() < n
    assert {p.page for p in store.query(embedder.embed_queries(["lagarta"])[0], 50)} == {1}

    pdf.unlink()                                                                   # PDF removido
    ingest_folder(rag_settings.manuals_dir, store, embedder, rag_settings)
    assert store.count() == 0


def test_store_returns_page_and_similarity(rag_settings: Settings) -> None:
    from app.rag.ingest import ingest_folder
    from app.rag.store import ChromaStore

    rag_settings.manuals_dir.mkdir()
    make_pdf(rag_settings.manuals_dir / "milho.pdf", [PAGE])
    store = ChromaStore(rag_settings.chroma_dir, "teste")
    ingest_folder(rag_settings.manuals_dir, store, FakeEmbedder(), rag_settings)
    hit = store.query(FakeEmbedder().embed_queries([PAGE.split(".")[0]])[0], 1)[0]
    assert hit.source_file == "milho.pdf" and hit.page == 1 and 0.0 < hit.similarity <= 1.0


def test_titles_come_from_sources_md(tmp_path: Path) -> None:
    from app.rag.ingest import read_titles

    md = tmp_path / "FONTES.md"
    md.write_text("| Ficheiro | Título |\n|---|---|\n| `milho.pdf` | Manual do Milho | x |\n", encoding="utf-8")
    assert read_titles(md) == {"milho.pdf": "Manual do Milho"}


# ---------------------------------------------------------------- modo extractivo

def test_extractive_focuses_on_best_sentences_in_order() -> None:
    text = ("O milho gosta de sol. A lagarta do funil ataca o cartucho. Use cinza no cartucho do milho. "
            "A colheita faz-se em Abril. O armazém deve estar seco.")
    answer = ExtractiveAnswerer(word_ranker, sentences_per_passage=2).answer(
        "como controlar a lagarta no cartucho", [passage(text)])
    assert "A lagarta do funil ataca o cartucho. Use cinza no cartucho do milho." in answer.text
    assert "armazém" not in answer.text
    assert "Fonte: Manual do Milho, página 3" in answer.text
    assert answer.mode == "extractivo"


def test_extractive_marks_skipped_sentences() -> None:
    text = "Primeira sobre lagarta. Segunda nada. Terceira nada. Quarta sobre lagarta."
    answer = ExtractiveAnswerer(word_ranker, sentences_per_passage=2).answer("lagarta", [passage(text)])
    assert "Primeira sobre lagarta. (…) Quarta sobre lagarta." in answer.text


def test_extractive_removes_near_duplicate_passages() -> None:
    a = passage("A lagarta do funil ataca o milho novo e come as folhas do cartucho.", 0.9)
    b = passage("A lagarta do funil ataca o milho novo e come as folhas do cartucho todas.", 0.88)
    c = passage("O caju precisa de poda depois da colheita para arejar a copa.", 0.85)
    assert ExtractiveAnswerer(word_ranker).select_passages([a, b, c]) == [a, c]


# ---------------------------------------------------------------- serviço

class FakeStore:
    def __init__(self, passages: list[Passage]) -> None:
        self.passages = passages

    def query(self, embedding, k):
        return sorted(self.passages, key=lambda p: -p.similarity)[:k]

    def count(self) -> int:
        return len(self.passages)


class FakeAnswerer:
    def answer(self, question, passages):
        return LLMAnswer("resposta [1]", "falso", passages)


def service_with(passages: list[Passage], min_similarity: float = 0.8, require_keyword: bool = False) -> RagService:
    # require_keyword=False nos testes de outros comportamentos; a regra tem testes próprios abaixo
    return RagService(FakeStore(passages), FakeEmbedder(), FakeAnswerer(), min_similarity,
                      require_keyword=require_keyword)


def test_below_threshold_is_forwarded_to_technician() -> None:
    result = service_with([passage("texto qualquer", 0.79)]).ask("Como se marca um golo de bicicleta?")
    assert result.forward_to_technician and result.answer == NOT_FOUND and result.sources == []
    assert result.max_similarity == pytest.approx(0.79)


def test_threshold_is_inclusive() -> None:
    assert not service_with([passage("texto qualquer", 0.80)]).ask("pergunta").forward_to_technician


def test_portuguese_passages_are_preferred() -> None:
    en = passage("The fall armyworm damages maize.", 0.95, language="en")
    pt = passage("A lagarta do funil ataca o milho.", 0.85)
    assert [p.language for p in service_with([en, pt]).ask("lagarta").sources] == ["pt"]


def test_english_used_when_no_portuguese() -> None:
    en = passage("The fall armyworm damages maize.", 0.95, language="en")
    assert service_with([en]).ask("lagarta").sources == [en]


def test_safety_warning_from_question() -> None:
    result = service_with([passage("Faça a monda regularmente.", 0.9)]).ask("Que insecticida devo usar no milho?")
    assert result.safety_warning and SAFETY_WARNING in result.answer


def test_safety_warning_from_excerpt() -> None:
    result = service_with([passage("Aplique 20 ml por bomba de cipermetrina.", 0.9)]).ask("como matar a lagarta?")
    assert result.safety_warning


def test_safety_warning_also_when_not_found() -> None:
    result = service_with([passage("x", 0.1)]).ask("Qual é a dose de herbicida para o arroz?")
    assert result.forward_to_technician and result.safety_warning


def test_no_safety_warning_for_normal_question() -> None:
    result = service_with([passage("A palha cobre o solo e guarda a humidade.", 0.9)]).ask("como guardar a humidade?")
    assert not result.safety_warning


@pytest.mark.parametrize(("text", "expected"), [
    ("Qual é a dose de fungicida?", True), ("Pulverizar com calda bordalesa", True),
    ("Use 30 ml/ha", True), ("A palha cobre o solo", False), ("Quando semear o milho?", False),
])
def test_mentions_pesticide(text: str, expected: bool) -> None:
    assert mentions_pesticide(text) is expected


# ---------------------------------------------------------------- script de avaliação

def test_avaliar_rag_tables_before_and_after_keyword_rule() -> None:
    from scripts.avaliar_rag import Result, suggest, threshold_table

    results = [
        Result("r1", True, [(0.90, True)]),
        Result("r2", True, [(0.85, False), (0.84, True)]),    # a palavra só está no 2.º excerto
        Result("n1", False, [(0.88, False)]),                  # semelhança alta, mas sem a palavra
        Result("n2", False, [(0.80, True)]),
    ]
    before = threshold_table(results, [0.80, 0.84, 0.89], keyword_rule=False)
    after = threshold_table(results, [0.80, 0.84, 0.89], keyword_rule=True)
    assert [(r.unanswerable_pass, r.answerable_blocked) for r in before] == [(2, 0), (1, 0), (0, 1)]
    assert [(r.unanswerable_pass, r.answerable_blocked) for r in after] == [(1, 0), (0, 0), (0, 1)]
    assert suggest(after, max_rate=0.0).threshold == 0.84
    assert suggest(before, max_rate=0.0).threshold == 0.89


# ---------------------------------------------------------------- API /ask

@pytest.fixture
def client() -> Iterator[TestClient]:
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_ask_returns_answer_with_sources(client: TestClient) -> None:
    app.dependency_overrides[get_rag_service] = lambda: service_with([passage("A lagarta do funil ataca.", 0.9)])
    response = client.post("/ask", json={"question": "  O que é a lagarta do funil?  "})
    assert response.status_code == 200
    body = response.json()
    assert body["forward_to_technician"] is False
    assert body["sources"][0]["page"] == 3 and body["sources"][0]["title"] == "Manual do Milho"
    assert body["mode"] == "falso" and body["max_similarity"] == pytest.approx(0.9)


def test_ask_not_found(client: TestClient) -> None:
    app.dependency_overrides[get_rag_service] = lambda: service_with([passage("x", 0.5)])
    body = client.post("/ask", json={"question": "Quem ganhou o jogo de futebol?"}).json()
    assert body["forward_to_technician"] is True and body["sources"] == []


@pytest.mark.parametrize("question", ["", "  a ", "x" * 501])
def test_ask_rejects_bad_questions(client: TestClient, question: str) -> None:
    app.dependency_overrides[get_rag_service] = lambda: service_with([])
    assert client.post("/ask", json={"question": question}).status_code == 422


def test_ask_without_rag_returns_503(client: TestClient) -> None:
    app.state.rag = None
    assert client.post("/ask", json={"question": "lagarta do funil"}).status_code == 503


# ---------------------------------------------------------------- limpeza: marcadores, créditos, títulos

def test_bullets_rendered_as_question_marks_become_bullets() -> None:
    cleaned = clean_pages(["Dois métodos:\n? sementeira numa cama\n? sementeira num tabuleiro\nQual é o melhor?"])[0]
    assert "• sementeira numa cama • sementeira num tabuleiro" in cleaned
    assert cleaned.endswith("Qual é o melhor?")              # um "?" verdadeiro no fim da frase fica


def test_photo_credits_and_control_chars_are_removed() -> None:
    cleaned = clean_pages(["Saiba diferenciar o oídio\nFoto: Marlon Vagner Valentim Martins\nTubo de 1.5 m \x07Enxada"])[0]
    assert "Marlon" not in cleaned and "Foto" not in cleaned and "\x07" not in cleaned


@pytest.mark.parametrize(("chunk", "title_like"), [
    ("Lagarta do funil do milho em África: UM GUIA PARA O MANEJO INTEGRADO DE PRAGAS Primeira edição", True),
    ("10 metros 4 metros 3 metros 5 metros Plantio Preparação do Campo Demarcação", True),
    ("Separar a castanha do falso fruto, sem deixar resíduos na castanha.", False),   # curto, mas é uma frase
    ("Tubo de 1.5 m e enxada", True),                                                  # "1.5" não é fim de frase
    (" ".join(["palavra"] * 30), False),                                               # longo: fica sempre
])
def test_is_title_like(chunk: str, title_like: bool) -> None:
    from app.rag.text import is_title_like

    assert is_title_like(chunk) is title_like


def test_ingest_discards_title_chunks_and_reprocesses_on_new_pipeline(rag_settings: Settings, monkeypatch) -> None:
    from app.rag import ingest as ingest_module
    from app.rag.store import ChromaStore

    rag_settings.manuals_dir.mkdir()
    make_pdf(rag_settings.manuals_dir / "milho.pdf", ["MANUAL DO MILHO Primeira edição", PAGE])
    store = ChromaStore(rag_settings.chroma_dir, "teste")
    report = ingest_module.ingest_folder(rag_settings.manuals_dir, store, FakeEmbedder(), rag_settings)[0]
    assert len(report.discarded) == 1 and "MANUAL DO MILHO" in report.discarded[0]
    assert {p.page for p in store.query(FakeEmbedder().embed_queries(["milho"])[0], 50)} == {2}

    monkeypatch.setattr(ingest_module, "PIPELINE_VERSION", "99")   # processamento novo, mesmo PDF
    again = ingest_module.ingest_folder(rag_settings.manuals_dir, store, FakeEmbedder(), rag_settings)[0]
    assert again.status == "indexado"


# ---------------------------------------------------------------- regra das palavras importantes

def test_key_terms_skip_empty_and_generic_words() -> None:
    from app.rag.keywords import key_terms

    assert key_terms("Que pragas atacam a couve e como controlar?") == {"couve"}
    assert key_terms("O meu cajueiro tem oídio?") == {"cajueiro", "oidio"}
    assert key_terms("Como controlar as pragas?") == set()


@pytest.mark.parametrize(("term", "text", "expected"), [
    ("galinhas", "As galinhas e a galinha", True),
    ("galinha", "Doenças das galinhas", True),      # plural
    ("oidio", "O Oídio do cajueiro", True),          # acentos e maiúsculas
    ("caju", "a castanha de caju", True),
    ("caju", "poda do cajueiro", False),             # palavra curta (≤ 4 letras): só a palavra exacta
    ("tomate", "vai tomar a decisão", False),        # só 4 letras em comum
    ("couve", "pragas do caju", False),
])
def test_mentions_any(term: str, text: str, expected: bool) -> None:
    from app.rag.keywords import mentions_any

    assert mentions_any({term}, text) is expected


def test_keyword_rule_blocks_unrelated_excerpts() -> None:
    caju = passage("Controlo químico de pragas no caju: proteger a rebentação floral.", 0.885)
    result = service_with([caju], min_similarity=0.85, require_keyword=True).ask("Que pragas atacam a couve?")
    assert result.forward_to_technician
    assert result.mode == "nenhum (palavras da pergunta não aparecem nos excertos)"


def test_keyword_rule_keeps_only_matching_excerpts() -> None:
    caju = passage("Pragas do caju e a rebentação floral.", 0.90)
    couve = passage("A couve é atacada pela traça.", 0.86)
    result = service_with([caju, couve], min_similarity=0.85, require_keyword=True).ask("Pragas da couve?")
    assert result.sources == [couve]


def test_keyword_rule_does_not_block_generic_questions() -> None:
    result = service_with([passage("Texto sobre pragas.", 0.9)], require_keyword=True).ask("Como controlar as pragas?")
    assert not result.forward_to_technician


# ---------------------------------------------------------------- correcções da regra das palavras

@pytest.mark.parametrize(("term", "text", "expected"), [
    ("cor", "a corda e o corpo", False),     # curta: não basta começar igual
    ("pesa", "a pesagem da castanha", False),
    ("ovo", "os ovos da lagarta", True),     # curta, mas o plural conta
    ("ovos", "um ovo", True),
    ("cor", "a cor das folhas", True),
])
def test_short_words_need_exact_match(term: str, text: str, expected: bool) -> None:
    from app.rag.keywords import mentions_any

    assert mentions_any({term}, text) is expected


def test_contractions_are_empty_words() -> None:
    from app.rag.keywords import key_terms

    assert key_terms("Como envio dinheiro pelo M-Pesa?") == {"envio", "dinheiro", "pesa"}
    assert key_terms("Como criar tilápia num tanque?") == {"criar", "tilapia", "tanque"}
    assert key_terms("Há lagarta numa machamba dessas?") == {"lagarta"}


def test_mozambique_and_mocambique_are_the_same_word() -> None:
    from app.rag.keywords import key_terms, mentions_any

    assert key_terms("Que pragas chegaram a Moçambique?") == {"chegaram", "mocambique"}
    assert mentions_any({"mocambique"}, "Invasive pests in Mozambique")
    assert mentions_any(key_terms("Pragas em Mozambique"), "pragas novas em Moçambique")
