"""Serviço de perguntas e respostas: pesquisa nos manuais → limite de semelhança → resposta com fonte.

Não depende do FastAPI nem do Telegram: a API e o bot chamam este serviço.
"""

import logging
import re
from dataclasses import dataclass, field

from app.config import Settings
from app.llm import build_answerer
from app.llm.base import LLMClient, Passage
from app.rag.embedder import Embedder
from app.rag.keywords import key_terms, mentions_any

logger = logging.getLogger(__name__)

NOT_FOUND = "Não encontrei esta informação nos manuais. Um técnico vai responder."
SAFETY_WARNING = ("⚠️ Atenção: os produtos químicos (pesticidas) podem fazer mal às pessoas, aos animais e à água. "
                  "Antes de usar, confirme o produto e a dose com o extensionista ou com os Serviços Distritais "
                  "de Actividades Económicas (SDAE). Use luvas e máscara e guarde o produto longe das crianças.")

# Palavras que indicam pesticidas ou doses (na pergunta OU nos excertos encontrados)
PESTICIDE_RE = re.compile(
    r"\b(pesticidas?|insecticidas?|inseticidas?|fungicidas?|herbicidas?|acaricidas?|nematicidas?|agroqu[íi]micos?|"
    r"veneno|venenos|qu[íi]micos?|calda|pulveriz\w*|dose|doses|dosagem|dosagens|"
    r"\d+\s*(ml|l|g|kg|cc)\s*(/|por)\s*(ha|hectare|l|litro|bomba|pulverizador)|"
    r"cipermetrina|lambda[- ]?cialotrina|deltametrina|clorpirif[oó]s|emamectina|mancozeb\w*|"
    r"oxicloreto|enxofre|carbendazim|imidaclopride?|abamectina|glifosato|triadimefon\w*|"
    r"hexaconazol\w*|tebuconazol\w*|clorantraniliprole?|espinosade?|metomil)\b",
    re.IGNORECASE,
)


def mentions_pesticide(text: str) -> bool:
    return bool(PESTICIDE_RE.search(text))


@dataclass(frozen=True)
class RagAnswer:
    answer: str
    mode: str
    forward_to_technician: bool
    safety_warning: bool
    max_similarity: float | None
    sources: list[Passage] = field(default_factory=list)


class RagService:
    def __init__(self, store, embedder: Embedder, answerer: LLMClient, min_similarity: float, top_k: int = 5,
                 require_keyword: bool = True) -> None:
        self.store = store
        self.embedder = embedder
        self.answerer = answerer
        self.min_similarity = min_similarity
        self.top_k = top_k
        self.require_keyword = require_keyword

    def search(self, question: str) -> list[Passage]:
        """Os top_k chunks mais parecidos com a pergunta (sem aplicar o limite)."""
        return self.store.query(self.embedder.embed_queries([question])[0], self.top_k)

    def ask(self, question: str) -> RagAnswer:
        hits = self.search(question)
        max_similarity = max((h.similarity for h in hits), default=None)
        relevant = [h for h in hits if h.similarity >= self.min_similarity]
        reason = "sem excertos acima do limite"

        # Segunda verificação: pelo menos uma palavra importante da pergunta tem de estar no excerto.
        # Se a pergunta só tiver palavras genéricas, a regra não consegue decidir e não bloqueia.
        terms = key_terms(question) if self.require_keyword else set()
        if relevant and terms:
            relevant = [h for h in relevant if mentions_any(terms, h.text)]
            reason = "palavras da pergunta não aparecem nos excertos"

        if not relevant:
            warning = mentions_pesticide(question)
            text = NOT_FOUND + (f"\n\n{SAFETY_WARNING}" if warning else "")
            return RagAnswer(text, f"nenhum ({reason})", True, warning, max_similarity, [])

        # Excertos em português primeiro; os de outras línguas só se não houver nenhum em português
        portuguese = [h for h in relevant if h.language == "pt"]
        chosen = portuguese or relevant

        answer = self.answerer.answer(question, chosen)
        warning = mentions_pesticide(question) or any(mentions_pesticide(p.text) for p in answer.passages)
        text = answer.text + (f"\n\n{SAFETY_WARNING}" if warning else "")
        return RagAnswer(text, answer.mode, False, warning, max_similarity, answer.passages)


def load_rag_service(settings: Settings) -> RagService:
    """Carrega o modelo de embeddings e a base vectorial (demora alguns segundos: só no arranque)."""
    from app.rag.embedder import E5Embedder, make_sentence_ranker
    from app.rag.store import ChromaStore

    store = ChromaStore(settings.chroma_dir, settings.rag_collection)
    if store.count() == 0:
        raise RuntimeError("A base vectorial está vazia: corre primeiro 'python -m app.rag.ingest'.")
    embedder = E5Embedder(settings.embedding_model, settings.embedding_cache_dir)
    answerer = build_answerer(settings, make_sentence_ranker(embedder))
    logger.info("RAG carregado: %d chunks, modo de resposta %s", store.count(), settings.llm_provider)
    return RagService(store, embedder, answerer, settings.rag_min_similarity, settings.rag_top_k,
                      settings.rag_require_keyword)


def try_load_rag_service(settings: Settings) -> RagService | None:
    """Como load_rag_service, mas devolve None (e regista um aviso) se não conseguir: a API arranca na mesma."""
    try:
        return load_rag_service(settings)
    except Exception as error:
        logger.warning("Perguntas sobre os manuais desligadas: %s", error)
        return None
