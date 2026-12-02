"""Escolhe o RAG_MIN_SIMILARITY com números (perguntas de data/rag_perguntas.json).

Uso (na pasta do projecto, com o ambiente virtual activo, depois de 'python -m app.rag.ingest'):
    python scripts/avaliar_rag.py

Para cada pergunta guarda os 5 melhores excertos: a semelhança e se contêm uma palavra
importante da pergunta (regra da app/rag/keywords.py). Depois, para vários limites, conta:
- não respondíveis que PASSAM (o erro perigoso: mostrar excertos sem relação como resposta);
- respondíveis BLOQUEADAS (custo: vão para o técnico sem precisar).
Faz isto ANTES da regra das palavras (só o limite) e DEPOIS (limite + regra), como no serviço.
O limite sugerido é o MAIS BAIXO com ≤ 5% de não respondíveis a passar.
"""

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

MAX_UNANSWERABLE_PASS = 0.05


@dataclass(frozen=True)
class Result:
    question: str
    answerable: bool
    hits: list[tuple[float, bool]]          # (semelhança, contém palavra importante?) dos 5 melhores
    best_file: str = ""
    expected_file: str | None = None
    expected_in_top3: bool = False
    terms: set[str] = field(default_factory=set)

    @property
    def best_similarity(self) -> float:
        return max(s for s, _ in self.hits)

    def passes(self, threshold: float, keyword_rule: bool) -> bool:
        """Igual ao serviço: há algum excerto acima do limite (e, com a regra, que contenha a palavra)?"""
        return any(s >= threshold and (match or not keyword_rule) for s, match in self.hits)


@dataclass(frozen=True)
class Row:
    threshold: float
    unanswerable_pass: int
    num_unanswerable: int
    answerable_blocked: int
    num_answerable: int

    @property
    def unanswerable_pass_rate(self) -> float:
        return self.unanswerable_pass / self.num_unanswerable if self.num_unanswerable else 0.0

    @property
    def answerable_blocked_rate(self) -> float:
        return self.answerable_blocked / self.num_answerable if self.num_answerable else 0.0


def threshold_table(results: list[Result], thresholds: list[float], keyword_rule: bool) -> list[Row]:
    yes = [r for r in results if r.answerable]
    no = [r for r in results if not r.answerable]
    return [Row(t, sum(r.passes(t, keyword_rule) for r in no), len(no),
                sum(not r.passes(t, keyword_rule) for r in yes), len(yes)) for t in thresholds]


def suggest(table: list[Row], max_rate: float = MAX_UNANSWERABLE_PASS) -> Row | None:
    """O limite mais baixo com ≤ max_rate de não respondíveis a passar (bloqueia menos respondíveis)."""
    ok = [r for r in sorted(table, key=lambda r: r.threshold) if r.unanswerable_pass_rate <= max_rate]
    return ok[0] if ok else None


def print_table(table: list[Row], title: str) -> Row | None:
    print(f"\n=== {title}")
    print(f"{'limite':>6} | {'não respondíveis que passam (perigoso)':>38} | {'respondíveis bloqueadas (técnico)':>34}")
    print("-" * 86)
    for row in table:
        print(f"{row.threshold:6.2f} | {row.unanswerable_pass:6d}/{row.num_unanswerable:<3d} "
              f"({100 * row.unanswerable_pass_rate:5.1f}%){'':17s} | {row.answerable_blocked:6d}/{row.num_answerable:<3d} "
              f"({100 * row.answerable_blocked_rate:5.1f}%)")
    best = suggest(table)
    if best is None:
        print("❌ Nenhum limite deixa passar ≤ 5% das perguntas não respondíveis.")
    else:
        print(f"✅ Limite sugerido: {best.threshold:g} — não respondíveis que passam {best.unanswerable_pass}/"
              f"{best.num_unanswerable} ({100 * best.unanswerable_pass_rate:.1f}%); respondíveis bloqueadas "
              f"{best.answerable_blocked}/{best.num_answerable} ({100 * best.answerable_blocked_rate:.1f}%)")
    return best


def main() -> None:
    from app.config import BASE_DIR, get_settings
    from app.rag.embedder import E5Embedder
    from app.rag.keywords import key_terms, mentions_any
    from app.rag.store import ChromaStore

    parser = argparse.ArgumentParser(description="Escolhe o RAG_MIN_SIMILARITY.")
    parser.add_argument("--perguntas", type=Path, default=BASE_DIR / "data" / "rag_perguntas.json")
    args = parser.parse_args()

    settings = get_settings()
    store = ChromaStore(settings.chroma_dir, settings.rag_collection)
    if store.count() == 0:
        sys.exit("❌ A base vectorial está vazia. Corre primeiro: python -m app.rag.ingest")
    embedder = E5Embedder(settings.embedding_model, settings.embedding_cache_dir)
    data = json.loads(args.perguntas.read_text(encoding="utf-8"))

    results: list[Result] = []
    items = [(q, True) for q in data["respondiveis"]] + [(q, False) for q in data["nao_respondiveis"]]
    for item, answerable in items:
        question = item["pergunta"]
        hits = store.query(embedder.embed_queries([question])[0], settings.rag_top_k)
        terms = key_terms(question)
        expected = item.get("manual")
        results.append(Result(
            question, answerable,
            hits=[(h.similarity, (not terms) or mentions_any(terms, h.text)) for h in hits],
            best_file=hits[0].source_file, expected_file=expected,
            expected_in_top3=expected in {h.source_file for h in hits[:3]} if expected else False,
            terms=terms))

    print(f"Base: {store.count()} chunks | modelo {settings.embedding_model}")
    for title, answerable in [("RESPONDÍVEIS", True), ("NÃO RESPONDÍVEIS", False)]:
        print(f"\n--- {title} (ordenadas pela semelhança; 'palavra' = algum dos 5 excertos tem uma palavra importante)")
        for r in sorted((r for r in results if r.answerable == answerable), key=lambda r: -r.best_similarity):
            mark = ("✅" if r.expected_in_top3 else "❌ manual errado") if answerable else ""
            word = "sim" if any(m for _, m in r.hits) else "NÃO"
            print(f"  {r.best_similarity:.3f}  palavra:{word:3s}  {r.question[:58]:58s} → {r.best_file[:26]:26s} {mark}")

    yes = [r for r in results if r.answerable]
    print(f"\nManual certo nos 3 primeiros resultados: {sum(r.expected_in_top3 for r in yes)}/{len(yes)}")

    lo = min(r.best_similarity for r in results)
    hi = max(r.best_similarity for r in results)
    thresholds = [round(t / 100, 2) for t in range(int(lo * 100), int(hi * 100) + 2)]
    print_table(threshold_table(results, thresholds, keyword_rule=False), "ANTES: só o limite de semelhança")
    best = print_table(threshold_table(results, thresholds, keyword_rule=True),
                       "DEPOIS: limite + regra das palavras importantes")

    if best is not None:
        t = best.threshold
        blocked_by_rule = [r for r in yes if r.passes(t, False) and not r.passes(t, True)]
        print(f"\nRespondíveis bloqueadas POR ENGANO pela regra das palavras (com o limite {t:g}): {len(blocked_by_rule)}")
        for r in blocked_by_rule:
            print(f"   - {r.question}  (palavras procuradas: {', '.join(sorted(r.terms))})")
        passing = [r for r in results if not r.answerable and r.passes(t, True)]
        print(f"Não respondíveis que ainda passam com limite {t:g} + regra: {len(passing)}")
        for r in passing:
            print(f"   - {r.question}  (palavras: {', '.join(sorted(r.terms))})")
        n = best.num_unanswerable
        print(f"\nAtenção: com {n} perguntas não respondíveis, cada erro vale {100 / n:.0f}%"
              + (f"; 0 erros não garante 0% (a taxa real pode chegar a ~{100 * min(1, 3 / n):.0f}%)."
                 if best.unanswerable_pass == 0 else "."))


if __name__ == "__main__":
    main()
