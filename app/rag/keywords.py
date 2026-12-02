"""Segunda verificação do RAG: as palavras importantes da pergunta aparecem nos excertos?

Porquê: o modelo de embeddings dá semelhanças muito parecidas a tudo (0.79–0.92). Uma
pergunta sobre "couve" pode ficar com semelhança alta a um excerto sobre caju, só porque
ambos falam de "pragas". Esta regra exige que pelo menos uma palavra ESPECÍFICA da
pergunta (ex.: "couve", "galinhas", "oídio") apareça no excerto.

Como comparamos palavras:
- minúsculas e sem acentos: "Oídio" = "oidio";
- alguns nomes escritos de forma diferente contam como o mesmo: "Moçambique" = "Mozambique";
- palavras compridas (5+ letras): mesmas primeiras 5 letras: "galinha" = "galinhas", mas "tomate" ≠ "tomar";
- palavras curtas (4 letras ou menos): palavra exacta, só aceitando o plural com "s":
  "ovo" = "ovos", mas "cor" ≠ "corda" e "pesa" ≠ "pesagem".
"""

import re
import unicodedata

PREFIX_LETTERS = 5

# Palavras vazias: não dizem nada sobre o assunto da pergunta
STOPWORDS = {
    "como", "que", "qual", "quais", "quando", "onde", "quanto", "quanta", "quantos", "quantas", "porque", "porquê",
    "por", "para", "pra", "com", "sem", "sobre", "entre", "contra", "desde", "ate", "depois", "antes", "durante",
    "devo", "deve", "devem", "devemos", "posso", "pode", "podem", "podemos", "preciso", "precisa", "fazer", "faco",
    "faz", "fazem", "feito", "ser", "sao", "sera", "esta", "estao", "estar", "estou", "tem", "tenho", "temos", "ter",
    "tinha", "foi", "ficou", "ficar", "ficam", "nao", "sim", "muito", "muita", "muitos", "mais", "menos", "meu",
    "minha", "meus", "minhas", "teu", "tua", "seu", "sua", "seus", "suas", "nosso", "nossa", "uma", "umas", "uns",
    "dos", "das", "nos", "nas", "aos", "isso", "isto", "este", "esta", "estes", "estas", "esse", "essa", "esses",
    "essas", "aquele", "aquela", "ele", "ela", "eles", "elas", "voce", "voces", "lhe", "lhes", "sei", "saber", "usar",
    "uso", "melhor", "bom", "boa", "bons", "boas", "ano", "anos", "dia", "dias", "hoje", "amanha", "ontem", "agora",
    "todo", "toda", "todos", "todas", "outro", "outra", "coisa", "coisas", "alguma", "algum", "cada", "ainda", "ja",
    "assim", "entao", "aqui", "ali", "la", "novo", "nova", "novos", "novas", "grande", "pequeno", "pequena",
    # contracções de preposição + artigo/pronome
    "pelo", "pela", "pelos", "pelas", "num", "numa", "nuns", "numas", "dum", "duma", "duns", "dumas",
    "neste", "nesta", "nestes", "nestas", "nesse", "nessa", "nesses", "nessas", "naquele", "naquela",
    "deste", "desta", "destes", "destas", "desse", "dessa", "desses", "dessas", "daquele", "daquela",
    "dele", "dela", "deles", "delas", "nele", "nela", "neles", "nelas", "aquilo", "isso",
    # outras palavras sem conteúdo
    "quem", "qualquer", "mesmo", "mesma", "tambem", "apenas", "so", "vez", "vezes", "cerca", "tal", "tais",
}

# Formas diferentes do mesmo nome (já sem acentos) → forma única
CANONICAL = {"mozambique": "mocambique"}

# Palavras agrícolas tão gerais que aparecem em quase todos os manuais: não servem para confirmar o assunto
GENERIC = {
    "praga", "pragas", "doenca", "doencas", "planta", "plantas", "plantinha", "plantinhas", "folha", "folhas",
    "controlar", "controlo", "controle", "combater", "tratar", "tratamento", "cultura", "culturas", "machamba",
    "machambas", "campo", "campos", "colher", "colheita", "semear", "sementeira", "plantar", "plantio", "guardar",
    "problema", "problemas", "atacar", "ataca", "atacam", "atacada", "atacadas", "ataque", "bicho", "bichos", "sinal",
    "sinais", "sintoma", "sintomas", "agua", "solo", "produto", "produtos", "evitar", "acontece", "agricultor",
    "agricultores", "producao", "produzir", "manual", "manuais",
}

_WORD = re.compile(r"[a-z]+")


def normalize(text: str) -> str:
    """Minúsculas e sem acentos: 'Oídio' → 'oidio'."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def words(text: str) -> list[str]:
    return [CANONICAL.get(w, w) for w in _WORD.findall(normalize(text))]


def key_terms(question: str) -> set[str]:
    """Palavras importantes da pergunta (sem palavras vazias nem palavras agrícolas genéricas)."""
    return {w for w in words(question) if len(w) >= 3 and w not in STOPWORDS and w not in GENERIC}


def _singular(word: str) -> str:
    """Tira o 's' final do plural ('ovos' → 'ovo'); palavras de 3 letras ou menos ficam iguais."""
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


SHORT_WORD = 4  # 4 letras ou menos: comparação exacta


def same_word(a: str, b: str) -> bool:
    """Palavras curtas: iguais (aceitando o plural). Palavras compridas: as primeiras 5 letras iguais."""
    if min(len(a), len(b)) <= SHORT_WORD:
        return _singular(a) == _singular(b)
    return a[:PREFIX_LETTERS] == b[:PREFIX_LETTERS]


def mentions_any(terms: set[str], text: str) -> bool:
    """True se o texto contém pelo menos uma das palavras (comparadas como em same_word)."""
    text_words = set(words(text))
    return any(same_word(term, w) for term in terms for w in text_words)
