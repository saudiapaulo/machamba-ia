"""Configuração da aplicação, lida do ficheiro .env e das variáveis de ambiente."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Pasta raiz do projecto (machamba-ia/), para os caminhos não dependerem
# da pasta de onde se corre o servidor.
BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Todas as definições do sistema num só lugar.

    O pydantic-settings procura cada campo nas variáveis de ambiente
    (sem distinguir maiúsculas/minúsculas) e no ficheiro .env.
    Se não encontrar, usa o valor por omissão aqui definido.
    """

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Aplicação ---
    app_name: str = "Machamba IA"
    environment: str = "development"
    log_level: str = "INFO"

    # --- Limites de confiança da visão (ver CLAUDE.md) ---
    vision_high_confidence: float = 0.80
    vision_low_confidence: float = 0.50

    # --- Modelo de visão (gerado pelo notebook de treino) ---
    model_path: Path = BASE_DIR / "models" / "machamba_efficientnet_b0.pt"
    labels_path: Path = BASE_DIR / "models" / "labels.json"
    max_upload_mb: float = 8.0

    # --- Filtro de entrada CLIP ("é uma das 4 culturas?") ---
    # Se estiver desligado ou não carregar, todos os diagnósticos vão para o técnico.
    clip_enabled: bool = True
    clip_model: str = "ViT-B-32"
    clip_pretrained: str = "datacomp_xl_s13b_b90k"  # pesos da LAION, licença MIT
    clip_min_score: float = 0.50  # limite do modo "prompts"
    clip_cache_dir: Path = BASE_DIR / "models" / "clip"
    # Modo do filtro: "prompts" (frases) ou "probe" (regressão logística treinada).
    # No modo "probe", se o ficheiro faltar ou falhar, tudo vai para o técnico.
    clip_filter_mode: Literal["prompts", "probe"] = "prompts"
    clip_probe_path: Path = BASE_DIR / "models" / "clip_probe.pt"
    clip_probe_min_score: float = 0.50  # limite do modo "probe" (ver o relatório de treino)

    # --- RAG (perguntas sobre os manuais) ---
    # Medido com scripts/avaliar_rag.py (26+26 perguntas): com a regra das palavras ligada, 0.87 deixa
    # passar 0/26 perguntas sem resposta; ~27% das perguntas com resposta vão para o técnico.
    rag_min_similarity: float = 0.87
    rag_top_k: int = 5
    # Segunda verificação: exigir que uma palavra importante da pergunta apareça no excerto
    rag_require_keyword: bool = True
    rag_chunk_words: int = 200
    rag_chunk_overlap_words: int = 40
    manuals_dir: Path = BASE_DIR / "data" / "manuais"
    chroma_dir: Path = BASE_DIR / "data" / "chroma"
    rag_collection: str = "manuais"
    embedding_model: str = "intfloat/multilingual-e5-small"
    embedding_cache_dir: Path = BASE_DIR / "models" / "embeddings"

    # --- Modelo de linguagem (opcional: por omissão NÃO é usado nenhum) ---
    # extractivo = mostra excertos dos manuais (gratuito, sem rede)
    # openai_compat = Groq, OpenRouter, ... (LLM_BASE_URL, LLM_API_KEY, LLM_MODEL)
    # claude = API do Claude (ANTHROPIC_API_KEY, CLAUDE_MODEL)
    llm_provider: Literal["extractivo", "openai_compat", "claude"] = "extractivo"
    llm_base_url: str = ""
    llm_api_key: SecretStr | None = None
    llm_model: str = ""
    llm_timeout_seconds: float = 20.0
    anthropic_api_key: SecretStr | None = None
    claude_model: str = "claude-opus-5-5"

    @field_validator("model_path", "labels_path", "clip_cache_dir", "clip_probe_path", "manuals_dir",
                     "chroma_dir", "embedding_cache_dir")
    @classmethod
    def resolve_path(cls, value: Path) -> Path:
        """Caminhos relativos no .env são relativos à pasta do projecto."""
        return value if value.is_absolute() else BASE_DIR / value

    @model_validator(mode="after")
    def check_thresholds(self) -> "Settings":
        """Garante que os limites fazem sentido: 0 <= baixo < alto <= 1."""
        if not 0.0 <= self.vision_low_confidence < self.vision_high_confidence <= 1.0:
            raise ValueError(
                "Os limites de confiança têm de cumprir 0 <= VISION_LOW_CONFIDENCE "
                "< VISION_HIGH_CONFIDENCE <= 1."
            )
        if not 0.0 <= self.clip_min_score <= 1.0:
            raise ValueError("CLIP_MIN_SCORE tem de estar entre 0 e 1.")
        if not 0.0 <= self.clip_probe_min_score <= 1.0:
            raise ValueError("CLIP_PROBE_MIN_SCORE tem de estar entre 0 e 1.")
        if not 0.0 <= self.rag_min_similarity <= 1.0:
            raise ValueError("RAG_MIN_SIMILARITY tem de estar entre 0 e 1.")
        return self


@lru_cache
def get_settings() -> Settings:
    """Devolve as definições, lidas uma única vez e reutilizadas depois."""
    return Settings()
