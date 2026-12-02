"""Cliente da API do Claude (SDK anthropic). Só usado com LLM_PROVIDER=claude e ANTHROPIC_API_KEY.

Uma única tentativa (max_retries=0): qualquer falha vira LLMError e quem chama
passa para o modo extractivo.
"""

from typing import Any

from app.llm.base import LLMError, Passage
from app.llm.prompt import SYSTEM_PROMPT, build_user_message

# Modelos que aceitam a recuperação automática do lado do servidor quando recusam uma resposta
_SERVER_FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-2", "claude-fable-5-1"}


class ClaudeClient:
    def __init__(self, api_key: str, model: str, timeout: float = 20.0, client: Any = None) -> None:
        if client is None:
            import anthropic  # só importado neste modo

            client = anthropic.Anthropic(api_key=api_key, timeout=timeout, max_retries=0)
        self.client = client
        self.model = model

    def generate(self, question: str, passages: list[Passage]) -> str:
        import anthropic

        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": 16000,
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": build_user_message(question, passages)}],
            "output_config": {"effort": "low"},  # pergunta curta, resposta curta e baseada em excertos
        }
        if self.model in _SERVER_FALLBACK_MODELS:
            kwargs.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        try:
            response = self.client.beta.messages.create(**kwargs)
        except anthropic.RateLimitError as error:
            raise LLMError("429 limite atingido") from error
        except anthropic.APITimeoutError as error:
            raise LLMError("timeout") from error
        except anthropic.APIStatusError as error:
            raise LLMError(f"HTTP {error.status_code}") from error
        except anthropic.APIConnectionError as error:
            raise LLMError("rede") from error

        if response.stop_reason == "refusal":
            raise LLMError("recusa do modelo")
        text = "".join(block.text for block in response.content if block.type == "text").strip()
        if not text:
            raise LLMError("resposta vazia")
        return text
