"""Cliente genérico para serviços compatíveis com a API da OpenAI (Groq, OpenRouter, ...).

Faz UM pedido POST {base_url}/chat/completions com o httpx. Nunca repete o pedido:
qualquer falha (429, timeout, erro, resposta estranha) vira LLMError e quem chama
passa para o modo extractivo.
"""

import httpx

from app.llm.base import LLMError, Passage
from app.llm.prompt import SYSTEM_PROMPT, build_user_message


class OpenAICompatibleClient:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 20.0,
                 transport: httpx.BaseTransport | None = None) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        # transport: os testes usam um "servidor falso" (httpx.MockTransport), sem rede
        self.http = httpx.Client(timeout=timeout, transport=transport,
                                 headers={"Authorization": f"Bearer {api_key}"})

    def generate(self, question: str, passages: list[Passage]) -> str:
        body = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 600,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_message(question, passages)},
            ],
        }
        try:
            response = self.http.post(self.url, json=body)
        except httpx.TimeoutException as error:
            raise LLMError("timeout") from error
        except httpx.HTTPError as error:
            raise LLMError(f"rede: {type(error).__name__}") from error

        if response.status_code == 429:
            raise LLMError("429 limite atingido")
        if response.status_code >= 400:
            raise LLMError(f"HTTP {response.status_code}")
        try:
            text = response.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise LLMError("resposta inválida") from error
        if not isinstance(text, str) or not text.strip():
            raise LLMError("resposta vazia")
        return text.strip()
