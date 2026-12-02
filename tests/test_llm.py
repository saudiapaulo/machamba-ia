"""Testes dos clientes de modelos de linguagem, sem rede.

- OpenAICompatibleClient: "servidor falso" com httpx.MockTransport, que conta os pedidos.
- ClaudeClient: SDK falso (objecto com .beta.messages.create).
Em todas as falhas a resposta tem de ser a extractiva, com UM só pedido feito.
"""

import json
import logging
from types import SimpleNamespace

import httpx
import pytest

from app.config import Settings
from app.llm import ExtractiveAnswerer, GenerativeAnswerer, build_answerer
from app.llm.base import LLMError, Passage
from app.llm.claude import ClaudeClient
from app.llm.openai_compat import OpenAICompatibleClient
from app.llm.prompt import SYSTEM_PROMPT, build_user_message, has_citation

PASSAGES = [Passage("A lagarta do funil ataca o cartucho do milho. Faça a monda.", "milho.pdf",
                    "Manual do Milho", 4, 0.9)]
QUESTION = "Como controlo a lagarta do funil?"


def ranker(question: str, sentences: list[str]) -> list[float]:
    return [1.0] * len(sentences)


class FakeServer:
    """Servidor falso compatível com OpenAI: devolve sempre a mesma resposta e conta os pedidos."""

    def __init__(self, status: int = 200, body: object = None, raise_error: Exception | None = None) -> None:
        self.status, self.body, self.raise_error = status, body, raise_error
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.raise_error:
            raise self.raise_error
        if isinstance(self.body, str):
            return httpx.Response(self.status, text=self.body)
        return httpx.Response(self.status, json=self.body)


def ok_body(text: str) -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


def answerer_with(server: FakeServer) -> GenerativeAnswerer:
    client = OpenAICompatibleClient("https://falso.example/v1/", "chave-secreta", "modelo-x",
                                    transport=httpx.MockTransport(server))
    return GenerativeAnswerer(client, ExtractiveAnswerer(ranker), "openai_compat (modelo-x)")


# ---------------------------------------------------------------- prompt

def test_prompt_has_the_anti_invention_rules() -> None:
    assert "APENAS" in SYSTEM_PROMPT and "Não encontrei esta informação nos manuais" in SYSTEM_PROMPT
    message = build_user_message(QUESTION, PASSAGES)
    assert "[1] (Manual do Milho, página 4)" in message and QUESTION in message


def test_has_citation() -> None:
    assert has_citation("Faça a monda [1].") and not has_citation("Faça a monda.")


# ---------------------------------------------------------------- OpenAICompatibleClient

def test_good_answer_is_used_with_sources() -> None:
    server = FakeServer(body=ok_body("Faça a monda e vigie o cartucho [1]."))
    answer = answerer_with(server).answer(QUESTION, PASSAGES)
    assert answer.mode == "openai_compat (modelo-x)"
    assert "Faça a monda e vigie o cartucho [1]." in answer.text and "[1] Manual do Milho, página 4" in answer.text
    assert len(server.requests) == 1
    request = server.requests[0]
    assert str(request.url) == "https://falso.example/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer chave-secreta"
    body = json.loads(request.content)
    assert body["model"] == "modelo-x" and body["temperature"] == 0
    assert body["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}


@pytest.mark.parametrize(("server", "reason"), [
    (FakeServer(status=429, body={"error": "rate limit"}), "429 limite atingido"),
    (FakeServer(status=500, body={"error": "boom"}), "HTTP 500"),
    (FakeServer(raise_error=httpx.ReadTimeout("lento")), "timeout"),
    (FakeServer(raise_error=httpx.ConnectError("sem rede")), "rede: ConnectError"),
    (FakeServer(body="<html>isto não é JSON</html>"), "resposta inválida"),
    (FakeServer(body={"choices": []}), "resposta inválida"),
    (FakeServer(body=ok_body("   ")), "resposta vazia"),
])
def test_failures_fall_back_to_extractive_with_one_request(server: FakeServer, reason: str,
                                                           caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        answer = answerer_with(server).answer(QUESTION, PASSAGES)
    assert answer.mode == f"extractivo (recurso: {reason})"
    assert answer.text.startswith("Encontrei isto nos manuais:")
    assert len(server.requests) == 1          # nunca tenta de novo
    assert "falhou" in caplog.text


def test_answer_without_citation_is_rejected_and_logged(caplog: pytest.LogCaptureFixture) -> None:
    server = FakeServer(body=ok_body("Use um insecticida forte."))  # inventado e sem [n]
    with caplog.at_level(logging.WARNING):
        answer = answerer_with(server).answer(QUESTION, PASSAGES)
    assert answer.mode == "extractivo (recurso: sem citação)"
    assert "insecticida forte" not in answer.text
    assert "SEM citar" in caplog.text and len(server.requests) == 1


def test_api_key_never_appears_in_errors() -> None:
    client = OpenAICompatibleClient("https://falso.example/v1", "chave-secreta", "m",
                                    transport=httpx.MockTransport(FakeServer(status=401, body={})))
    with pytest.raises(LLMError) as error:
        client.generate(QUESTION, PASSAGES)
    assert "chave-secreta" not in str(error.value)


# ---------------------------------------------------------------- build_answerer (configuração)

def test_default_is_extractive() -> None:
    answerer = build_answerer(Settings(_env_file=None), ranker)
    assert isinstance(answerer, ExtractiveAnswerer) and answerer.mode == "extractivo"


def test_openai_compat_without_key_falls_back(caplog: pytest.LogCaptureFixture) -> None:
    settings = Settings(_env_file=None, llm_provider="openai_compat", llm_base_url="https://x/v1", llm_model="m")
    with caplog.at_level(logging.WARNING):
        answerer = build_answerer(settings, ranker)
    assert isinstance(answerer, ExtractiveAnswerer) and "LLM_API_KEY" in answerer.mode
    assert "LLM_API_KEY" in caplog.text


def test_openai_compat_configured() -> None:
    settings = Settings(_env_file=None, llm_provider="openai_compat", llm_base_url="https://x/v1",
                        llm_model="m", llm_api_key="k")
    assert isinstance(build_answerer(settings, ranker), GenerativeAnswerer)


def test_claude_without_key_falls_back() -> None:
    answerer = build_answerer(Settings(_env_file=None, llm_provider="claude"), ranker)
    assert isinstance(answerer, ExtractiveAnswerer) and "ANTHROPIC_API_KEY" in answerer.mode


def test_invalid_provider_is_rejected() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_provider="magia")


# ---------------------------------------------------------------- ClaudeClient (SDK falso)

class FakeAnthropic:
    """Imita client.beta.messages.create: devolve uma resposta ou lança uma excepção; conta as chamadas."""

    def __init__(self, response=None, error: Exception | None = None) -> None:
        self.calls: list[dict] = []
        self.response, self.error = response, error
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.response


def claude_reply(text: str, stop_reason: str = "end_turn"):
    return SimpleNamespace(stop_reason=stop_reason, content=[SimpleNamespace(type="text", text=text)])


def claude_answerer(fake: FakeAnthropic, model: str = "claude-opus-5-5") -> GenerativeAnswerer:
    return GenerativeAnswerer(ClaudeClient("k", model, client=fake), ExtractiveAnswerer(ranker), f"claude ({model})")


def anthropic_errors():
    import anthropic
    import httpx2

    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    return [
        (anthropic.RateLimitError("limite", response=httpx2.Response(429, request=request), body=None),
         "429 limite atingido"),
        (anthropic.APITimeoutError(request=request), "timeout"),
        (anthropic.InternalServerError("erro", response=httpx2.Response(500, request=request), body=None),
         "HTTP 500"),
        (anthropic.APIConnectionError(request=request), "rede"),
    ]


def test_claude_good_answer_and_request_shape() -> None:
    fake = FakeAnthropic(claude_reply("Faça a monda [1]."))
    answer = claude_answerer(fake).answer(QUESTION, PASSAGES)
    assert answer.mode == "claude (claude-opus-5-5)" and "Faça a monda [1]." in answer.text
    call = fake.calls[0]
    assert call["system"] == SYSTEM_PROMPT and call["model"] == "claude-opus-5-5"
    assert "temperature" not in call                      # recusado pelos modelos Claude actuais
    assert call["fallbacks"] == "default" and len(fake.calls) == 1


def test_claude_model_without_server_fallback_does_not_send_it() -> None:
    fake = FakeAnthropic(claude_reply("Faça a monda [1]."))
    claude_answerer(fake, model="claude-haiku-5-5").answer(QUESTION, PASSAGES)
    assert "fallbacks" not in fake.calls[0]


@pytest.mark.parametrize("index", range(4))
def test_claude_errors_fall_back_with_one_call(index: int) -> None:
    error, reason = anthropic_errors()[index]
    fake = FakeAnthropic(error=error)
    answer = claude_answerer(fake).answer(QUESTION, PASSAGES)
    assert answer.mode == f"extractivo (recurso: {reason})" and len(fake.calls) == 1


def test_claude_refusal_falls_back() -> None:
    answer = claude_answerer(FakeAnthropic(claude_reply("", stop_reason="refusal"))).answer(QUESTION, PASSAGES)
    assert answer.mode == "extractivo (recurso: recusa do modelo)"


def test_real_claude_client_has_no_retries() -> None:
    client = ClaudeClient("chave-falsa", "claude-opus-5-5")  # não faz pedidos ao ser criado
    assert client.client.max_retries == 0
