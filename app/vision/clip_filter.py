"""Pontuação CLIP: "esta foto é de milho, mandioca, caju ou tomate?" (0 = não, 1 = sim).

Dois modos, ambos por cima do mesmo codificador de imagem do CLIP:
- prompts: compara a foto com frases ("a photo of a maize leaf", "a photo of a person"...);
- probe:   uma regressão logística ("linear probe") treinada com fotos de exemplo
           (scripts/treinar_probe.py) olha para o vector da foto e decide.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import torch
from PIL import Image, ImageOps


class ClipScorer(Protocol):
    """Qualquer objecto que dá à foto uma pontuação entre 0 e 1. Os testes usam um falso."""

    def accept_score(self, image: Image.Image) -> float:
        ...


class ClipImageEncoder:
    """Codificador de imagem do CLIP (open_clip), em CPU: foto → vector de tamanho 1.

    Se receber frases, calcula também os seus vectores UMA vez e depois deita fora
    a parte de texto do modelo, para poupar memória.
    """

    def __init__(self, model_name: str, pretrained: str, cache_dir: Path, prompts: list[str] | None = None) -> None:
        import open_clip  # importado aqui: se a biblioteca faltar, só o filtro falha (com segurança)

        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, cache_dir=str(cache_dir))
        model.eval()
        self.text_features: torch.Tensor | None = None
        if prompts:
            tokenizer = open_clip.get_tokenizer(model_name)
            with torch.inference_mode():
                text = model.encode_text(tokenizer(prompts))
                self.text_features = text / text.norm(dim=-1, keepdim=True)
        self.logit_scale = float(model.logit_scale.detach().exp())
        self.preprocess = preprocess
        self.visual = model.visual  # guardamos só a parte de imagem
        del model

    @torch.inference_mode()
    def encode(self, image: Image.Image) -> torch.Tensor:
        """Vector da foto (normalizado para comprimento 1)."""
        image = ImageOps.exif_transpose(image).convert("RGB")
        features = self.visual(self.preprocess(image).unsqueeze(0))[0]
        return features / features.norm()


def prompt_score(features: torch.Tensor, text_features: torch.Tensor, logit_scale: float, num_accept: int) -> float:
    """Soma das probabilidades das frases "aceitar" (as primeiras 'num_accept')."""
    probabilities = (logit_scale * features @ text_features.T).softmax(dim=-1)
    return float(probabilities[:num_accept].sum())


class OpenClipScorer:
    """Modo 'prompts': compara a foto com as frases de app/vision/clip_prompts.py."""

    def __init__(self, model_name: str, pretrained: str, cache_dir: Path,
                 accept_prompts: list[str], reject_prompts: list[str]) -> None:
        self.encoder = ClipImageEncoder(model_name, pretrained, cache_dir, accept_prompts + reject_prompts)
        self.num_accept = len(accept_prompts)

    def score_features(self, features: torch.Tensor) -> float:
        return prompt_score(features, self.encoder.text_features, self.encoder.logit_scale, self.num_accept)

    def accept_score(self, image: Image.Image) -> float:
        return self.score_features(self.encoder.encode(image))


# ---------------------------------------------------------------- linear probe

@dataclass
class LinearProbe:
    """Regressão logística sobre o vector do CLIP: pontuação = sigmoide(w · (x - média)/desvio + b)."""

    weight: torch.Tensor          # (D,)
    bias: float
    mean: torch.Tensor            # (D,) — normalização calculada no treino
    std: torch.Tensor             # (D,)
    metadata: dict = field(default_factory=dict)

    def score_features(self, features: torch.Tensor) -> float:
        z = (features - self.mean) / self.std
        return float(torch.sigmoid(z @ self.weight + self.bias))

    def save(self, path: Path) -> None:
        torch.save({"weight": self.weight, "bias": torch.tensor(self.bias), "mean": self.mean,
                    "std": self.std, "metadata": self.metadata}, path)

    @classmethod
    def load(cls, path: Path) -> "LinearProbe":
        """Lê o ficheiro do probe. Falha (excepção) se faltar, estiver estragado ou incoerente."""
        data = torch.load(path, map_location="cpu", weights_only=True)  # só tensores e tipos simples
        weight, mean, std = data["weight"], data["mean"], data["std"]
        if not (weight.ndim == mean.ndim == std.ndim == 1 and weight.shape == mean.shape == std.shape):
            raise ValueError(f"Ficheiro do probe incoerente: formas {weight.shape}, {mean.shape}, {std.shape}")
        if bool((std <= 0).any()):
            raise ValueError("Ficheiro do probe incoerente: desvio-padrão ≤ 0")
        return cls(weight.float(), float(data["bias"]), mean.float(), std.float(), dict(data.get("metadata", {})))


class ProbeScorer:
    """Modo 'probe': o codificador do CLIP + a regressão logística treinada."""

    def __init__(self, encoder: ClipImageEncoder, probe: LinearProbe) -> None:
        self.encoder = encoder
        self.probe = probe

    def accept_score(self, image: Image.Image) -> float:
        return self.probe.score_features(self.encoder.encode(image))
