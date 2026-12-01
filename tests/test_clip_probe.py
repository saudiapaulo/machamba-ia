"""Testes do linear probe: ficheiro, modo 'probe' com falha segura e contas do treino."""

from pathlib import Path

import pytest
import torch
from PIL import Image
from pydantic import ValidationError

from app.config import Settings
from app.vision import service as service_module
from app.vision.clip_filter import LinearProbe, ProbeScorer
from app.vision.gate import GateResult
from app.vision.prediction import summarize
from app.vision.service import build_gate
from scripts.avaliar_filtro import group_name
from scripts.treinar_probe import (balanced_weights, fit_logistic, group_of, pick_threshold, predict,
                                   stratified_folds)

DIM = 8
IMAGE = Image.new("RGB", (300, 300))


def make_probe(clip_model: str = "ViT-B-32", pretrained: str = "datacomp_xl_s13b_b90k") -> LinearProbe:
    return LinearProbe(weight=torch.ones(DIM), bias=-1.0, mean=torch.zeros(DIM), std=torch.ones(DIM),
                       metadata={"clip_model": clip_model, "clip_pretrained": pretrained, "threshold": 0.6})


class FakeEncoder:
    """Codificador falso: devolve sempre o mesmo vector."""

    def __init__(self, *args, vector: torch.Tensor | None = None, **kwargs) -> None:
        self.vector = vector if vector is not None else torch.full((DIM,), 0.5)

    def encode(self, image: Image.Image) -> torch.Tensor:
        return self.vector


# ---------- ficheiro do probe ----------

def test_probe_save_and_load_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "probe.pt"
    make_probe().save(path)
    loaded = LinearProbe.load(path)
    assert torch.equal(loaded.weight, torch.ones(DIM))
    assert loaded.bias == pytest.approx(-1.0)
    assert loaded.metadata["threshold"] == 0.6


def test_probe_score_is_sigmoid() -> None:
    x = torch.full((DIM,), 0.5)  # w·x + b = 8·0.5 − 1 = 3
    assert make_probe().score_features(x) == pytest.approx(float(torch.sigmoid(torch.tensor(3.0))))


def test_corrupt_probe_file_fails(tmp_path: Path) -> None:
    path = tmp_path / "probe.pt"
    path.write_bytes(b"isto nao e um ficheiro torch")
    with pytest.raises(Exception):
        LinearProbe.load(path)


def test_inconsistent_probe_file_fails(tmp_path: Path) -> None:
    path = tmp_path / "probe.pt"
    torch.save({"weight": torch.ones(DIM), "bias": torch.tensor(0.0), "mean": torch.zeros(DIM + 1),
                "std": torch.ones(DIM), "metadata": {}}, path)
    with pytest.raises(ValueError):
        LinearProbe.load(path)


# ---------- modo 'probe' no arranque ----------

def probe_settings(path: Path, min_score: float = 0.5) -> Settings:
    return Settings(_env_file=None, clip_enabled=True, clip_filter_mode="probe",
                    clip_probe_path=path, clip_probe_min_score=min_score)


def test_probe_mode_missing_file_is_unavailable(tmp_path: Path) -> None:
    gate = build_gate(probe_settings(tmp_path / "nao_existe.pt"))
    assert not gate.available
    assert "probe" in gate.describe()


def test_probe_mode_wrong_clip_model_is_unavailable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(service_module, "ClipImageEncoder", FakeEncoder)
    path = tmp_path / "probe.pt"
    make_probe(clip_model="OUTRO-MODELO").save(path)
    assert not build_gate(probe_settings(path)).available


def test_probe_mode_works_and_uses_its_own_threshold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                     labels) -> None:
    monkeypatch.setattr(service_module, "ClipImageEncoder", FakeEncoder)
    path = tmp_path / "probe.pt"
    make_probe().save(path)
    score = float(torch.sigmoid(torch.tensor(3.0)))  # ~0.953 com o FakeEncoder
    prediction = summarize([0.0, 0.90, 0.04, 0.02, 0.02, 0.02], labels)

    passes = build_gate(probe_settings(path, min_score=score))         # fronteira exacta: passa
    assert passes.available and "clip-probe" in passes.describe()
    assert passes.check(IMAGE, prediction).result is GateResult.SUPPORTED

    blocks = build_gate(probe_settings(path, min_score=0.99))
    assert blocks.check(IMAGE, prediction).result is GateResult.NOT_SUPPORTED


def test_prompts_is_default_mode() -> None:
    assert Settings(_env_file=None).clip_filter_mode == "prompts"


def test_invalid_mode_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, clip_filter_mode="magia")


def test_probe_scorer_combines_encoder_and_probe() -> None:
    scorer = ProbeScorer(FakeEncoder(vector=torch.zeros(DIM)), make_probe())
    assert scorer.accept_score(IMAGE) == pytest.approx(float(torch.sigmoid(torch.tensor(-1.0))))


# ---------- contas do treino ----------

def test_balanced_weights_make_classes_count_the_same() -> None:
    y = torch.tensor([1.0, 0.0, 0.0, 0.0])
    w = balanced_weights(y)
    assert float(w[y == 1].sum()) == pytest.approx(float(w[y == 0].sum()))


def test_fit_logistic_separates_easy_data() -> None:
    torch.manual_seed(0)
    X = torch.cat([torch.randn(40, DIM) + 2, torch.randn(40, DIM) - 2])
    y = torch.cat([torch.ones(40), torch.zeros(40)])
    scores = predict(fit_logistic(X, y, l2=1e-2), X)
    assert float(((scores >= 0.5).float() == y).float().mean()) > 0.95


def test_stratified_folds_cover_everything_and_spread_groups() -> None:
    groups = ["ccmt"] * 10 + ["manga"] * 5 + ["feijao"] * 5
    folds = stratified_folds(groups, k=5, seed=42)
    assert sorted(i for f in folds for i in f) == list(range(20))
    for fold in folds:
        assert {groups[i] for i in fold} == {"ccmt", "manga", "feijao"}


def test_pick_threshold_respects_false_accept_limit() -> None:
    scores = torch.tensor([0.9, 0.8, 0.7, 0.3, 0.2, 0.75])
    y = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    rates = pick_threshold(scores, y)
    assert rates.false_accepts == 0 and rates.threshold == pytest.approx(0.76)


def test_group_names() -> None:
    assert group_of(Path("manga_healthy_001.jpg")) == "manga"
    assert group_of(Path("outros_cao_003.jpg")) == "nao_plantas"
    assert group_name(Path("ccmt_cassava_healthy_001.jpg"), True) == "mandioca (CCMT)"
    assert group_name(Path("healthy91_.jpg"), True) == "fotos do autor"
