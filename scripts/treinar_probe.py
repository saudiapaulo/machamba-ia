"""Treina o "linear probe" do filtro de entrada: aceitar (4 culturas) vs rejeitar (o resto).

Passos (na pasta do projecto, com o ambiente virtual activo):
    python scripts/treinar_probe.py recolher   # junta as fotos de treino em data/probe_treino/
    python scripts/treinar_probe.py treinar    # calcula os vectores, treina e escreve o relatório

Regras importantes:
- data/filtro/ e data/filtro_externo/ são SÓ para avaliação: nenhuma foto de treino
  pode ser igual a uma delas (comparamos o conteúdo).
- O limite escolhe-se pela validação cruzada no treino (falsos aceites ≤ 5%),
  nunca pelas fotos de avaliação.
- Treinamos duas versões: com e sem mangueira (a MangoLeafBD é CC BY-NC).
"""

import argparse
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.avaliar_filtro import compute_rates, suggest_threshold  # noqa: E402
from scripts.preparar_filtro import (BEANS_DATASET, FILTER_DIR, MANGO_DATASET, PEXELS_DATASET,  # noqa: E402
                                     ROOT, SEED, SWEETPOTATO_DATASET, Saver, folder_hashes, list_images,
                                     prepare_accept, prepare_other, prepare_sweetpotato, sample_viewer_by_class,
                                     sha1)

TRAIN_DIR = ROOT / "data" / "probe_treino"
EXTERNAL_ROOT = ROOT / "data" / "filtro_externo"
REPORT_DIR = ROOT / "data" / "relatorios_filtro"
CACHE_PATH = TRAIN_DIR / "vectores.pt"

CCMT_TRAIN_PER_CLASS = 30
MANGO_TRAIN, BEANS_TRAIN = 240, 240
MAX_FALSE_ACCEPT = 0.05
L2_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
FOLDS = 5
THRESHOLD_GRID = [round(0.01 * i, 2) for i in range(1, 100)]

# Não plantas para o treino: mais categorias do que na avaliação (12 fotos cada, ~300 no total)
TRAIN_OTHER_GROUPS: list[tuple[str, str, list[str], int]] = [
    ("pessoa_de_costas", "from behind", ["from behind", "facing away", "back to the camera", "back view",
                                        "rear view"], 12),
    ("pessoas_rua", "people walking street", ["people", "person", "man", "woman"], 12),
    ("maos", "hands holding", ["hand"], 12),
    ("galinha", "chicken", ["chicken", "hen", "rooster"], 12),
    ("cabra", "goat", ["goat"], 12),
    ("vaca", "cow", ["cow", "cattle"], 12),
    ("cao", "dog", ["dog"], 12),
    ("gato", "cat", ["cat"], 12),
    ("comida", "plate of food", ["plate", "food"], 12),
    ("mota", "motorcycle", ["motorcycle", "motorbike"], 12),
    ("carro", "car street", ["car"], 12),
    ("bicicleta", "bicycle", ["bicycle", "bike"], 12),
    ("parede", "wall texture", ["wall"], 12),
    ("chao", "ground soil dirt", ["ground", "soil", "dirt", "sand"], 12),
    ("estrada", "dirt road", ["road", "street"], 12),
    ("ceu", "sky clouds", ["sky"], 12),
    ("papel", "paper notes", ["paper", "notebook", "handwrit", "document"], 12),
    ("livro", "book", ["book"], 12),
    ("telemovel", "smartphone", ["phone"], 12),
    ("computador", "laptop", ["laptop", "computer"], 12),
    ("ferramentas", "tools", ["tool", "hammer", "wrench", "screwdriver"], 12),
    ("casa", "house building", ["house", "building"], 12),
    ("quarto", "room interior", ["room", "interior", "kitchen"], 12),
    ("garrafa", "plastic bottle", ["bottle"], 12),
    ("tecido", "fabric", ["fabric", "cloth", "textile"], 12),
]

REJECT_GROUPS = ["manga", "feijao", "batata_doce", "nao_plantas"]


def group_of(path: Path) -> str:
    """Grupo de uma foto de treino, pelo prefixo do nome."""
    name = path.name
    for prefix, group in [("ccmt_", "ccmt"), ("manga_", "manga"), ("feijao_", "feijao"),
                          ("batata_doce_", "batata_doce"), ("outros_", "nao_plantas")]:
        if name.startswith(prefix):
            return group
    return "outro"


# ---------------------------------------------------------------- recolher

def collect(ccmt_dir: Path) -> None:
    """Junta as fotos de treino, excluindo tudo o que está nas pastas de avaliação."""
    import httpx

    forbidden = folder_hashes(FILTER_DIR / "aceitar", FILTER_DIR / "rejeitar", EXTERNAL_ROOT)
    print(f"Fotos de avaliação proibidas no treino: {len(forbidden)}")
    accept = Saver(TRAIN_DIR / "aceitar", exclude=forbidden)
    reject = Saver(TRAIN_DIR / "rejeitar", exclude=forbidden)
    rng = random.Random(SEED + 1)  # outra seed: amostras diferentes das de avaliação

    print("➡️  aceitar: CCMT")
    print(f"   {sum(prepare_accept(ccmt_dir, accept, per_class=CCMT_TRAIN_PER_CLASS).values())} novas")
    with httpx.Client(timeout=180, follow_redirects=True) as client:
        steps = [
            ("mangueira", lambda: sample_viewer_by_class(client, reject, MANGO_DATASET, "train", "label",
                                                         MANGO_TRAIN, "manga", rng, max_requests=400)),
            ("feijão", lambda: sample_viewer_by_class(client, reject, BEANS_DATASET, "train", "labels",
                                                      BEANS_TRAIN, "feijao", rng, max_requests=400)),
            ("batata-doce (todas as que sobram)", lambda: prepare_sweetpotato(
                reject, rng, quotas={"Leaf rust": 100, "alternaria_sweet_potato_leaf_spot": 100}, warn=False)),
            ("não plantas", lambda: sum(prepare_other(client, reject, rng, TRAIN_OTHER_GROUPS, pages=3).values())),
        ]
        for name, step in steps:
            print(f"➡️  rejeitar: {name}")
            try:
                print(f"   {step()} novas")
            except Exception as error:
                print(f"   ❌ {type(error).__name__}: {error}")

    counts: dict[str, int] = {}
    for folder in (TRAIN_DIR / "aceitar", TRAIN_DIR / "rejeitar"):
        for p in list_images(folder):
            counts[group_of(p)] = counts.get(group_of(p), 0) + 1
    print(f"\nFotos de treino por grupo: {counts}")
    write_train_sources(counts)


def write_train_sources(counts: dict[str, int]) -> None:
    text = f"""# Fontes das fotos de TREINO do linear probe

Gerado por `scripts/treinar_probe.py recolher`. Fora do Git. Nenhuma foto é igual às de
`data/filtro/` ou `data/filtro_externo/` (comparação por conteúdo).

| Grupo | Fotos | Origem | Licença |
|---|---|---|---|
| aceitar `ccmt_*` | {counts.get('ccmt', 0)} | CCMT Raw Data (local), {CCMT_TRAIN_PER_CLASS} por classe | Por confirmar (Mendeley) |
| rejeitar `manga_*` | {counts.get('manga', 0)} | https://huggingface.co/datasets/{MANGO_DATASET} | **CC BY-NC 3.0 — não comercial** |
| rejeitar `feijao_*` | {counts.get('feijao', 0)} | https://huggingface.co/datasets/{BEANS_DATASET} | MIT |
| rejeitar `batata_doce_*` | {counts.get('batata_doce', 0)} | https://huggingface.co/datasets/{SWEETPOTATO_DATASET} (só folhas) | Nenhuma declarada |
| rejeitar `outros_*` | {counts.get('nao_plantas', 0)} | Legendas: https://huggingface.co/datasets/{PEXELS_DATASET}; fotos: Pexels | CC BY-SA 4.0 / Licença Pexels |

⚠️ O probe treinado com `manga_*` (`models/clip_probe.pt`) herda a restrição **CC BY-NC**:
só pode ser usado sem fins comerciais. A versão `models/clip_probe_sem_manga.pt` não usa essas fotos.
"""
    (TRAIN_DIR / "FONTES.md").write_text(text, encoding="utf-8")


# ---------------------------------------------------------------- vectores do CLIP (com cache)

def embed_paths(paths: list[Path], encoder) -> torch.Tensor:
    """Vectores CLIP das fotos, guardando-os em cache pelo conteúdo (SHA-1) para não repetir."""
    from PIL import Image

    cache: dict[str, torch.Tensor] = torch.load(CACHE_PATH, weights_only=True) if CACHE_PATH.exists() else {}
    vectors, new = [], 0
    for i, path in enumerate(paths):
        key = sha1(path.read_bytes())
        if key not in cache:
            with Image.open(path) as img:
                cache[key] = encoder.encode(img)
            new += 1
            if new % 100 == 0:
                print(f"   ... {new} vectores novos ({i + 1}/{len(paths)})")
        vectors.append(cache[key])
    if new:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cache, CACHE_PATH)
    return torch.stack(vectors)


# ---------------------------------------------------------------- regressão logística (torch)

def balanced_weights(y: torch.Tensor) -> torch.Tensor:
    """Peso de cada exemplo para que 'aceitar' e 'rejeitar' contem o mesmo no total."""
    n, n_pos = len(y), float(y.sum())
    n_neg = n - n_pos
    return torch.where(y > 0.5, n / (2 * n_pos), n / (2 * n_neg))


def fit_logistic(X: torch.Tensor, y: torch.Tensor, l2: float, iters: int = 100):
    """Regressão logística com pesos equilibrados e regularização L2. Devolve (w, b, média, desvio)."""
    X, y = X.double(), y.double()
    mean, std = X.mean(0), X.std(0).clamp_min(1e-6)
    Z = (X - mean) / std
    weights = balanced_weights(y)
    w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([w, b], max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Z @ w + b, y, weight=weights)
        loss = loss + l2 * (w ** 2).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return w.detach().float(), float(b.detach()), mean.float(), std.float()


def predict(model, X: torch.Tensor) -> torch.Tensor:
    w, b, mean, std = model
    return torch.sigmoid(((X - mean) / std) @ w + b)


def stratified_folds(groups: list[str], k: int, seed: int) -> list[list[int]]:
    """Divide os índices em k partes, com cada grupo (dataset) espalhado por todas as partes."""
    rng = random.Random(seed)
    folds: list[list[int]] = [[] for _ in range(k)]
    for group in sorted(set(groups)):
        idx = [i for i, g in enumerate(groups) if g == group]
        rng.shuffle(idx)
        for j, i in enumerate(idx):
            folds[j % k].append(i)
    return folds


def out_of_fold_scores(X: torch.Tensor, y: torch.Tensor, groups: list[str], l2: float) -> torch.Tensor:
    """Pontuação de cada foto dada por um modelo que NÃO a viu no treino (validação cruzada)."""
    scores = torch.zeros(len(y))
    for fold in stratified_folds(groups, FOLDS, SEED):
        test = torch.tensor(fold)
        train = torch.tensor(sorted(set(range(len(y))) - set(fold)))
        scores[test] = predict(fit_logistic(X[train], y[train], l2), X[test])
    return scores


def pick_threshold(scores: torch.Tensor, y: torch.Tensor):
    """O limite mais baixo com falsos aceites ≤ 5% (None se nenhum servir)."""
    accept = scores[y > 0.5].tolist()
    reject = scores[y < 0.5].tolist()
    table = [compute_rates(accept, reject, t) for t in THRESHOLD_GRID]
    return suggest_threshold(table, MAX_FALSE_ACCEPT)


def train_variant(X, y, groups, name: str) -> dict:
    """Escolhe a regularização e o limite por validação cruzada e treina o modelo final."""
    best = None
    for l2 in L2_GRID:
        rates = pick_threshold(out_of_fold_scores(X, y, groups, l2), y)
        frr = rates.false_reject_rate if rates else 1.0
        print(f"   [{name}] L2={l2:g}: falsos rejeitados {100 * frr:.1f}% com falsos aceites ≤ 5%"
              + (f" (limite {rates.threshold:g})" if rates else " — nenhum limite serve"))
        if rates and (best is None or frr < best[1] - 1e-9 or (abs(frr - best[1]) < 1e-9 and l2 > best[0])):
            best = (l2, frr, rates)
    if best is None:
        raise RuntimeError(f"[{name}] nenhuma regularização consegue falsos aceites ≤ 5% na validação cruzada")
    l2, _, rates = best
    return {"l2": l2, "threshold": rates.threshold, "cv_rates": rates, "model": fit_logistic(X, y, l2)}


# ---------------------------------------------------------------- treinar

def train(settings) -> None:
    from app.vision.clip_filter import ClipImageEncoder, LinearProbe

    paths = list_images(TRAIN_DIR / "aceitar") + list_images(TRAIN_DIR / "rejeitar")
    if not paths:
        sys.exit("❌ Sem fotos de treino. Corre primeiro: python scripts/treinar_probe.py recolher")
    forbidden = folder_hashes(FILTER_DIR / "aceitar", FILTER_DIR / "rejeitar", EXTERNAL_ROOT)
    leaked = [p for p in paths if sha1(p.read_bytes()) in forbidden]
    if leaked:
        sys.exit(f"❌ {len(leaked)} fotos de treino são iguais a fotos de avaliação (ex.: {leaked[0].name}).")

    print(f"A carregar o CLIP {settings.clip_model} / {settings.clip_pretrained}...")
    encoder = ClipImageEncoder(settings.clip_model, settings.clip_pretrained, settings.clip_cache_dir)
    print(f"A calcular os vectores de {len(paths)} fotos de treino (com cache)...")
    X = embed_paths(paths, encoder)
    groups = [group_of(p) for p in paths]
    y = torch.tensor([1.0 if g == "ccmt" else 0.0 for g in groups])
    counts = {g: groups.count(g) for g in sorted(set(groups))}
    print(f"Fotos por grupo: {counts}")

    # Fotos de avaliação de "rejeitar" (só para o teste "deixar um dataset de fora")
    eval_reject = list_images(FILTER_DIR / "rejeitar")
    X_eval = embed_paths(eval_reject, encoder) if eval_reject else torch.zeros(0, X.shape[1])
    eval_groups = [group_of(p) for p in eval_reject]

    report: list[str] = []
    variants = {"clip_probe": None, "clip_probe_sem_manga": "manga"}
    for file_name, excluded in variants.items():
        keep = [i for i, g in enumerate(groups) if g != excluded]
        Xv, yv, gv = X[keep], y[keep], [groups[i] for i in keep]
        print(f"\n➡️  Variante {file_name} ({len(keep)} fotos)")
        result = train_variant(Xv, yv, gv, file_name)
        w, b, mean, std = result["model"]
        rates = result["cv_rates"]
        used = {g: gv.count(g) for g in sorted(set(gv))}
        licenses = ["CCMT: por confirmar", "feijão (Makerere): MIT", "batata-doce: sem licença declarada",
                    "Pexels: legendas CC BY-SA 4.0, fotos Licença Pexels"]
        if "manga" in used:
            licenses.append("MangoLeafBD: CC BY-NC 3.0 — o probe herda a restrição NÃO COMERCIAL")
        probe = LinearProbe(w, b, mean, std, {
            "clip_model": settings.clip_model,
            "clip_pretrained": settings.clip_pretrained,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "variant": file_name,
            "photos_per_group": used,
            "l2": result["l2"],
            "threshold": result["threshold"],
            "cv_false_accept_rate": round(rates.false_accept_rate, 4),
            "cv_false_reject_rate": round(rates.false_reject_rate, 4),
            "licenses": licenses,
            "non_commercial": "manga" in used,
        })
        out = ROOT / "models" / f"{file_name}.pt"
        probe.save(out)
        line = (f"{file_name}: L2={result['l2']:g}, limite (validação cruzada) = {result['threshold']:g}, "
                f"falsos aceites {100 * rates.false_accept_rate:.1f}%, falsos rejeitados "
                f"{100 * rates.false_reject_rate:.1f}% — guardado em {out.relative_to(ROOT)} "
                f"({out.stat().st_size / 1024:.0f} KB)")
        print("   " + line)
        report.append(line)

    # ------------------------------------------------ deixar um dataset de fora
    print("\n➡️  Teste 'deixar um dataset de fora' (variante completa)")
    report.append("\nDeixar um dataset de fora (o probe nunca viu esse dataset; limite escolhido sem ele):")
    header = f"{'dataset deixado de fora':24s} | {'limite':>6} | {'treino desse dataset':>22} | {'avaliação (data/filtro)':>24}"
    print(header)
    report.append(header)
    for held_out in REJECT_GROUPS:
        keep = [i for i, g in enumerate(groups) if g != held_out]
        out_idx = [i for i, g in enumerate(groups) if g == held_out]
        if not out_idx:
            continue
        result = train_variant(X[keep], y[keep], [groups[i] for i in keep], f"sem {held_out}")
        thr, model = result["threshold"], result["model"]
        s_train = predict(model, X[out_idx])
        ev_idx = [i for i, g in enumerate(eval_groups) if g == held_out]
        s_eval = predict(model, X_eval[ev_idx]) if ev_idx else torch.zeros(0)
        line = (f"{held_out:24s} | {thr:6.2f} | passam {int((s_train >= thr).sum()):3d}/{len(out_idx):<3d} "
                f"({100 * float((s_train >= thr).float().mean()):5.1f}%) | passam {int((s_eval >= thr).sum()):3d}/"
                f"{len(ev_idx):<3d} ({100 * float((s_eval >= thr).float().mean()) if ev_idx else 0:5.1f}%)")
        print(line)
        report.append(line)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "treino_probe.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"\nRelatório: {REPORT_DIR / 'treino_probe.txt'}")


def main() -> None:
    from app.config import get_settings
    from scripts.preparar_filtro import DEFAULT_CCMT

    parser = argparse.ArgumentParser(description="Treina o linear probe do filtro CLIP.")
    parser.add_argument("passo", choices=["recolher", "treinar"])
    parser.add_argument("--ccmt", type=Path, default=DEFAULT_CCMT)
    args = parser.parse_args()
    if args.passo == "recolher":
        collect(args.ccmt)
    else:
        train(get_settings())


if __name__ == "__main__":
    main()
