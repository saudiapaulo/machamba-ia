"""Prepara as fotos para avaliar o filtro CLIP (data/filtro/aceitar e data/filtro/rejeitar).

O script só ACRESCENTA fotos: nunca apaga nem substitui ficheiros que já lá estejam.
Pode ser corrido várias vezes: cada grupo tem uma quota, e só descarrega o que falta.
Fotos repetidas (mesmo conteúdo, mesmo com nome diferente) são ignoradas.

ACEITAR  — 3 fotos aleatórias (seed 42) de cada classe do dataset CCMT local.
REJEITAR — amostras pequenas descarregadas do Hugging Face:
  - folhas de mangueira  (Project-AgML/MangoLeafBD_disease_classification)
  - folhas de feijão     (AI-Lab-Makerere/beans)
  - folhas de batata-doce (bazudde/Sweetpotato_images, só classes de folha)
  - coisas que não são plantas (CaptionEmporium/pexels-568k-internvl2: legendas
    no Hugging Face; as fotos vêm do servidor do Pexels)

Os datasets em formato parquet são lidos através da API pública do Hugging Face
(dataset viewer), linha a linha — assim não é preciso instalar pandas/pyarrow
nem descarregar o dataset inteiro.

Uso (na pasta do projecto, com o ambiente virtual activo):
    python scripts/preparar_filtro.py
    python scripts/preparar_filtro.py --ccmt "D:/outra/pasta/CCMT Dataset"
    python scripts/preparar_filtro.py --so-aceitar
"""

import argparse
import hashlib
import random
import re
import sys
import time
from io import BytesIO
from pathlib import Path

import httpx
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
FILTER_DIR = ROOT / "data" / "filtro"
DEFAULT_CCMT = (Path.home() / "Downloads" / "Dataset for Crop Pest and Disease Detection (1)"
                / "Dataset for Crop Pest and Disease Detection" / "Raw Data" / "CCMT Dataset")
VIEWER = "https://datasets-server.huggingface.co"
SEED = 42
# Tamanho mínimo do lado menor. As folhas de plantas podem ser mais pequenas
# (alguns datasets de folhas só têm ~200 px); as "não plantas" têm de ter 224 px.
LEAF_MIN_SIDE = 128
OTHER_MIN_SIDE = 224
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CCMT_PER_CLASS = 3
MANGO_DATASET, MANGO_TOTAL = "Project-AgML/MangoLeafBD_disease_classification", 20
BEANS_DATASET, BEANS_TOTAL = "AI-Lab-Makerere/beans", 15
SWEETPOTATO_DATASET = "bazudde/Sweetpotato_images"
SWEETPOTATO_LEAF_CLASSES = {"Leaf rust": 5, "alternaria_sweet_potato_leaf_spot": 5}  # "Root rot" fica de fora
PEXELS_DATASET = "CaptionEmporium/pexels-568k-internvl2"

# Coisas que não são plantas: (etiqueta, pesquisa, palavras obrigatórias na legenda, quantidade).
# A pesquisa do Hugging Face procura palavras soltas, por isso confirmamos na legenda
# que a foto é mesmo do tipo pedido.
OTHER_GROUPS: list[tuple[str, str, list[str], int]] = [
    ("pessoa_de_costas", "person from behind", ["from behind", "facing away", "back to the camera",
                                                "back view", "rear view"], 4),
    ("galinha", "chicken", ["chicken", "hen", "rooster"], 3),
    ("cabra", "goat", ["goat"], 2),
    ("cao", "dog", ["dog"], 2),
    ("comida", "plate of food", ["plate"], 3),
    ("mota", "motorcycle", ["motorcycle", "motorbike"], 3),
    ("carro", "car parked street", ["car"], 2),
    ("parede", "concrete wall", ["wall"], 2),
    ("ceu", "blue sky clouds", ["sky"], 2),
    ("papel", "handwritten notes paper", ["paper", "notebook", "handwrit"], 3),
    ("chao", "dirt ground soil", ["ground", "soil", "dirt", "sand"], 2),
    ("telemovel", "smartphone", ["phone"], 2),
]
# Legendas com estas palavras são excluídas: plantas (não queremos plantas no grupo
# "outras coisas") e caras (pediste pessoas de costas ou sem cara).
PLANT_WORDS = re.compile(r"\b(leaf|leaves|plants?|trees?|grass|flowers?|garden|forest|foliage|bush(es)?|crops?|"
                         r"fields?|vegetation|vegetables?|fruits?|salad|herbs?|moss|palm)\b")
FACE_WORDS = re.compile(r"\b(faces?|facial|smil\w*|portrait|looking at the camera|eyes|selfie|expression)\b")


# ---------------------------------------------------------------- utilidades

def slug(text: str) -> str:
    """'Leaf rust' → 'leaf_rust'."""
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def sha1(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def count_prefix(folder: Path, prefix: str) -> int:
    """Quantas fotos deste grupo já existem (pelo prefixo do nome)."""
    return sum(1 for p in list_images(folder) if p.name.startswith(prefix + "_"))


def image_size(data: bytes) -> tuple[int, int] | None:
    """Tamanho da imagem, ou None se não abrir."""
    try:
        with Image.open(BytesIO(data)) as img:
            img.load()
            return img.size
    except Exception:
        return None


def folder_hashes(*folders: Path) -> set[str]:
    """Conteúdo (SHA-1) de todas as fotos destas pastas."""
    return {sha1(p.read_bytes()) for folder in folders for p in list_images(folder)}


def shrink(data: bytes, max_side: int) -> bytes:
    """Reduz uma foto enorme para 'max_side' px no lado maior (JPEG). Fotos pequenas ficam iguais."""
    with Image.open(BytesIO(data)) as img:
        if max(img.size) <= max_side:
            return data
        img = img.convert("RGB")
        img.thumbnail((max_side, max_side), Image.BICUBIC)
        out = BytesIO()
        img.save(out, "JPEG", quality=90)
        return out.getvalue()


class Saver:
    """Grava fotos numa pasta sem repetir conteúdo e sem substituir ficheiros.

    exclude: fotos proibidas (ex.: as de avaliação, quando estamos a juntar fotos de treino).
    max_side: se indicado, fotos maiores são reduzidas antes de gravar.
    """

    def __init__(self, folder: Path, exclude: set[str] | None = None, max_side: int | None = None) -> None:
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.hashes = folder_hashes(folder) | (exclude or set())
        self.max_side = max_side

    def save(self, data: bytes, prefix: str, ext: str = ".jpg", min_side: int = LEAF_MIN_SIDE) -> bool:
        original_hash = sha1(data)
        if original_hash in self.hashes:
            return False  # já existe (com este ou outro nome) ou é proibida
        size = image_size(data)
        if size is None or min(size) < min_side:
            return False  # estragada ou pequena demais
        if self.max_side:
            stored = shrink(data, self.max_side)
            ext = ext if stored is data else ".jpg"
        else:
            stored = data
        i = 1
        while (path := self.folder / f"{prefix}_{i:03d}{ext}").exists():
            i += 1
        path.write_bytes(stored)
        self.hashes |= {original_hash, sha1(stored)}
        return True


def http_get(client: httpx.Client, url: str, params: dict | None = None, tries: int = 5) -> httpx.Response:
    """GET com novas tentativas: a rede pode falhar a meio.

    Se o servidor disser "429 Too Many Requests" (pedidos a mais), esperamos mais tempo.
    Erros 4xx que não sejam 429 não se repetem: tentar de novo não ajuda.
    """
    for attempt in range(1, tries + 1):
        try:
            response = client.get(url, params=params)
            response.raise_for_status()
            return response
        except (httpx.HTTPError, httpx.StreamError) as error:
            status = error.response.status_code if isinstance(error, httpx.HTTPStatusError) else None
            if attempt == tries or (status is not None and 400 <= status < 500 and status != 429):
                raise
            wait = 30 * attempt if status == 429 else 2 * attempt
            print(f"      (falha: {status or type(error).__name__}; espero {wait}s, tentativa {attempt + 1}/{tries})")
            time.sleep(wait)
    raise RuntimeError("inalcançável")


# ---------------------------------------------------------------- aceitar

def prepare_accept(ccmt_dir: Path, saver: Saver, per_class: int = CCMT_PER_CLASS) -> dict[str, int]:
    """Copia 'per_class' fotos aleatórias de cada classe do CCMT. Devolve quantas copiou por classe."""
    if not ccmt_dir.is_dir():
        raise FileNotFoundError(f"Não encontrei o dataset CCMT em {ccmt_dir}")
    added: dict[str, int] = {}
    for crop_dir in sorted(d for d in ccmt_dir.iterdir() if d.is_dir()):
        for disease_dir in sorted(d for d in crop_dir.iterdir() if d.is_dir()):
            prefix = f"ccmt_{slug(crop_dir.name)}_{slug(disease_dir.name)}"
            need = per_class - count_prefix(saver.folder, prefix)
            files = list_images(disease_dir)
            random.Random(f"{SEED}-{crop_dir.name}-{disease_dir.name}").shuffle(files)
            n = 0
            for path in files:
                if need <= 0:
                    break
                if saver.save(path.read_bytes(), prefix, path.suffix.lower()):
                    need -= 1
                    n += 1
            added[f"{crop_dir.name}/{disease_dir.name}"] = n
    return added


# ---------------------------------------------------------------- rejeitar: Hugging Face

def viewer_info(client: httpx.Client, dataset: str) -> dict:
    info = http_get(client, f"{VIEWER}/info", {"dataset": dataset}).json()["dataset_info"]
    return info["default"]


def sample_viewer_rows(client: httpx.Client, saver: Saver, dataset: str, split: str,
                       quotas: dict[str, int], key_of_row, rng: random.Random, max_requests: int = 80) -> int:
    """Tira fotos de um dataset parquet, linha a linha, até cumprir uma quota por grupo.

    quotas: {prefixo do ficheiro: quantidade}; key_of_row(row) diz a que prefixo a linha pertence
    (ou None para a ignorar). Lê blocos de 10 linhas em posições aleatórias.
    """
    num_rows = viewer_info(client, dataset)["splits"][split]["num_examples"]
    need = {prefix: quota - count_prefix(saver.folder, prefix) for prefix, quota in quotas.items()}
    added, requests = 0, 0
    while any(q > 0 for q in need.values()) and requests < max_requests:
        offset = rng.randrange(0, max(1, num_rows - 10))
        requests += 1
        try:
            rows = http_get(client, f"{VIEWER}/rows", {"dataset": dataset, "config": "default", "split": split,
                                                       "offset": offset, "length": 10}).json()["rows"]
        except httpx.HTTPStatusError as error:
            if error.response.status_code == 422:  # este bloco de linhas não pode ser lido: tenta outro
                continue
            raise
        for row in (r["row"] for r in rows):
            prefix = key_of_row(row)
            if need.get(prefix, 0) <= 0:
                continue
            if saver.save(http_get(client, row["image"]["src"]).content, prefix):
                need[prefix] -= 1
                added += 1
    missing = {p: q for p, q in need.items() if q > 0}
    if missing:
        print(f"   ⚠️  Não consegui completar: {missing}")
    return added


def sample_viewer_by_class(client: httpx.Client, saver: Saver, dataset: str, split: str, label_field: str,
                           total: int, prefix_base: str, rng: random.Random, must_include: str | None = None,
                           max_requests: int = 80) -> int:
    """Tira 'total' fotos espalhadas pelas classes de um dataset parquet."""
    names: list[str] = viewer_info(client, dataset)["features"][label_field]["names"]
    # Quotas por classe: divide o total; as que sobram vão primeiro para 'must_include'
    base, extra = divmod(total, len(names))
    order = sorted(range(len(names)), key=lambda i: (names[i] != must_include, names[i]))
    prefixes = [f"{prefix_base}_{slug(n)}" for n in names]
    quotas = {prefixes[i]: base + (1 if pos < extra else 0) for pos, i in enumerate(order)}
    return sample_viewer_rows(client, saver, dataset, split, quotas,
                              lambda row: prefixes[row[label_field]], rng, max_requests)


def prepare_sweetpotato(saver: Saver, rng: random.Random, quotas: dict[str, int] = SWEETPOTATO_LEAF_CLASSES,
                        warn: bool = True) -> int:
    """Batata-doce: os JPG estão soltos no repositório, por isso usamos o huggingface_hub."""
    from huggingface_hub import hf_hub_download, list_repo_files

    files = list_repo_files(SWEETPOTATO_DATASET, repo_type="dataset")
    added = 0
    for cls, quota in quotas.items():
        prefix = f"batata_doce_{slug(cls)}"
        need = quota - count_prefix(saver.folder, prefix)
        candidates = sorted(f for f in files if f"/images/{cls}/" in f and f.lower().endswith((".jpg", ".jpeg", ".png")))
        rng.shuffle(candidates)
        for name in candidates:
            if need <= 0:
                break
            path = hf_hub_download(SWEETPOTATO_DATASET, name, repo_type="dataset")
            if saver.save(Path(path).read_bytes(), prefix, Path(name).suffix.lower()):
                need -= 1
                added += 1
        if need > 0 and warn:
            print(f"   ⚠️  Batata-doce '{cls}': faltaram {need} fotos")
    return added


def caption_text(row: dict) -> str:
    return " ".join(str(row.get(k) or "") for k in ("alt", "title", "internvl2_caption")).lower()


def prepare_other(client: httpx.Client, saver: Saver, rng: random.Random,
                  groups: list[tuple[str, str, list[str], int]] = OTHER_GROUPS, pages: int = 1) -> dict[str, int]:
    """Coisas que não são plantas, escolhidas pela legenda (dataset de fotos do Pexels)."""
    added: dict[str, int] = {}
    for tag, query, required, quota in groups:
        prefix = f"outros_{tag}"
        need = quota - count_prefix(saver.folder, prefix)
        added[tag] = 0
        if need <= 0:
            continue
        rows = []
        for page in range(pages):  # cada página tem até 100 resultados da pesquisa
            rows += http_get(client, f"{VIEWER}/search", {
                "dataset": PEXELS_DATASET, "config": "default", "split": "train",
                "query": query, "offset": 100 * page, "length": 100}).json()["rows"]
        candidates = []
        for row in (r["row"] for r in rows):
            text = caption_text(row)
            if row.get("type") != "photo" or not any(w in text for w in required):
                continue
            if PLANT_WORDS.search(text) or FACE_WORDS.search(text):
                continue
            candidates.append(row)
        rng.shuffle(candidates)
        for row in candidates:
            if need <= 0:
                break
            # Pedimos ao Pexels uma versão com 640 px de largura (o original pode ter 6000 px)
            url = row["url"].split("?")[0] + "?auto=compress&cs=tinysrgb&w=640"
            if saver.save(http_get(client, url).content, prefix, min_side=OTHER_MIN_SIDE):
                need -= 1
                added[tag] += 1
        if need > 0:
            print(f"   ⚠️  '{tag}': só encontrei {quota - need} de {quota} fotos adequadas")
    return added


# ---------------------------------------------------------------- aceitar: fontes externas (só teste)

EXTERNAL_DIR = ROOT / "data" / "filtro_externo" / "aceitar"
# (pasta, dataset, licença, descrição, quota, função que diz se a linha serve)
EXTERNAL_GROUPS = [
    ("mandioca_malawi", "Project-AgML/image_safari_cassava_qed_lilongwe", "CC BY-SA 4.0",
     "fotos de campo de mandioca, QED Lilongwe (Malawi), projecto Image Safari, sem etiquetas de doença",
     30, lambda row: True),
    ("mandioca_dsa2023", "andrewkatumba/cassava_leaf_diseases_dsa_2023", "CC BY-SA 4.0",
     "folhas de mandioca (classes cbsd, cmd, healthy); o cartão não indica o país", 30, lambda row: True),
    ("milho_tanzania", "Project-AgML/maize_disease_classification", "CC BY 4.0",
     "milho de campo, Tanzânia (Mduma & Mayo; classes Healthy, MLN, MSV)", 30, lambda row: True),
    ("tomate_nigeria", "Project-AgML/tuta_absoluta_tomato_leaf_classification", "MIT",
     "folhas de tomate de 3 machambas de Yobe (Nigéria), saudáveis ou com Tuta absoluta", 30, lambda row: True),
    ("plantvillage_milho", "geraldmc/plantvillage-full", "CC0 1.0",
     "PlantVillage (fundo de laboratório), só a cultura do milho",
     20, lambda row: "corn" in str(row.get("host", "")).lower()),
    ("plantvillage_tomate", "geraldmc/plantvillage-full", "CC0 1.0",
     "PlantVillage (fundo de laboratório), só a cultura do tomate",
     20, lambda row: "tomato" in str(row.get("host", "")).lower()),
]


def prepare_external(client: httpx.Client, rng: random.Random) -> dict[str, int]:
    """Fotos de milho, mandioca e tomate de fora do CCMT — SÓ para testar, nunca para treinar."""
    added: dict[str, int] = {}
    for folder, dataset, _, _, quota, accepts in EXTERNAL_GROUPS:
        saver = Saver(EXTERNAL_DIR / folder, max_side=1024)  # algumas fotos têm 4600 px
        try:
            added[folder] = sample_viewer_rows(client, saver, dataset, "train", {folder: quota},
                                               lambda row, a=accepts, f=folder: f if a(row) else None,
                                               rng, max_requests=150)
        except Exception as error:
            added[folder] = 0
            print(f"   ❌ {folder} ({dataset}) falhou: {type(error).__name__}: {error}")
    lines = ["# Fontes das fotos externas de \"aceitar\" (só para teste do filtro)", "",
             "Nunca usar para treinar. Fora do Git. Fotos maiores do que 1024 px foram reduzidas.", "",
             "| Pasta | Fotos | Dataset | Licença | Descrição |", "|---|---|---|---|---|"]
    for folder, dataset, license_, desc, _, _ in EXTERNAL_GROUPS:
        n = len(list_images(EXTERNAL_DIR / folder))
        lines.append(f"| `{folder}/` | {n} | https://huggingface.co/datasets/{dataset} | {license_} | {desc} |")
    lines += ["| `autor/` | (a juntar) | Fotos de telemóvel do autor | — | — |", ""]
    (EXTERNAL_DIR.parent / "FONTES.md").write_text("\n".join(lines), encoding="utf-8")
    return added


# ---------------------------------------------------------------- FONTES.md

def write_sources(accept_dir: Path, reject_dir: Path) -> Path:
    accept = list_images(accept_dir)
    reject = list_images(reject_dir)
    n_ccmt = sum(p.name.startswith("ccmt_") for p in accept)

    def n(prefix: str) -> int:
        return sum(p.name.startswith(prefix) for p in reject)

    text = f"""# Fontes das fotos de avaliação do filtro CLIP

Estas fotos servem **só para avaliar o filtro localmente** (`scripts/avaliar_filtro.py`).
Não vão para o Git (`data/filtro/` está no `.gitignore`) e não devem ser redistribuídas.
Gerado por `scripts/preparar_filtro.py`.

## aceitar/ — {len(accept)} fotos

| Grupo | Fotos | Origem | Licença |
|---|---|---|---|
| Fotos já existentes (não criadas pelo script) | {len(accept) - n_ccmt} | Pasta do autor | — |
| `ccmt_*` | {n_ccmt} | Crop Pest and Disease Detection (CCMT), Raw Data — https://data.mendeley.com/datasets/bwh3zbpkpv — {CCMT_PER_CLASS} por classe, seed {SEED} | **Por confirmar** na página do Mendeley (a verificação automática falhou) |

## rejeitar/ — {len(reject)} fotos

| Grupo | Fotos | Origem | Licença |
|---|---|---|---|
| `manga_*` | {n("manga_")} | https://huggingface.co/datasets/{MANGO_DATASET} (8 classes, incluindo Healthy) | CC BY-NC 3.0 (uso não comercial) |
| `feijao_*` | {n("feijao_")} | https://huggingface.co/datasets/{BEANS_DATASET} | MIT |
| `batata_doce_*` | {n("batata_doce_")} | https://huggingface.co/datasets/{SWEETPOTATO_DATASET} (só "Leaf rust" e "alternaria_sweet_potato_leaf_spot"; "Root rot" excluído) | **Nenhuma licença declarada** no Hugging Face — usar só para avaliação local |
| `outros_*` | {n("outros_")} | Legendas: https://huggingface.co/datasets/{PEXELS_DATASET}; fotos: servidor do Pexels (images.pexels.com), versão de 640 px | Legendas: CC BY-SA 4.0. Fotos: Licença Pexels (https://www.pexels.com/license/) |

Os grupos `outros_*` foram escolhidos pela legenda, excluindo legendas que falam de
plantas ou de caras. A legenda pode estar errada: **revê estas fotos à mão** antes de
confiar nos resultados.

⚠️ **MangoLeafBD é CC BY-NC (não comercial).** Qualquer modelo treinado com fotos deste
dataset (ex.: o linear probe `models/clip_probe.pt`) herda essa restrição: só pode ser
usado sem fins comerciais.
"""
    path = FILTER_DIR / "FONTES.md"
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------- principal

def main() -> None:
    parser = argparse.ArgumentParser(description="Prepara as fotos para avaliar o filtro CLIP.")
    parser.add_argument("--ccmt", type=Path, default=DEFAULT_CCMT, help="pasta 'CCMT Dataset' da Raw Data")
    parser.add_argument("--so-aceitar", action="store_true", help="só prepara a pasta 'aceitar'")
    parser.add_argument("--externo", action="store_true",
                        help="só prepara data/filtro_externo/aceitar (milho, mandioca e tomate de fora do CCMT)")
    args = parser.parse_args()

    if args.externo:
        print("➡️  ACEITAR EXTERNO (só para teste)")
        with httpx.Client(timeout=180, follow_redirects=True) as client:
            for folder, n in prepare_external(client, random.Random(SEED)).items():
                print(f"   {folder}: {n} fotos novas, {len(list_images(EXTERNAL_DIR / folder))} no total")
        print(f"Fontes e licenças: {EXTERNAL_DIR.parent / 'FONTES.md'}")
        return

    accept_dir, reject_dir = FILTER_DIR / "aceitar", FILTER_DIR / "rejeitar"
    failures: list[str] = []

    print("➡️  ACEITAR (dataset CCMT local)")
    try:
        added = prepare_accept(args.ccmt, Saver(accept_dir))
        print(f"   {sum(added.values())} fotos novas")
    except Exception as error:
        failures.append(f"CCMT: {error}")
        print(f"   ❌ {error}")

    # Garantias pedidas: os casos problemáticos têm de estar representados
    if count_prefix(accept_dir, "ccmt_cassava_healthy") < 3:
        print("   ⚠️  Há menos de 3 fotos de mandioca saudável!")
    if sum(p.name.startswith("ccmt_cashew_") for p in list_images(accept_dir)) < 3:
        print("   ⚠️  Há menos de 3 fotos de caju!")

    if not args.so_aceitar:
        rng = random.Random(SEED)
        saver = Saver(reject_dir)
        with httpx.Client(timeout=120, follow_redirects=True) as client:
            steps = [
                ("folhas de mangueira", lambda: sample_viewer_by_class(
                    client, saver, MANGO_DATASET, "train", "label", MANGO_TOTAL, "manga", rng, must_include="Healthy")),
                ("folhas de feijão", lambda: sample_viewer_by_class(
                    client, saver, BEANS_DATASET, "train", "labels", BEANS_TOTAL, "feijao", rng, must_include="healthy")),
                ("folhas de batata-doce", lambda: prepare_sweetpotato(saver, rng)),
                ("coisas que não são plantas", lambda: prepare_other(client, saver, rng)),
            ]
            for name, step in steps:
                print(f"➡️  REJEITAR: {name}")
                try:
                    result = step()
                    total = sum(result.values()) if isinstance(result, dict) else result
                    print(f"   {total} fotos novas")
                except Exception as error:
                    failures.append(f"{name}: {type(error).__name__}: {error}")
                    print(f"   ❌ Falhou: {type(error).__name__}: {error}")

    sources = write_sources(accept_dir, reject_dir)
    print(f"\nTotal: {len(list_images(accept_dir))} em aceitar, {len(list_images(reject_dir))} em rejeitar")
    print(f"Fontes e licenças: {sources}")
    if failures:
        print("\n⚠️  Partes que falharam (corre o script outra vez para tentar de novo):")
        for f in failures:
            print(f"   - {f}")
        sys.exit(1)


if __name__ == "__main__":
    main()
