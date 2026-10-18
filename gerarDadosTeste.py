import random
from pathlib import Path

import pandas as pd
from PIL import Image

DATA_DIR = Path("data")
TILES_DIR = DATA_DIR / "tiles"
PARTICOES_PATH = DATA_DIR / "particoes.csv"

TAMANHO_TILE = 224
SEED = 42
PROPORCAO_ROTULOS_TROCADOS = 0.2

# Classes FICTÍCIAS, só para testar o código. Não são diagnósticos.
CLASSES = {
    "paciente1": "classe_a",
    "paciente2": "classe_a",
    "paciente3": "classe_b",
    "paciente4": "classe_b",
}

# 12 tiles por imagem: 8 treino, 2 validação, 2 teste
SPLITS = ["train"] * 8 + ["val"] * 2 + ["test"] * 2

def recortarTile(imagem):
    largura, altura = imagem.size

    x = random.randint(0, largura - TAMANHO_TILE)
    y = random.randint(0, altura - TAMANHO_TILE)

    return imagem.crop((x, y, x + TAMANHO_TILE, y + TAMANHO_TILE))

def trocarClasse(classe):
    if classe == "classe_a":
        return "classe_b"

    return "classe_a"

def main():
    TILES_DIR.mkdir(parents=True, exist_ok=True)
    random.seed(SEED)

    linhas = []

    for nome, classe in CLASSES.items():
        caminhos = list(DATA_DIR.glob(f"{nome}.*"))

        if not caminhos:
            print(f"Imagem não encontrada: {nome}")
            continue

        with Image.open(caminhos[0]) as imagem:
            imagem = imagem.convert("RGB")

        for indice, split in enumerate(SPLITS, start=1):
            destino = TILES_DIR / f"{nome}_tile{indice:02d}.png"
            recortarTile(imagem).save(destino)

            classeFinal = classe

            # troca alguns rótulos de propósito para gerar erros no teste
            if random.random() < PROPORCAO_ROTULOS_TROCADOS:
                classeFinal = trocarClasse(classe)

            linhas.append({
                "caminho": destino.as_posix(),
                "classe": classeFinal,
                "split": split,
            })

    particoes = pd.DataFrame(linhas)
    particoes.to_csv(PARTICOES_PATH, index=False)

    print(f"Tiles gerados: {len(particoes)}")
    print(particoes.groupby(["split", "classe"]).size())
    print(f"Partições salvas em: {PARTICOES_PATH}")

if __name__ == "__main__":
    main()
