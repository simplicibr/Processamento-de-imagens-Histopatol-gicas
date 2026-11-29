import csv
from pathlib import Path

import pandas as pd
from PIL import Image

IMAGES_DIR = Path("imagens")

MANIFESTS_DIR = Path("manifests")

RESULTS_DIR = Path("resultados")

MANIFEST_PATH = RESULTS_DIR / "manifesto.csv"

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    treino = pd.read_csv(MANIFESTS_DIR / "train.csv")
    validacao = pd.read_csv(MANIFESTS_DIR / "validation.csv")

    # as imagens do treino não podem aparecer na validação
    repetidas = set(treino["image_id"]) & set(validacao["image_id"])
    print(f"image_id presentes em treino e validação: {len(repetidas)}")

    imagens = pd.concat([treino, validacao], ignore_index=True)

    print(f"Imagens listadas nos manifestos: {len(imagens)}")

    rows = []

    for _, linha in imagens.iterrows():
        path = IMAGES_DIR / linha["image_path"]

        row = {
            "image_id": linha["image_id"],
            "arquivo": path.name,
            "caminho": path.as_posix(),
            "label": linha["label"],
            "split": linha["split"],
            "tamanho_bytes": "",
            "largura": "",
            "altura": "",
            "formato": "",
            "modo_cor": "",
            "valida": False,
        }

        try:
            row["tamanho_bytes"] = path.stat().st_size

            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                row["largura"] = image.width
                row["altura"] = image.height
                row["formato"] = image.format
                row["modo_cor"] = image.mode
                row["valida"] = True

        except Exception as error:
            print(f"\nErro ao ler {path}: {error}")

        rows.append(row)

    with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as file:
        fieldnames = [
            "image_id", "arquivo", "caminho", "label", "split",
            "tamanho_bytes", "largura", "altura", "formato", "modo_cor", "valida"
        ]

        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Manifesto salvo em: {MANIFEST_PATH}")

if __name__ == "__main__":
    main()
