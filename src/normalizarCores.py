from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent

import numpy as np
import pandas as pd
from PIL import Image

IMAGES_DIR = BASE_DIR / "imagens"
MANIFESTS_DIR = Path("manifests")
RESULTS_DIR = Path("resultados")

# a referência precisa ser uma imagem do conjunto de treino (train.csv)
REFERENCE_PATH = (
    IMAGES_DIR
    / "NCT-CRC-HE-100K-NONORM"
    / "NORM"
    / "NORM-AAAWMSFI.tif"
)

def calcularEstatisticas(imagem):
    pixels = np.asarray(imagem, dtype=np.float32)

    media = pixels.mean(axis=(0,1))
    desvio = pixels.std(axis=(0,1))

    return media, desvio

def normalizarCores(imagem,mediaRef,desvioRef):
    pixels = np.asarray(imagem, dtype=np.float32)
    media, desvio = calcularEstatisticas(pixels)
    desvioSeguro = np.where(desvio == 0,1,desvio)

    pixelsNormalizados = ( (pixels - media) * (desvioRef/desvioSeguro) + mediaRef)

    pixelsNormalizados = np.clip(pixelsNormalizados, 0, 255)
    pixelsNormalizados = pixelsNormalizados.astype(np.uint8)
    return Image.fromarray(pixelsNormalizados)

def main():
    destinoDir = RESULTS_DIR / "normalizadas"
    destinoDir.mkdir(parents=True, exist_ok=True)

    with Image.open(REFERENCE_PATH) as imagem:
        referencia = imagem.convert("RGB")

    mediaRef, desvioRef = calcularEstatisticas(referencia)

    treino = pd.read_csv(MANIFESTS_DIR / "train.csv")

    # uma imagem de cada classe, só para inspecionar o efeito da normalização
    exemplos = treino.groupby("label").head(1)

    print(f"Imagem de referência: {REFERENCE_PATH}")
    print(f"Imagens para normalizar: {len(exemplos)}")

    for caminho in exemplos["image_path"]:
        caminho = IMAGES_DIR / caminho

        with Image.open(caminho) as imagem:
            original = imagem.convert("RGB")
            normalizada = normalizarCores(original, mediaRef, desvioRef)

        destino = destinoDir/f"normalizada_{caminho.stem}.png"
        normalizada.save(destino)

        print(f"Salva: {destino}")

if __name__ == "__main__":
    main()
