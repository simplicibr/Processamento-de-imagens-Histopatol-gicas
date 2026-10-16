from pathlib import Path

import numpy as np
from PIL import Image

DATA_DIR = Path("data")
RESULTS_DIR = Path("resultados")
REFERENCE_PATH = DATA_DIR/"paciente1.png"

EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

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
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with Image.open(REFERENCE_PATH) as imagem:
        referencia = imagem.convert("RGB")

    mediaRef, desvioRef = calcularEstatisticas(referencia)

    imagens = sorted(
        path
        for path in DATA_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in EXTENSIONS
        and path.resolve() != REFERENCE_PATH.resolve()
    )

    print(f"Imagem de referência: {REFERENCE_PATH}")
    print(f"Imagens para normalizar: {len(imagens)}")

    for caminho in imagens:
        with Image.open(caminho) as imagem:
            original = imagem.convert("RGB")
            normalizada = normalizarCores(original, mediaRef, desvioRef)

        destino = RESULTS_DIR/f"normalizada_{caminho.stem}.png"
        normalizada.save(destino)

        print(f"Salva: {destino}")

if __name__ == "__main__":
    main()
