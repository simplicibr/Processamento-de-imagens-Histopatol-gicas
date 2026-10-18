import json
import platform
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from normalizarCores import calcularEstatisticas, normalizarCores

DATA_DIR = Path("data")
RESULTS_DIR = Path("resultados")
PARTICOES_PATH = DATA_DIR / "particoes.csv"
REFERENCE_PATH = DATA_DIR / "paciente1.png"

TAMANHO = (128, 128)
SEED = 42
NORMALIZAR = False

def extrairFeatures(imagem):
    rgb = np.asarray(imagem, dtype=np.float32)
    hsv = np.asarray(imagem.convert("HSV"), dtype=np.float32)

    features = []

    for pixels in (rgb, hsv):
        features += list(pixels.mean(axis=(0, 1)))
        features += list(pixels.std(axis=(0, 1)))

    for canal in range(3):
        histograma, _ = np.histogram(rgb[:, :, canal], bins=8, range=(0, 255))
        features += list(histograma / histograma.sum())

    return features

def carregarImagem(caminho, estatisticasRef):
    with Image.open(caminho) as imagem:
        imagem = imagem.convert("RGB")

    if estatisticasRef is not None:
        imagem = normalizarCores(imagem, *estatisticasRef)

    return imagem.resize(TAMANHO)

def calcularFeatures(particao, estatisticasRef):
    features = []
    imagens = []

    for caminho in particao["caminho"]:
        imagem = carregarImagem(caminho, estatisticasRef)
        features.append(extrairFeatures(imagem))
        imagens.append(imagem)

    return np.array(features), imagens

def salvarMatriz(yReal, yPred, classes):
    matriz = confusion_matrix(yReal, yPred, labels=classes)

    pd.DataFrame(matriz, index=classes, columns=classes).to_csv(
        RESULTS_DIR / "matriz_confusao.csv"
    )

    ConfusionMatrixDisplay(matriz, display_labels=classes).plot(cmap="Blues")
    plt.title("Matriz de confusão (teste)")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "matriz_confusao.png")
    plt.close()

def salvarErros(teste, yPred, imagens):
    erros = teste.assign(predito=yPred)
    erros = erros[erros["classe"] != erros["predito"]]
    erros.to_csv(RESULTS_DIR / "erros_teste.csv", index=False)

    print(f"Erros no teste: {len(erros)}")

    indices = list(erros.index[:8])

    if not indices:
        return

    fig, eixos = plt.subplots(1, len(indices), figsize=(3 * len(indices), 3), squeeze=False)

    for ax, indice in zip(eixos[0], indices):
        ax.imshow(imagens[indice])
        ax.set_title(f"real: {teste.loc[indice, 'classe']}\npred: {yPred[indice]}")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "erros_teste.png")
    plt.close()

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    random.seed(SEED)
    np.random.seed(SEED)

    particoes = pd.read_csv(PARTICOES_PATH)
    classes = sorted(particoes["classe"].unique())

    treino = particoes[particoes["split"] == "train"].reset_index(drop=True)
    validacao = particoes[particoes["split"] == "val"].reset_index(drop=True)
    teste = particoes[particoes["split"] == "test"].reset_index(drop=True)

    print(f"Treino: {len(treino)} | Validação: {len(validacao)} | Teste: {len(teste)}")

    estatisticasRef = None

    if NORMALIZAR:
        with Image.open(REFERENCE_PATH) as imagem:
            estatisticasRef = calcularEstatisticas(imagem.convert("RGB"))

    inicio = time.perf_counter()
    xTreino, _ = calcularFeatures(treino, estatisticasRef)
    xValidacao, _ = calcularFeatures(validacao, estatisticasRef)
    xTeste, imagensTeste = calcularFeatures(teste, estatisticasRef)
    tempoFeatures = time.perf_counter() - inicio

    modelo = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    )

    inicio = time.perf_counter()
    modelo.fit(xTreino, treino["classe"])
    tempoTreino = time.perf_counter() - inicio

    print("\n=== Validação ===")
    yValidacao = modelo.predict(xValidacao)
    print(classification_report(validacao["classe"], yValidacao, labels=classes, zero_division=0))

    inicio = time.perf_counter()
    yTeste = modelo.predict(xTeste)
    tempoInferencia = time.perf_counter() - inicio

    print("=== Teste ===")
    print(classification_report(teste["classe"], yTeste, labels=classes, zero_division=0))

    metricas = classification_report(
        teste["classe"], yTeste, labels=classes, output_dict=True, zero_division=0
    )

    with (RESULTS_DIR / "metricas_teste.json").open("w", encoding="utf-8") as file:
        json.dump(metricas, file, indent=2, ensure_ascii=False)

    salvarMatriz(teste["classe"], yTeste, classes)
    salvarErros(teste, yTeste, imagensTeste)

    registro = {
        "seed": SEED,
        "normalizar_cores": NORMALIZAR,
        "imagem_referencia": str(REFERENCE_PATH) if NORMALIZAR else None,
        "tamanho_imagem": TAMANHO,
        "modelo": str(modelo),
        "quantidade": {
            "treino": len(treino),
            "validacao": len(validacao),
            "teste": len(teste),
        },
        "versoes": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "pillow": Image.__version__,
        },
        "custo": {
            "tempo_features_s": round(tempoFeatures, 2),
            "tempo_treino_s": round(tempoTreino, 2),
            "tempo_inferencia_s": round(tempoInferencia, 4),
        },
    }

    with (RESULTS_DIR / "registro_execucao.json").open("w", encoding="utf-8") as file:
        json.dump(registro, file, indent=2, ensure_ascii=False)

    print(f"\nResultados salvos em: {RESULTS_DIR}")

if __name__ == "__main__":
    main()
