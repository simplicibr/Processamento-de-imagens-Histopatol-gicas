import io
import json
import os
import platform
import random
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from PIL import Image, ImageFilter
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, f1_score

from normalizarCores import calcularEstatisticas, normalizarCores, IMAGES_DIR, REFERENCE_PATH

MANIFESTS_DIR = Path("manifests")
RESULTS_DIR = Path("resultados")

SEED = 42
# rode com:  python baseline.py --normalizar  para ligar a normalização de cor
NORMALIZAR = "--normalizar" in sys.argv

# cada configuração salva seus resultados em uma pasta própria
SAIDA_DIR = RESULTS_DIR / ("normalizado" if NORMALIZAR else "baseline")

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

def lerParametros(texto):
    # exemplo: "brightness=0.15;contrast=1.20"
    parametros = {}

    for item in texto.split(";"):
        nome, valor = item.split("=")
        parametros[nome] = float(valor)

    return parametros

def aplicarPerturbacao(imagem, tipo, parametros, seed):
    valores = lerParametros(parametros)

    if tipo == "brightness_contrast":
        pixels = np.asarray(imagem, dtype=np.float32) / 255
        pixels = (pixels - 0.5) * valores["contrast"] + 0.5 + valores["brightness"]
        pixels = np.clip(pixels, 0, 1) * 255
        return Image.fromarray(pixels.astype(np.uint8))

    if tipo == "jpeg":
        buffer = io.BytesIO()
        imagem.save(buffer, format="JPEG", quality=int(valores["quality"]))
        buffer.seek(0)
        return Image.open(buffer).convert("RGB")

    if tipo == "gaussian_blur":
        return imagem.filter(ImageFilter.GaussianBlur(radius=valores["sigma"]))

    if tipo == "gaussian_noise":
        gerador = np.random.default_rng(int(seed))
        pixels = np.asarray(imagem, dtype=np.float32)
        ruido = gerador.normal(0, valores["stddev"], pixels.shape)
        pixels = np.clip(pixels + ruido, 0, 255)
        return Image.fromarray(pixels.astype(np.uint8))

    raise ValueError(f"Perturbação desconhecida: {tipo}")

def carregarImagem(linha, estatisticasRef):
    with Image.open(IMAGES_DIR / linha["image_path"]) as imagem:
        imagem = imagem.convert("RGB")

    if linha["perturbation"] != "none":
        imagem = aplicarPerturbacao(
            imagem, linha["perturbation"], linha["parameters"], linha["seed"]
        )

    if estatisticasRef is not None:
        imagem = normalizarCores(imagem, *estatisticasRef)

    return imagem

def calcularFeatures(manifesto, estatisticasRef):
    print(f"Calculando features de {len(manifesto)} imagens...")

    features = []

    for _, linha in manifesto.iterrows():
        imagem = carregarImagem(linha, estatisticasRef)
        features.append(extrairFeatures(imagem))

    return np.array(features)

def predizer(modelo, x):
    probabilidades = modelo.predict_proba(x)

    yPred = modelo.classes_[probabilidades.argmax(axis=1)]
    confianca = probabilidades.max(axis=1)

    return yPred, confianca

def salvarPredicoes(manifesto, yPred, confianca, nomeArquivo):
    predicoes = pd.DataFrame({
        "image_id": manifesto["image_id"],
        "predicted_label": yPred,
        "confidence": confianca.round(6),
    })

    predicoes.to_csv(SAIDA_DIR / nomeArquivo, index=False)

def salvarMatriz(yReal, yPred, classes, nome):
    matriz = confusion_matrix(yReal, yPred, labels=classes)

    pd.DataFrame(matriz, index=classes, columns=classes).to_csv(
        SAIDA_DIR / f"matriz_confusao_{nome}.csv"
    )

    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(matriz, display_labels=classes).plot(cmap="Blues", ax=ax)
    ax.set_title(f"Matriz de confusão ({nome})")
    plt.tight_layout()
    plt.savefig(SAIDA_DIR / f"matriz_confusao_{nome}.png")
    plt.close()

def salvarExemplos(manifesto, yPred, estatisticasRef, nome):
    manifesto = manifesto.assign(predito=yPred)
    erros = manifesto[manifesto["label"] != manifesto["predito"]]
    acertos = manifesto[manifesto["label"] == manifesto["predito"]]

    erros.to_csv(SAIDA_DIR / f"erros_{nome}.csv", index=False)

    print(f"Erros em {nome}: {len(erros)}")

    quantidade = 6

    grupos = [
        ("Erro", erros.sample(min(len(erros), quantidade), random_state=SEED)),
        ("Acerto", acertos.sample(min(len(acertos), quantidade), random_state=SEED)),
    ]

    fig, eixos = plt.subplots(2, quantidade, figsize=(3 * quantidade, 6.5), squeeze=False)

    for ax in eixos.ravel():
        ax.axis("off")

    for linhaEixos, (titulo, grupo) in zip(eixos, grupos):
        for ax, (_, linha) in zip(linhaEixos, grupo.iterrows()):
            ax.imshow(carregarImagem(linha, estatisticasRef))
            ax.set_title(
                f"{titulo}\nreal: {linha['label']} | pred: {linha['predito']}\n{linha['perturbation']}",
                fontsize=8,
            )

    plt.tight_layout()
    plt.savefig(SAIDA_DIR / f"exemplos_{nome}.png")
    plt.close()

def main():
    SAIDA_DIR.mkdir(parents=True, exist_ok=True)

    random.seed(SEED)
    np.random.seed(SEED)

    treino = pd.read_csv(MANIFESTS_DIR / "train.csv")
    validacao = pd.read_csv(MANIFESTS_DIR / "validation.csv")
    robustez = pd.read_csv(MANIFESTS_DIR / "robustness.csv")

    # a robustez usa as imagens da validação, com a perturbação indicada no manifesto
    robustez = robustez.rename(columns={"source_image_path": "image_path"})
    treino["perturbation"] = "none"
    validacao["perturbation"] = "none"

    classes = sorted(treino["label"].unique())

    print(f"Treino: {len(treino)} | Validação: {len(validacao)} | Robustez: {len(robustez)}")
    print(f"Normalizar cores: {NORMALIZAR}")

    estatisticasRef = None

    if NORMALIZAR:
        with Image.open(REFERENCE_PATH) as imagem:
            estatisticasRef = calcularEstatisticas(imagem.convert("RGB"))

    inicio = time.perf_counter()
    xTreino = calcularFeatures(treino, estatisticasRef)
    tempoFeaturesTreino = time.perf_counter() - inicio

    modelo = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    )

    inicio = time.perf_counter()
    modelo.fit(xTreino, treino["label"])
    tempoTreino = time.perf_counter() - inicio

    inicio = time.perf_counter()
    xValidacao = calcularFeatures(validacao, estatisticasRef)
    yValidacao, confValidacao = predizer(modelo, xValidacao)
    tempoValidacao = time.perf_counter() - inicio

    print("\n=== Validação ===")
    print(classification_report(validacao["label"], yValidacao, labels=classes, zero_division=0))

    inicio = time.perf_counter()
    xRobustez = calcularFeatures(robustez, estatisticasRef)
    yRobustez, confRobustez = predizer(modelo, xRobustez)
    tempoRobustez = time.perf_counter() - inicio

    print("=== Robustez ===")
    print(classification_report(robustez["label"], yRobustez, labels=classes, zero_division=0))

    f1Validacao = f1_score(validacao["label"], yValidacao, labels=classes, average="macro", zero_division=0)
    f1Robustez = f1_score(robustez["label"], yRobustez, labels=classes, average="macro", zero_division=0)

    print(f"F1-macro validação: {f1Validacao:.4f}")
    print(f"F1-macro robustez: {f1Robustez:.4f}")
    print(f"Queda de F1-macro: {f1Validacao - f1Robustez:.4f}")

    f1PorPerturbacao = {}

    for tipo in sorted(robustez["perturbation"].unique()):
        mascara = (robustez["perturbation"] == tipo).values

        f1PorPerturbacao[tipo] = float(f1_score(
            robustez["label"][mascara], yRobustez[mascara],
            labels=classes, average="macro", zero_division=0
        ))

        print(f"F1-macro em {tipo}: {f1PorPerturbacao[tipo]:.4f}")

    salvarPredicoes(validacao, yValidacao, confValidacao, "predictions_validation.csv")
    salvarPredicoes(robustez, yRobustez, confRobustez, "predictions_robustness.csv")

    metricas = {
        "f1_macro_validacao": float(f1Validacao),
        "f1_macro_robustez": float(f1Robustez),
        "queda_f1_macro": float(f1Validacao - f1Robustez),
        "f1_macro_por_perturbacao": f1PorPerturbacao,
        "validacao": classification_report(
            validacao["label"], yValidacao, labels=classes, output_dict=True, zero_division=0
        ),
        "robustez": classification_report(
            robustez["label"], yRobustez, labels=classes, output_dict=True, zero_division=0
        ),
    }

    with (SAIDA_DIR / "metricas.json").open("w", encoding="utf-8") as file:
        json.dump(metricas, file, indent=2, ensure_ascii=False)

    salvarMatriz(validacao["label"], yValidacao, classes, "validacao")
    salvarMatriz(robustez["label"], yRobustez, classes, "robustez")

    salvarExemplos(validacao, yValidacao, estatisticasRef, "validacao")
    salvarExemplos(robustez, yRobustez, estatisticasRef, "robustez")

    registro = {
        "seed": SEED,
        "normalizar_cores": NORMALIZAR,
        "imagem_referencia": str(REFERENCE_PATH) if NORMALIZAR else None,
        "modelo": str(modelo),
        "quantidade": {
            "treino": len(treino),
            "validacao": len(validacao),
            "robustez": len(robustez),
        },
        "versoes": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "pillow": Image.__version__,
        },
        "hardware": {
            "sistema": platform.platform(),
            "nucleos_cpu": os.cpu_count(),
            "gpu": False,
        },
        "custo": {
            "tempo_features_treino_s": round(tempoFeaturesTreino, 2),
            "tempo_treino_s": round(tempoTreino, 2),
            "tempo_inferencia_validacao_s": round(tempoValidacao, 2),
            "tempo_inferencia_robustez_s": round(tempoRobustez, 2),
        },
    }

    with (SAIDA_DIR / "registro_execucao.json").open("w", encoding="utf-8") as file:
        json.dump(registro, file, indent=2, ensure_ascii=False)

    print(f"\nResultados salvos em: {SAIDA_DIR}")

if __name__ == "__main__":
    main()
