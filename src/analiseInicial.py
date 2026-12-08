from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from baseline import aplicarPerturbacao
from normalizarCores import calcularEstatisticas, normalizarCores, IMAGES_DIR, REFERENCE_PATH

MANIFESTS_DIR = Path("manifests")
RESULTS_DIR = Path("resultados")
SAIDA_DIR = RESULTS_DIR / "analise_inicial"

SEED = 42

def carregarImagem(caminho):
    with Image.open(IMAGES_DIR / caminho) as imagem:
        return imagem.convert("RGB")

def distribuicaoClasses(treino, validacao, robustez, classes):
    tabela = pd.DataFrame({
        "treino": treino["label"].value_counts(),
        "validacao": validacao["label"].value_counts(),
    }).reindex(classes).fillna(0).astype(int)

    tabela.to_csv(SAIDA_DIR / "distribuicao_classes.csv")

    # quantas imagens de cada classe recebem cada perturbação
    tabelaRobustez = pd.crosstab(robustez["perturbation"], robustez["label"])
    tabelaRobustez = tabelaRobustez.reindex(columns=classes, fill_value=0)

    tabelaRobustez.to_csv(SAIDA_DIR / "distribuicao_robustez.csv")

    print("Distribuição de classes:")
    print(tabela.T)
    print("\nPerturbações por classe (robustness.csv):")
    print(tabelaRobustez)

    fig, eixos = plt.subplots(1, 2, figsize=(14, 4.5))
    posicao = np.arange(len(classes))

    eixos[0].bar(posicao - 0.2, tabela["treino"], width=0.4, label="treino")
    eixos[0].bar(posicao + 0.2, tabela["validacao"], width=0.4, label="validação")
    eixos[0].set_title("Imagens por classe")

    base = np.zeros(len(classes))

    for perturbacao, linha in tabelaRobustez.iterrows():
        eixos[1].bar(posicao, linha.values, bottom=base, label=perturbacao)
        base += linha.values

    eixos[1].set_title("Perturbações por classe (robustness.csv)")

    for ax in eixos:
        ax.set_xticks(posicao)
        ax.set_xticklabels(classes)
        ax.set_ylabel("Quantidade")
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(SAIDA_DIR / "distribuicao_classes.png")
    plt.close()

def gradeExemplos(exemplos):
    fig, eixos = plt.subplots(3, 3, figsize=(9, 9.5))

    for ax, (_, linha) in zip(eixos.ravel(), exemplos.iterrows()):
        ax.imshow(carregarImagem(linha["image_path"]))
        ax.set_title(linha["label"])
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(SAIDA_DIR / "grade_exemplos.png")
    plt.close()

def originalVsNormalizado(exemplos):
    with Image.open(REFERENCE_PATH) as imagem:
        mediaRef, desvioRef = calcularEstatisticas(imagem.convert("RGB"))

    fig, eixos = plt.subplots(2, len(exemplos), figsize=(2.2 * len(exemplos), 5))

    for ax in eixos.ravel():
        ax.axis("off")

    for coluna, (_, linha) in enumerate(exemplos.iterrows()):
        original = carregarImagem(linha["image_path"])

        eixos[0, coluna].imshow(original)
        eixos[0, coluna].set_title(linha["label"], fontsize=9)
        eixos[1, coluna].imshow(normalizarCores(original, mediaRef, desvioRef))

    eixos[0, 0].set_title("original\n" + exemplos.iloc[0]["label"], fontsize=9)
    eixos[1, 0].set_title("normalizada", fontsize=9)

    plt.tight_layout()
    plt.savefig(SAIDA_DIR / "original_vs_normalizado.png")
    plt.close()

def efeitoPerturbacoes(exemplos, robustez):
    # uma imagem de treino só para ilustrar, com os parâmetros do robustness.csv
    original = carregarImagem(exemplos.iloc[-1]["image_path"])
    casos = robustez.drop_duplicates("perturbation")

    fig, eixos = plt.subplots(1, len(casos) + 1, figsize=(3 * (len(casos) + 1), 3.6))

    for ax in eixos:
        ax.axis("off")

    eixos[0].imshow(original)
    eixos[0].set_title("original", fontsize=9)

    for ax, (_, caso) in zip(eixos[1:], casos.iterrows()):
        perturbada = aplicarPerturbacao(original, caso["perturbation"], caso["parameters"], caso["seed"])
        ax.imshow(perturbada)
        ax.set_title(f"{caso['perturbation']}\n{caso['parameters']}", fontsize=8)

    plt.tight_layout()
    plt.savefig(SAIDA_DIR / "efeito_perturbacoes.png")
    plt.close()

def varianciaLaplaciano(imagem):
    # medida simples de foco: quanto menor, mais desfocada
    cinza = np.asarray(imagem.convert("L"), dtype=np.float32)

    laplaciano = (
        4 * cinza[1:-1, 1:-1]
        - cinza[:-2, 1:-1]
        - cinza[2:, 1:-1]
        - cinza[1:-1, :-2]
        - cinza[1:-1, 2:]
    )

    return float(laplaciano.var())

def calcularEstatisticasImagens(imagens):
    linhas = []

    for indice, (_, linha) in enumerate(imagens.iterrows(), start=1):
        imagem = carregarImagem(linha["image_path"])

        rgb = np.asarray(imagem, dtype=np.float32).mean(axis=(0, 1))
        hsv = np.asarray(imagem.convert("HSV"), dtype=np.float32).mean(axis=(0, 1))

        linhas.append({
            "image_id": linha["image_id"],
            "label": linha["label"],
            "split": linha["split"],
            "R": rgb[0], "G": rgb[1], "B": rgb[2],
            "H": hsv[0], "S": hsv[1], "V": hsv[2],
            "laplaciano_var": varianciaLaplaciano(imagem),
        })

        if indice % 2000 == 0:
            print(f"{indice}/{len(imagens)} imagens analisadas")

    return pd.DataFrame(linhas)

def graficoCor(estatisticas, classes):
    treino = estatisticas[estatisticas["split"] == "train"]
    medias = treino.groupby("label")[["R", "G", "B"]].mean().reindex(classes)
    desvios = treino.groupby("label")[["R", "G", "B"]].std().reindex(classes)

    posicao = np.arange(len(classes))

    fig, ax = plt.subplots(figsize=(10, 4.5))

    for deslocamento, canal, cor in [(-0.27, "R", "red"), (0, "G", "green"), (0.27, "B", "blue")]:
        ax.bar(posicao + deslocamento, medias[canal], width=0.26, yerr=desvios[canal],
               color=cor, alpha=0.7, capsize=2, label=canal)

    ax.set_xticks(posicao)
    ax.set_xticklabels(classes)
    ax.set_ylabel("Intensidade média (0-255)")
    ax.set_title("Cor média por classe no treino")
    ax.legend()

    plt.tight_layout()
    plt.savefig(SAIDA_DIR / "cor_por_classe.png")
    plt.close()

def graficoFoco(estatisticas, classes):
    treino = estatisticas[estatisticas["split"] == "train"]
    dados = [treino[treino["label"] == classe]["laplaciano_var"] for classe in classes]

    fig, ax = plt.subplots(figsize=(10, 4.5))

    ax.boxplot(dados, showfliers=False)
    ax.set_xticks(range(1, len(classes) + 1))
    ax.set_xticklabels(classes)
    ax.set_yscale("log")
    ax.set_ylabel("Variância do Laplaciano")
    ax.set_title("Foco por classe no treino (menor = mais desfocada)")

    plt.tight_layout()
    plt.savefig(SAIDA_DIR / "foco_por_classe.png")
    plt.close()

def main():
    if not IMAGES_DIR.exists():
        print(f"Pasta de imagens não encontrada: {IMAGES_DIR}")
        return

    SAIDA_DIR.mkdir(parents=True, exist_ok=True)

    inicio = time.perf_counter()

    treino = pd.read_csv(MANIFESTS_DIR / "train.csv")
    validacao = pd.read_csv(MANIFESTS_DIR / "validation.csv")
    robustez = pd.read_csv(MANIFESTS_DIR / "robustness.csv")

    classes = sorted(treino["label"].unique())

    distribuicaoClasses(treino, validacao, robustez, classes)

    # uma imagem de treino por classe, sempre a mesma por causa da seed
    exemplos = treino.groupby("label").sample(1, random_state=SEED).sort_values("label")

    gradeExemplos(exemplos)
    originalVsNormalizado(exemplos)
    efeitoPerturbacoes(exemplos, robustez)

    estatisticas = calcularEstatisticasImagens(pd.concat([treino, validacao], ignore_index=True))
    estatisticas.to_csv(SAIDA_DIR / "estatisticas_por_imagem.csv", index=False)

    colunas = ["R", "G", "B", "H", "S", "V", "laplaciano_var"]

    porClasse = estatisticas.groupby(["split", "label"])[colunas].agg(["mean", "std"])
    porClasse.columns = [f"{coluna}_{medida}" for coluna, medida in porClasse.columns]
    porClasse.to_csv(SAIDA_DIR / "estatisticas_por_classe.csv")

    graficoCor(estatisticas, classes)
    graficoFoco(estatisticas, classes)

    print(f"\nConcluído em {time.perf_counter() - inicio:.1f} s")
    print(f"Resultados em: {SAIDA_DIR}")

if __name__ == "__main__":
    main()
