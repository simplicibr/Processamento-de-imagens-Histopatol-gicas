
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from normalizarCores import calcularEstatisticas, normalizarCores, IMAGES_DIR, REFERENCE_PATH

BASE_DIR = Path(__file__).resolve().parent

MANIFESTS_DIR = BASE_DIR / "manifests"

RESULTS_DIR = BASE_DIR / "resultados"


def escolherImagem():
    manifesto_path = RESULTS_DIR / "manifesto.csv"

    if not manifesto_path.exists():
        raise FileNotFoundError(
            f"Manifesto não encontrado: {manifesto_path}"
        )

    manifesto = pd.read_csv(manifesto_path)

    treino = manifesto[manifesto["split"] == "train"]
    validacao = manifesto[manifesto["split"] == "validation"]

    classes = sorted(treino["label"].unique())

    print("=== Visualizador de imagens ===\n")
    print("Classes disponíveis:")

    for indice, classe in enumerate(classes, start=1):
        print(f"{indice}. {classe}")

    while True:
        escolha = input("\nEscolha uma classe pelo número: ")

        try:
            indice = int(escolha)

            if 1 <= indice <= len(classes):
                break

            print("Número fora da lista. Tente novamente.")

        except ValueError:
            print("Digite um número. Tente novamente.")

    # Sorteia uma imagem de treino da classe escolhida
    imagensClasse = treino[
        treino["label"] == classes[indice - 1]
    ]

    linha = imagensClasse.sample(1).iloc[0]

    # O caminho do manifesto já começa com "imagens/"
    image_path = BASE_DIR / linha["caminho"]

    if not image_path.exists():
        raise FileNotFoundError(
            f"Imagem não encontrada: {image_path}"
        )

    return image_path


def main():
    image_path = escolherImagem()

    print(f"\nImagem selecionada: {image_path}")
    print("\nO que deseja visualizar?")
    print("1. Imagem original")
    print("2. Imagem normalizada")

    while True:
        opcao = input("Escolha: ")

        if opcao in ("1", "2"):
            break

        print("Opção inválida. Digite 1 ou 2.")

    if not image_path.exists():
        print(f"Imagem não encontrada: {image_path}")
        return

    with Image.open(image_path) as image:
        original = image.convert("RGB")

        if opcao == "2":
            with Image.open(REFERENCE_PATH) as referencia:
                mediaRef, desvioRef = calcularEstatisticas(referencia.convert("RGB"))

            original = normalizarCores(original, mediaRef, desvioRef)

        red, green, blue = original.split()

        for name, channel in [ 
            ("Vermelho", red),
            ("Verde", green),
            ("Azul", blue)
        ]:
            pixels = np.array(channel)
            print(f"{name}: média = {pixels.mean():.2f}")
            print(f"{name}: desvio padrão = {pixels.std():.2f}")

        fig = plt.figure(figsize=(14, 8))
        gs = fig.add_gridspec(2, 4)

        axes = [
            fig.add_subplot(gs[0, i])
            for i in range(4)
        ]

        hist_ax = fig.add_subplot(gs[1, :])

        axes[0].imshow(original)
        axes[0].set_title("Original")

        axes[1].imshow(red, cmap="gray", vmin=0, vmax=255)
        axes[1].set_title("Canal vermelho")

        axes[2].imshow(green, cmap="gray", vmin=0, vmax=255)
        axes[2].set_title("Canal verde")

        axes[3].imshow(blue, cmap="gray", vmin=0, vmax=255)
        axes[3].set_title("Canal azul")

        for ax in axes[:4]:
            ax.axis("off")

        for channel, color in enumerate(["red", "green", "blue"]):
            histogram = original.getchannel(channel).histogram()
            hist_ax.plot(histogram, color=color, label=color)

        hist_ax.set_title("Distribuição de cores")
        hist_ax.set_xlabel("Intensidade (0-255)")
        hist_ax.set_ylabel("Quantidade de pixels")
        hist_ax.legend()

        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    main()
