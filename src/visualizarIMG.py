
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

DATA_DIR = Path("data")

EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
RESULTS_DIR = Path("resultados")

def escolherImagem():
    imagens = sorted(
        path
        for path in DATA_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in EXTENSIONS
    )

    if not imagens:
        print("Nenhuma imagem encontrada na pasta data.")
        return None

    print("=== Visualizador de imagens ===\n")
    print("Imagens disponíveis:")

    for indice, caminho in enumerate(imagens, start=1):
        print(f"{indice}. {caminho.relative_to(DATA_DIR)}")

    while True:
        escolha = input("\nEscolha uma imagem pelo número: ")

        try:
            indice = int(escolha)

            if 1 <= indice <= len(imagens):
                return imagens[indice - 1]

            print("Número fora da lista. Tente novamente.")

        except ValueError:
            print("Digite um número. Tente novamente.")

def main():
    image_path = escolherImagem()

    if image_path is None:
        return

    print(f"\nImagem selecionada: {image_path}")
    print("\nO que deseja visualizar?")
    print("1. Imagem original")
    print("2. Imagem normalizada")

    while True:
        opcao = input("Escolha: ")

        if opcao in ("1", "2"):
            break

        print("Opção inválida. Digite 1 ou 2.")

    if opcao == "1":
        caminhoVisualizado = image_path
    else:
        caminhoVisualizado = (
            RESULTS_DIR / f"normalizada_{image_path.stem}.png"
        )

    if not caminhoVisualizado.exists():
        print(f"Imagem não encontrada: {caminhoVisualizado}")
        return

    with Image.open(caminhoVisualizado) as image:
        original = image.convert("RGB")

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