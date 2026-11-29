import re
import time
from pathlib import Path

import pandas as pd
from remotezip import RemoteZip

IMAGES_DIR = Path("imagens")
MANIFESTS_DIR = Path("manifests")
CITATION_PATH = Path("CITATION.md")

TENTATIVAS = 3

def lerFonte():
    texto = CITATION_PATH.read_text(encoding="utf-8")

    registro = re.search(r"zenodo\.(\d+)", texto)
    arquivo = re.search(r"`([^`]+\.zip)`", texto)

    if registro is None or arquivo is None:
        return None

    return f"https://zenodo.org/record/{registro.group(1)}/files/{arquivo.group(1)}"

def baixarImagem(arquivoZip, caminho):
    for tentativa in range(1, TENTATIVAS + 1):
        try:
            arquivoZip.extract(caminho, path=IMAGES_DIR)
            return True

        except Exception as error:
            print(f"Erro em {caminho} (tentativa {tentativa}): {error}")
            time.sleep(2)

    return False

def main():
    url = lerFonte()

    if url is None:
        print(f"Não encontrei o registro do Zenodo em {CITATION_PATH}.")
        return

    treino = pd.read_csv(MANIFESTS_DIR / "train.csv")
    validacao = pd.read_csv(MANIFESTS_DIR / "validation.csv")

    # só as imagens listadas nos manifestos, nunca o conjunto completo
    caminhos = list(treino["image_path"]) + list(validacao["image_path"])
    faltando = [caminho for caminho in caminhos if not (IMAGES_DIR / caminho).exists()]

    print(f"Imagens nos manifestos: {len(caminhos)}")
    print(f"Imagens que faltam: {len(faltando)}")

    if not faltando:
        print(f"Todas as imagens já estão em: {IMAGES_DIR}")
        return

    print(f"\nConectando a: {url}")

    inicio = time.perf_counter()
    falhas = []

    with RemoteZip(url) as arquivoZip:
        nomes = set(arquivoZip.namelist())

        for indice, caminho in enumerate(faltando, start=1):
            if caminho not in nomes or not baixarImagem(arquivoZip, caminho):
                falhas.append(caminho)

            if indice % 500 == 0:
                print(f"{indice}/{len(faltando)} imagens processadas")

    print(f"\nDownload concluído em {(time.perf_counter() - inicio) / 60:.1f} min")
    print(f"Imagens com falha: {len(falhas)}")

    if falhas:
        print("Rode o script de novo para tentar baixar as que faltam.")

if __name__ == "__main__":
    main()
