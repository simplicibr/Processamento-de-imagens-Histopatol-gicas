import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

IMAGES_DIR = Path("imagens")
MANIFESTS_DIR = Path("manifests")
RESULTS_DIR = Path("resultados")
AVALIADOR_PATH = Path("evaluate_pathoshift_crc.mjs")

# pasta de resultados -> argumentos do baseline.py
CONFIGURACOES = {
    "baseline": [],
    "normalizado": ["--normalizar"],
}

def executar(descricao, comando):
    print(f"\n=== {descricao} ===")

    inicio = time.perf_counter()
    resultado = subprocess.run(comando)

    if resultado.returncode != 0:
        print(f"\nErro em: {descricao}. Execução interrompida.")
        sys.exit(1)

    print(f"Concluído em {time.perf_counter() - inicio:.1f} s")

def avaliar(pasta, nome, manifesto):
    saida = RESULTS_DIR / pasta / f"avaliador_{nome}.json"

    resultado = subprocess.run(
        [
            "node", str(AVALIADOR_PATH),
            "--manifest", str(MANIFESTS_DIR / manifesto),
            "--predictions", str(RESULTS_DIR / pasta / f"predictions_{nome}.csv"),
            "--output", str(saida),
        ],
        capture_output=True,
        text=True,
    )

    if resultado.returncode != 0:
        print(f"Avaliador falhou em {pasta}/{nome}:\n{resultado.stderr}")
        return

    with saida.open(encoding="utf-8") as file:
        metricas = json.load(file)

    print(f"{pasta} | {nome}: acurácia = {metricas['accuracy']:.4f} | F1-macro = {metricas['f1_macro']:.4f}")

def main():
    # garante que os caminhos relativos funcionem de qualquer lugar
    os.chdir(Path(__file__).resolve().parent)

    if not IMAGES_DIR.exists() or not MANIFESTS_DIR.exists():
        print("Pastas 'imagens' e 'manifests' não encontradas. Veja a organização do projeto.")
        return

    inicio = time.perf_counter()
    python = sys.executable

    executar("1. Inspeção das imagens", [python, "inspecionarIMG.py"])
    executar("2. Análise de dimensões e classes", [python, "analisarDimensoes.py"])
    executar("2b. Análise inicial (distribuição, exemplos, cor e foco)", [python, "analiseInicial.py"])
    executar("3. Exemplos de normalização de cor", [python, "normalizarCores.py"])

    for pasta, argumentos in CONFIGURACOES.items():
        executar(f"4. Baseline ({pasta})", [python, "baseline.py"] + argumentos)

    print("\n=== 5. Avaliador oficial ===")

    if shutil.which("node") is None:
        print("Node.js não encontrado. Instale o Node 18+ para rodar o avaliador oficial.")
    else:
        for pasta in CONFIGURACOES:
            avaliar(pasta, "validation", "validation.csv")
            avaliar(pasta, "robustness", "robustness.csv")

    print(f"\nTudo concluído em {(time.perf_counter() - inicio) / 60:.1f} min")
    print(f"Resultados em: {RESULTS_DIR}")

if __name__ == "__main__":
    main()
