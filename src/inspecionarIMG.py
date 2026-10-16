import csv
from pathlib import Path
from PIL import Image

DATA_DIR = Path("data")

EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

RESULTS_DIR = Path("resultados")

MANIFEST_PATH = RESULTS_DIR / "manifesto.csv"

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    images = [
        path
        for path in DATA_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in EXTENSIONS
    ]

    print(f"Imagens encontradas: {len(images)}")

    rows = []

    for path in sorted(images):
        row = {
            "arquivo": path.name,
            "caminho": path.as_posix(),
            "tamanho_bytes": path.stat().st_size,
            "largura": "",
            "altura": "",
            "formato": "",
            "modo_cor": "",
            "valida": False,
        }

        try:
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
            "arquivo", "caminho", "tamanho_bytes", "largura", "altura",
            "formato", "modo_cor", "valida"
        ]

        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Manifesto salvo em: {MANIFEST_PATH}")

if __name__ == "__main__":
    main()