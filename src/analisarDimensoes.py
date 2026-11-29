import pandas as pd
manifesto = pd.read_csv("resultados/manifesto.csv")

validas = manifesto[manifesto["valida"] == True]

print("Quantidade de imagens válidas:", len(validas))
print("Quantidade de imagens inválidas:", len(manifesto) - len(validas))
print("\nDimensoes encontradas:")
print("\nResumo:")
print("Menor largura:", validas["largura"].min())
print("Maior largura:", validas["largura"].max())
print("Menor altura:", validas["altura"].min())
print("Maior altura:", validas["altura"].max())

print(
    validas.groupby(["largura", "altura"])
    .size()
    .reset_index(name="quantidade")
)

print("\nDistribuição de classes:")
print(
    validas.groupby(["split", "label"])
    .size()
    .unstack(fill_value=0)
)
