# PathoShift-CRC — Processamento Robusto de Imagens Histopatológicas

## Integrantes

- **Integrante 1:** Miguel Nogueira
- **Integrante 2:** Gustavo Simplício

## Repositório Git

- **URL do repositório:** https://github.com/simplicibr/Processamento-de-imagens-Histopatol-gicas
- **Branch principal:** `main`


## 1. Descrição

Este projeto implementa um pipeline experimental para classificação de imagens histopatológicas do conjunto PathoShift-CRC.

São comparadas duas configurações:

- **Baseline:** extração de características RGB/HSV e histogramas, seguida de classificação com Random Forest.
- **Proposta:** a mesma abordagem, com normalização de cores baseada na média e no desvio-padrão dos canais RGB em relação a uma imagem de referência.

O pipeline também avalia a robustez diante de perturbações de brilho/contraste, compressão JPEG, desfoque gaussiano e ruído gaussiano.

**Imagem de referência da normalização:** o arquivo `normalizarCores.py` está configurado para procurar:

```text
imagens/NCT-CRC-HE-100K-NONORM/NORM/NORM-AAAWMSFI.tif
```

## 2. Dependências e ambiente

### Requisitos

- Python 3.10 ou superior.
- Node.js 18 ou superior, para executar o avaliador local.
- Ambiente local com pelo menos 4 núcleos de CPU, 8 GiB de RAM e 3 GiB de espaço livre.
- Adicionar as imagens na pasta imagens do formato imagens\NCT-CRC-HE-100K-NONORM/todas as pastas de imagem
- Adicionar a pasta resultados

### Bibliotecas Python

Instale as dependências com:

```bash
python -m pip install -r requirements.txt
```

Dependências utilizadas pelo código:

- `numpy`
- `pandas`
- `Pillow`
- `scikit-learn`
- `matplotlib`

O módulo `json`, `pathlib`, `random`, `subprocess`, `time` e os demais módulos da biblioteca padrão do Python não precisam ser instalados separadamente.

O avaliador `evaluate_pathoshift_crc.mjs` utiliza apenas módulos nativos do Node.js e não requer pacotes npm externos.

## 3. Configuração principal e reprodutibilidade

As configurações principais estão em `baseline.py`:

| Configuração | Valor |
|---|---|
| Seed | `42` |
| Classificador | `RandomForestClassifier` |
| Número de árvores | `300` |
| Balanceamento | `class_weight="balanced"` |
| Paralelismo | `n_jobs=-1` |
| Normalização de cores | Desativada no baseline; ativada com `--normalizar` |

A seed `42` é utilizada para controlar a aleatoriedade do experimento. A perturbação de ruído gaussiano utiliza a seed registrada em cada linha de `robustness.csv`.

A normalização utiliza uma imagem de referência e calcula a média e o desvio-padrão dos canais RGB. A transformação é aplicada antes da extração de características quando a opção `--normalizar` está ativada.

## 4. Como executar

Execute os comandos a partir da raiz do projeto, depois de instalar as dependências e posicionar corretamente as pastas `imagens/` e `manifests/`.

### Executar o pipeline completo

```bash
python rodarTudo.py
```

O script executa, em sequência:

1. Inspeção das imagens e geração de `resultados/manifesto.csv`.
2. Análise de dimensões e distribuição das classes.
3. Análise inicial, incluindo exemplos, cor e foco.
4. Geração de exemplos de normalização de cor.
5. Treinamento e avaliação do baseline.
6. Treinamento e avaliação da configuração com normalização de cores.
7. Execução do avaliador local, caso Node.js esteja instalado.

Para visualizar uma imagem e seus canais de cor:

```bash
python visualizarIMG.py
```

Esse último comando é interativo e depende da geração prévia de `resultados/manifesto.csv`.

## 5. Avaliação das predições

O script `rodarTudo.py` chama automaticamente o avaliador local para as predições de validação e robustez, se Node.js estiver disponível.

## 6. Arquivos de saída

Os resultados são gravados na pasta `resultados/`.

As principais pastas são:

- `resultados/analise_inicial/`: gráficos e tabelas da análise exploratória.
- `resultados/baseline/`: resultados do classificador sem normalização.
- `resultados/normalizado/`: resultados do classificador com normalização de cores.

Cada configuração gera, entre outros arquivos:

- `predictions_validation.csv`
- `predictions_robustness.csv`
- `metricas.json`
- `registro_execucao.json`
- matrizes de confusão em CSV e PNG
- exemplos de acertos e erros em PNG
- `erros_validacao.csv` e `erros_robustez.csv`

Os arquivos de predição seguem o formato exigido:

```csv
image_id,predicted_label,confidence
TUM_AAAABBBB,TUM,0.87
```