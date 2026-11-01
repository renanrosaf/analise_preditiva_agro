# AgroVision API — Monitoramento Agrícola Inteligente com Visão Computacional

API REST desenvolvida em **FastAPI** para automação do monitoramento fitossanitário e estimativa de safra na **Agricultura de Precisão**, integrando uma **Rede Neural Convolucional (CNN)** construída do zero em **TensorFlow/Keras** (para diagnóstico de doenças foliares) e três arquiteturas da família **YOLO — YOLOv8n, YOLOv9t e YOLOv11n** (para detecção e localização de frutos em campo).

## Links Oficiais do Projeto e Entrega

| Recurso | Link de Acesso |
| :--- | :--- |
| **API em Produção (Render)** | [https://analise-preditiva-agro.onrender.com](https://analise-preditiva-agro.onrender.com) |
| **Documentação Interativa (Swagger UI)** | [https://analise-preditiva-agro.onrender.com/docs](https://analise-preditiva-agro.onrender.com/docs) |
| **Health Check da API** | [https://analise-preditiva-agro.onrender.com/health](https://analise-preditiva-agro.onrender.com/health) |
| **Quadro Kanban no Trello (Público)** | [Acesse o Quadro do Projeto no Trello](https://trello.com/invite/b/63d7daa59167879c509e4411/ATTI50a18e28ddf195bfc618bb89b466f8ee41355DC4/projeto-m2-ia-visao-computacional-folhas-e-frutos) |
| **Vídeo de Apresentação (Google Drive)** | [Assista à Demonstração em Vídeo no Google Drive](https://drive.google.com/file/d/1PSTkPT-AoOyxaQA3FW5cpM5KrLqAGNoE/view?usp=sharing) |
| **Repositório GitHub (Privado)** | [https://github.com/renanrosaf/analise\_preditiva\_agro](https://github.com/renanrosaf/analise_preditiva_agro) |

## 1. Contextualização e Problema que o Software Resolve

No setor de **Agricultura de Precisão**, dois gargalos operacionais impactam diretamente a rentabilidade e a sustentabilidade das lavouras em grandes hectares:
1. **Disseminação rápida de pragas e fitopatologias:** inspeções visuais humanas são lentas, caras e sujeitas a fadiga, permitindo que infecções fúngicas, bacterianas e virais se espalhem antes do manejo corretivo.
2. **Dificuldade logística na contagem de frutos e previsão de colheita:** estimar manualmente a carga de frutos maduros na planta gera erros de planejamento de colheita, armazenamento e escoamento.

A **AgroVision API** soluciona esses problemas fornecendo um **back-end inteligente** capaz de processar imagens capturadas por drones, tratores ou dispositivos móveis em campo através de duas frentes especializadas:
* **Diagnóstico Fitossanitário Foliar (`POST /classificar-folha`):** classifica folhas entre **Saudáveis** e **Doentes**, identificando a patologia específica entre 14 classes de culturas agrícolas (tomate, batata e pimentão) com retorno do grau de confiança e alerta de incerteza.
* **Detecção e Contagem de Frutos (`POST /detectar-fruto?modelo=v8|v9|v11`):** localiza frutos (`Tomato` e `apple`) na imagem, retornando a contagem total, a contagem por espécie e as coordenadas exatas de cada *bounding box* (`x1`, `y1`, `x2`, `y2`), permitindo que o cliente selecione dinamicamente qual versão da arquitetura YOLO (**v8**, **v9** ou **v11**) executará a inferência.

## 2. Técnicas, Tecnologias e Diagrama de Arquitetura

### 2.1 Stack Tecnológica

| Camada | Tecnologias e Bibliotecas | Finalidade no Projeto |
| :--- | :--- | :--- |
| **Linguagem Base** | Python 3.11+ | Desenvolvimento dos experimentos de IA e da API REST |
| **Classificação Foliar (CNN)** | TensorFlow / Keras (`tf.keras`) | Construção e treino do zero da Rede Neural Convolucional (`.keras`) |
| **Detecção de Objetos (YOLO)** | Ultralytics / PyTorch (`torch`) | *Fine-tuning* e inferência dos modelos YOLOv8n, YOLOv9t e YOLOv11n (`.pt`) |
| **Análise de Dados e Visão** | Pandas, NumPy, Matplotlib, Seaborn, OpenCV (`cv2`), Pillow (`PIL`), Scikit-Learn | Análise exploratória (EDA), divisão estratificada, matrizes de confusão e pré-processamento |
| **API REST e Validação** | FastAPI, Uvicorn (ASGI), Pydantic v2, Python-Multipart | Exposição das rotas HTTP, validação estrita de parâmetros/uploads e documentação OpenAPI (`/docs`) |
| **Infraestrutura e Deploy** | Docker (`python:3.11-slim`), Render Web Services, Postman | Conteinerização otimizada para CPU e publicação em nuvem com testes de requisição |
| **Gestão e Versionamento** | Trello (Kanban) e Git / GitHub (GitFlow) | Rastreamento ágil de tarefas (WIP = 1) e controle de versão por *feature branches* |

### 2.2 Diagrama de Arquitetura do Sistema

```mermaid
flowchart LR
    subgraph Cliente["Cliente (Drone / Trator / Postman / Web)"]
        REQ1["Upload de Imagem Foliar\nPOST /classificar-folha"]
        REQ2["Upload de Imagem de Frutos\nPOST /detectar-fruto?modelo=v8|v9|v11"]
    end

    subgraph FastAPI["AgroVision API (FastAPI + Uvicorn em Contêiner Docker)"]
        VAL["Validador de Upload e Schemas\n(app/image_utils.py + app/schemas.py)"]
        REG["Gerenciador de Modelos e Memória\n(app/model_loader.py)"]
        
        subgraph Modelos["Modelos Treinados (models/)"]
            CNN["CNN PlantVillage\ncnn_plantvillage.keras\n+ classes_plantvillage.json"]
            Y8["YOLOv8 Nano\nyolov8_best.pt"]
            Y9["YOLOv9 Tiny\nyolov9_best.pt"]
            Y11["YOLOv11 Nano\nyolov11_best.pt"]
        end
    end

    REQ1 --> VAL
    REQ2 --> VAL
    VAL --> REG
    REG -->|Pré-processamento RGB 128x128| CNN
    REG -->|Query ?modelo=v8| Y8
    REG -->|Query ?modelo=v9| Y9
    REG -->|Query ?modelo=v11| Y11
    CNN -->|JSON: Condição + Classe + Confiança + Top 3| Cliente
    Y8 & Y9 & Y11 -->|JSON: Contagem + Classes + Bounding Boxes xyxy| Cliente
```

### 2.3 Fundamentos de Deep Learning Aplicados na Prática

1. **Convolução (`Conv2D`), Pooling (`MaxPooling2D`) e `Flatten` na CNN:**
   * **`Conv2D`:** quatro blocos convolucionais progressivos (`32`, `64`, `128` e `256` filtros `3x3`, ativação `ReLU` e `padding="same"`) que extraem hierarquicamente bordas e nervuras (Bloco 1), texturas foliares (Blocos 2 e 3) e padrões semânticos das lesões necróticas/bacterianas (Bloco 4).
   * **`MaxPooling2D`:** janelas `2x2` que reduzem a dimensão espacial pela metade a cada bloco (`128x128` $\rightarrow$ `64x64` $\rightarrow$ `32x32` $\rightarrow$ `16x16` $\rightarrow$ `8x8`), conferindo invariância espacial local e reduzindo o número de parâmetros.
   * **`Flatten` e `Dense`:** a camada `Flatten` achata o tensor 3D final (`8x8x256`) em um vetor 1D de `16.384` elementos, conectando-o ao classificador denso (`Dense(256)` com regularização `L2` $\rightarrow$ `Dense(14, softmax)`).
   * **Controle de Overfitting e Desbalanceamento:** uso combinado de **Data Augmentation** (*RandomFlip*, *RandomRotation*, *RandomZoom*, *RandomContrast*), `BatchNormalization`, `Dropout` (`0.4` e `0.5`), pesos balanceados (`class_weight="balanced"`) e callbacks `EarlyStopping` (`patience=5`) + `ReduceLROnPlateau`.
2. **Boas Práticas de Fine-Tuning na Família YOLO (v8, v9 e v11):**
   * *Transfer Learning* a partir de pesos pré-treinados no COCO (`yolov8n.pt`, `yolov9t.pt` e `yolo11n.pt`) mantendo **exatamente os mesmos hiperparâmetros** (`epochs=30`, `imgsz=640`, `batch=16`, `patience=10`, `seed=42`, `close_mosaic=10`) e o mesmo `data_colab.yaml` para uma comparação científica justa.

## 3. Estrutura de Diretórios e Fluxo GitFlow

```text
analise_preditiva_agro/
├── app/
│   ├── __init__.py                         # Inicialização do pacote da aplicação
│   ├── main.py                             # Instância FastAPI e rotas (/health, /classificar-folha, /detectar-fruto)
│   ├── model_loader.py                     # Carregamento e gerenciamento otimizado da CNN e dicionário YOLO
│   ├── image_utils.py                      # Validação MIME/extensão e pré-processamento de imagens
│   └── schemas.py                          # Modelos Pydantic de contrato de entrada e saída JSON
├── models/
│   ├── cnn_plantvillage.keras              # Modelo CNN treinado do zero (Keras/TensorFlow)
│   ├── classes_plantvillage.json           # Mapeamento das 14 classes foliares e condição (Saudavel/Doente)
│   ├── yolov8_best.pt                      # Melhores pesos do fine-tuning do YOLOv8 Nano
│   ├── yolov9_best.pt                      # Melhores pesos do fine-tuning do YOLOv9 Tiny
│   └── yolov11_best.pt                     # Melhores pesos do fine-tuning do YOLOv11 Nano
├── notebooks/
│   ├── 01_eda_plantvillage.ipynb           # EDA, validação e divisão estratificada do PlantVillage
│   ├── 02_eda_dataset_frutos.ipynb         # EDA, auditoria de boxes e vazamento do dataset de frutos
│   ├── 03_treino_cnn.ipynb                 # Construção, treino da CNN com Data Augmentation e teste de sanidade
│   ├── 04_avaliacao_cnn.ipynb              # Avaliação da CNN no teste, feature maps, matriz de confusão e erros
│   ├── 05_treino_yolo_v8.ipynb             # Treinamento e validação do YOLOv8n
│   ├── 06_treino_yolo_v9.ipynb             # Treinamento e validação do YOLOv9t
│   ├── 07_treino_yolo_v11.ipynb            # Treinamento e validação do YOLOv11n
│   └── 08_avaliacao_yolo.ipynb             # Comparativo v8 vs v9 vs v11 e auditoria de Falsos Positivos/Negativos
├── docs/
│   ├── postman_classificar_folha.png       # Evidência de requisição 200 OK no Postman (/classificar-folha)
│   ├── postman_detectar_fruto.png          # Evidência de requisição 200 OK no Postman (/detectar-fruto)
│   ├── comparativo_metricas_yolo.png       # Gráfico comparativo de mAP, Precision e Recall (v8, v9, v11)
│   ├── comparativo_visual_yolo_teste.png   # Comparação visual de predições Ground Truth vs YOLOs
│   ├── analise_visual_fp_fn_yolo.png       # Auditoria visual de TP, FP e FN no conjunto de teste
│   └── *.csv                               # Tabelas consolidadas de métricas exportadas dos experimentos
├── Dockerfile                              # Receita de imagem Docker de produção (python:3.11-slim)
├── .dockerignore                           # Exclusão de artefatos pesados de desenvolvimento no build
├── requirements.txt                        # Dependências de produção revisadas (CPU-optimized)
└── README.md                               # Documentação principal do projeto
```

## 4. Resultados Experimentais e Métricas

### 4.1 EDA e Desempenho da CNN — Classificação de Saúde Foliar (PlantVillage)

* **Dataset ([PlantVillage — Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease)):** `17.390` imagens válidas (`0` corrompidas), padronizadas em `256x256 px RGB`, distribuídas em `14` classes de pimentão (*Pepper bell*), batata (*Potato*) e tomate (*Tomato*), divididas de forma estratificada (`70%` treino / `15%` validação / `15%` teste com `seed=42`).
* **Desbalanceamento identificado na EDA:** `81,5%` de folhas doentes (`14.170`) contra `18,5%` de folhas saudáveis (`3.220`), com razão de `14,0x` entre a maior classe (`Tomato_Bacterial_spot`, `2.127` fotos) e a menor (`Potato___healthy`, `152` fotos).
* **Convergência no Treinamento (`25` épocas):** Acurácia de treino de `98,28%` e acurácia de validação de `95,97%` (*gap* de apenas `+2,31 p.p.`, comprovando ausência de *overfitting* severo).

| Escopo de Avaliação (Conjunto de Teste — 2.844 imagens) | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Multiclasse — 14 Classes (Weighted Avg)** | **93,74%** (`0.9374`) | **94,43%** (`0.9443`) | **93,74%** (`0.9374`) | **93,77%** (`0.9377`) |
| **Multiclasse — 14 Classes (Macro Avg)** | **93,74%** (`0.9374`) | **93,55%** (`0.9355`) | **95,88%** (`0.9588`) | **94,41%** (`0.9441`) |
| **Binário — Doente vs. Saudável (Positivo = Doente)** | **98,84%** (`0.9884`) | **99,96%** (`0.9996`) | **98,65%** (`0.9865`) | **99,30%** (`0.9930`) |

* **Destaques da Análise de Erros da CNN:**
  * Apenas `32` falsos negativos críticos (`Doente` $\rightarrow$ `Saudavel` em `2.362` folhas doentes, concentrados em estágios iniciais de `Tomato__Target_Spot`) e apenas `1` falso alarme (`Saudavel` $\rightarrow$ `Doente` em `482` folhas saudáveis), que a inspeção visual revelou tratar-se de *label noise* no dataset original (foto de pimentões amarelos necrosados rotulada por engano na pasta `Pepper__bell___healthy`).

### 4.2 EDA e Comparativo YOLOv8n vs. YOLOv9t vs. YOLOv11n — Detecção de Frutos

* **Dataset ([Apple and Tomato Detection — Roboflow Universe](https://universe.roboflow.com/workshop-qdwaw/apple-and-tomato-detection1/dataset/1), Licença `CC BY 4.0`):** `1.545` imagens em resolução `640x640 px` (`1.265` treino / `153` validação / `127` teste) contendo `5.773` *bounding boxes* anotadas (`2.982` de `apple` / `51,65%` e `2.791` de `Tomato` / `48,35%`, razão `1,1x`).

| Modelo | Arquivo de Pesos | Tamanho | Parâmetros | Latência CPU (ms/img) | Precision (Test) | Recall (Test) | F1-Score (Test) | mAP@50 (Val) | mAP@50 (Test) | mAP@50-95 (Test) | TP / FP / FN ($\text{IoU}\ge0.5$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLOv8n** | `yolov8_best.pt` | 6,20 MB | 3,14 M | 315,89 ms | 0.8203 | **0.8485** | 0.8342 | 0.8638 | 0.8960 | 0.6004 | 359 / 171 / 38 |
| **YOLOv9t** | `yolov9_best.pt` | **4,62 MB** | **2,11 M** | 273,06 ms | 0.8445 | 0.8244 | 0.8343 | 0.8648 | 0.8998 | 0.6027 | 362 / 167 / 35 |
| **YOLOv11n** | `yolov11_best.pt` | 5,25 MB | 2,61 M | **229,57 ms** | **0.8800** | 0.8469 | **0.8631** | **0.8824** | **0.9300** | **0.6269** | **368 / 130 / 29** |

* **Conclusões Técnicas da Avaliação do YOLO:**
  * O **YOLOv11n (`v11`)** destacou-se como o modelo mais preciso e rápido, atingindo **`93,00%` de `mAP@50`** no conjunto de teste (`92,46%` em `Tomato` e `93,55%` em `apple`), reduzindo os Falsos Positivos em **-24,0%** (`130` vs. `171` do YOLOv8n) e os Falsos Negativos em **-23,7%** (`29` vs. `38` do YOLOv8n), graças ao mecanismo de atenção espacial `C2PSA`.
  * O **YOLOv9t (`v9`)** provou ser a arquitetura mais compacta em armazenamento (`4,62 MB`, `-33,8%` parâmetros que o v8n) e resolveu casos de sobreposição severa de frutos onde o YOLOv8n gerava caixas duplas.

## 5. Endpoints da API e Exemplos de Uso

### 5.1 `GET /health` — Verificação de Status
Retorna a disponibilidade da API, da CNN e das três versões do YOLO:
```json
{
  "status": "ok",
  "cnn_carregada": true,
  "num_classes_cnn": 14,
  "modelos_yolo_carregados": ["v8", "v9", "v11"]
}
```

### 5.2 `POST /classificar-folha` — Classificação de Saúde Foliar (CNN)
* **Parâmetro (`multipart/form-data`):** `arquivo` (imagem `.jpg`, `.png` ou `.webp`).
* **Exemplo de Resposta (`200 OK`):**
```json
{
  "arquivo": "0b3e5032-8ae8-49ac-8157-a1cac3df01dd___RS_HL 1817.JPG",
  "condicao": "Saudavel",
  "classe_predita": "Potato___healthy",
  "confianca": 0.9985,
  "baixa_confianca": false,
  "top_3_predicoes": [
    {
      "classe": "Potato___healthy",
      "condicao": "Saudavel",
      "confianca": 0.9985
    },
    {
      "classe": "Pepper__bell___healthy",
      "condicao": "Saudavel",
      "confianca": 0.0012
    },
    {
      "classe": "Tomato___Early_blight",
      "condicao": "Doente",
      "confianca": 0.0002
    }
  ]
}
```

### 5.3 `POST /detectar-fruto` — Detecção de Frutos com Escolha Dinâmica do YOLO
* **Query Parameters:**
  * `modelo`: escolha dinâmica entre `"v8"`, `"v9"` ou `"v11"` (padrão: `"v11"`). Valores fora dessas opções retornam `422 Unprocessable Entity`.
  * `confianca_minima`: limiar de confiança entre `0.05` e `0.95` (padrão: `0.25`).
* **Parâmetro (`multipart/form-data`):** `arquivo` (imagem `.jpg`, `.png` ou `.webp`).
* **Exemplo de Resposta (`200 OK`):**
```json
{
  "arquivo": "tomates_teste.jpg",
  "modelo_utilizado": "v11",
  "arquivo_pesos": "yolov11_best.pt",
  "resolucao_imagem": {
    "largura": 640,
    "altura": 640
  },
  "total_frutos_detectados": 2,
  "contagem_por_classe": {
    "Tomato": 2,
    "apple": 0
  },
  "deteccoes": [
    {
      "classe_id": 0,
      "classe_nome": "Tomato",
      "confianca": 0.8614,
      "bounding_box": {
        "x1": 42.15,
        "y1": 78.4,
        "x2": 358.9,
        "y2": 589.2,
        "largura": 316.75,
        "altura": 510.8
      }
    }
  ]
}
```

### 5.4 Evidências de Teste no Postman
Os prints das requisições realizadas contra a URL pública no Render (`200 OK`) encontram-se versionados na pasta `docs/`:
* Classificação Foliar (`POST /classificar-folha`): `docs/postman_classificar_folha.png`
* Detecção de Frutos (`POST /detectar-fruto?modelo=v11`): `docs/postman_detectar_fruto.png`

## 6. Como Executar o Sistema (Localmente e via Docker)

### 6.1 Execução Local (Ambiente Virtual Python)

```bash
# 1. Clone o repositório e acesse a pasta
git clone https://github.com/renanrosaf/analise_preditiva_agro.git
cd analise_preditiva_agro

# 2. Crie e ative o ambiente virtual
python -m venv .venv
# No Windows (Git Bash):
source .venv/Scripts/activate
# No Windows (PowerShell):
# .\.venv\Scripts\Activate.ps1
# No Linux/macOS:
# source .venv/bin/activate

# 3. Instale as dependências
pip install --upgrade pip
pip install -r requirements.txt

# 4. Inicie o servidor Uvicorn
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Acesse no navegador: **`http://127.0.0.1:8000/docs`**

### 6.2 Execução Conteinerizada (Docker)

```bash
# 1. Construa a imagem Docker a partir do Dockerfile
docker build --provenance=false -t agrovision-api:latest .

# 2. Execute o contêiner mapeando a porta 8000
docker run --rm -p 8000:8000 --name agrovision-container agrovision-api:latest
```
Acesse no navegador: **`http://localhost:8000/docs`**

## 7. Limitações Identificadas e Melhorias Futuras

1. **Adaptação de Domínio (*Domain Adaptation*) para Campo Aberto na CNN:** Como as imagens do dataset *PlantVillage* foram capturadas em bancada com fundo neutro e iluminação controlada, uma melhoria prioritária é enriquecer o conjunto de treino com imagens de campo reais (folhas sobrepostas, solo, orvalho e sombras solares) ou aplicar segmentação prévia da folha antes da classificação.
2. **Distinção de Estágios de Maturação nos Frutos:** O dataset de detecção atual agrupa frutos verdes, maduros e danificados nas classes gerais `Tomato` e `apple`, o que causa confusões ocasionais entre tomates verdes imaturos e maçãs verdes. Expandir a rotulagem para subcategorias fenológicas (`tomate_verde`, `tomate_maduro`, `fruto_danificado`) permitirá estimar diretamente o ponto ideal de colheita.
3. **Exportação e Quantização para ONNX / TensorRT / TFLite (`INT8`/`FP16`):** Converter os pesos `.keras` e `.pt` para o runtime ONNX reduzirá ainda mais o consumo de memória RAM em servidores de borda (*Edge AI* em drones/tratores Raspberry Pi ou NVIDIA Jetson) e reduzirá a latência de inferência em CPU pela metade.
4. **Rastreamento em Vídeo com ByteTrack / BoT-SORT:** Integrar algoritmos de *Multi-Object Tracking* sobre os modelos YOLOv11 para contabilizar frutos únicos ao longo de vídeos contínuos gravados por tratores em movimento, evitando a dupla contagem do mesmo fruto em quadros consecutivos.

## 8. Créditos e Licenças dos Datasets
* **PlantVillage Dataset:** disponibilizado publicamente via [Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease).
* **Apple and Tomato Detection Dataset (v1):** disponibilizado por `workshop-qdwaw` no [Roboflow Universe](https://universe.roboflow.com/workshop-qdwaw/apple-and-tomato-detection1/dataset/1) sob licença **CC BY 4.0**.


## 9. Autor

**Renan Rosa Ferreira**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/renanrosaferreira/)
[![GitHub](https://img.shields.io/badge/GitHub-100000?style=for-the-badge&logo=github&logoColor=white)](https://github.com/renanrosaf)
