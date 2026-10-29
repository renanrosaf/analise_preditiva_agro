"""carrega os modelos no lifespan e disponibiliza as rotas base para validar no /docs"""
from contextlib import asynccontextmanager
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from app.image_utils import ler_e_validar_imagem, preprocessar_imagem_cnn
from app.model_loader import registry
from app.schemas import (
    ClassificacaoFolhaResponse,
    HealthResponse,
    TopPredicaoFolha,
)

LIMIAR_CONFIANCA_CNN = 0.70


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Executa uma única vez ao iniciar o servidor Uvicorn, carregando os modelos em memória."""
    registry.carregar_todos()
    yield


app = FastAPI(
    title="AgroVision API — Monitoramento Agrícola Inteligente",
    description=(
        "API REST de Visão Computacional para Agricultura de Precisão:\n"
        "- **Classificação Foliar (CNN TensorFlow/Keras):** identifica folhas saudáveis vs. doentes (PlantVillage).\n"
        "- **Detecção de Frutos (YOLOv8n, YOLOv9t e YOLOv11n):** localiza maçãs e tomates em campo."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", tags=["Status"])
def root():
    """Rota inicial de boas-vindas e orientação da API."""
    return {
        "mensagem": "AgroVision API online! Acesse /docs para interagir via Swagger UI.",
        "documentacao": "/docs",
        "healthcheck": "/health",
        "endpoints_ia": ["/classificar-folha", "/detectar-fruto?modelo=v8|v9|v11"],
    }


@app.get("/health", response_model=HealthResponse, tags=["Status"])
def health_check() -> HealthResponse:
    """Verifica se a CNN e as 3 versões do YOLO estão carregadas em memória."""
    class_names = registry.cnn_meta.get("class_names", [])
    return HealthResponse(
        status="ok",
        cnn_carregada=registry.cnn_model is not None,
        num_classes_cnn=len(class_names),
        modelos_yolo_carregados=list(registry.yolo_models.keys()),
    )


@app.post(
    "/classificar-folha",
    response_model=ClassificacaoFolhaResponse,
    tags=["Visão Computacional - Folhas (CNN)"],
    summary="Classifica a saúde de uma folha (Saudável vs. Doente e patologia específica)",
)
async def classificar_folha(
    arquivo: UploadFile = File(..., description="Imagem da folha (JPG, PNG ou WEBP)")
) -> ClassificacaoFolhaResponse:
    """
    Recebe o upload de uma imagem de folha, valida o formato, aplica o pré-processamento
    idêntico ao treinamento (TensorFlow 128x128 RGB) e retorna a condição fitossanitária,
    a classe específica e o grau de confiança.
    """
    if registry.cnn_model is None:
        raise HTTPException(status_code=503, detail="Modelo CNN não está carregado em memória.")

    # 1. Valida o tipo de arquivo e lê os bytes enviados via UploadFile
    conteudo_bytes = await ler_e_validar_imagem(arquivo)

    # 2. Pré-processa exatamente igual ao treino (tf.io.decode_image + tf.image.resize sem dividir por 255)
    img_size = tuple(registry.cnn_meta.get("img_size", [128, 128]))
    img_batch = preprocessar_imagem_cnn(conteudo_bytes, img_size=img_size)

    # 3. Executa a inferência em memória com training=False
    probs = registry.cnn_model(img_batch, training=False).numpy()[0]
    class_names = registry.cnn_meta["class_names"]

    # Ordena os índices do maior para o menor score de probabilidade
    indices_ordenados = np.argsort(probs)[::-1]
    idx_top1 = int(indices_ordenados[0])
    classe_top1 = class_names[idx_top1]
    conf_top1 = round(float(probs[idx_top1]), 4)
    condicao_top1 = "Saudavel" if "healthy" in classe_top1.lower() else "Doente"

    # Monta o Top-3 de predições para transparência diagnóstica
    top_3 = []
    for idx in indices_ordenados[:3]:
        nome_c = class_names[int(idx)]
        top_3.append(
            TopPredicaoFolha(
                classe=nome_c,
                condicao="Saudavel" if "healthy" in nome_c.lower() else "Doente",
                confianca=round(float(probs[int(idx)]), 4),
            )
        )

    # 4. Retorna o JSON estruturado com classe, condição e confiança
    return ClassificacaoFolhaResponse(
        arquivo=arquivo.filename or "imagem.jpg",
        condicao=condicao_top1,
        classe_predita=classe_top1,
        confianca=conf_top1,
        baixa_confianca=(conf_top1 < LIMIAR_CONFIANCA_CNN),
        top_3_predicoes=top_3,
    )