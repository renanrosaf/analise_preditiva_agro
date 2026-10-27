"""carrega os modelos no lifespan e disponibiliza as rotas base para validar no /docs"""
from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.model_loader import registry
from app.schemas import HealthResponse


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