"""carrega os modelos no lifespan e disponibiliza as rotas base para validar no /docs"""
from contextlib import asynccontextmanager
import numpy as np
from fastapi import FastAPI, File, Query, UploadFile
from app.image_utils import (
    decodificar_imagem_pil,
    ler_e_validar_imagem,
    preprocessar_imagem_cnn,
)
from app.model_loader import registry
from app.schemas import (
    ClassificacaoFolhaResponse,
    CoordenadasBox,
    DeteccaoFrutoResponse,
    FrutoDetectado,
    HealthResponse,
    TopPredicaoFolha,
    VersaoYolo,
)

LIMIAR_CONFIANCA_CNN = 0.70


@asynccontextmanager
async def lifespan(app: FastAPI):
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
    return {
        "mensagem": "AgroVision API online! Acesse /docs para interagir via Swagger UI.",
        "documentacao": "/docs",
        "healthcheck": "/health",
        "endpoints_ia": ["/classificar-folha", "/detectar-fruto?modelo=v8|v9|v11"],
    }


@app.get("/health", response_model=HealthResponse, tags=["Status"])
def health_check() -> HealthResponse:
    cnn_meta = registry.get_cnn_meta()
    class_names = cnn_meta.get("class_names", [])
    return HealthResponse(
        status="ok",
        cnn_carregada=True,
        num_classes_cnn=len(class_names),
        modelos_yolo_carregados=list(registry.yolo_filenames.keys()),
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
    conteudo_bytes = await ler_e_validar_imagem(arquivo)
    cnn_meta = registry.get_cnn_meta()
    img_size = tuple(cnn_meta.get("img_size", [128, 128]))
    img_batch = preprocessar_imagem_cnn(conteudo_bytes, img_size=img_size)

    probs = registry.prever_cnn(img_batch)
    class_names = cnn_meta["class_names"]

    indices_ordenados = np.argsort(probs)[::-1]
    idx_top1 = int(indices_ordenados[0])
    classe_top1 = class_names[idx_top1]
    conf_top1 = round(float(probs[idx_top1]), 4)
    condicao_top1 = "Saudavel" if "healthy" in classe_top1.lower() else "Doente"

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

    return ClassificacaoFolhaResponse(
        arquivo=arquivo.filename or "imagem.jpg",
        condicao=condicao_top1,
        classe_predita=classe_top1,
        confianca=conf_top1,
        baixa_confianca=(conf_top1 < LIMIAR_CONFIANCA_CNN),
        top_3_predicoes=top_3,
    )


@app.post(
    "/detectar-fruto",
    response_model=DeteccaoFrutoResponse,
    tags=["Visão Computacional - Frutos (YOLO)"],
    summary="Detecta e localiza frutos escolhendo dinamicamente YOLOv8, YOLOv9 ou YOLOv11",
)
async def detectar_fruto(
    modelo: VersaoYolo = Query(
        default="v11",
        description="Versão do modelo YOLO para inferência: 'v8', 'v9' ou 'v11'.",
    ),
    confianca_minima: float = Query(
        default=0.25,
        ge=0.05,
        le=0.95,
        description="Limiar mínimo de confiança para filtrar bounding boxes (0.05 a 0.95).",
    ),
    arquivo: UploadFile = File(..., description="Imagem dos frutos em campo/bancada (JPG, PNG ou WEBP)"),
) -> DeteccaoFrutoResponse:
    conteudo_bytes = await ler_e_validar_imagem(arquivo)
    imagem_pil = decodificar_imagem_pil(conteudo_bytes)
    largura_img, altura_img = imagem_pil.size

    saida_yolo = registry.prever_yolo(modelo, imagem_pil, confianca_minima)
    contagem_por_classe = {nome: 0 for nome in saida_yolo["names"]}
    lista_deteccoes = []

    for cls_id, cls_nome, conf, x1, y1, x2, y2 in saida_yolo["boxes"]:
        x1_r, y1_r, x2_r, y2_r = round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)
        lista_deteccoes.append(
            FrutoDetectado(
                classe_id=cls_id,
                classe_nome=cls_nome,
                confianca=round(conf, 4),
                bounding_box=CoordenadasBox(
                    x1=x1_r,
                    y1=y1_r,
                    x2=x2_r,
                    y2=y2_r,
                    largura=round(x2_r - x1_r, 2),
                    altura=round(y2_r - y1_r, 2),
                ),
            )
        )
        contagem_por_classe[cls_nome] = contagem_por_classe.get(cls_nome, 0) + 1

    return DeteccaoFrutoResponse(
        arquivo=arquivo.filename or "imagem.jpg",
        modelo_utilizado=modelo,
        arquivo_pesos=registry.yolo_filenames[modelo],
        resolucao_imagem={"largura": largura_img, "altura": altura_img},
        total_frutos_detectados=len(lista_deteccoes),
        contagem_por_classe=contagem_por_classe,
        deteccoes=lista_deteccoes,
    )