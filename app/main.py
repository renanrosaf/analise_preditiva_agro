"""carrega os modelos no lifespan e disponibiliza as rotas base para validar no /docs"""
from contextlib import asynccontextmanager
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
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

    conteudo_bytes = await ler_e_validar_imagem(arquivo)
    img_size = tuple(registry.cnn_meta.get("img_size", [128, 128]))
    img_batch = preprocessar_imagem_cnn(conteudo_bytes, img_size=img_size)

    probs = registry.cnn_model(img_batch, training=False).numpy()[0]
    class_names = registry.cnn_meta["class_names"]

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
    summary="Detecta e localiza frutos (Tomato / apple) escolhendo dinamicamente YOLOv8, YOLOv9 ou YOLOv11",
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
    """
    Recebe uma imagem via UploadFile e um Query Parameter dinâmico (?modelo=v8|v9|v11),
    seleciona a instância pré-carregada no dicionário de modelos em memória e retorna
    as coordenadas das bounding boxes (x1, y1, x2, y2), classes e confianças.
    """
    # 1. Busca a instância no dicionário pré-carregado em memória
    if modelo not in registry.yolo_models:
        raise HTTPException(
            status_code=503,
            detail=f"Modelo YOLO '{modelo}' não está carregado em memória.",
        )

    # 2. Valida o tipo de arquivo (retorna HTTP 400 se inválido/vazio/corrompido)
    conteudo_bytes = await ler_e_validar_imagem(arquivo)
    imagem_pil = decodificar_imagem_pil(conteudo_bytes)
    largura_img, altura_img = imagem_pil.size

    # 3. Executa a inferência usando o modelo selecionado no dicionário
    yolo_instance = registry.yolo_models[modelo]
    resultados = yolo_instance.predict(
        source=imagem_pil,
        imgsz=640,
        conf=confianca_minima,
        verbose=False,
    )
    res = resultados[0]
    nomes_classes = res.names

    # 4. Extrai cada bounding box (x1, y1, x2, y2), classe e confiança
    lista_deteccoes = []
    contagem_por_classe = {nome: 0 for nome in nomes_classes.values()}

    if res.boxes is not None:
        for box in res.boxes:
            cls_id = int(box.cls[0].item())
            cls_nome = str(nomes_classes.get(cls_id, f"classe_{cls_id}"))
            conf = round(float(box.conf[0].item()), 4)
            x1, y1, x2, y2 = [round(float(v), 2) for v in box.xyxy[0].cpu().numpy().tolist()]

            lista_deteccoes.append(
                FrutoDetectado(
                    classe_id=cls_id,
                    classe_nome=cls_nome,
                    confianca=conf,
                    bounding_box=CoordenadasBox(
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        largura=round(x2 - x1, 2),
                        altura=round(y2 - y1, 2),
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