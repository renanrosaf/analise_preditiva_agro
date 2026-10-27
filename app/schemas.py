"""Definição dos modelos Pydantic que documentam automaticamente o /docs"""
from typing import Dict, List, Literal
from pydantic import BaseModel, Field

VersaoYolo = Literal["v8", "v9", "v11"]


class HealthResponse(BaseModel):
    status: str = Field(..., example="ok")
    cnn_carregada: bool = Field(..., example=True)
    num_classes_cnn: int = Field(..., example=14)
    modelos_yolo_carregados: List[str] = Field(..., example=["v8", "v9", "v11"])


class TopPredicaoFolha(BaseModel):
    classe: str = Field(..., example="Tomato_Bacterial_spot")
    condicao: Literal["Saudavel", "Doente"] = Field(..., example="Doente")
    confianca: float = Field(..., ge=0.0, le=1.0, example=0.9842)


class ClassificacaoFolhaResponse(BaseModel):
    arquivo: str = Field(..., example="folha_tomate.jpg")
    condicao: Literal["Saudavel", "Doente"] = Field(..., example="Doente")
    classe_predita: str = Field(..., example="Tomato_Bacterial_spot")
    confianca: float = Field(..., ge=0.0, le=1.0, example=0.9842)
    baixa_confianca: bool = Field(
        ...,
        description="True quando a confiança é inferior ao limiar de segurança (0.70).",
        example=False,
    )
    top_3_predicoes: List[TopPredicaoFolha]


class CoordenadasBox(BaseModel):
    x1: float = Field(..., description="Coordenada X superior esquerda (px)", example=120.5)
    y1: float = Field(..., description="Coordenada Y superior esquerda (px)", example=85.0)
    x2: float = Field(..., description="Coordenada X inferior direita (px)", example=340.2)
    y2: float = Field(..., description="Coordenada Y inferior direita (px)", example=310.8)
    largura: float = Field(..., description="Largura da caixa em pixels", example=219.7)
    altura: float = Field(..., description="Altura da caixa em pixels", example=225.8)


class FrutoDetectado(BaseModel):
    classe_id: int = Field(..., example=0)
    classe_nome: str = Field(..., example="Tomato")
    confianca: float = Field(..., ge=0.0, le=1.0, example=0.8731)
    bounding_box: CoordenadasBox


class DeteccaoFrutoResponse(BaseModel):
    arquivo: str = Field(..., example="tomates_campo.jpg")
    modelo_utilizado: VersaoYolo = Field(..., example="v11")
    arquivo_pesos: str = Field(..., example="yolov11_best.pt")
    resolucao_imagem: Dict[str, int] = Field(..., example={"largura": 640, "altura": 640})
    total_frutos_detectados: int = Field(..., example=3)
    contagem_por_classe: Dict[str, int] = Field(..., example={"Tomato": 3, "apple": 0})
    deteccoes: List[FrutoDetectado]