"""carrega o CNN e o dicionário com as 3 versões do YOLO"""
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional
import tensorflow as tf
from ultralytics import YOLO

logger = logging.getLogger("agrovision.models")

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"


class ModelRegistry:
    """Gerenciador de modelos com carregamento sob demanda (lazy loading) e cache em memória."""

    def __init__(self) -> None:
        self._cnn_model: Optional[tf.keras.Model] = None
        self._cnn_meta: Optional[Dict[str, Any]] = None
        self._yolo_models: Dict[str, YOLO] = {}
        self.yolo_filenames: Dict[str, str] = {
            "v8": "yolov8_best.pt",
            "v9": "yolov9_best.pt",
            "v11": "yolov11_best.pt",
        }

    def carregar_todos(self) -> None:
        """Verifica a integridade dos arquivos no disco durante o startup sem estourar a memória RAM."""
        caminho_cnn = MODELS_DIR / "cnn_plantvillage.keras"
        caminho_json = MODELS_DIR / "classes_plantvillage.json"

        if not caminho_cnn.exists() or not caminho_json.exists():
            raise FileNotFoundError(f"Arquivos da CNN não encontrados em {MODELS_DIR}.")

        for versao, nome_arquivo in self.yolo_filenames.items():
            if not (MODELS_DIR / nome_arquivo).exists():
                raise FileNotFoundError(f"Peso YOLO '{nome_arquivo}' não encontrado em {MODELS_DIR}.")

        logger.info("Arquivos dos modelos validados com sucesso no disco.")

    def get_cnn_meta(self) -> Dict[str, Any]:
        """Carrega e retorna os metadados das classes da CNN."""
        if self._cnn_meta is None:
            caminho_json = MODELS_DIR / "classes_plantvillage.json"
            with open(caminho_json, "r", encoding="utf-8") as f:
                self._cnn_meta = json.load(f)
        return self._cnn_meta

    def get_cnn_model(self) -> tf.keras.Model:
        """Carrega o modelo Keras em memória apenas quando solicitado e mantém em cache."""
        if self._cnn_model is None:
            caminho_cnn = MODELS_DIR / "cnn_plantvillage.keras"
            logger.info("Carregando modelo CNN (%s) em memória...", caminho_cnn.name)
            self._cnn_model = tf.keras.models.load_model(str(caminho_cnn))
        return self._cnn_model

    def get_yolo_model(self, versao: str) -> YOLO:
        """Carrega o modelo YOLO especificado ('v8', 'v9' ou 'v11') apenas quando solicitado."""
        if versao not in self.yolo_filenames:
            raise ValueError(f"Versão YOLO inválida: {versao}")

        if versao not in self._yolo_models:
            nome_arquivo = self.yolo_filenames[versao]
            caminho_pt = MODELS_DIR / nome_arquivo
            logger.info("Carregando modelo YOLO %s (%s) em memória...", versao, nome_arquivo)
            self._yolo_models[versao] = YOLO(str(caminho_pt))

        return self._yolo_models[versao]


registry = ModelRegistry()