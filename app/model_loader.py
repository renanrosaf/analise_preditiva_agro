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
    """Armazena as instâncias carregadas em memória para evitar leitura de disco a cada requisição."""

    def __init__(self) -> None:
        self.cnn_model: Optional[tf.keras.Model] = None
        self.cnn_meta: Dict[str, Any] = {}
        self.yolo_models: Dict[str, YOLO] = {}
        self.yolo_filenames: Dict[str, str] = {
            "v8": "yolov8_best.pt",
            "v9": "yolov9_best.pt",
            "v11": "yolov11_best.pt",
        }

    def carregar_todos(self) -> None:
        """Carrega a CNN (.keras + .json) e o dicionário YOLO (v8, v9, v11) na inicialização da API."""
        caminho_cnn = MODELS_DIR / "cnn_plantvillage.keras"
        caminho_json = MODELS_DIR / "classes_plantvillage.json"

        if not caminho_cnn.exists() or not caminho_json.exists():
            raise FileNotFoundError(
                f"Arquivos da CNN não encontrados em {MODELS_DIR}. "
                "Verifique cnn_plantvillage.keras e classes_plantvillage.json."
            )

        logger.info("Carregando modelo CNN de %s ...", caminho_cnn.name)
        self.cnn_model = tf.keras.models.load_model(str(caminho_cnn))
        with open(caminho_json, "r", encoding="utf-8") as f:
            self.cnn_meta = json.load(f)

        # Dicionário que mapeia 'v8', 'v9' e 'v11' para as instâncias pré-carregadas da rede YOLO
        for versao, nome_arquivo in self.yolo_filenames.items():
            caminho_pt = MODELS_DIR / nome_arquivo
            if not caminho_pt.exists():
                raise FileNotFoundError(f"Peso YOLO '{nome_arquivo}' não encontrado em {MODELS_DIR}.")
            logger.info("Carregando modelo YOLO (%s) de %s ...", versao, nome_arquivo)
            self.yolo_models[versao] = YOLO(str(caminho_pt))

        logger.info("Todos os modelos foram carregados em memória com sucesso!")


registry = ModelRegistry()