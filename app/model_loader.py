"""carrega o CNN e o dicionário com as 3 versões do YOLO"""
import ctypes
import gc
import json
import logging
import multiprocessing as mp
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

logger = logging.getLogger("agrovision.models")

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"


def _liberar_ram_linux() -> None:
    """Força a coleta de lixo e devolve páginas livres de memória ao Linux."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _worker_cnn_loop(caminho_keras: str, conn) -> None:
    """Processo isolado exclusivo para a CNN (TensorFlow), mantendo a RAM abaixo de 320 MB."""
    import tensorflow as tf
    try:
        tf.config.threading.set_inter_op_parallelism_threads(1)
        tf.config.threading.set_intra_op_parallelism_threads(1)
    except Exception:
        pass

    modelo = tf.keras.models.load_model(caminho_keras, compile=False)
    while True:
        msg = conn.recv()
        if msg is None:
            break
        probs = modelo.predict(msg, verbose=0)[0].tolist()
        conn.send(probs)


def _worker_yolo_loop(caminho_pt: str, conn) -> None:
    """Processo isolado exclusivo para o YOLO (PyTorch/Ultralytics), mantendo a RAM abaixo de 260 MB."""
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(1)
    modelo = YOLO(caminho_pt)
    while True:
        msg = conn.recv()
        if msg is None:
            break
        imagem_pil, conf_min = msg
        res = modelo.predict(source=imagem_pil, imgsz=640, conf=conf_min, verbose=False)[0]
        nomes = res.names
        boxes_out = []
        if res.boxes is not None:
            for b in res.boxes:
                cls_id = int(b.cls[0].item())
                conf = float(b.conf[0].item())
                x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].cpu().numpy().tolist()]
                boxes_out.append((cls_id, str(nomes.get(cls_id, f"classe_{cls_id}")), conf, x1, y1, x2, y2))
        conn.send({"names": list(nomes.values()), "boxes": boxes_out})


class ModelRegistry:
    """Gerencia os modelos garantindo que TensorFlow e PyTorch nunca coexistam na RAM em containers de 512 MB."""

    def __init__(self) -> None:
        self._cnn_meta: Optional[Dict[str, Any]] = None
        self.yolo_filenames: Dict[str, str] = {
            "v8": "yolov8_best.pt",
            "v9": "yolov9_best.pt",
            "v11": "yolov11_best.pt",
        }
        self._active_worker_key: Optional[str] = None
        self._worker_proc: Optional[mp.Process] = None
        self._parent_conn = None
        # Fallback local para Windows
        self._local_cnn = None
        self._local_yolo: Dict[str, Any] = {}

    def carregar_todos(self) -> None:
        """Valida a existência dos arquivos no disco durante o startup (~45 MB de RAM)."""
        caminho_cnn = MODELS_DIR / "cnn_plantvillage.keras"
        caminho_json = MODELS_DIR / "classes_plantvillage.json"

        if not caminho_cnn.exists() or not caminho_json.exists():
            raise FileNotFoundError(f"Arquivos da CNN não encontrados em {MODELS_DIR}.")

        for nome_arquivo in self.yolo_filenames.values():
            if not (MODELS_DIR / nome_arquivo).exists():
                raise FileNotFoundError(f"Peso YOLO '{nome_arquivo}' não encontrado em {MODELS_DIR}.")

        logger.info("Arquivos dos modelos validados no disco com sucesso.")

    def get_cnn_meta(self) -> Dict[str, Any]:
        if self._cnn_meta is None:
            with open(MODELS_DIR / "classes_plantvillage.json", "r", encoding="utf-8") as f:
                self._cnn_meta = json.load(f)
        return self._cnn_meta

    def _parar_worker_atual(self) -> None:
        if self._worker_proc is not None:
            try:
                if self._parent_conn:
                    self._parent_conn.send(None)
                    self._parent_conn.close()
            except Exception:
                pass
            if self._worker_proc.is_alive():
                self._worker_proc.terminate()
                self._worker_proc.join(timeout=3)
            self._worker_proc = None
            self._parent_conn = None
            self._active_worker_key = None
            _liberar_ram_linux()

    def _garantir_worker_linux(self, chave: str, target_fn, arg_path: str) -> None:
        if self._active_worker_key == chave and self._worker_proc is not None and self._worker_proc.is_alive():
            return
        self._parar_worker_atual()
        ctx = mp.get_context("fork")
        parent_conn, child_conn = ctx.Pipe()
        proc = ctx.Process(target=target_fn, args=(arg_path, child_conn), daemon=True)
        proc.start()
        self._parent_conn = parent_conn
        self._worker_proc = proc
        self._active_worker_key = chave

    def prever_cnn(self, img_batch: np.ndarray) -> np.ndarray:
        caminho_cnn = str(MODELS_DIR / "cnn_plantvillage.keras")
        if os.name == "posix":
            self._garantir_worker_linux("cnn", _worker_cnn_loop, caminho_cnn)
            self._parent_conn.send(img_batch)
            probs_list = self._parent_conn.recv()
            return np.array(probs_list, dtype=np.float32)
        else:
            import tensorflow as tf
            if self._local_cnn is None:
                self._local_cnn = tf.keras.models.load_model(caminho_cnn, compile=False)
            return self._local_cnn.predict(img_batch, verbose=0)[0]

    def prever_yolo(self, versao: str, imagem_pil, conf_min: float) -> Dict[str, Any]:
        nome_arq = self.yolo_filenames[versao]
        caminho_pt = str(MODELS_DIR / nome_arq)
        if os.name == "posix":
            self._garantir_worker_linux(f"yolo_{versao}", _worker_yolo_loop, caminho_pt)
            self._parent_conn.send((imagem_pil, conf_min))
            return self._parent_conn.recv()
        else:
            from ultralytics import YOLO
            if versao not in self._local_yolo:
                self._local_yolo[versao] = YOLO(caminho_pt)
            res = self._local_yolo[versao].predict(source=imagem_pil, imgsz=640, conf=conf_min, verbose=False)[0]
            nomes = res.names
            boxes_out = []
            if res.boxes is not None:
                for b in res.boxes:
                    cls_id = int(b.cls[0].item())
                    conf = float(b.conf[0].item())
                    x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].cpu().numpy().tolist()]
                    boxes_out.append((cls_id, str(nomes.get(cls_id, f"classe_{cls_id}")), conf, x1, y1, x2, y2))
            return {"names": list(nomes.values()), "boxes": boxes_out}


registry = ModelRegistry()