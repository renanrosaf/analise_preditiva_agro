""" Funções para validar o arquivo do upload e prepara a imagem para a CNN usando tf.io.decode_image e tf.imagem.resize"""
from io import BytesIO
from typing import Tuple
import numpy as np
from PIL import Image, UnidentifiedImageError
from fastapi import HTTPException, UploadFile

TIPOS_MIME_PERMITIDOS = {"image/jpeg", "image/jpg", "image/png", "image/webp", "image/bmp"}
EXTENSOES_PERMITIDAS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


async def ler_e_validar_imagem(arquivo: UploadFile) -> bytes:
    """Valida o tipo do arquivo enviado e retorna seus bytes."""
    if not arquivo or not arquivo.filename:
        raise HTTPException(status_code=400, detail="Nenhum arquivo de imagem foi enviado.")

    nome_lower = arquivo.filename.lower()
    ext_valida = any(nome_lower.endswith(ext) for ext in EXTENSOES_PERMITIDAS)
    mime_valido = (arquivo.content_type or "").lower() in TIPOS_MIME_PERMITIDOS

    if not (ext_valida or mime_valido):
        raise HTTPException(
            status_code=400,
            detail=f"Formato de arquivo inválido ({arquivo.filename}). Envie JPG, PNG ou WEBP.",
        )

    conteudo = await arquivo.read()
    if not conteudo:
        raise HTTPException(status_code=400, detail="O arquivo enviado está vazio.")

    return conteudo


def decodificar_imagem_pil(conteudo_bytes: bytes) -> Image.Image:
    """Converte os bytes recebidos em um objeto PIL.Image RGB."""
    try:
        imagem = Image.open(BytesIO(conteudo_bytes)).convert("RGB")
        return imagem
    except (UnidentifiedImageError, Exception) as exc:
        raise HTTPException(status_code=400, detail="Arquivo de imagem corrompido ou inválido.") from exc


def preprocessar_imagem_cnn(conteudo_bytes: bytes, img_size: Tuple[int, int] = (128, 128)) -> np.ndarray:
    """
    Decodifica e redimensiona a imagem para (1, 128, 128, 3) em float32 [0..255]
    usando PIL + NumPy (sem carregar o TensorFlow no processo principal).
    """
    imagem = decodificar_imagem_pil(conteudo_bytes)
    imagem_resized = imagem.resize((img_size[1], img_size[0]), Image.Resampling.BILINEAR)
    arr = np.asarray(imagem_resized, dtype=np.float32)
    return np.expand_dims(arr, axis=0)