""" Funções para validar o arquivo do upload e prepara a imagem para a CNN usando tf.io.decode_image e tf.imagem.resize"""
from io import BytesIO
from typing import Tuple
import numpy as np
import tensorflow as tf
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


def preprocessar_imagem_cnn(conteudo_bytes: bytes, img_size: Tuple[int, int] = (128, 128)) -> tf.Tensor:
    """
    Decodifica e redimensiona a imagem usando o pipeline nativo do TensorFlow.
    Não divide por 255 manualmente pois o modelo .keras já possui a camada Rescaling(1./255).
    """
    try:
        img_tensor = tf.io.decode_image(conteudo_bytes, channels=3, expand_animations=False)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Não foi possível decodificar a imagem enviada.") from exc

    img_resized = tf.image.resize(img_tensor, [img_size[0], img_size[1]])
    img_batch = tf.expand_dims(tf.cast(img_resized, tf.float32), axis=0)
    return img_batch


def decodificar_imagem_pil(conteudo_bytes: bytes) -> Image.Image:
    """Converte os bytes recebidos em um objeto PIL.Image RGB para inferência no YOLO."""
    try:
        imagem = Image.open(BytesIO(conteudo_bytes)).convert("RGB")
        return imagem
    except (UnidentifiedImageError, Exception) as exc:
        raise HTTPException(status_code=400, detail="Arquivo de imagem corrompido ou inválido.") from exc