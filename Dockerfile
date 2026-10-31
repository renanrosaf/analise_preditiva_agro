FROM python:3.11-slim

# Evita arquivos .pyc, exibe logs em tempo real e silencia avisos do TensorFlow/Ultralytics
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_ENABLE_ONEDNN_OPTS=0 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    PORT=8000

WORKDIR /code

# Instala bibliotecas mínimas do sistema Linux exigidas pelo OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copia e instala as dependências primeiro (aproveita o cache de camadas do Docker)
COPY requirements.txt /code/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /code/requirements.txt

# Copia os pesos treinados (.keras, .json e .pt) e o código da API
COPY models /code/models
COPY app /code/app

# Cria diretório de configuração gravável para o Ultralytics (compatível com Hugging Face / Render)
RUN mkdir -p /tmp/Ultralytics && chmod -R 777 /tmp/Ultralytics

EXPOSE 8000

# Inicializa o servidor Uvicorn lendo a variável PORT (padrão 8000)
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]