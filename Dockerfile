FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860 \
    HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface

# Taranmış Türkçe PDF'ler için Tesseract OCR desteği + temel sistem kütüphaneleri
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-tur \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces güvenlik standardı: UID 1000 non-root kullanıcı
RUN useradd -m -u 1000 user
WORKDIR /app

# Bağımlılıkları önce kur (Docker katman önbelleği için)
COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && \
    pip install torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install -r /app/requirements.txt

# Uygulama kodları, kurallar ve arayüz
COPY src /app/src
COPY frontend /app/frontend
COPY scripts/download_models.py /app/scripts/download_models.py
COPY data/rules /app/data/rules
COPY data/raw /app/data/raw
COPY data/annotated/qa_questions.yaml /app/data/annotated/qa_questions.yaml
COPY data/annotated/ner_schema.json /app/data/annotated/ner_schema.json

RUN mkdir -p /app/checkpoints /home/user/.cache/huggingface && \
    chown -R user:user /app /home/user

USER user
EXPOSE 7860

# Başlangıçta tanımlıysa HF Hub'dan eğitilmiş modelleri çekip FastAPI + Web UI sunucusunu aç
CMD ["sh", "-c", "python scripts/download_models.py && exec uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
