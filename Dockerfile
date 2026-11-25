FROM python:3.11-slim

WORKDIR /srv
ENV PYTHONUNBUFFERED=1 HF_HOME=/srv/.hf

# torch CPU (menor); o modelo é baixado do Hugging Face na inicialização.
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY app ./app

EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
