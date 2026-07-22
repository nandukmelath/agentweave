# AgentWeave — container for free hosting (Hugging Face Spaces / Render / Fly / any Docker host)
FROM python:3.12-slim

WORKDIR /app

# system libs Pillow needs
RUN apt-get update && apt-get install -y --no-install-recommends libjpeg62-turbo zlib1g \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Hosts inject $PORT (HF Spaces uses 7860, Render/Fly set their own). Default 7860.
ENV PORT=7860
EXPOSE 7860

CMD ["sh", "-c", "python -m uvicorn backend.app:app --host 0.0.0.0 --port ${PORT:-7860}"]
