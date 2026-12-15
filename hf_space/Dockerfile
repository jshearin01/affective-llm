FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/tmp/huggingface \
    HF_HUB_DISABLE_XET=1 \
    PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libsndfile1 \
    espeak-ng \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps (PyTorch CUDA-capable wheel works seamlessly on both GPU and CPU!)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Pre-bake quantized Kokoro-82M ONNX TTS (~120 MB total) at build time for <1s cold start & 0 GPU VRAM
RUN mkdir -p /app/tts_models && \
    curl -fsSL https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx -o /app/tts_models/kokoro-v1.0.int8.onnx && \
    curl -fsSL https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin -o /app/tts_models/voices-v1.0.bin

COPY affective_llm /app/affective_llm
COPY scenarios.py tts_engine.py app.py /app/
COPY static /app/static

# Run as non-root user (HF Spaces best practice)
RUN useradd -m -u 1000 user && chown -R user:user /app /tmp
USER user

EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
