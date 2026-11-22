# Detector API (scripts/serve.py) for Cloudflare Containers, CPU only.
# Built and pushed by `wrangler deploy` in youtube_transcript_ai_detector/server (see its wrangler.toml).
# Local test:  docker build -t detector . ; docker run -p 8000:8000 detector ; then open http://127.0.0.1:8000/docs
# To ship another model, change MODEL_DIR (plus the paths in .dockerignore and DETECTOR_VERSION in wrangler.toml).
FROM --platform=linux/amd64 python:3.12-slim

WORKDIR /app
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

# CPU-only PyTorch keeps the image ~1.5 GB instead of ~6 GB with CUDA.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install "transformers>=4.56" "fastapi>=0.115" "uvicorn[standard]>=0.30" sentencepiece protobuf tqdm

ARG MODEL_DIR=runs/round4/model
COPY ${MODEL_DIR}/config.json ${MODEL_DIR}/model.safetensors ${MODEL_DIR}/tokenizer.json \
     ${MODEL_DIR}/tokenizer_config.json ${MODEL_DIR}/detector.json /app/model/
COPY src/ /app/src/
COPY scripts/serve.py /app/scripts/serve.py

EXPOSE 8000
# 0.0.0.0 is safe here: the container has no public address, only the Worker can reach it.
CMD ["python", "scripts/serve.py", "--model", "/app/model", "--device", "cpu", "--host", "0.0.0.0", "--port", "8000"]
