# syntax=docker/dockerfile:1.7
# Two stages, one image: the SPA is built with node and served by the same
# python process that answers the API and the gRPC stream. One container, no
# CORS, and no way for the UI and the API to drift apart in a deploy.

FROM node:22-alpine AS web
WORKDIR /web
COPY web/package.json web/package-lock.json* ./
RUN npm ci || npm install
COPY web/ ./
RUN npm run build

FROM python:3.12-slim AS runtime
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --no-cache-dir .

# The speaker model, fetched at build time rather than committed: 26 MB of ONNX
# that never changes, and the pod has no internet egress to fetch it at runtime.
ADD https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/resolve/main/voxceleb_resnet34_LM.onnx \
    /app/models/voxceleb_resnet34_LM.onnx

COPY --from=web /web/dist ./web/dist

ENV VOICE_MODEL_PATH=/app/models/voxceleb_resnet34_LM.onnx \
    VOICE_WEB_DIR=/app/web/dist \
    VOICE_DB_PATH=/data/voices.db \
    VOICE_HTTP_PORT=8080 \
    VOICE_GRPC_PORT=50051

RUN useradd -u 65532 -m app && mkdir -p /data && chown -R app:app /data /app
USER app

EXPOSE 8080 50051
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8080/api/health').read()"

CMD ["voice-pipeline"]
