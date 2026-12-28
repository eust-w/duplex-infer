# docker run --gpus all -p 127.0.0.1:8100:8100 -v ~/.cache/huggingface:/root/.cache/huggingface ghcr.io/eust-w/duplex-infer MODEL
FROM python:3.12-slim
# The compiler prepares kernels for the GPU at the first start.
RUN apt-get update && apt-get install -y --no-install-recommends g++ && rm -rf /var/lib/apt/lists/* && pip install --no-cache-dir uv
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY duplex_infer duplex_infer
RUN uv pip install --system --no-cache '.[all]'
WORKDIR /
EXPOSE 8100
ENTRYPOINT ["duplex-infer", "--host", "0.0.0.0"]
