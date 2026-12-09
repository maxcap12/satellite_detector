# Environment only: the repo, data, runs and weight cache are mounted at run time (see docker/run.sh),
# so editing code never needs a rebuild.
#   docker build -t spark-seg -f docker/Dockerfile .
#   docker build -t spark-seg -f docker/Dockerfile --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu130 .   # driver >= 580
FROM python:3.12-slim

# cu128 = CUDA 12.8 build: supports the RTX 5090 (sm_120) and needs NVIDIA driver >= 570 on the host
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu128

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface TORCH_HOME=/cache/torch MPLCONFIGDIR=/tmp/matplotlib HOME=/tmp

RUN apt-get update && apt-get install -y --no-install-recommends git libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && git config --system --add safe.directory '*'      # lets train.py record the commit as a non-root user

COPY requirements.txt /tmp/requirements.txt
RUN pip install torch torchvision --index-url "$TORCH_INDEX" \
    && pip install -r /tmp/requirements.txt

WORKDIR /workspace
