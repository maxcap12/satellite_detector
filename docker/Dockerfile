# Training image for SPARK 2024 segmentation.
# RTX 5090 (Blackwell, sm_120) needs PyTorch >= 2.7 built against CUDA 12.8.
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TORCH_HOME=/cache/torch \
    HF_HOME=/cache/hf

# libgl/libglib for OpenCV, git so config.json records the commit
RUN apt-get update && apt-get install -y --no-install-recommends \
        git libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

COPY docker/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

# code is bind-mounted at /workspace; mark it safe for git (owned by the host user)
RUN git config --system --add safe.directory /workspace
WORKDIR /workspace
