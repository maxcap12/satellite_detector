#!/bin/bash -l
# One-time setup on the Uni.lu Iris cluster. Run it on a GPU node so torch picks up CUDA:
#   srun -p gpu --gres=gpu:1 -c 7 --time=01:00:00 --pty bash -i
#   bash hpc/setup_env.sh
set -eo pipefail
cd "$(dirname "$0")/.."

module purge
module load lang/Python            # `module avail lang/Python` to see versions

python -m venv "$HOME/venvs/spark"
source "$HOME/venvs/spark/bin/activate"
pip install --upgrade pip
# Iris has V100 GPUs (sm_70). Default PyPI torch is built for CUDA 13, which dropped Volta
# ("no kernel image is available"), so install the CUDA 12.6 build first.
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126   # newest pair on cu126
pip install -r requirements.txt

# Cache the ImageNet encoder weights in $SCRATCH ($HOME quota is small), so jobs never need the internet.
export TORCH_HOME=${TORCH_HOME:-$SCRATCH/.cache/torch}
python - <<'PY'
import segmentation_models_pytorch as smp, torch
for enc in ["resnet34", "resnet50"]:
    smp.Unet(enc, encoder_weights="imagenet", classes=3)
print("torch", torch.__version__, "cuda available:", torch.cuda.is_available())
PY
