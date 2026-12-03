#!/usr/bin/env bash
# One-time setup on Colab (or any Linux box with an NVIDIA GPU). Run from the project root:
#   bash setup/setup_colab.sh
set -euo pipefail
cd "$(dirname "$0")/.."

# Headless OpenGL (EGL) for MuJoCo rendering + FFmpeg for video decoding.
if command -v apt-get >/dev/null; then
  apt-get -qq update && apt-get -qq install -y libegl1 libgl1 libglfw3 ffmpeg > /dev/null
fi

# Colab already has CUDA PyTorch; on Linux LeRobot's [libero] extra pulls in hf-libero.
pip install -q "lerobot[smolvla,libero,training,dataset]==0.7.0" imageio imageio-ffmpeg av

python scripts/vla.py download   # no-op for files already in the folder
python scripts/vla.py check
