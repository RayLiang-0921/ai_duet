#!/usr/bin/env bash
# 在 WSL2 中以 GPU 執行樂團（band_mrt2.py → band/ 套件）；聲音由 Windows 端的播放程式送到喇叭，沒接上時改經 WSLg 的 PulseAudio。
set -euo pipefail

cd "$(dirname "$0")"
source "${AI_DUET_VENV:-$HOME/ai_duet_gpu_venv}/bin/activate"

export MAGENTA_HOME="${MAGENTA_HOME:-/mnt/c/Users/ray/Documents/Magenta}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_ALLOCATOR=platform
export TF_CPP_MIN_LOG_LEVEL=2   # 不印 XLA 的一般警告（例如編譯時試記憶體用量的 out of memory 訊息，都是無害的）

# libpulse 以 apt-get download 解壓到使用者目錄（免 sudo），見 README「GPU 加速 (WSL2)」
PULSE_LIB="$HOME/pulse_libs/root/usr/lib/x86_64-linux-gnu"
export LD_LIBRARY_PATH="$PULSE_LIB:$PULSE_LIB/pulseaudio:${LD_LIBRARY_PATH:-}"

echo "[AI Duet] 啟動中（約 1 分半；第一次或新增樂器後會久一點）..."
exec python band_mrt2.py
