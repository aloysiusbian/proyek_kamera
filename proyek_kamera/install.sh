#!/usr/bin/env bash
# Instalasi untuk Raspberry Pi 5 (Raspberry Pi OS 64-bit)
set -e
cd "$(dirname "$0")"
sudo apt update
sudo apt remove -y python3-rpi.gpio || true
sudo apt install -y build-essential cmake pkg-config python3-dev python3-venv \
  python3-rpi-lgpio libopenblas-dev liblapack-dev libjpeg-dev libgl1 libglib2.0-0
python3 -m venv --system-site-packages venv
source venv/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install ultralytics face_recognition requests numpy pillow ncnn
pip install "setuptools<81"
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt').export(format='ncnn')" \
  || echo "Ekspor NCNN gagal, program tetap berjalan dengan yolov8n.pt"
[ -f .env ] || cp .env.contoh .env
chmod 600 .env
echo "Selesai. Isi file .env terlebih dahulu."
