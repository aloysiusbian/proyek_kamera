#!/usr/bin/env bash
# Jalankan TANPA sudo dari folder proyek
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
sudo tee /etc/systemd/system/kamera-pengawas.service > /dev/null << UNIT
[Unit]
Description=Kamera Pengawas Cerdas
Wants=network-online.target
After=network-online.target

[Service]
User=$USER
SupplementaryGroups=gpio
WorkingDirectory=$DIR
Environment=TAMPILKAN=0
Environment=PYTHONUNBUFFERED=1
ExecStart="$DIR/venv/bin/python" "$DIR/main.py"
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
UNIT
sudo systemctl daemon-reload
sudo systemctl enable --now kamera-pengawas
systemctl status kamera-pengawas --no-pager
