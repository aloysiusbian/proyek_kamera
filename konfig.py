"""Membaca file .env di folder proyek."""
import os
from pathlib import Path


def muat_env():
    berkas = Path(__file__).resolve().parent / ".env"
    if not berkas.exists():
        return
    for baris in berkas.read_text(encoding="utf-8").splitlines():
        baris = baris.strip()
        if baris and not baris.startswith("#") and "=" in baris:
            kunci, nilai = baris.split("=", 1)
            os.environ.setdefault(kunci.strip(), nilai.strip().strip("\"'"))
