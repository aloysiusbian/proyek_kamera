#!/usr/bin/env python3
"""Mengambil foto wajah Shucbert dari berbagai sudut lewat kamera HP."""
import os
import time
from datetime import datetime
from pathlib import Path

import cv2
import face_recognition

from konfig import muat_env

muat_env()
URL = os.getenv("URL_KAMERA", "http://192.168.137.112:8080/video")
FOLDER = Path(__file__).resolve().parent / "wajah_dikenal" / "Shucbert"

POSE = [
    "Hadap depan, ekspresi netral", "Hadap depan, tersenyum",
    "Menoleh sedikit ke kiri", "Menoleh sedikit ke kanan",
    "Menoleh lebih jauh ke kiri (sekitar 30 derajat)",
    "Menoleh lebih jauh ke kanan (sekitar 30 derajat)",
    "Dagu sedikit naik", "Dagu sedikit turun",
    "Jarak sekitar 1 meter", "Jarak sekitar 1,4 meter",
    "Pencahayaan berbeda", "Dengan/tanpa kacamata (sesuai kebiasaan)",
]


def jepret():
    cap = cv2.VideoCapture(URL)
    frame = None
    for _ in range(10):  # buang frame awal
        ok, baru = cap.read()
        if ok:
            frame = baru
    cap.release()
    return frame


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    for i, pose in enumerate(POSE, 1):
        while True:
            if input(f"\n[{i}/{len(POSE)}] {pose}. Enter (s = lewati): ") == "s":
                break
            for n in (3, 2, 1):
                print(n, flush=True)
                time.sleep(1)
            frame = jepret()
            if frame is None:
                print("Kamera tidak tersambung, coba lagi.")
                continue
            jumlah = len(face_recognition.face_locations(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            if jumlah != 1:
                print(f"Terdeteksi {jumlah} wajah (harus 1), ulangi.")
                continue
            path = FOLDER / f"shucbert_{datetime.now():%H%M%S}_{i:02d}.jpg"
            if cv2.imwrite(str(path), frame):
                print("Tersimpan:", path.name)
                break
            print("Gagal menyimpan, coba lagi.")
    print("\nSelesai. Jalankan ulang main.py agar foto dimuat.")


if __name__ == "__main__":
    main()
