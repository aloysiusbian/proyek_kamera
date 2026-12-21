#!/usr/bin/env python3
"""Sistem Kamera Pengawas Cerdas: YOLOv8n + Face Recognition + HC-SR04 + Telegram.

Proyek Akhir Embedded System
  Aloysius Abian Dwi Hananta (235314174)
  Shucbert Berkath Manalu    (235314204)
"""

import csv
import logging
import os
import signal
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import face_recognition
import numpy as np
import requests
import RPi.GPIO as GPIO
from PIL import Image, ImageOps
from ultralytics import YOLO

from konfig import muat_env

muat_env()

# ===================== KONFIGURASI =====================
BASE_DIR = Path(__file__).resolve().parent
DIR_WAJAH = BASE_DIR / "wajah_dikenal"
DIR_BUKTI = BASE_DIR / "bukti_deteksi"

# Rahasia dibaca dari environment variable (lihat panduan, file .env)
BOT_TOKEN = os.getenv("BOT_TOKEN", "")
CHAT_ID = os.getenv("CHAT_ID", "")
# IP Webcam: http://IP:8080/video | DroidCam: http://IP:4747/video
URL_KAMERA = os.getenv("URL_KAMERA", "http://192.168.1.10:8080/video")
# Set TAMPILKAN=0 untuk mode headless
TAMPILKAN = os.getenv("TAMPILKAN", "1") == "1" and bool(os.getenv("DISPLAY"))

PIN_TRIG = 23                # BCM (pin fisik 16)
PIN_ECHO = 24                # BCM (pin fisik 18), lewat voltage divider
PIN_BUZZER = 18              # BCM (pin fisik 12)
# Isi BUZZER_AKTIF_LOW=1 di .env jika modul berbunyi saat sinyal LOW
BUZZER_ON = GPIO.LOW if os.getenv("BUZZER_AKTIF_LOW", "0") == "1" else GPIO.HIGH
BUZZER_OFF = GPIO.HIGH if BUZZER_ON == GPIO.LOW else GPIO.LOW
BATAS_JARAK_CM = 150.0
TOLERANCE = 0.5              # makin kecil makin ketat
CONF_YOLO = 0.5
FRAME_WAJAH_TERTUTUP = 3     # frame berturut-turut
FRAME_WAJAH_ASING = 2        # frame berturut-turut
COOLDOWN_DETIK = 30
MAKS_GAGAL_FRAME = 5
MAKS_SNAPSHOT = 1000         # file terlama dihapus agar storage tidak penuh

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("kamera")
berhenti = threading.Event()
dijeda = threading.Event()     # diatur lewat /pause dan /resume
FILE_LOG = BASE_DIR / "logs" / "log_deteksi.csv"


def catat_csv(status, jarak, label, notifikasi):
    try:
        FILE_LOG.parent.mkdir(exist_ok=True)
        baru = not FILE_LOG.exists()
        with open(FILE_LOG, "a", newline="") as f:
            w = csv.writer(f)
            if baru:
                w.writerow(["waktu", "status", "jarak_cm", "label", "notifikasi"])
            w.writerow([f"{datetime.now():%Y-%m-%d %H:%M:%S}", status,
                        f"{jarak:.1f}", label, notifikasi])
    except OSError as e:
        log.error("Gagal menulis log CSV: %s", e)


# ===================== KAMERA =====================
class Kamera(threading.Thread):
    """Membaca stream di thread terpisah dan hanya menyimpan frame terbaru."""

    def __init__(self, url):
        super().__init__(daemon=True)
        self.url = url
        self._kunci = threading.Lock()
        self._frame = None
        self._nomor = 0
        self._waktu = 0.0

    def _buka(self):
        return cv2.VideoCapture(self.url, cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000,
        ])

    def run(self):
        cap = self._buka()
        gagal = 0
        try:
            while not berhenti.is_set():
                ok, frame = cap.read()
                if ok:
                    gagal = 0
                    with self._kunci:
                        self._frame = frame
                        self._nomor += 1
                        self._waktu = time.monotonic()
                    continue
                gagal += 1
                if gagal >= MAKS_GAGAL_FRAME:
                    log.warning("Kamera terputus, menyambung ulang...")
                    cap.release()
                    berhenti.wait(2)
                    cap = self._buka()
                    gagal = 0
                else:
                    berhenti.wait(0.2)
        finally:
            cap.release()

    def ambil(self, maks_umur=3.0):
        """Return (nomor_frame, salinan_frame) atau (0, None) jika basi."""
        with self._kunci:
            if self._frame is None or time.monotonic() - self._waktu > maks_umur:
                return 0, None
            return self._nomor, self._frame.copy()


# ===================== SENSOR HC-SR04 =====================
def setup_gpio():
    GPIO.setmode(GPIO.BCM)
    GPIO.setwarnings(False)
    GPIO.setup(PIN_TRIG, GPIO.OUT, initial=GPIO.LOW)
    GPIO.setup(PIN_ECHO, GPIO.IN)
    GPIO.setup(PIN_BUZZER, GPIO.OUT, initial=BUZZER_OFF)
    time.sleep(0.5)


def baca_sekali(timeout=0.04):
    """Satu kali pengukuran (cm). Mengembalikan 999 jika gagal."""
    GPIO.output(PIN_TRIG, GPIO.HIGH)
    time.sleep(0.00001)
    GPIO.output(PIN_TRIG, GPIO.LOW)

    batas = time.monotonic() + timeout
    while GPIO.input(PIN_ECHO) == GPIO.LOW:
        if time.monotonic() > batas:
            return 999.0
    mulai = time.monotonic()

    batas = mulai + timeout
    while GPIO.input(PIN_ECHO) == GPIO.HIGH:
        if time.monotonic() > batas:
            return 999.0
    jarak = (time.monotonic() - mulai) * 34300 / 2
    return jarak if 2 <= jarak <= 400 else 999.0


def baca_jarak():
    """Filter median dari 3 kali pembacaan."""
    hasil = []
    for _ in range(3):
        hasil.append(baca_sekali())
        time.sleep(0.06)  # jeda agar gema sebelumnya hilang
    return statistics.median(hasil)


# ===================== BUZZER =====================
def _bip(jumlah):
    try:
        for _ in range(jumlah):
            if berhenti.is_set():
                break
            GPIO.output(PIN_BUZZER, BUZZER_ON)
            time.sleep(0.2)
            GPIO.output(PIN_BUZZER, BUZZER_OFF)
            time.sleep(0.15)
    finally:
        GPIO.output(PIN_BUZZER, BUZZER_OFF)


def bunyikan_buzzer(jumlah=3):
    """Berbunyi di thread terpisah agar deteksi tidak terhenti."""
    t = threading.Thread(target=_bip, args=(jumlah,))
    t.start()
    return t


# ===================== WAJAH =====================
def muat_wajah():
    """Nama diambil dari nama folder: wajah_dikenal/Shucbert/*.jpg."""
    DIR_WAJAH.mkdir(exist_ok=True)
    encodings, nama = [], []
    for berkas in sorted(DIR_WAJAH.glob("*/*")):
        if berkas.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        try:
            with Image.open(berkas) as img:
                img = ImageOps.exif_transpose(img).convert("RGB")
                img.thumbnail((1000, 1000))
                data = np.array(img)
            hasil = face_recognition.face_encodings(data)
        except Exception as e:
            log.warning("Gagal membaca %s: %s", berkas.name, e)
            continue
        if len(hasil) != 1:
            log.warning("%s dilewati (terdeteksi %d wajah, harus 1)",
                        berkas.name, len(hasil))
            continue
        encodings.append(hasil[0])
        nama.append(berkas.parent.name)
    log.info("Database wajah: %d foto, %s", len(nama), sorted(set(nama)))
    if not nama:
        log.warning("Database kosong: semua wajah akan dianggap Unknown")
    return encodings, nama


def kenali_wajah(crop, db_enc, db_nama):
    """Return list (nama, jarak_wajah, kotak) pada potongan gambar orang."""
    skala = min(1.0, 640 / max(crop.shape[:2]))
    if skala < 1.0:
        crop = cv2.resize(crop, None, fx=skala, fy=skala)
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    lokasi = face_recognition.face_locations(rgb, model="hog")
    hasil = []
    for enc, kotak in zip(face_recognition.face_encodings(rgb, lokasi), lokasi):
        nama, jarak = "Unknown", None
        if db_enc:
            semua = face_recognition.face_distance(db_enc, enc)
            i = int(np.argmin(semua))
            jarak = float(semua[i])
            if jarak < TOLERANCE:
                nama = db_nama[i]
        hasil.append((nama, jarak, tuple(int(v / skala) for v in kotak)))
    return hasil


# ===================== TELEGRAM =====================
def api(metode):
    return f"https://api.telegram.org/bot{BOT_TOKEN}/{metode}"


def kirim_telegram_pesan(teks):
    try:
        requests.post(api("sendMessage"),
                      data={"chat_id": CHAT_ID, "text": teks},
                      timeout=10).raise_for_status()
    except requests.RequestException as e:
        # Jangan cetak e: URL di dalamnya memuat token
        log.error("Gagal kirim pesan: %s", type(e).__name__)


def kirim_telegram_foto(path_foto, caption):
    """Kirim foto via sendPhoto (multipart/form-data), maksimal 3 percobaan."""
    for percobaan in range(1, 4):
        try:
            mulai = time.monotonic()
            with open(path_foto, "rb") as f:
                r = requests.post(api("sendPhoto"),
                                  data={"chat_id": CHAT_ID, "caption": caption},
                                  files={"photo": f}, timeout=20)
            r.raise_for_status()
            log.info("Foto terkirim (latensi %.2f detik)",
                     time.monotonic() - mulai)
            return True
        except (requests.RequestException, OSError) as e:
            log.error("Gagal kirim foto (%d/3): %s",
                      percobaan, type(e).__name__)
            if berhenti.wait(3):
                break
    return False


def simpan_snapshot(frame, awalan="bukti"):
    DIR_BUKTI.mkdir(exist_ok=True)
    path = DIR_BUKTI / f"{awalan}_{datetime.now():%Y%m%d_%H%M%S_%f}.jpg"
    if not cv2.imwrite(str(path), frame):
        log.error("Gagal menyimpan snapshot (cek ruang penyimpanan)")
        return None
    berkas = sorted(DIR_BUKTI.glob("*.jpg"), key=lambda p: p.stat().st_mtime)
    for lama in berkas[:-MAKS_SNAPSHOT]:
        lama.unlink(missing_ok=True)
    return path


def proses_perintah(teks, kamera, mulai):
    perintah = teks.split()[0].split("@")[0].lower() if teks.split() else ""
    if perintah == "/status":
        jumlah = len(list(DIR_BUKTI.glob("*.jpg")))
        aktif = int(time.monotonic() - mulai)
        _, frame = kamera.ambil()
        kirim_telegram_pesan(
            f"Status sistem: {'DIJEDA' if dijeda.is_set() else 'AKTIF'}\n"
            f"Kamera: {'terhubung' if frame is not None else 'TERPUTUS'}\n"
            f"Lama aktif: {aktif // 3600} jam {aktif % 3600 // 60} menit\n"
            f"Snapshot tersimpan: {jumlah}")
    elif perintah == "/pause":
        dijeda.set()
        kirim_telegram_pesan("Notifikasi dijeda. Kirim /resume untuk mengaktifkan.")
    elif perintah == "/resume":
        dijeda.clear()
        kirim_telegram_pesan("Notifikasi aktif kembali.")
    elif perintah == "/foto":
        _, frame = kamera.ambil()
        if frame is None:
            kirim_telegram_pesan("Kamera sedang terputus.")
            return
        path = simpan_snapshot(frame, "manual")
        if path:
            kirim_telegram_foto(
                path, f"Kondisi ruangan {datetime.now():%d-%m-%Y %H:%M:%S}")


def pendengar_telegram(kamera, mulai):
    """Background thread: long polling getUpdates."""
    offset = None
    siap = False  # pesan lama sebelum program hidup diabaikan
    while not berhenti.is_set():
        try:
            params = {"timeout": 20 if siap else 0}
            if not siap:
                params["offset"] = -1
            elif offset is not None:
                params["offset"] = offset
            r = requests.get(api("getUpdates"), params=params, timeout=30)
            r.raise_for_status()
            for u in r.json().get("result", []):
                offset = u["update_id"] + 1
                pesan = u.get("message", {})
                if not siap:
                    continue
                if str(pesan.get("chat", {}).get("id")) != CHAT_ID:
                    continue  # hanya pemilik yang boleh memberi perintah
                proses_perintah(pesan.get("text", ""), kamera, mulai)
            siap = True
        except Exception as e:
            log.error("Polling Telegram gagal: %s", type(e).__name__)
            berhenti.wait(5)


# ===================== PROGRAM UTAMA =====================
def kotak_teks(img, x1, y1, x2, y2, teks, warna):
    cv2.rectangle(img, (x1, y1), (x2, y2), warna, 2)
    cv2.putText(img, teks, (x1, max(y1 - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, warna, 2)


def main():
    if not BOT_TOKEN or not CHAT_ID:
        raise SystemExit("BOT_TOKEN dan CHAT_ID belum diatur.")
    for sinyal in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sinyal, lambda *_: berhenti.set())

    DIR_BUKTI.mkdir(exist_ok=True)
    db_enc, db_nama = muat_wajah()
    ncnn = BASE_DIR / "yolov8n_ncnn_model"
    bobot = ncnn if ncnn.is_dir() else BASE_DIR / "yolov8n.pt"
    model = YOLO(str(bobot), task="detect")
    log.info("Model: %s", bobot.name)
    setup_gpio()

    kamera = Kamera(URL_KAMERA)
    pengirim = ThreadPoolExecutor(max_workers=1)
    kamera.start()
    mulai = time.monotonic()
    threading.Thread(target=pendengar_telegram, args=(kamera, mulai),
                     daemon=True).start()
    log.info("Sistem aktif")

    frame_terakhir = 0
    hitung_tertutup = hitung_asing = 0
    kirim_terakhir = log_aman_terakhir = float("-inf")

    try:
        while not berhenti.is_set():
            nomor, frame = kamera.ambil()
            if frame is None or nomor == frame_terakhir:
                if frame is None:
                    hitung_tertutup = hitung_asing = 0
                berhenti.wait(0.05)
                continue
            frame_terakhir = nomor
            tampil = frame.copy()

            hasil = model(frame, classes=[0], conf=CONF_YOLO, verbose=False)[0]
            orang = [(tuple(map(int, b.xyxy[0])), float(b.conf[0]))
                     for b in hasil.boxes]

            jarak = baca_jarak() if orang else 999.0

            if orang and jarak < BATAS_JARAK_CM:
                ada_tertutup = False
                dikenal, asing = [], []
                for (x1, y1, x2, y2), conf in orang:
                    x1, y1 = max(x1, 0), max(y1, 0)
                    crop = frame[y1:y2, x1:x2]
                    wajah = kenali_wajah(crop, db_enc, db_nama) if crop.size else []
                    kotak_teks(tampil, x1, y1, x2, y2,
                               f"Orang {conf:.2f}", (0, 255, 255))
                    if not wajah:
                        ada_tertutup = True
                    for nama, d, (atas, kanan, bawah, kiri) in wajah:
                        aman = nama != "Unknown"
                        label = nama if d is None else f"{nama} {d:.2f}"
                        kotak_teks(tampil, x1 + kiri, y1 + atas,
                                   x1 + kanan, y1 + bawah, label,
                                   (0, 255, 0) if aman else (0, 0, 255))
                        (dikenal if aman else asing).append(label)

                hitung_asing = hitung_asing + 1 if asing else 0
                hitung_tertutup = hitung_tertutup + 1 if ada_tertutup else 0

                status = detail = None
                if asing and hitung_asing >= FRAME_WAJAH_ASING:
                    status = "WAJAH TIDAK DIKENAL"
                    detail = ", ".join(asing) + " (nama, face distance)"
                elif hitung_tertutup >= FRAME_WAJAH_TERTUTUP:
                    status = "WAJAH TERTUTUP/TIDAK TERLIHAT"
                    detail = f"skor YOLO {max(c for _, c in orang):.2f}"

                sekarang = time.monotonic()
                if (status and not dijeda.is_set()
                        and sekarang - kirim_terakhir >= COOLDOWN_DETIK):
                    cv2.putText(tampil, f"{status} | {jarak:.0f} cm", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    bunyikan_buzzer()  # tetap bunyi walau internet mati
                    kirim_terakhir = sekarang
                    path = simpan_snapshot(tampil)
                    if path:
                        caption = ("Ada orang mendekat (tidak dikenal)\n"
                                   f"Status: {status}\n"
                                   f"Jarak: {jarak:.1f} cm\n"
                                   f"Label: {detail}\n"
                                   f"Waktu: {datetime.now():%d-%m-%Y %H:%M:%S}")
                        pengirim.submit(kirim_telegram_foto, path, caption)
                        log.warning("%s pada %.1f cm", status, jarak)
                        catat_csv(status, jarak, detail, "dikirim")
                elif (dikenal and not asing and not ada_tertutup
                      and sekarang - log_aman_terakhir >= 10):
                    log.info("AMAN: %s pada %.1f cm",
                             ", ".join(dikenal), jarak)
                    catat_csv("AMAN", jarak, ", ".join(dikenal), "tidak")
                    log_aman_terakhir = sekarang
                elif (status and dijeda.is_set()
                      and sekarang - log_aman_terakhir >= 10):
                    catat_csv(status, jarak, detail, "dijeda")
                    log_aman_terakhir = sekarang
            else:
                hitung_tertutup = hitung_asing = 0

            if TAMPILKAN:
                cv2.imshow("Kamera Pengawas", tampil)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        berhenti.set()
        pengirim.shutdown(wait=True, cancel_futures=True)
        kamera.join(timeout=8)
        GPIO.cleanup()
        if TAMPILKAN:
            cv2.destroyAllWindows()
        log.info("Sistem berhenti")


if __name__ == "__main__":
    main()
