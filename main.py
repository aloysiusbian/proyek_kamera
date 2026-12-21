#!/usr/bin/env python3
"""Sistem Kamera Pengawas Cerdas: YOLOv8n + Face Recognition + HC-SR04 + Telegram.

Proyek Akhir Embedded System
  Aloysius Abian Dwi Hananta (235314174)
  Shucbert Berkath Manalu    (235314204)

Alur: YOLOv8n mendeteksi manusia, lalu HC-SR04 (thread terpisah) memverifikasi
bahwa orang berada dalam radius pemeriksaan, baru wajah dicek.
Kalibrasi radius: python main.py --kalibrasi
"""

import csv
import html
import logging
import os
import signal
import statistics
import sys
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
FILE_LOG = BASE_DIR / "logs" / "log_deteksi.csv"

BOT_TOKEN = os.getenv("BOT_TOKEN", "")
CHAT_ID = os.getenv("CHAT_ID", "")
# IP Webcam: http://IP:8080/video | DroidCam: http://IP:4747/video
URL_KAMERA = os.getenv("URL_KAMERA", "http://192.168.137.219:8080/video")
TAMPILKAN = os.getenv("TAMPILKAN", "1") == "1" and bool(os.getenv("DISPLAY"))
PERANGKAT = os.getenv("NAMA_PERANGKAT", "Raspberry Pi 5 - Ruang Utama")

PIN_TRIG = 23                # BCM (pin fisik 16)
PIN_ECHO = 24                # BCM (pin fisik 18), lewat voltage divider
PIN_BUZZER = 18              # BCM (pin fisik 12)
BUZZER_ON = GPIO.LOW if os.getenv("BUZZER_AKTIF_LOW", "0") == "1" else GPIO.HIGH
BUZZER_OFF = GPIO.HIGH if BUZZER_ON == GPIO.LOW else GPIO.LOW

TOLERANCE = 0.5              # makin kecil makin ketat
CONF_YOLO = 0.5
# Radius pemeriksaan: orang di luar radius ini tidak dicek.
RADIUS_CM = float(os.getenv("RADIUS_CM", "200"))
# Rasio tinggi kotak YOLO terhadap tinggi frame saat orang berdiri tepat di
# batas radius. Ukur dengan: python main.py --kalibrasi
UKURAN_RADIUS = float(os.getenv("UKURAN_RADIUS", "0.45"))
ZONA_TENGAH = float(os.getenv("ZONA_TENGAH", "0.2"))  # +/- dari tengah frame
TOLERANSI_KAMERA = 0.5   # sensor ditolak jika kotak < separuh ukuran radius
KEPALA_RASIO = 0.6           # bagian atas kotak orang yang dicari wajahnya
WAJAH_INTERVAL = 0.5         # detik antarpengecekan wajah
KONFIRMASI_ASING = 1.0       # detik wajah tidak dikenal terus terlihat
KONFIRMASI_TERTUTUP = 2.0    # detik wajah tertutup/membelakangi
COOLDOWN_DETIK = 30
MASUK_COOLDOWN_DETIK = int(os.getenv("MASUK_COOLDOWN_DETIK", "60"))
# Lama jeda bawaan untuk /pause (menit). 0 = tanpa batas waktu.
JEDA_DEFAULT_MENIT = int(os.getenv("JEDA_DEFAULT_MENIT", "120"))
MAKS_GAGAL_FRAME = 5
MAKS_SNAPSHOT = 1000
TRIPWIRE_Y = 0.85

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("kamera")
berhenti = threading.Event()
dijeda = threading.Event()
jeda = {"sampai": None}
statistik = {"deteksi": 0, "aman": 0, "masuk": 0, "terdekat": None,
             "terakhir": "-", "fps": 0.0}
kunci_heat = threading.Lock()
heat = None


def catat_csv(status, jarak, label, notifikasi):
    try:
        FILE_LOG.parent.mkdir(exist_ok=True)
        baru = not FILE_LOG.exists()
        with open(FILE_LOG, "a", newline="") as f:
            w = csv.writer(f)
            if baru:
                w.writerow(["waktu", "status", "jarak_cm", "label", "notifikasi"])
            w.writerow([f"{datetime.now():%Y-%m-%d %H:%M:%S}", status,
                        "NA" if jarak is None else f"{jarak:.1f}",
                        label, notifikasi])
    except OSError as e:
        log.error("Gagal menulis log CSV: %s", e)


class Kondisi:
    """Mengukur berapa lama suatu kondisi terus terjadi (toleransi celah)."""

    def __init__(self, toleransi=1.0):
        self.toleransi = toleransi
        self.mulai = None
        self.terakhir = 0.0

    def perbarui(self, aktif, now):
        if not aktif:
            return 0.0
        if self.mulai is None or now - self.terakhir > self.toleransi:
            self.mulai = now
        self.terakhir = now
        return now - self.mulai

    def reset(self):
        self.mulai = None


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


def baca_sekali(timeout=0.03):
    """Satu kali pengukuran (cm). Mengembalikan 999 jika gagal."""
    GPIO.output(PIN_TRIG, GPIO.HIGH)
    time.sleep(0.00001)
    GPIO.output(PIN_TRIG, GPIO.LOW)

    batas = time.perf_counter() + timeout
    while GPIO.input(PIN_ECHO) == GPIO.LOW:
        if time.perf_counter() > batas:
            return 999.0
    mulai = time.perf_counter()

    batas = mulai + timeout
    while GPIO.input(PIN_ECHO) == GPIO.HIGH:
        if time.perf_counter() > batas:
            return 999.0
    jarak = (time.perf_counter() - mulai) * 34300 / 2
    return jarak if 2 <= jarak <= 400 else 999.0


def baca_jarak():
    """Filter median dari 3 kali pembacaan."""
    hasil = []
    for _ in range(3):
        hasil.append(baca_sekali())
        time.sleep(0.06)
    return statistics.median(hasil)


class Sensor(threading.Thread):
    """Membaca jarak di latar belakang, hanya saat YOLO melihat orang."""

    def __init__(self):
        super().__init__(daemon=True)
        self.ada_orang = threading.Event()
        self._kunci = threading.Lock()
        self._jarak = None
        self._waktu = 0.0
        self._gagal = 0
        self._pernah = False

    def run(self):
        while not berhenti.is_set():
            if not self.ada_orang.wait(0.5):
                continue
            try:
                j = baca_jarak()
            except RuntimeError:
                berhenti.wait(0.5)
                continue
            with self._kunci:
                self._pernah = True
                self._jarak = None if j >= 999 else j
                self._waktu = time.monotonic()
                self._gagal = self._gagal + 1 if j >= 999 else 0
            berhenti.wait(0.1)

    def terbaru(self, maks_umur=1.5):
        with self._kunci:
            if self._jarak is None or time.monotonic() - self._waktu > maks_umur:
                return None
            return self._jarak

    def status(self):
        with self._kunci:
            if not self._pernah:
                return "siaga"
            return "tidak terbaca" if self._gagal >= 5 else "OK"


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
    except RuntimeError:
        pass
    finally:
        try:
            GPIO.output(PIN_BUZZER, BUZZER_OFF)
        except RuntimeError:
            pass


def bunyikan_buzzer(jumlah=3):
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
    """Return list (nama, face_distance, kotak) pada potongan gambar."""
    skala = min(1.0, 512 / max(crop.shape[:2]))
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


def zona_orang(kotak, W, H, jarak):
    """Menentukan apakah orang berada dalam radius. Return (dekat, sumber).

    Orang di tengah frame (searah sensor) diverifikasi sensor. Orang di
    pinggir frame, atau saat sensor tidak terbaca, dinilai dari ukuran kotak.
    """
    x1, y1, x2, y2 = kotak
    tinggi = max(y2 - y1, 0) / H
    tengah = abs((x1 + x2) / 2 / W - 0.5) <= ZONA_TENGAH
    if tengah and jarak is not None:
        if tinggi < UKURAN_RADIUS * TOLERANSI_KAMERA:
            return False, "sensor ditolak kamera"
        return jarak <= RADIUS_CM, "sensor + kamera"
    sumber = "kamera (sensor tak terbaca)" if tengah else "kamera (luar sumbu sensor)"
    return tinggi >= UKURAN_RADIUS, sumber


def evaluasi_wajah(frame, orang, db_enc, db_nama):
    """Dijalankan di thread pekerja agar deteksi YOLO tidak tertahan."""
    H, W = frame.shape[:2]
    dikenal, asing, kotak, tertutup, nama_ok = [], [], [], False, []
    for (x1, y1, x2, y2), _ in orang:
        x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
        tinggi = y2 - y1
        if tinggi <= 0 or x2 <= x1:
            continue
        crop = frame[y1:y1 + int(tinggi * KEPALA_RASIO), x1:x2]
        wajah = kenali_wajah(crop, db_enc, db_nama) if crop.size else []
        if not wajah:
            tertutup = True
        for nama, d, (atas, kanan, bawah, kiri) in wajah:
            label = nama if d is None else f"{nama} {d:.2f}"
            aman = nama != "Unknown"
            if aman:
                nama_ok.append(nama)
            kotak.append((x1 + kiri, y1 + atas, x1 + kanan, y1 + bawah,
                          label, aman))
            (dikenal if aman else asing).append(label)
    return {"frame": frame, "orang": orang, "dikenal": dikenal,
            "asing": asing, "tertutup": tertutup, "kotak": kotak,
            "nama": sorted(set(nama_ok))}


# ===================== TELEGRAM =====================
def api(metode):
    return f"https://api.telegram.org/bot{BOT_TOKEN}/{metode}"


def kirim_telegram_pesan(teks):
    try:
        requests.post(api("sendMessage"),
                      data={"chat_id": CHAT_ID, "text": teks,
                            "parse_mode": "HTML"},
                      timeout=10).raise_for_status()
    except requests.RequestException as e:
        log.error("Gagal kirim pesan: %s", type(e).__name__)


def kirim_telegram_foto(path_foto, caption):
    """Kirim foto via sendPhoto (multipart/form-data), maksimal 3 percobaan."""
    for percobaan in range(1, 4):
        try:
            mulai = time.monotonic()
            with open(path_foto, "rb") as f:
                r = requests.post(api("sendPhoto"),
                                  data={"chat_id": CHAT_ID, "caption": caption,
                                        "parse_mode": "HTML"},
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


def kirim_dokumen(path, caption):
    try:
        with open(path, "rb") as f:
            requests.post(api("sendDocument"),
                          data={"chat_id": CHAT_ID, "caption": caption},
                          files={"document": f}, timeout=30).raise_for_status()
    except (requests.RequestException, OSError) as e:
        log.error("Gagal kirim dokumen: %s", type(e).__name__)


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


def baris(label, nilai):
    return f"<code>{label:<11}: {html.escape(str(nilai))}</code>"


def teks_jarak(jarak):
    return "tidak terbaca" if jarak is None else f"{jarak:.1f} cm"


# ===================== TAMPILAN =====================
def teks_cv(img, teks, x, y, skala=0.5, warna=(255, 255, 255), tebal=1):
    cv2.putText(img, teks, (x, y), cv2.FONT_HERSHEY_SIMPLEX, skala, warna,
                tebal, cv2.LINE_AA)


def hias(frame, nomor, jarak, orang):
    """Foto bukti: banner, kotak orang, tripwire, dan info bawah."""
    img = frame.copy()
    t, l = img.shape[:2]
    k = max(l / 640, 0.5)
    p = lambda v: int(v * k)
    for i, ((x1, y1, x2, y2), conf) in enumerate(orang):
        label = f"Orang {conf:.0%}"
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        atas = max(y1, p(62))
        cv2.rectangle(img, (x1, atas - p(20)), (x1 + p(100), atas),
                      (0, 0, 255), -1)
        teks_cv(img, label, x1 + p(4), atas - p(5), 0.5 * k)
        teks_cv(img, label, p(10), p(60 + 20 * i), 0.5 * k, (0, 255, 255))
    garis = int(t * TRIPWIRE_Y)
    cv2.line(img, (0, garis), (l, garis), (0, 255, 0), 2)
    teks_cv(img, "TRIPWIRE AKTIF", p(8), garis - p(8), 0.5 * k, (0, 255, 0))
    cv2.rectangle(img, (0, 0), (l, p(38)), (0, 0, 255), -1)
    teks_cv(img, "SISTEM PERINGATAN AKTIF", p(10), p(26), 0.7 * k, tebal=2)
    teks_cv(img, f"#{nomor:04d}", l - p(85), p(26), 0.7 * k, tebal=2)
    lapis = img.copy()
    cv2.rectangle(lapis, (0, t - p(48)), (l, t), (0, 0, 0), -1)
    img = cv2.addWeighted(lapis, 0.6, img, 0.4, 0)
    teks_cv(img, f"{datetime.now():%Y-%m-%d %H:%M:%S}", p(10), t - p(28), 0.5 * k)
    teks_cv(img, f"Jarak: {teks_jarak(jarak)}  |  {PERANGKAT}", p(10), t - p(8),
            0.45 * k)
    return img


def gambar_pratinjau(frame, orang, kotak_wajah, dekat=None):
    img = frame.copy()
    for i, ((x1, y1, x2, y2), conf) in enumerate(orang):
        dekat_ini = dekat is None or (i < len(dekat) and dekat[i])
        warna = (0, 255, 255) if dekat_ini else (150, 150, 150)
        cv2.rectangle(img, (x1, y1), (x2, y2), warna, 2)
        teks_cv(img, f"Orang {conf:.2f}", x1, max(y1 - 8, 15), 0.6, warna, 2)
    for x1, y1, x2, y2, label, aman in kotak_wajah:
        warna = (0, 255, 0) if aman else (0, 0, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), warna, 2)
        teks_cv(img, label, x1, max(y1 - 8, 15), 0.6, warna, 2)
    return img


# ===================== PERINTAH TELEGRAM =====================
def kirim_heatmap(kamera):
    _, frame = kamera.ambil()
    with kunci_heat:
        data = None if heat is None else heat.copy()
    if (frame is None or data is None or data.max() == 0
            or data.shape != frame.shape[:2]):
        kirim_telegram_pesan("Data heatmap belum ada atau kamera terputus.")
        return
    peta = cv2.applyColorMap((data / data.max() * 255).astype(np.uint8),
                             cv2.COLORMAP_JET)
    FILE_LOG.parent.mkdir(exist_ok=True)
    path = FILE_LOG.parent / "heatmap.jpg"
    cv2.imwrite(str(path), cv2.addWeighted(frame, 0.6, peta, 0.4, 0))
    kirim_telegram_foto(path, "Heatmap posisi orang sejak program aktif")


def kirim_laporan():
    hari = f"{datetime.now():%Y-%m-%d}"
    data = []
    if FILE_LOG.exists():
        with open(FILE_LOG, newline="") as f:
            data = [r for r in csv.DictReader(f) if r["waktu"].startswith(hari)]
    if not data:
        kirim_telegram_pesan("Belum ada catatan hari ini.")
        return
    peringatan = sum(r["notifikasi"] == "dikirim"
                     and r["status"] not in ("AMAN", "MASUK") for r in data)
    masuk = sum(r["status"] == "MASUK" for r in data)
    aman = sum(r["status"] == "AMAN" for r in data)
    kirim_dokumen(FILE_LOG, f"Laporan {hari}: {peringatan} peringatan, "
                            f"{masuk} masuk, {aman} catatan aman")


def atur_jeda(menit):
    jeda["sampai"] = time.monotonic() + menit * 60 if menit > 0 else None
    dijeda.set()


def teks_mode():
    if not dijeda.is_set():
        return "ARMED"
    sampai = jeda["sampai"]
    if sampai is None:
        return "DIJEDA (tanpa batas)"
    sisa = max(int((sampai - time.monotonic()) // 60) + 1, 1)
    return f"DIJEDA (sisa {sisa} menit)"


def proses_perintah(teks, kamera, sensor, mulai):
    perintah = teks.split()[0].split("@")[0].lower() if teks.split() else ""
    menit = int(time.monotonic() - mulai) // 60
    if perintah == "/status":
        _, frame = kamera.ambil()
        kirim_telegram_pesan("\n".join([
            "<b>STATUS SISTEM</b>", "",
            baris("Mode", teks_mode()),
            baris("Kamera", "terhubung" if frame is not None else "TERPUTUS"),
            baris("Sensor", sensor.status()),
            baris("FPS", f"{statistik['fps']:.1f}"),
            baris("Uptime", f"{menit} menit"),
            baris("Perangkat", PERANGKAT)]))
    elif perintah == "/stats":
        dekat = statistik["terdekat"]
        kirim_telegram_pesan("\n".join([
            "<b>STATISTIK SESI INI</b>", "",
            baris("Peringatan", statistik["deteksi"]),
            baris("Masuk", statistik["masuk"]),
            baris("Aman", statistik["aman"]),
            baris("Terdekat", "-" if dekat is None else f"{dekat:.1f} cm"),
            baris("Terakhir", statistik["terakhir"]),
            baris("FPS", f"{statistik['fps']:.1f}"),
            baris("Uptime", f"{menit} menit")]))
    elif perintah in ("/disarm", "/pause"):
        menit = JEDA_DEFAULT_MENIT
        bagian = teks.split()
        if len(bagian) > 1:
            try:
                menit = max(int(bagian[1]), 0)
            except ValueError:
                kirim_telegram_pesan("Format: /pause [menit], contoh /pause 60. "
                                     "/pause 0 = tanpa batas waktu.")
                return
        atur_jeda(menit)
        batas = f"selama {menit} menit" if menit else "tanpa batas waktu"
        kirim_telegram_pesan(
            f"Sistem <b>DIJEDA</b> {batas}.\nKamera tidak mendeteksi dan "
            "buzzer mati.\nKirim /arm untuk mengaktifkan kembali.")
    elif perintah in ("/arm", "/resume"):
        dijeda.clear()
        jeda["sampai"] = None
        kirim_telegram_pesan("Sistem <b>ARMED</b>. Kamera mendeteksi kembali.")
    elif perintah in ("/snapshot", "/foto"):
        _, frame = kamera.ambil()
        if frame is None:
            kirim_telegram_pesan("Kamera sedang terputus.")
            return
        path = simpan_snapshot(frame, "manual")
        if path:
            kirim_telegram_foto(
                path, f"Kondisi ruangan {datetime.now():%d-%m-%Y %H:%M:%S}")
    elif perintah == "/heatmap":
        kirim_heatmap(kamera)
    elif perintah == "/laporan":
        kirim_laporan()


def pendengar_telegram(kamera, sensor, mulai):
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
                proses_perintah(pesan.get("text", ""), kamera, sensor, mulai)
            siap = True
        except Exception as e:
            log.error("Polling Telegram gagal: %s", type(e).__name__)
            berhenti.wait(5)


# ===================== PROGRAM UTAMA =====================
def simpan_env(kunci, nilai):
    berkas = BASE_DIR / ".env"
    isi = berkas.read_text(encoding="utf-8").splitlines() if berkas.exists() else []
    for i, b in enumerate(isi):
        if b.strip().startswith(kunci + "="):
            isi[i] = f"{kunci}={nilai}"
            break
    else:
        isi.append(f"{kunci}={nilai}")
    berkas.write_text("\n".join(isi) + "\n", encoding="utf-8")


def kalibrasi():
    """Mengukur rasio tinggi kotak YOLO saat orang berdiri di batas radius."""
    signal.signal(signal.SIGINT, lambda *_: berhenti.set())
    print(f"\n=== KALIBRASI RADIUS {RADIUS_CM:.0f} cm ===")
    print(f"Berdirilah TEPAT {RADIUS_CM:.0f} cm di depan sensor, menghadap kamera,")
    print("di tengah frame, dan diam. Mengambil 20 sampel (maks 90 detik)...\n")
    ncnn = BASE_DIR / "yolov8n_ncnn_model"
    model = YOLO(str(ncnn if ncnn.is_dir() else BASE_DIR / "yolov8n.pt"),
                 task="detect")
    setup_gpio()
    kamera, sensor = Kamera(URL_KAMERA), Sensor()
    kamera.start()
    sensor.start()
    sensor.ada_orang.set()
    sampel, terakhir, frame_terakhir = [], 0.0, 0
    batas = time.monotonic() + 90
    try:
        while len(sampel) < 20 and time.monotonic() < batas and not berhenti.is_set():
            nomor, frame = kamera.ambil()
            if frame is None or nomor == frame_terakhir:
                berhenti.wait(0.05)
                continue
            frame_terakhir = nomor
            H, W = frame.shape[:2]
            hasil = model(frame, classes=[0], conf=CONF_YOLO, verbose=False)[0]
            kotak = [tuple(map(int, b.xyxy[0])) for b in hasil.boxes]
            if not kotak or time.monotonic() - terakhir < 0.7:
                continue
            x1, y1, x2, y2 = max(kotak, key=lambda k: k[3] - k[1])
            terakhir = time.monotonic()
            rasio, pos, j = (y2 - y1) / H, (x1 + x2) / 2 / W, sensor.terbaru()
            sampel.append((rasio, pos, j))
            print(f"[{len(sampel):2d}/20] rasio={rasio:.2f}  posisi={pos:.2f}  "
                  f"sensor={'tidak terbaca' if j is None else f'{j:.1f} cm'}")
    finally:
        berhenti.set()
        sensor.ada_orang.set()
        sensor.join(timeout=2)
        kamera.join(timeout=8)
        GPIO.cleanup()
    if len(sampel) < 5:
        print("\nSampel terlalu sedikit. Pastikan orang terlihat jelas, lalu ulangi.")
        return
    rasio = round(statistics.median(s[0] for s in sampel), 2)
    pos = statistics.median(s[1] for s in sampel)
    sens = [s[2] for s in sampel if s[2] is not None]
    print("\n=== HASIL ===")
    print(f"Rasio tinggi kotak (median): {rasio}")
    print(f"Posisi horizontal (median) : {pos:.2f} (tengah = 0.50)")
    if sens:
        j = statistics.median(sens)
        print(f"Jarak sensor (median)      : {j:.1f} cm")
        if abs(j - RADIUS_CM) > 30:
            print(f"Peringatan: sensor membaca {j:.0f} cm, bukan {RADIUS_CM:.0f} cm. "
                  "Cek posisi berdiri atau arah sensor.")
    else:
        print("Sensor tidak terbaca: sistem akan memakai kamera saja.")
    if abs(pos - 0.5) > ZONA_TENGAH:
        print("Peringatan: posisi di luar zona tengah. Sejajarkan sensor dan kamera.")
    if input(f"\nSimpan UKURAN_RADIUS={rasio} ke .env? (y/n): ").strip().lower() == "y":
        simpan_env("UKURAN_RADIUS", rasio)
        print("Tersimpan. Jalankan ulang main.py.")


def main():
    global heat
    if "--kalibrasi" in sys.argv:
        kalibrasi()
        return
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
    sensor = Sensor()
    pengirim = ThreadPoolExecutor(max_workers=1)
    pekerja = ThreadPoolExecutor(max_workers=1)
    kamera.start()
    sensor.start()
    mulai = time.monotonic()
    threading.Thread(target=pendengar_telegram, args=(kamera, sensor, mulai),
                     daemon=True).start()
    log.info("Sistem aktif")
    pengirim.submit(kirim_telegram_pesan, "\n".join([
        "<b>SISTEM AKTIF v3.0</b>", "",
        baris("Perangkat", PERANGKAT),
        baris("Mulai", f"{datetime.now():%Y-%m-%d %H:%M:%S}"),
        baris("Pemicu", "YOLO + sensor"),
        baris("Radius", f"{RADIUS_CM:.0f} cm"),
        baris("Cooldown", f"{COOLDOWN_DETIK} detik"),
        baris("Model", "YOLOv8n"),
        baris("Tripwire", "Aktif"), "",
        "<b>Perintah Bot:</b>",
        "/arm /pause [menit] /status /stats", "/snapshot /heatmap /laporan"]))

    frame_terakhir = 0
    k_asing, k_tutup = Kondisi(1.0), Kondisi(1.0)
    kirim_terakhir = log_aman_terakhir = eval_terakhir = float("-inf")
    masuk_terakhir = float("-inf")
    pekerjaan = None
    kotak_wajah, waktu_kotak = [], 0.0
    sumber_job = "-"
    waktu_loop = time.monotonic()
    buzzer = None

    try:
        while not berhenti.is_set():
            if dijeda.is_set():
                sampai = jeda["sampai"]
                if sampai is not None and time.monotonic() >= sampai:
                    dijeda.clear()
                    jeda["sampai"] = None
                    pengirim.submit(kirim_telegram_pesan,
                                    "Jeda berakhir. Sistem <b>ARMED</b> kembali.")
                else:
                    # Saat dijeda: tanpa YOLO, wajah, sensor, dan buzzer
                    sensor.ada_orang.clear()
                    k_asing.reset()
                    k_tutup.reset()
                    kotak_wajah = []
                    pekerjaan = None
                    statistik["fps"] = 0.0
                    waktu_loop = time.monotonic()
                    if TAMPILKAN:
                        cv2.waitKey(1)
                    berhenti.wait(0.3)
                    continue
            nomor, frame = kamera.ambil()
            if frame is None or nomor == frame_terakhir:
                if frame is None:
                    k_asing.reset()
                    k_tutup.reset()
                berhenti.wait(0.02)
                continue
            frame_terakhir = nomor
            sekarang = time.monotonic()
            statistik["fps"] = (0.9 * statistik["fps"]
                                + 0.1 / max(sekarang - waktu_loop, 1e-3))
            waktu_loop = sekarang

            hasil = model(frame, classes=[0], conf=CONF_YOLO, verbose=False)[0]
            orang = [(tuple(map(int, b.xyxy[0])), float(b.conf[0]))
                     for b in hasil.boxes]
            dekat = [False] * len(orang)

            # Ambil hasil pengecekan wajah jika sudah selesai
            wajah = None
            if pekerjaan is not None and pekerjaan.done():
                try:
                    wajah = pekerjaan.result()
                except Exception as e:
                    log.error("Pengecekan wajah gagal: %s", e)
                pekerjaan = None

            if not orang:
                sensor.ada_orang.clear()
                k_asing.reset()
                k_tutup.reset()
                kotak_wajah = []
            else:
                sensor.ada_orang.set()
                with kunci_heat:
                    if heat is None or heat.shape != frame.shape[:2]:
                        heat = np.zeros(frame.shape[:2], np.float32)
                    for (x1, y1, x2, y2), _ in orang:
                        heat[max(y1, 0):y2, max(x1, 0):x2] += 1

                jarak = sensor.terbaru()
                if jarak is not None and (statistik["terdekat"] is None
                                          or jarak < statistik["terdekat"]):
                    statistik["terdekat"] = jarak

                # YOLO dan sensor bekerja sama menentukan siapa yang dalam radius
                H, W = frame.shape[:2]
                sumber = set()
                dekat = []
                for kotak_o, _ in orang:
                    d, sb = zona_orang(kotak_o, W, H, jarak)
                    dekat.append(d)
                    if d:
                        sumber.add(sb)
                orang_dekat = [o for o, d in zip(orang, dekat) if d]

                if not orang_dekat:
                    k_asing.reset()
                    k_tutup.reset()
                    kotak_wajah = []
                    wajah = None
                elif pekerjaan is None and sekarang - eval_terakhir >= WAJAH_INTERVAL:
                    eval_terakhir = sekarang
                    sumber_job = ", ".join(sorted(sumber))
                    pekerjaan = pekerja.submit(evaluasi_wajah, frame, orang_dekat,
                                               db_enc, db_nama)

                if wajah is not None:
                    kotak_wajah, waktu_kotak = wajah["kotak"], sekarang
                    d_asing = k_asing.perbarui(bool(wajah["asing"]), sekarang)
                    d_tutup = k_tutup.perbarui(wajah["tertutup"], sekarang)

                    status = detail = None
                    if d_asing >= KONFIRMASI_ASING:
                        status = "WAJAH TIDAK DIKENAL"
                        detail = ", ".join(wajah["asing"]) + " (nama, face distance)"
                    elif d_tutup >= KONFIRMASI_TERTUTUP:
                        status = "WAJAH TERTUTUP/TIDAK TERLIHAT"
                        detail = f"skor YOLO {max(c for _, c in wajah['orang']):.2f}"

                    if status and sekarang - kirim_terakhir >= COOLDOWN_DETIK:
                        buzzer = bunyikan_buzzer()
                        kirim_terakhir = sekarang
                        statistik["deteksi"] += 1
                        statistik["terakhir"] = f"{datetime.now():%H:%M:%S}"
                        n = statistik["deteksi"]
                        bukti = hias(wajah["frame"], n, jarak, wajah["orang"])
                        path = simpan_snapshot(bukti)
                        if path:
                            lewat = any(k[3] >= frame.shape[0] * TRIPWIRE_Y
                                        for k, _ in wajah["orang"])
                            caption = "\n".join([
                                "<b>PENYUSUP TERDETEKSI!</b>",
                                "Ada orang mendekat (tidak dikenal)", "",
                                baris("Waktu", f"{datetime.now():%Y-%m-%d %H:%M:%S}"),
                                baris("Jarak", teks_jarak(jarak)),
                                baris("Verifikasi", sumber_job),
                                baris("Deteksi ke", n),
                                baris("Uptime", f"{int(sekarang - mulai) // 60} menit"),
                                baris("Perangkat", PERANGKAT),
                                baris("Status", status),
                                baris("Tripwire", "dilewati" if lewat else "tidak"),
                                "", "<b>Objek YOLO:</b>",
                                *[f"- Orang {c:.0%}" for _, c in wajah["orang"][:5]],
                                "", "<i>Foto bukti terlampir.</i>"])
                            pengirim.submit(kirim_telegram_foto, path, caption)
                            log.warning("%s (jarak %s)", status, teks_jarak(jarak))
                            catat_csv(status, jarak, detail, "dikirim")
                    elif (not status and wajah["dikenal"]
                          and not wajah["asing"] and not wajah["tertutup"]):
                        nama = ", ".join(wajah["nama"])
                        if sekarang - masuk_terakhir >= MASUK_COOLDOWN_DETIK:
                            masuk_terakhir = sekarang
                            statistik["masuk"] += 1
                            foto = gambar_pratinjau(wajah["frame"],
                                                    wajah["orang"], wajah["kotak"])
                            path = simpan_snapshot(foto, "masuk")
                            if path:
                                caption = "\n".join([
                                    "<b>ANDA MASUK KE RUANGAN</b>",
                                    f"Selamat datang, {html.escape(nama)}.", "",
                                    baris("Waktu", f"{datetime.now():%Y-%m-%d %H:%M:%S}"),
                                    baris("Jarak", teks_jarak(jarak)),
                                    baris("Verifikasi", sumber_job),
                                    baris("Perangkat", PERANGKAT)])
                                pengirim.submit(kirim_telegram_foto, path, caption)
                            log.info("MASUK: %s (jarak %s)", nama, teks_jarak(jarak))
                            catat_csv("MASUK", jarak, nama, "dikirim")
                        elif sekarang - log_aman_terakhir >= 10:
                            statistik["aman"] += 1
                            log.info("AMAN: %s (jarak %s)",
                                     ", ".join(wajah["dikenal"]), teks_jarak(jarak))
                            catat_csv("AMAN", jarak, ", ".join(wajah["dikenal"]),
                                      "tidak")
                            log_aman_terakhir = sekarang

            if TAMPILKAN:
                kotak = kotak_wajah if sekarang - waktu_kotak < 1.5 else []
                cv2.imshow("Kamera Pengawas",
                           gambar_pratinjau(frame, orang, kotak, dekat))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        berhenti.set()
        sensor.ada_orang.set()
        pekerja.shutdown(wait=True, cancel_futures=True)
        pengirim.shutdown(wait=True, cancel_futures=True)
        sensor.join(timeout=2)
        if buzzer is not None:
            buzzer.join(timeout=2)
        kamera.join(timeout=8)
        GPIO.cleanup()
        if TAMPILKAN:
            cv2.destroyAllWindows()
        log.info("Sistem berhenti")


if __name__ == "__main__":
    main()