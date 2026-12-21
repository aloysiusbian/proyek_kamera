# Cara Menjalankan (Raspberry Pi 5)

**Wiring:** VCC ke pin 2, TRIG ke pin 16, GND ke pin 6.
ECHO ke resistor 1 kΩ, lalu ke pin 18. Dari pin 18, resistor 2 kΩ ke GND.
**Buzzer aktif (modul 3 pin):** VCC ke pin 1 (3,3V), I/O ke pin 12, GND ke pin 14.

1. Ekstrak di home: `unzip proyek_kamera.zip && cd proyek_kamera`
2. Pasang: `bash install.sh`
3. Isi `.env`: `nano .env` (token, chat ID, URL IP Webcam)
4. Aktifkan venv: `source venv/bin/activate`
5. Uji sensor: `python uji_sensor.py`, lalu buzzer: `python uji_buzzer.py`
6. Ambil foto wajah: `python ambil_foto.py`
7. Jalankan: `python main.py` (tekan q untuk keluar)
8. Auto-boot (setelah semua berhasil): `bash pasang_autoboot.sh`

Hentikan service sebelum menjalankan manual:
`sudo systemctl stop kamera-pengawas`

**Perintah Telegram:** `/status`, `/foto`, `/pause`, `/resume`
