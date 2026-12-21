# Panduan Instalasi dan Wiring
**Sistem Kamera Pengawas Cerdas (Raspberry Pi + YOLOv8n + Face Recognition + HC-SR04 + Telegram)**

## 1. Wiring

Matikan Raspberry Pi sebelum merangkai.

| HC-SR04 | Terhubung ke | Pin fisik | BCM |
|---|---|---|---|
| VCC | 5V | 2 | - |
| TRIG | GPIO23 | 16 | 23 |
| ECHO | Resistor 1kΩ, lalu titik tengah ke GPIO24 | 18 | 24 |
| GND | GND | 6 | - |

| Modul buzzer aktif | Terhubung ke | Pin fisik | BCM |
|---|---|---|---|
| VCC | 3,3V | 1 | - |
| I/O | GPIO18 | 12 | 18 |
| GND | GND | 14 | - |

Gunakan modul 3 pin bertransistor yang mendukung 3,3 V. Jika berbunyi terus saat siaga, set `BUZZER_AKTIF_LOW=1` di `.env`.

```
HC-SR04                               Raspberry Pi
 VCC  ------------------------------- 5V     (pin 2)
 TRIG ------------------------------- GPIO23 (pin 16)
 ECHO ---[ 1 kΩ ]---+---------------- GPIO24 (pin 18)
                    |
                  [ 2 kΩ ]
                    |
 GND  --------------+---------------- GND    (pin 6)
```

Tegangan pada GPIO24: Vout = 5 V × 2k / (1k + 2k) = **3,33 V**.

**Jangan** menghubungkan ECHO langsung ke GPIO karena 5 V dapat merusak Raspberry Pi.

## 2. Instalasi (Raspberry Pi 5)

Gunakan Raspberry Pi OS **64-bit** dan pastikan terhubung internet.

```bash
cd ~
unzip proyek_kamera.zip
cd proyek_kamera
bash install.sh
nano .env
source venv/bin/activate
python uji_sensor.py
python uji_buzzer.py
```

`install.sh` memasang semua library (termasuk `rpi-lgpio`) dan mengekspor YOLOv8n ke NCNN. Kompilasi `dlib` bisa memakan waktu cukup lama.

## 3. Setup Kamera Smartphone

### Mode Wi-Fi / hotspot
1. Pasang aplikasi **IP Webcam** di HP Android.
2. Hubungkan HP dan Raspberry Pi ke jaringan yang sama.
3. Atur resolusi video ke 640×480 (atau 1280×720), lalu pilih **Start server**.
4. Catat alamat yang tampil, misalnya `http://192.168.1.10:8080`.
5. URL untuk program: `http://192.168.1.10:8080/video`.

Jika memakai **DroidCam**, URL-nya `http://IP_HP:4747/video`.

### Mode USB Tethering
1. Sambungkan HP ke Pi dengan kabel data.
2. Aktifkan **USB Tethering** di pengaturan HP.
3. Jalankan server IP Webcam.
4. Di Pi, jalankan `ip route`. Alamat `default via ...` pada antarmuka `usb0` (atau `enx...`) umumnya adalah IP HP.
5. Gunakan `http://IP_TERSEBUT:8080/video`.

Sambungkan HP ke pengisi daya dan matikan penghemat baterai untuk aplikasi kamera.

## 4. Database Wajah

Foto disimpan di `wajah_dikenal/Shucbert/`. Nama folder menjadi nama yang dikenali.

```bash
python ambil_foto.py
```

Program memandu 12 pose. Satu foto hanya berisi satu wajah, terang, tajam, dan tanpa masker. Foto dari galeri juga boleh disalin ke folder yang sama. Jalankan ulang `main.py` setelah menambah foto.

## 5. Bot Telegram

1. Cari **@BotFather** di Telegram, kirim `/newbot`, lalu isi nama dan username (diakhiri `bot`).
2. Salin **BOT_TOKEN** yang diberikan.
3. Buka bot Anda, tekan **Start**, lalu kirim pesan apa saja.
4. Buka `https://api.telegram.org/bot<BOT_TOKEN>/getUpdates` di browser.
5. Ambil angka pada `"chat":{"id": ...}`. Itu adalah **CHAT_ID**. Lakukan saat `main.py` tidak berjalan.

Isi file `~/proyek_kamera/.env`:

```
BOT_TOKEN=isi_token_anda
CHAT_ID=isi_chat_id_anda
URL_KAMERA=http://192.168.1.10:8080/video
TAMPILKAN=1
BUZZER_AKTIF_LOW=0
```

Jangan menampilkan isi `.env` di screenshot. Jalankan program:

```bash
source venv/bin/activate
python main.py
```

Tekan `q` pada jendela video untuk berhenti. Perintah bot: `/status`, `/foto`, `/pause`, `/resume`.

## 6. Auto-boot dengan systemd

Jalankan tanpa `sudo` setelah program berhasil diuji:

```bash
bash pasang_autoboot.sh
journalctl -u kamera-pengawas -f
```

Hentikan dengan `sudo systemctl stop kamera-pengawas` sebelum menjalankan manual.

## 7. Troubleshooting

| Masalah | Solusi |
|---|---|
| Kamera tidak tersambung | Buka URL di browser. Pastikan satu jaringan, server aktif, URL berakhiran `/video`, dan router tidak mengaktifkan *AP/client isolation*. |
| `dlib` gagal terpasang | Pastikan `cmake` dan `build-essential` ada. Jika proses terhenti karena memori, jalankan `CMAKE_BUILD_PARALLEL_LEVEL=1 pip install dlib`. |
| Pesan "Please install face_recognition_models" | Jalankan `pip install "setuptools<81"`. |
| Buzzer tidak berbunyi | Jalankan `uji_buzzer.py`, periksa wiring dan `BUZZER_AKTIF_LOW`. |
| Error GPIO di Pi 5 | Pasang `python3-rpi-lgpio` dan buat venv dengan `--system-site-packages`. |
| Jarak selalu 999 | Periksa VCC 5V, GND bersama, TRIG/ECHO tidak tertukar, dan nilai resistor. Arahkan sensor tegak lurus ke objek (jangkauan 2–400 cm). |
| Foto Telegram gagal terkirim | Periksa internet, token, CHAT_ID, sudah menekan Start, dan jam Pi (`timedatectl`). |
| Perintah `/status` tidak dibalas | Pastikan CHAT_ID benar dan hanya satu program yang memakai token tersebut. |
| Orang terdaftar dianggap Unknown | Tambah foto, perbaiki cahaya, atau naikkan `TOLERANCE` menjadi 0,55. |
| Orang asing dianggap dikenal | Turunkan `TOLERANCE` menjadi 0,45. |
| Sering salah alarm "wajah tertutup" | Naikkan `FRAME_WAJAH_TERTUTUP` dan atur kamera setinggi wajah. |
