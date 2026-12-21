# Sistem Kamera Pengawas Cerdas (Raspberry Pi 5)

Proyek Akhir **Sistem Tertanam A** — Kelompok 8  
- Aloysius Abian Dwi Hananta (235314174)  
- Shucbert Berkath Manalu (235314204)

Sistem pengawas ruangan berbasis **Raspberry Pi 5** yang menggabungkan deteksi manusia **YOLOv8n (NCNN)**, verifikasi jarak hybrid **sensor ultrasonik HC-SR04 + rasio tinggi kotak kamera**, dan pengenalan wajah (*face recognition whitelist*). Sistem membunyikan buzzer aktif saat orang asing atau wajah tertutup terdeteksi dalam radius pemeriksaan serta mengirim foto bukti ke Telegram.

## Fitur Utama (v3.0)
- **Deteksi manusia lokal:** YOLOv8n format NCNN (`416×416`, `classes=[0]`, `conf=0.5`).
- **Verifikasi radius hybrid (`zona_orang()`):** Thread sensor HC-SR04 terpisah (median 3×) untuk zona tengah frame (±20%), dengan *fallback* ke rasio tinggi kotak YOLO bila di luar sumbu sensor atau sensor `NA`. Dilengkapi mode `--kalibrasi`.
- **Pengenalan wajah asinkron:** `face_recognition` (dlib/HOG, toleransi `0.5`) berjalan di `ThreadPoolExecutor` pada potongan 60% atas kotak manusia.
- **Konfirmasi berbasis durasi:** Peringatan aktif jika wajah tidak dikenal ≥ `1.0` s atau wajah tertutup/tidak terlihat ≥ `2.0` s (cooldown `30` s).
- **Notifikasi & visualisasi:** Buzzer aktif 3× (tetap bekerja tanpa internet), overlay banner + garis *tripwire* virtual (`Y = 0.85`), notifikasi sambutan penghuni terdaftar (`MASUK`, cooldown `60` s), *heatmap* posisi, dan log CSV (`logs/log_deteksi.csv`).
- **Kontrol jarak jauh Telegram:** `/arm` (`/resume`), `/pause [menit]` (`/disarm`), `/status`, `/stats`, `/snapshot` (`/foto`), `/heatmap`, dan `/laporan`.
- **Auto-reconnect & auto-boot:** Kamera otomatis menyambung ulang setelah 5× gagal baca frame dan mendukung service `systemd`.

## Pemetaan Pin (Raspberry Pi 5)
| Komponen | Pin Komponen | GPIO (BCM) | Pin Fisik | Catatan |
| :--- | :--- | :---: | :---: | :--- |
| HC-SR04 | VCC / GND | – | 2 / 6 | Catu 5 V & GND bersama |
| HC-SR04 | Trig | GPIO23 | 16 | Output 3,3 V |
| HC-SR04 | Echo | GPIO24 | 18 | Lewat *voltage divider* 1 kΩ & 2 kΩ (5 V → ±3,3 V) |
| Buzzer aktif 3 pin | VCC / GND | – | 1 / 14 | Catu 3,3 V & GND bersama |
| Buzzer aktif 3 pin | I/O | GPIO18 | 12 | Atur `BUZZER_AKTIF_LOW` di `.env` bila perlu |

## Struktur Folder
- `main.py` — Program utama (v3.0)
- `konfig.py` — Pemuat variabel konfigurasi `.env`
- `ambil_foto.py` — Pengambilan foto referensi *whitelist*
- `uji_sensor.py` / `uji_buzzer.py` — Skrip uji perangkat keras
- `wajah_dikenal/<nama>/` — Folder foto wajah terdaftar
- `bukti_deteksi/` — Snapshot bukti (`bukti_*.jpg`, `masuk_*.jpg`, `manual_*.jpg`)
- `logs/` — File `log_deteksi.csv` dan `heatmap.jpg`
- `yolov8n_ncnn_model/` — Model YOLOv8n hasil ekspor NCNN

## Cara Menjalankan
1. Salin `.env.contoh` menjadi `.env`, lalu isi `BOT_TOKEN`, `CHAT_ID`, dan `URL_KAMERA`.  
   *(Jangan unggah file `.env` ke GitHub.)*
2. Jalankan `bash install.sh` untuk memasang dependensi dan menyiapkan model.
3. Aktifkan *virtual environment*: `source venv/bin/activate`
4. (Opsional) Kalibrasi batas radius kamera: `python main.py --kalibrasi`
5. Jalankan program utama: `python main.py`

> **Catatan keamanan:** Pastikan `.env`, token bot, dan foto wajah pribadi sudah dimasukkan ke `.gitignore` sebelum *push* ke repositori publik.
