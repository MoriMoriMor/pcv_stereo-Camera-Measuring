# Pengukuran 3D Stereo Kamera vs Single Kamera (Kalibrasi Papan Catur + FPS)

Proyek Computer Vision berbasis Python & OpenCV (kompatibel penuh dengan **Spyder IDE**) untuk:
0. **Kalibrasi Stereo Kamera** menggunakan papan catur (ukuran 1 kotak = **2.5 cm**).
1. **Mengukur Jarak, Tinggi, Panjang (Kedalaman Z), dan Lebar** untuk **Individu (Mahasiswa)** dan **1 Objek Pilihan** dalam video secara real-time.
2. **Menampilkan FPS** (Total FPS, Stereo FPS, dan Single Camera FPS).
3. **Membandingkan hasil Stereo Kamera vs Single Kamera (Monocular)** dalam video output serta file laporan CSV & grafik.

---

## Struktur Proyek

```text
stereo-camera-measurement/
├── config.py                    # Pengaturan kamera, papan catur (2.5 cm), & mode deteksi
├── stereo_utils.py              # Engine kalibrasi, disparity SGBM, 3D measurement, tracker & HUD
├── 00_cek_kamera_dan_papan.py   # Langkah 0A: Cek kamera & auto-deteksi inner corners papan catur
├── 01_kalibrasi_stereo.py       # Langkah 0B: Ambil foto papan catur & kalibrasi stereo
├── 02_ukur_stereo_vs_single.py  # Langkah 1-3: Ukur orang + 1 objek, bandingkan single cam, tampilkan FPS, rekam video
├── 03_analisis_dan_grafik.py    # Langkah 4: Buat grafik perbandingan dari hasil CSV
├── tests/test_pipeline.py       # Pengujian otomatis pipeline kalibrasi & pengukuran sintetis
├── data/                        # Menyimpan camera_profile.json & stereo_calibration.npz
└── output/                      # Menyimpan video hasil (.mp4), CSV perbandingan, dan grafik PNG
```

---

## Cara Menjalankan di Spyder IDE

1. Buka folder proyek ini di **Spyder**, lalu buka file `config.py` dan sesuaikan `KNOWN_PERSON_HEIGHT_CM` dengan tinggi badan Anda (default `170.0` cm).
2. Jalankan **`00_cek_kamera_dan_papan.py`** (`F5`):
   - Pastikan kedua lensa kamera tampil (`KIRI` & `KANAN`).
   - Arahkan papan catur (kotak 2.5 cm) agar ukuran *inner corners* terdeteksi otomatis, lalu tekan **`S`** untuk menyimpan profil kamera.
3. Jalankan **`01_kalibrasi_stereo.py`** (`F5`):
   - Ambil **15–20 pasang foto** papan catur dengan variasi sudut dan jarak (tekan **`SPACE`** atau **`A`** untuk auto-capture).
   - Program akan menyimpan `data/stereo_calibration.npz` dan `output/verifikasi_rektifikasi.png`.
4. Jalankan **`02_ukur_stereo_vs_single.py`** (`F5`), lalu pilih mode di jendela preview:
   - **`[1]` Rekam Dulu (Hitung Mundur 5 detik):** Cocok saat Anda sendiri & berdiri jauh dari laptop — program merekam video mentah dulu, lalu Anda bisa pilih frame yang pas di laptop, drag kotak **Individu** & **1 Objek Pilihan**, dan memprosesnya menjadi video akhir.
   - **`[2]` Live Auto-Deteksi:** Kosongkan frame selama 3 detik untuk merekam latar belakang, lalu Anda + 1 objek terpisah masuk ke frame dan otomatis terdeteksi tanpa perlu menyentuh mouse.
   - **`[3]` Live Manual:** Langsung drag kotak target di layar.
   - Video akhir tersimpan ke `output/hasil_pengukuran_*.mp4` beserta panel **Stereo vs Single Kamera** dan **FPS**, lalu tekan **`Q`** saat selesai.
5. (Opsional) Jalankan **`03_analisis_dan_grafik.py`** (`F5`) untuk membuat grafik PNG ringkasan perbandingan.

---

## Catatan Perbandingan Stereo vs Single Kamera

- **Stereo Kamera** menggunakan triangulasi dari dua lensa terkalibrasi (`P1`, `Q`, dan `StereoSGBM`), sehingga mampu mengukur **Jarak, Tinggi, Lebar, dan Panjang/Kedalaman (ΔZ)** tanpa perlu mengetahui ukuran asli objek terlebih dahulu.
- **Single Kamera (Monocular)** hanya menggunakan 1 lensa (`K1`) dengan metode *Triangle Similarity*, sehingga wajib mengetahui ukuran referensi (misalnya `KNOWN_PERSON_HEIGHT_CM`), tidak dapat mengukur kedalaman/ketebalan 3D (**Panjang ΔZ = N/A**), dan mengalami kesalahan skala pada objek yang jaraknya berbeda jika ukuran objek tidak diketahui — namun memiliki FPS pemrosesan yang lebih tinggi karena tidak menghitung peta disparity.
