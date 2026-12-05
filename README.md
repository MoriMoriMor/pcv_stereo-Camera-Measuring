# Stereo Camera 3D Measurement vs Single Camera

Proyek Python/OpenCV (kompatibel dengan Spyder) untuk kalibrasi stereo papan catur (`2.5 cm`), pengukuran **Jarak, Tinggi, Lebar, Panjang** untuk Individu + 1 Objek pilihan, tampilan **FPS**, dan perbandingan dengan **Single Kamera**.

## File Utama
- `config.py` — Pengaturan kamera, ukuran papan catur (`2.5 cm`), dan tinggi referensi (`KNOWN_PERSON_HEIGHT_CM`).
- `00_cek_kamera_dan_papan.py` — Cek kamera & deteksi otomatis *inner corners* papan catur.
- `01_kalibrasi_stereo.py` — Kalibrasi stereo + indikator validasi (`RMS`, `Epipolar Y-Err`, `Baseline`, `Tx`).
- `02_ukur_stereo_vs_single.py` — Pengukuran Stereo vs Single Kamera, FPS, dan rekam video `.mp4` + `.csv`.
- `03_analisis_dan_grafik.py` — Membuat grafik PNG perbandingan dari CSV terakhir.

## Urutan Menjalankan di Spyder
1. Sesuaikan `KNOWN_PERSON_HEIGHT_CM` di `config.py`.
2. Jalankan `00_cek_kamera_dan_papan.py` (`F5`) → tekan `S` untuk menyimpan profil.
3. Jalankan `01_kalibrasi_stereo.py` (`F5`) → ambil 15–20 pasang foto → pastikan indikator hijau `KALIBRASI BERHASIL & VALID`.
4. Jalankan `02_ukur_stereo_vs_single.py` (`F5`) → pilih `[1]` (rekam 5s countdown + slider frame + drag 2 kotak di 1 jendela), `[2]` (live auto), atau `[3]` (live manual) → tekan `Q` saat selesai.
5. *(Opsional)* Jalankan `03_analisis_dan_grafik.py` (`F5`) untuk grafik ringkasan.
