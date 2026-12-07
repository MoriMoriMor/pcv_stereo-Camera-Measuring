# Stereo Camera 3D Measurement vs Single Camera

Sistem Computer Vision berbasis Python dan OpenCV untuk mengukur **jarak, tinggi, lebar, dan panjang (kedalaman)** secara real-time pada **individu (mahasiswa)** serta **1 objek pilihan** menggunakan kamera stereo yang dikalibrasi dengan papan catur (`2.5 cm` per kotak), lengkap dengan pengukuran **FPS** dan perbandingan terhadap **single camera (monocular)**.

![Demo Pengukuran Stereo vs Single Kamera](assets/demo_pengukuran.gif)

> [!NOTE]
> Video hasil akhir beresolusi penuh tersedia di [assets/hasil_pengukuran.mp4](assets/hasil_pengukuran.mp4).

---

## Fitur Utama

- **Deteksi kamera & papan catur otomatis** — mendukung kamera stereo *side-by-side* maupun *dual USB* (melewati webcam bawaan laptop secara otomatis).
- **Kalibrasi stereo & indikator validasi** — menghitung matriks intrinsik, ekstrinsik, rektifikasi epipolar, serta memvalidasi `RMS Error`, `Epipolar Y-Error`, dan arah `Tx`.
- **Pengukuran 3D real-time (Stereo)** — menghitung `Jarak (Z)`, `Tinggi (Y)`, `Lebar (X)`, dan `Panjang/Tebal (ΔZ)` tanpa perlu mengetahui ukuran objek terlebih dahulu.
- **Perbandingan Single Kamera (Monocular)** — membandingkan hasil pengukuran dan kecepatan pemrosesan (**FPS**) antara stereo vs 1 lensa.
- **Seleksi target fleksibel** — mendukung mode *Rekam Dulu* (countdown 5 detik + slider frame + drag 2 kotak dalam 1 jendela), *Live Auto-Deteksi* (background subtraction), *Live Manual*, dan *YOLOv8* (opsional).

---

## Prasyarat & Instalasi

- Python 3.9+ (kompatibel dengan **Spyder IDE** dan OpenCV 4 / OpenCV 5)
- Kamera stereo (*side-by-side* atau 2 webcam USB terpisah)
- Papan catur kalibrasi dengan ukuran kotak **2.5 cm × 2.5 cm**

```bash
pip install -r requirements.txt
```

> [!TIP]
> Secara default proyek berjalan penuh hanya dengan `opencv-python` dan `numpy` (menggunakan selector 1-jendela + `TrackerMIL` / `AutoForegroundDetector`). Jika ingin deteksi objek otomatis berbasis AI, instal paket opsional `ultralytics`.

---

## Struktur Proyek

```text
stereo-camera-measurement/
├── config.py                    # Konfigurasi kamera, papan catur (2.5 cm), tinggi referensi, & SGBM
├── stereo_utils.py              # Engine rektifikasi, StereoSGBM, proyeksi 3D, tracker, & renderer HUD
├── 00_cek_kamera_dan_papan.py   # Langkah 0A: Cek kamera stereo & auto-deteksi inner corners papan catur
├── 01_kalibrasi_stereo.py       # Langkah 0B: Pengambilan foto kalibrasi, stereoCalibrate, & verifikasi
├── 02_ukur_stereo_vs_single.py  # Langkah 1-3: Pengukuran 3D, FPS, perbandingan single cam, & rekam video
├── 03_analisis_dan_grafik.py    # Langkah 4: Ekstraksi ringkasan CSV & grafik perbandingan PNG
├── tests/test_pipeline.py       # Pengujian otomatis end-to-end berbasis data sintetis
├── assets/                      # Gambar verifikasi, tangkapan layar hasil, grafik, GIF, & video demo
├── data/                        # Profil kamera (camera_profile.json) & hasil kalibrasi (.npz)
└── output/                      # Video rekaman (.mp4), data frame-by-frame (.csv), & grafik hasil
```

---

## Alur Kerja & Penjelasan Tiap Langkah

```mermaid
flowchart LR
    A["00_cek_kamera_dan_papan.py<br/>Cek Lensa & Inner Corners"] --> B["01_kalibrasi_stereo.py<br/>Kalibrasi & Rektifikasi"]
    B --> C["02_ukur_stereo_vs_single.py<br/>Disparity, 3D Measure & FPS"]
    C --> D["03_analisis_dan_grafik.py<br/>Grafik & Evaluasi CSV"]
```

### Langkah 0A — Cek Kamera & Ukuran Papan Catur (`00_cek_kamera_dan_papan.py`)

**Apa yang dilakukan:**
Memindai indeks kamera yang terhubung, menampilkan pratinjau lensa **Kiri** dan **Kanan** secara berdampingan, memastikan posisi Kiri–Kanan tidak tertukar (`[X]`), serta mendeteksi otomatis jumlah *inner corners* papan catur lalu menyimpannya ke [data/camera_profile.json](data/camera_profile.json).

**Kenapa proses ini diperlukan:**
1. Laptop umumnya memiliki webcam bawaan di **Index 0**, sedangkan kamera stereo dual-USB berada di **Index 1 & 2**. Tanpa pemetaan indeks ini, program bisa keliru mengambil webcam laptop.
2. Pada kamera stereo, "Kamera Kiri" adalah sisi kiri dari sudut pandang kamera (mata kiri). Urutan yang tertukar membuat nilai *disparity* menjadi negatif sehingga kedalaman gagal dihitung.
3. OpenCV menghitung titik sudut dalam (*inner corners*), yaitu `(jumlah_kotak - 1)`. Untuk papan `10 × 7` kotak, nilai inner corners-nya adalah `(9, 6)`.

---

### Langkah 0B — Kalibrasi Stereo Kamera (`01_kalibrasi_stereo.py`)

**Apa yang dilakukan:**
Mengambil 15–20 pasang foto papan catur (`2.5 cm/kotak`) dari berbagai sudut dan jarak, menjalankan `calibrateCamera`, `stereoCalibrate`, dan `stereoRectify`, lalu menyimpan parameter ke `data/stereo_calibration.npz` beserta gambar bukti dengan indikator status di [assets/verifikasi_rektifikasi.png](assets/verifikasi_rektifikasi.png).

![Verifikasi Rektifikasi Stereo](assets/verifikasi_rektifikasi.png)

**Kenapa proses ini bisa bekerja dan kenapa wajib dilakukan:**
- **Kalibrasi Intrinsik (`K1, D1, K2, D2`):** Lensa webcam memiliki distorsi radial/tangensial (garis lurus tampak melengkung di tepi) serta panjang fokus (`fx, fy`) dalam satuan piksel yang belum diketahui. Dengan mengetahui ukuran fisik kotak papan catur sebesar **2.5 cm**, algoritma memetakan koordinat 3D dunia nyata `(X, Y, Z)` ke piksel 2D `(u, v)`.
- **Kalibrasi Ekstrinsik (`R, T`):** Kedua lensa tidak pernah sejajar sempurna secara mekanis. `stereoCalibrate` mencari matriks rotasi `R` dan vektor translasi `T` antar dua lensa, di mana `||T||` adalah **baseline** (`10.55 cm` pada rig pengujian).
- **Rektifikasi Epipolar (`R1, R2, P1, P2, Q`):** `stereoRectify` memutar dan meluruskan bidang gambar kedua kamera secara matematis sehingga titik fisik yang sama di lensa Kiri dan Kanan berada tepat pada **baris piksel Y yang sama** (garis epipolar horizontal hijau). Ini membuat pencarian pasangan piksel menjadi masalah 1D yang jauh lebih cepat dan akurat.
- **Indikator Validasi Otomatis:**
  - **`RMS Error` ($\le 1.2\text{ px}$):** Mengukur seberapa kecil kesalahan proyeksi ulang sudut papan catur ke gambar (hasil pengujian: `0.37 px`).
  - **`Epipolar Y-Err` ($\le 1.5\text{ px}$):** Mengukur rata-rata selisih vertikal $|y_L - y_R|$ setelah rektifikasi (hasil pengujian: `0.28 px`).
  - **`Tx < 0`:** Membuktikan orientasi Kamera Kiri berada di sebelah kiri Kamera Kanan.

---

### Langkah 1, 2, dan 3 — Pengukuran 3D, FPS, & Perbandingan Single Kamera (`02_ukur_stereo_vs_single.py`)

Sebelum menjalankan skrip, sesuaikan `KNOWN_PERSON_HEIGHT_CM` di [config.py](config.py) dengan tinggi badan sebenarnya (cm) sebagai referensi pembanding untuk Single Kamera.

Saat dijalankan (`F5`), tersedia 3 mode penggunaan:
- **`[SPACE / 1]` Rekam Dulu (Countdown 5 detik):** Cocok saat pengguna merekam sendirian dan berdiri jauh dari laptop. Program menghitung mundur 5 detik, merekam video stereo mentah, lalu membuka **1 jendela terpadu** berisi *slider frame* dan drag mouse untuk memilih kotak **ORANG** dan **1 OBJEK**, sebelum memproses seluruh video akhir.
- **`[2]` Live Auto-Deteksi:** Mengosongkan frame 3 detik untuk merekam latar belakang statis, lalu otomatis mendeteksi orang dan 1 objek terpisah tanpa menyentuh mouse.
- **`[3]` Live Manual:** Drag kotak orang dan objek langsung pada feed kamera live.

![Contoh Hasil Pengukuran Stereo vs Single Kamera](assets/sample_pengukuran.png)

**Kenapa tiap metrik bisa terukur demikian:**

1. **Pencocokan Disparity (`StereoSGBM`):**
   Karena gambar sudah terektifikasi horizontal, algoritma *Semi-Global Block Matching* mencari pergeseran horizontal (disparity $d = x_L - x_R$) tiap blok piksel antara gambar Kiri dan Kanan. Objek yang dekat ke kamera memiliki pergeseran piksel besar ($d$ besar), sedangkan latar belakang yang jauh memiliki $d$ kecil.

2. **Perhitungan Jarak (`Jarak / Z`):**
   Menggunakan `cv2.reprojectImageTo3D(disp, Q)` yang secara geometris menerapkan prinsip triangulasi:
   $$Z = \frac{f \cdot B}{d}$$
   dengan $f$ adalah panjang fokus hasil rektifikasi (`P1[0,0]`) dan $B$ adalah jarak baseline antar lensa (`10.55 cm`). Untuk mencegah titik tembok di pojok kotak bounding box mengacaukan jarak target, sistem mengambil klaster kedalaman *foreground* di sekitar persentil ke-30 bagian tengah box dan menghitung median-nya.

3. **Perhitungan Lebar (`L`) dan Tinggi (`T`):**
   Dari jarak $Z$ dan lebar/tinggi piksel mask *foreground* target (`w_px, h_px`), ukuran nyata dihitung melalui model kamera lubang jarum (*pinhole*):
   $$\text{Lebar} = \frac{w_{\text{px}} \cdot Z}{f_x}, \qquad \text{Tinggi} = \frac{h_{\text{px}} \cdot Z}{f_y}$$

4. **Perhitungan Panjang / Kedalaman (`P / ΔZ`):**
   Diambil dari rentang kedalaman titik-titik *foreground* target (`persentil 90% - persentil 10%` dari nilai $Z$ pada klaster target). Bagian objek yang menghadap sedikit menyamping atau bervolume (seperti tubuh manusia atau galon) menghasilkan sebaran kedalaman $Z$ yang terbaca langsung oleh stereo.

5. **Perbandingan dengan Single Kamera (Monocular):**
   Single kamera hanya memakai 1 lensa (`K1`) sehingga tidak memiliki peta disparity. Jarak harus diestimasi dengan *Triangle Similarity*:
   $$Z_{\text{single}} = \frac{H_{\text{referensi}} \cdot f_y}{h_{\text{px}}}$$
   - **Untuk Individu:** Single kamera bergantung penuh pada asumsi `KNOWN_PERSON_HEIGHT_CM`. Jika tinggi yang terlihat berkurang (misal duduk, membungkuk, atau kaki terpotong frame), $Z_{\text{single}}$ akan meleset seolah-olah orang menjauh.
   - **Untuk Objek Asing (tanpa ukuran referensi):** Single kamera mengalami *scale ambiguity*—tidak dapat mengetahui jarak objek secara mandiri, sehingga terpaksa mengasumsikan objek berada di bidang kedalaman yang sama dengan orang (`Asumsi Z=Orang`). Ketika objek dipegang lebih maju atau diletakkan lebih belakang dari orang, estimasi ukuran/jarak single kamera langsung meleset.
   - **Dimensi Panjang ($\Delta Z$):** Single kamera selalu bernilai **`N/A`** karena 1 proyeksi 2D tidak memiliki informasi ketebalan kedalaman per piksel.

6. **Tampilan FPS (`FPSMeter`):**
   Menghitung waktu eksekusi per frame untuk **Total FPS** (keseluruhan loop + rendering), **Stereo FPS** (rektifikasi + `StereoSGBM` + triangulasi), dan **Single FPS** (perhitungan pinhole monocular). Ini memperlihatkan *trade-off* nyata: stereo jauh lebih informatif secara 3D tetapi lebih berat secara komputasi dibanding single kamera.

---

### Langkah 4 — Analisis Data & Grafik Perbandingan (`03_analisis_dan_grafik.py`)

**Apa yang dilakukan:**
Membaca file CSV terbaru dari `output/`, menghitung rata-rata seluruh metrik jarak, tinggi, lebar, panjang, serta FPS, lalu menggambar grafik batang perbandingan ke PNG.

![Grafik Perbandingan Stereo vs Single Kamera](assets/grafik_perbandingan.png)

---

## Ringkasan Hasil Pengujian Nyata

Data berikut diambil langsung dari rekaman pengujian **402 frame** ([assets/perbandingan_stereo_vs_single.csv](assets/perbandingan_stereo_vs_single.csv)) dengan kalibrasi papan catur `2.5 cm` (`9 × 6` inner corners, `RMS = 0.37 px`, `Epipolar Y-Err = 0.28 px`, `Baseline = 10.55 cm`):

| Target | Metrik | Stereo Kamera | Single Kamera | Keterangan |
| :--- | :--- | :---: | :---: | :--- |
| **Individu** | Jarak ($Z$) | `226.8 cm` | `219.0 cm` | Single butuh `KNOWN_PERSON_HEIGHT_CM = 170 cm` |
| **Individu** | Tinggi ($T$) | `155.1 cm` | `170.0 cm` | Single mengunci nilai referensi |
| **Individu** | Lebar ($L$) | `50.5 cm` | `57.1 cm` | Terpengaruh error estimasi jarak |
| **Individu** | Panjang ($\Delta Z$) | `21.7 cm` | `N/A` | Single tidak bisa mengukur kedalaman 3D |
| **Objek (Galon)** | Jarak ($Z$) | `242.8 cm` | `219.0 cm` | Single mengasumsikan jarak sama dengan orang |
| **Objek (Galon)** | Tinggi ($T$) | `54.2 cm` | `54.2 cm` | Stereo mengukur tanpa ukuran referensi |
| **Objek (Galon)** | Lebar ($L$) | `28.9 cm` | `28.6 cm` | Stereo mengukur langsung dari disparity |
| **Objek (Galon)** | Panjang ($\Delta Z$) | `27.6 cm` | `N/A` | Single tidak bisa mengukur ketebalan 3D |

- **Kecepatan Pemrosesan Rata-rata:** `8.4 FPS` (Total pipeline + penulisan video), `9.9 FPS` (Pipeline Stereo SGBM), dan `> 48.000 FPS` (kalkulasi aritmetika monocular murni tanpa komputasi disparity).

> [!IMPORTANT]
> Untuk hasil *disparity* stereo terbaik, gunakan pencahayaan ruangan yang merata dan pilih objek yang memiliki tekstur/pola visual (hindari benda polos mengkilap atau tembok putih rata karena `StereoSGBM` membutuhkan fitur visual untuk mencocokkan piksel Kiri dan Kanan).

---

## Pengujian Otomatis

Jalankan pengujian pipeline sintetis untuk memverifikasi akurasi kalibrasi, rektifikasi, estimasi kedalaman, detektor *foreground*, dan rendering HUD tanpa memerlukan kamera fisik:

```bash
python tests/test_pipeline.py
```
