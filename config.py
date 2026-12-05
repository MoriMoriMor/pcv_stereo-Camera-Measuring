"""
Konfigurasi utama untuk proyek Pengukuran 3D Stereo Kamera vs Single Kamera.
File ini dirancang agar mudah diedit langsung dari Spyder IDE.
"""

from pathlib import Path
import json

# =============================================================================
# PATH DIREKTORI PROYEK
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CALIB_IMG_DIR = DATA_DIR / "calib_images"
OUTPUT_DIR = BASE_DIR / "output"
CALIB_FILE = DATA_DIR / "stereo_calibration.npz"
CAMERA_PROFILE_FILE = DATA_DIR / "camera_profile.json"

DATA_DIR.mkdir(parents=True, exist_ok=True)
CALIB_IMG_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# PENGATURAN KAMERA STEREO
# =============================================================================
# Pilih salah satu:
# - "side_by_side": 1 perangkat USB kamera menghasilkan 1 frame lebar [Kiri | Kanan]
# - "dual_index"  : 2 perangkat USB terpisah (LEFT_CAM_ID dan RIGHT_CAM_ID)
CAMERA_MODE = "side_by_side"

# Untuk mode "side_by_side":
SIDE_BY_SIDE_CAM_ID = 0
SIDE_BY_SIDE_WIDTH = 1280   # Resolusi gabungan (mis. 1280x480 -> 640x480 per mata)
SIDE_BY_SIDE_HEIGHT = 480

# Untuk mode "dual_index":
LEFT_CAM_ID = 0
RIGHT_CAM_ID = 1
DUAL_WIDTH = 640
DUAL_HEIGHT = 480

# Tukar posisi Kiri <-> Kanan jika kamera terpasang terbalik
SWAP_LEFT_RIGHT = False

# Gunakan DirectShow di Windows agar kamera terbuka cepat dan stabil
USE_DSHOW = True

# Sumber video untuk skrip 02_ukur_stereo_vs_single.py:
# - "camera" untuk live webcam stereo
# - atau isi path string ke file video mentah, mis. r"data/video_mentah.mp4"
VIDEO_SOURCE = "camera"
VIDEO_SOURCE_RIGHT = None  # Diisi hanya jika dual_index memakai 2 file video terpisah

# =============================================================================
# PENGATURAN PAPAN CATUR KALIBRASI
# =============================================================================
# Ukuran 1 kotak papan catur user = 2.5 cm
SQUARE_SIZE_CM = 2.5

# Jumlah TITIK SUDUT DALAM (inner corners) = (jumlah_kotak_mendatar - 1, jumlah_kotak_menurun - 1)
# Contoh: papan 10x7 kotak memiliki inner corners (9, 6). Papan catur standar 8x8 -> (7, 7).
# Jalankan 00_cek_kamera_dan_papan.py untuk deteksi otomatis!
CHESSBOARD_SIZE = (9, 6)

# Target jumlah pasangan gambar kalibrasi yang diambil
TARGET_CALIB_IMAGES = 20

# =============================================================================
# PENGATURAN DETEKSI & PENGUKURAN (STEREO & SINGLE KAMERA)
# =============================================================================
# Mode deteksi:
# - "auto"   : Pakai YOLOv8 jika library 'ultralytics' terpasang, selain itu pakai ROI manual + TrackerMIL
# - "manual" : Selalu pilih Individu & 1 Objek dengan drag mouse (tanpa perlu download model)
DETECTION_MODE = "auto"
YOLO_MODEL_NAME = "yolov8n.pt"
YOLO_CONFIDENCE = 0.40

# Tinggi asli mahasiswa (cm) untuk referensi perbandingan Single Kamera (Triangle Similarity).
# Ubah sesuai tinggi badan Anda yang sebenarnya!
KNOWN_PERSON_HEIGHT_CM = 170.0

# Opsional: lebar asli objek pilihan (cm) untuk mode Single Kamera.
# Biarkan None jika objek tidak diketahui ukurannya sebelumnya (Single Kamera akan menunjukkan keterbatasannya).
KNOWN_OBJECT_WIDTH_CM = None

# =============================================================================
# PARAMETER STEREO SGBM (DISPARITY / KEDALAMAN)
# =============================================================================
# Skala pemrosesan SGBM (1.0 = resolusi penuh per mata, 0.5 = lebih cepat / FPS lebih tinggi)
SGBM_SCALE = 1.0
MIN_DISPARITY = 0
NUM_DISPARITIES = 96       # Harus kelipatan 16 (mis. 64, 80, 96, 128)
SGBM_BLOCK_SIZE = 7        # Bilangan ganjil (5, 7, 9)
MAX_DEPTH_CM = 600.0       # Batas jarak maksimum valid (cm)
MIN_DEPTH_CM = 20.0        # Batas jarak minimum valid (cm)

# Smoothing temporal agar angka jarak/ukuran tidak berkedip (0.0 - 1.0, makin kecil makin halus)
EMA_ALPHA = 0.25

# Rekam hasil video otomatis saat menjalankan 02_ukur_stereo_vs_single.py
AUTO_RECORD_OUTPUT = True
TARGET_RECORD_FPS = 20.0


def load_camera_profile_overrides() -> None:
    """Memuat profil kamera/papan catur hasil 00_cek_kamera_dan_papan.py jika ada."""
    global CAMERA_MODE, SIDE_BY_SIDE_CAM_ID, SIDE_BY_SIDE_WIDTH, SIDE_BY_SIDE_HEIGHT
    global LEFT_CAM_ID, RIGHT_CAM_ID, DUAL_WIDTH, DUAL_HEIGHT, SWAP_LEFT_RIGHT, CHESSBOARD_SIZE

    if not CAMERA_PROFILE_FILE.exists():
        return

    try:
        data = json.loads(CAMERA_PROFILE_FILE.read_text(encoding="utf-8"))
        CAMERA_MODE = data.get("camera_mode", CAMERA_MODE)
        SIDE_BY_SIDE_CAM_ID = int(data.get("side_by_side_cam_id", SIDE_BY_SIDE_CAM_ID))
        SIDE_BY_SIDE_WIDTH = int(data.get("side_by_side_width", SIDE_BY_SIDE_WIDTH))
        SIDE_BY_SIDE_HEIGHT = int(data.get("side_by_side_height", SIDE_BY_SIDE_HEIGHT))
        LEFT_CAM_ID = int(data.get("left_cam_id", LEFT_CAM_ID))
        RIGHT_CAM_ID = int(data.get("right_cam_id", RIGHT_CAM_ID))
        DUAL_WIDTH = int(data.get("dual_width", DUAL_WIDTH))
        DUAL_HEIGHT = int(data.get("dual_height", DUAL_HEIGHT))
        SWAP_LEFT_RIGHT = bool(data.get("swap_left_right", SWAP_LEFT_RIGHT))
        if "chessboard_size" in data and len(data["chessboard_size"]) == 2:
            CHESSBOARD_SIZE = (int(data["chessboard_size"][0]), int(data["chessboard_size"][1]))
    except Exception as exc:
        print(f"[PERINGATAN] Gagal membaca {CAMERA_PROFILE_FILE.name}: {exc}")


load_camera_profile_overrides()
