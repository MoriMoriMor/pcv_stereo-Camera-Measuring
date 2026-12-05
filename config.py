from pathlib import Path
import json

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CALIB_IMG_DIR = DATA_DIR / "calib_images"
OUTPUT_DIR = BASE_DIR / "output"
CALIB_FILE = DATA_DIR / "stereo_calibration.npz"
CAMERA_PROFILE_FILE = DATA_DIR / "camera_profile.json"

DATA_DIR.mkdir(parents=True, exist_ok=True)
CALIB_IMG_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Kamera
CAMERA_MODE = "side_by_side"  # "side_by_side" atau "dual_index"
SIDE_BY_SIDE_CAM_ID = 0
SIDE_BY_SIDE_WIDTH = 1280
SIDE_BY_SIDE_HEIGHT = 480
LEFT_CAM_ID = 0
RIGHT_CAM_ID = 1
DUAL_WIDTH = 640
DUAL_HEIGHT = 480
SWAP_LEFT_RIGHT = False
USE_DSHOW = True

VIDEO_SOURCE = "camera"       # "camera" atau path file video
VIDEO_SOURCE_RIGHT = None

# Papan catur (1 kotak = 2.5 cm)
SQUARE_SIZE_CM = 2.5
CHESSBOARD_SIZE = (9, 6)      # Inner corners (kolom, baris)
TARGET_CALIB_IMAGES = 20

# Deteksi & referensi Single Kamera
DETECTION_MODE = "auto"       # "auto" (YOLOv8 jika ada) atau "manual"
YOLO_MODEL_NAME = "yolov8n.pt"
YOLO_CONFIDENCE = 0.40
KNOWN_PERSON_HEIGHT_CM = 170.0
KNOWN_OBJECT_WIDTH_CM = None

# Stereo SGBM & output
SGBM_SCALE = 1.0
MIN_DISPARITY = 0
NUM_DISPARITIES = 96          # Kelipatan 16
SGBM_BLOCK_SIZE = 7           # Ganjil
MAX_DEPTH_CM = 600.0
MIN_DEPTH_CM = 20.0
EMA_ALPHA = 0.25
AUTO_RECORD_OUTPUT = True
TARGET_RECORD_FPS = 20.0


def load_camera_profile_overrides() -> None:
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
        print(f"[PERINGATAN] Gagal memuat profil kamera: {exc}")


load_camera_profile_overrides()
