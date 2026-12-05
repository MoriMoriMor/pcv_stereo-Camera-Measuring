"""
Modul utilitas inti untuk kalibrasi stereo kamera, estimasi kedalaman (disparity),
deteksi/pelacakan individu & objek pilihan, pengukuran 3D Stereo vs Single Kamera,
serta rendering HUD video output.
"""

from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

import config


COMMON_CHESSBOARD_SIZES: List[Tuple[int, int]] = [
    (9, 6),
    (8, 6),
    (7, 6),
    (7, 5),
    (7, 7),
    (6, 5),
    (6, 4),
    (10, 7),
    (8, 5),
    (9, 7),
    (11, 8),
]


@dataclass
class MeasurementResult:
    """Hasil pengukuran dimensi dan jarak satu target."""
    jarak_cm: Optional[float]
    tinggi_cm: Optional[float]
    lebar_cm: Optional[float]
    panjang_cm: Optional[float]
    valid_ratio: float = 0.0
    note: str = ""


class EMAFilter:
    """Exponential Moving Average untuk menghaluskan angka pengukuran agar stabil."""

    def __init__(self, alpha: float = 0.25) -> None:
        self.alpha = float(alpha)
        self.state: Dict[str, float] = {}

    def update(self, key: str, value: Optional[float]) -> Optional[float]:
        if value is None or not np.isfinite(value):
            return self.state.get(key)
        if key not in self.state:
            self.state[key] = float(value)
        else:
            self.state[key] = self.alpha * float(value) + (1.0 - self.alpha) * self.state[key]
        return self.state[key]

    def reset(self, prefix: str = "") -> None:
        if not prefix:
            self.state.clear()
        else:
            for k in list(self.state.keys()):
                if k.startswith(prefix):
                    del self.state[k]


def _open_single_capture(
    source: int | str,
    width: Optional[int] = None,
    height: Optional[int] = None,
    use_dshow: bool = True,
) -> cv2.VideoCapture:
    """Membuka kamera atau file video dengan fallback backend yang aman di Windows."""
    if isinstance(source, int) and use_dshow and os.name == "nt":
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(source)
    else:
        cap = cv2.VideoCapture(source)

    if isinstance(source, int) and cap.isOpened():
        if width is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        if height is not None:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
    return cap


class StereoCameraReader:
    """Pembaca frame tersinkronisasi untuk kamera stereo side-by-side, dual USB, atau file video."""

    def __init__(
        self,
        camera_mode: Optional[str] = None,
        video_source: Optional[str] = None,
        video_source_right: Optional[str] = None,
        swap_left_right: Optional[bool] = None,
    ) -> None:
        self.camera_mode = camera_mode if camera_mode is not None else config.CAMERA_MODE
        self.video_source = video_source if video_source is not None else config.VIDEO_SOURCE
        self.video_source_right = (
            video_source_right if video_source_right is not None else config.VIDEO_SOURCE_RIGHT
        )
        self.swap_left_right = (
            swap_left_right if swap_left_right is not None else config.SWAP_LEFT_RIGHT
        )
        self.cap_main: Optional[cv2.VideoCapture] = None
        self.cap_right: Optional[cv2.VideoCapture] = None
        self.is_video_file = str(self.video_source).lower() != "camera"

    def open(self) -> bool:
        if self.is_video_file:
            if self.camera_mode == "dual_index" and self.video_source_right:
                self.cap_main = _open_single_capture(self.video_source, use_dshow=False)
                self.cap_right = _open_single_capture(self.video_source_right, use_dshow=False)
                return self.cap_main.isOpened() and self.cap_right.isOpened()
            self.cap_main = _open_single_capture(self.video_source, use_dshow=False)
            return self.cap_main.isOpened()

        if self.camera_mode == "side_by_side":
            self.cap_main = _open_single_capture(
                config.SIDE_BY_SIDE_CAM_ID,
                config.SIDE_BY_SIDE_WIDTH,
                config.SIDE_BY_SIDE_HEIGHT,
                config.USE_DSHOW,
            )
            return self.cap_main.isOpened()

        if self.camera_mode == "dual_index":
            self.cap_main = _open_single_capture(
                config.LEFT_CAM_ID, config.DUAL_WIDTH, config.DUAL_HEIGHT, config.USE_DSHOW
            )
            self.cap_right = _open_single_capture(
                config.RIGHT_CAM_ID, config.DUAL_WIDTH, config.DUAL_HEIGHT, config.USE_DSHOW
            )
            return self.cap_main.isOpened() and self.cap_right.isOpened()

        raise ValueError(f"CAMERA_MODE tidak dikenali: {self.camera_mode}")

    def read(self) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
        if self.cap_main is None:
            return False, None, None

        if self.camera_mode == "dual_index" and self.cap_right is not None:
            # Grab terlebih dahulu untuk sinkronisasi waktu yang lebih rapat
            ok1 = self.cap_main.grab()
            ok2 = self.cap_right.grab()
            if not (ok1 and ok2):
                return False, None, None
            ret1, left = self.cap_main.retrieve()
            ret2, right = self.cap_right.retrieve()
            if not (ret1 and ret2):
                return False, None, None
        else:
            ret, frame = self.cap_main.read()
            if not ret or frame is None:
                return False, None, None
            h, w = frame.shape[:2]
            if w < 2:
                return False, None, None
            mid = w // 2
            left = frame[:, :mid].copy()
            right = frame[:, mid : mid * 2].copy()

        if left.shape[:2] != right.shape[:2]:
            right = cv2.resize(right, (left.shape[1], left.shape[0]))

        if self.swap_left_right:
            left, right = right, left

        return True, left, right

    def get_source_fps(self) -> float:
        if self.cap_main is None:
            return config.TARGET_RECORD_FPS
        fps = self.cap_main.get(cv2.CAP_PROP_FPS)
        if fps and 5.0 <= fps <= 120.0:
            return float(fps)
        return float(config.TARGET_RECORD_FPS)

    def release(self) -> None:
        if self.cap_main is not None:
            self.cap_main.release()
            self.cap_main = None
        if self.cap_right is not None:
            self.cap_right.release()
            self.cap_right = None


def detect_chessboard_corners(
    gray: np.ndarray, board_size: Tuple[int, int]
) -> Tuple[bool, Optional[np.ndarray]]:
    """Mendeteksi sudut dalam papan catur dengan akurasi sub-piksel."""
    flags_sb = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    found, corners = cv2.findChessboardCornersSB(gray, board_size, flags=flags_sb)
    if found and corners is not None:
        return True, corners.astype(np.float32)

    flags_std = (
        cv2.CALIB_CB_ADAPTIVE_THRESH
        | cv2.CALIB_CB_NORMALIZE_IMAGE
        | cv2.CALIB_CB_FAST_CHECK
    )
    found, corners = cv2.findChessboardCorners(gray, board_size, flags=flags_std)
    if found and corners is not None:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners_sub = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        return True, corners_sub.astype(np.float32)

    return False, None


def auto_detect_chessboard(
    gray: np.ndarray, candidates: Optional[List[Tuple[int, int]]] = None
) -> Tuple[Optional[Tuple[int, int]], Optional[np.ndarray]]:
    """Mencari ukuran inner corners papan catur yang cocok dari daftar kandidat."""
    for size in candidates or COMMON_CHESSBOARD_SIZES:
        found, corners = detect_chessboard_corners(gray, size)
        if found:
            return size, corners
    return None, None


def load_stereo_calibration(calib_path: str | os.PathLike = config.CALIB_FILE) -> Dict[str, np.ndarray]:
    """Memuat file kalibrasi stereo .npz."""
    if not os.path.exists(calib_path):
        raise FileNotFoundError(
            f"File kalibrasi tidak ditemukan: {calib_path}\n"
            "Jalankan 01_kalibrasi_stereo.py terlebih dahulu."
        )
    data = np.load(calib_path, allow_pickle=False)
    return {k: data[k] for k in data.files}


class DepthAndMeasurementEngine:
    """Menghitung rektifikasi stereo, peta disparity/depth (cm), serta perbandingan Single Kamera."""

    def __init__(self, calib: Dict[str, np.ndarray]) -> None:
        self.K1 = calib["K1"]
        self.D1 = calib["D1"]
        self.K2 = calib["K2"]
        self.D2 = calib["D2"]
        self.R1 = calib["R1"]
        self.R2 = calib["R2"]
        self.P1 = calib["P1"]
        self.P2 = calib["P2"]
        self.Q = calib["Q"]
        self.T = calib["T"]

        img_size_arr = calib["image_size"]
        self.image_size = (int(img_size_arr[0]), int(img_size_arr[1]))  # (W, H)

        self.mapLx, self.mapLy = cv2.initUndistortRectifyMap(
            self.K1, self.D1, self.R1, self.P1, self.image_size, cv2.CV_16SC2
        )
        self.mapRx, self.mapRy = cv2.initUndistortRectifyMap(
            self.K2, self.D2, self.R2, self.P2, self.image_size, cv2.CV_16SC2
        )

        # Focal length hasil rektifikasi (untuk Stereo) & lensa tunggal K1 (untuk Single Cam)
        self.fx_rect = float(self.P1[0, 0])
        self.fy_rect = float(self.P1[1, 1])
        self.fx_mono = float(self.K1[0, 0])
        self.fy_mono = float(self.K1[1, 1])
        self.baseline_cm = float(np.linalg.norm(self.T))

        self.sgbm_scale = float(np.clip(config.SGBM_SCALE, 0.25, 1.0))
        num_disp = max(16, int(round((config.NUM_DISPARITIES * self.sgbm_scale) / 16.0)) * 16)
        block_size = int(config.SGBM_BLOCK_SIZE)
        if block_size % 2 == 0:
            block_size += 1
        block_size = max(3, block_size)

        self.sgbm = cv2.StereoSGBM_create(
            minDisparity=int(config.MIN_DISPARITY),
            numDisparities=num_disp,
            blockSize=block_size,
            P1=8 * 1 * block_size * block_size,
            P2=32 * 1 * block_size * block_size,
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=32,
            preFilterCap=63,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

    def rectify_pair(
        self, left: np.ndarray, right: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        target_w, target_h = self.image_size
        if (left.shape[1], left.shape[0]) != (target_w, target_h):
            left = cv2.resize(left, (target_w, target_h))
        if (right.shape[1], right.shape[0]) != (target_w, target_h):
            right = cv2.resize(right, (target_w, target_h))

        left_rect = cv2.remap(left, self.mapLx, self.mapLy, cv2.INTER_LINEAR)
        right_rect = cv2.remap(right, self.mapRx, self.mapRy, cv2.INTER_LINEAR)
        return left_rect, right_rect

    def compute_depth_map(
        self, left_rect: np.ndarray, right_rect: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Menghasilkan peta kedalaman Z (cm) beresolusi penuh & visualisasi disparity berwarna."""
        gray_l = cv2.cvtColor(left_rect, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(right_rect, cv2.COLOR_BGR2GRAY)

        if self.sgbm_scale < 0.99:
            sw = max(64, int(round(gray_l.shape[1] * self.sgbm_scale)))
            sh = max(64, int(round(gray_l.shape[0] * self.sgbm_scale)))
            gray_l_in = cv2.resize(gray_l, (sw, sh), interpolation=cv2.INTER_AREA)
            gray_r_in = cv2.resize(gray_r, (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            gray_l_in, gray_r_in = gray_l, gray_r

        disp_raw = self.sgbm.compute(gray_l_in, gray_r_in).astype(np.float32) / 16.0
        if self.sgbm_scale < 0.99:
            disp_full = cv2.resize(
                disp_raw / self.sgbm_scale,
                (left_rect.shape[1], left_rect.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        else:
            disp_full = disp_raw

        # Proyeksi ke 3D memakai matriks Q (satuan cm karena SQUARE_SIZE_CM = 2.5 cm)
        points_3d = cv2.reprojectImageTo3D(disp_full, self.Q)
        z_map = points_3d[:, :, 2]

        # Tangani kasus langka apabila tanda Z terbalik akibat orientasi T
        valid_disp = disp_full > max(1.0, float(config.MIN_DISPARITY) + 0.5)
        if np.any(valid_disp):
            med_z = float(np.median(z_map[valid_disp]))
            if med_z < 0:
                z_map = -z_map

        valid_mask = (
            valid_disp
            & np.isfinite(z_map)
            & (z_map >= float(config.MIN_DEPTH_CM))
            & (z_map <= float(config.MAX_DEPTH_CM))
        )
        depth_map_cm = np.where(valid_mask, z_map, np.nan).astype(np.float32)

        # Visualisasi peta kedalaman berwarna (merah = dekat, biru = jauh)
        disp_norm = np.clip(disp_full / max(16.0, float(config.NUM_DISPARITIES)), 0.0, 1.0)
        disp_u8 = (disp_norm * 255.0).astype(np.uint8)
        disp_vis = cv2.applyColorMap(disp_u8, cv2.COLORMAP_TURBO)
        disp_vis[~valid_disp] = (20, 20, 20)
        return depth_map_cm, disp_vis

    def measure_stereo_box(
        self, bbox: Tuple[int, int, int, int], depth_map_cm: np.ndarray
    ) -> MeasurementResult:
        """Menghitung jarak, tinggi, lebar, dan panjang/tebal (Z-span) 3D dari stereo depth map."""
        h_img, w_img = depth_map_cm.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1 = max(0, min(w_img - 2, x1))
        y1 = max(0, min(h_img - 2, y1))
        x2 = max(x1 + 2, min(w_img, x2))
        y2 = max(y1 + 2, min(h_img, y2))

        roi_z = depth_map_cm[y1:y2, x1:x2]
        valid = np.isfinite(roi_z)
        valid_ratio = float(np.mean(valid))
        if np.count_nonzero(valid) < 25:
            return MeasurementResult(None, None, None, None, valid_ratio, "disparity minim")

        # Fokus ke bagian tengah box (60%) untuk mencari kedalaman foreground target
        bh = y2 - y1
        bw = x2 - x1
        cy1, cy2 = int(bh * 0.2), max(int(bh * 0.2) + 1, int(bh * 0.8))
        cx1, cx2 = int(bw * 0.2), max(int(bw * 0.2) + 1, int(bw * 0.8))
        center_z = roi_z[cy1:cy2, cx1:cx2]
        center_valid = center_z[np.isfinite(center_z)]
        all_valid = roi_z[valid]

        seed_pool = center_valid if center_valid.size >= 20 else all_valid
        # Ambil persentil ke-30 sebagai jangkar foreground agar latar belakang (tembok) tersaring
        z_fg_seed = float(np.percentile(seed_pool, 30))
        tol_cm = max(18.0, 0.18 * z_fg_seed)
        fg_mask = valid & (np.abs(roi_z - z_fg_seed) <= tol_cm)
        fg_vals = roi_z[fg_mask]
        if fg_vals.size < 20:
            fg_vals = all_valid
            fg_mask = valid

        jarak_cm = float(np.median(fg_vals))

        # Perhalus dimensi XY dari mask foreground apabila cukup rapat, jika tidak pakai bbox penuh
        ys, xs = np.where(fg_mask)
        if xs.size >= 30:
            fg_w_px = float(np.percentile(xs, 97) - np.percentile(xs, 3))
            fg_h_px = float(np.percentile(ys, 97) - np.percentile(ys, 3))
            # Jaga agar kotak tidak menyusut ekstrem jika bagian tengah objek minim tekstur
            w_px = fg_w_px if fg_w_px >= 0.45 * bw else float(bw)
            h_px = fg_h_px if fg_h_px >= 0.45 * bh else float(bh)
        else:
            w_px = float(bw)
            h_px = float(bh)

        lebar_cm = (w_px * jarak_cm) / self.fx_rect
        tinggi_cm = (h_px * jarak_cm) / self.fy_rect

        # Panjang/ketebalan sepanjang sumbu Z yang terlihat dari point cloud foreground
        panjang_cm = float(max(0.5, np.percentile(fg_vals, 90) - np.percentile(fg_vals, 10)))

        return MeasurementResult(
            jarak_cm=jarak_cm,
            tinggi_cm=tinggi_cm,
            lebar_cm=lebar_cm,
            panjang_cm=panjang_cm,
            valid_ratio=valid_ratio,
            note="3D Stereo",
        )

    def measure_single_camera(
        self,
        bbox: Tuple[int, int, int, int],
        is_person: bool,
        person_mono_depth_cm: Optional[float] = None,
    ) -> MeasurementResult:
        """
        Menghitung estimasi Monocular (Single Kamera) memakai pinhole & Triangle Similarity.
        Single kamera hanya memakai 1 lensa (K1) tanpa disparity.
        """
        x1, y1, x2, y2 = [float(v) for v in bbox]
        w_px = max(2.0, x2 - x1)
        h_px = max(2.0, y2 - y1)

        if is_person:
            ref_h = float(config.KNOWN_PERSON_HEIGHT_CM)
            jarak_cm = (ref_h * self.fy_mono) / h_px
            tinggi_cm = ref_h
            lebar_cm = (w_px * jarak_cm) / self.fx_mono
            return MeasurementResult(
                jarak_cm=jarak_cm,
                tinggi_cm=tinggi_cm,
                lebar_cm=lebar_cm,
                panjang_cm=None,
                note="Ref Tinggi",
            )

        if config.KNOWN_OBJECT_WIDTH_CM is not None:
            ref_w = float(config.KNOWN_OBJECT_WIDTH_CM)
            jarak_cm = (ref_w * self.fx_mono) / w_px
            lebar_cm = ref_w
            tinggi_cm = (h_px * jarak_cm) / self.fy_mono
            return MeasurementResult(
                jarak_cm=jarak_cm,
                tinggi_cm=tinggi_cm,
                lebar_cm=lebar_cm,
                panjang_cm=None,
                note="Ref Lebar",
            )

        if person_mono_depth_cm is not None and np.isfinite(person_mono_depth_cm):
            # Tanpa referensi ukuran objek, 1 kamera tidak tahu jarak asli -> berasumsi sebidang dgn orang
            jarak_cm = float(person_mono_depth_cm)
            lebar_cm = (w_px * jarak_cm) / self.fx_mono
            tinggi_cm = (h_px * jarak_cm) / self.fy_mono
            return MeasurementResult(
                jarak_cm=jarak_cm,
                tinggi_cm=tinggi_cm,
                lebar_cm=lebar_cm,
                panjang_cm=None,
                note="Asumsi Z=Orang",
            )

        return MeasurementResult(None, None, None, None, note="Perlu Ref")


def _create_cv_tracker():
    """Membuat tracker OpenCV yang tersedia di OpenCV 4 maupun OpenCV 5."""
    for attr in ("TrackerCSRT_create", "TrackerMIL_create"):
        fn = getattr(cv2, attr, None)
        if callable(fn):
            return fn()
    legacy = getattr(cv2, "legacy", None)
    if legacy is not None:
        for attr in ("TrackerCSRT_create", "TrackerKCF_create", "TrackerMIL_create"):
            fn = getattr(legacy, attr, None)
            if callable(fn):
                return fn()
    raise RuntimeError("Tidak ada tracker OpenCV (MIL/CSRT) yang tersedia.")


class ObjectTrackerManager:
    """
    Mengelola deteksi & pelacakan untuk:
    1) Individu (Mahasiswa / Person)
    2) 1 Objek pilihan user (selain orang)
    Mendukung YOLOv8 (jika terpasang) dan mode manual OpenCV ROI + TrackerMIL.
    """

    def __init__(self, mode: str = config.DETECTION_MODE) -> None:
        self.yolo_model = None
        self.backend = "manual"
        if mode == "auto":
            try:
                from ultralytics import YOLO  # type: ignore

                self.yolo_model = YOLO(config.YOLO_MODEL_NAME)
                self.backend = "yolo"
                print(f"[INFO] Detektor aktif: YOLOv8 ({config.YOLO_MODEL_NAME})")
            except Exception as exc:
                print(
                    f"[INFO] YOLOv8 tidak digunakan ({exc}). "
                    "Menggunakan mode interaktif OpenCV ROI + TrackerMIL."
                )
                self.backend = "manual"
        else:
            print("[INFO] Detektor aktif: Mode Manual OpenCV ROI + TrackerMIL.")

        self.person_tracker = None
        self.object_tracker = None
        self.person_bbox: Optional[Tuple[int, int, int, int]] = None
        self.object_bbox: Optional[Tuple[int, int, int, int]] = None
        self.object_label: str = "Objek Pilihan"

        # Khusus mode YOLO: daftar kandidat objek non-person yang terdeteksi
        self.yolo_candidates: List[Tuple[Tuple[int, int, int, int], str, float]] = []
        self.selected_obj_index: int = 0
        self.locked_object_class: Optional[str] = None

    def select_roi_interactive(self, frame: np.ndarray, target: str) -> bool:
        """Meminta user menggambar kotak di jendela OpenCV untuk 'person' atau 'object'."""
        title = (
            "Pilih INDIVIDU (Mahasiswa) lalu tekan ENTER/SPACE"
            if target == "person"
            else "Pilih 1 OBJEK SELAIN ORANG lalu tekan ENTER/SPACE"
        )
        preview = frame.copy()
        cv2.rectangle(preview, (0, 0), (preview.shape[1], 44), (15, 23, 42), -1)
        cv2.putText(
            preview,
            title,
            (12, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        roi = cv2.selectROI("Seleksi Target", preview, fromCenter=False, showCrosshair=True)
        cv2.destroyWindow("Seleksi Target")
        x, y, w, h = [int(v) for v in roi]
        if w < 10 or h < 10:
            return False

        bbox = (x, y, x + w, y + h)
        tracker = _create_cv_tracker()
        tracker.init(frame, (x, y, w, h))
        if target == "person":
            self.person_tracker = tracker
            self.person_bbox = bbox
        else:
            self.object_tracker = tracker
            self.object_bbox = bbox
            self.object_label = "Objek Pilihan"
        return True

    def cycle_yolo_object(self) -> None:
        """Berpindah ke objek kandidat lain di mode YOLO."""
        if not self.yolo_candidates:
            return
        self.selected_obj_index = (self.selected_obj_index + 1) % len(self.yolo_candidates)
        _, label, _ = self.yolo_candidates[self.selected_obj_index]
        self.locked_object_class = label
        print(f"[INFO] Objek pilihan diganti ke: {label}")

    def pick_yolo_object_at_point(self, px: int, py: int) -> None:
        """Memilih objek yang diklik user dengan mouse di jendela utama."""
        for idx, (bbox, label, _) in enumerate(self.yolo_candidates):
            x1, y1, x2, y2 = bbox
            if x1 <= px <= x2 and y1 <= py <= y2:
                self.selected_obj_index = idx
                self.locked_object_class = label
                print(f"[INFO] Objek dipilih via klik: {label}")
                return

    def update(
        self, frame: np.ndarray
    ) -> Tuple[Optional[Tuple[int, int, int, int]], Optional[Tuple[int, int, int, int]], str]:
        if self.backend == "yolo" and self.yolo_model is not None:
            return self._update_yolo(frame)
        return self._update_manual(frame)

    def _update_manual(
        self, frame: np.ndarray
    ) -> Tuple[Optional[Tuple[int, int, int, int]], Optional[Tuple[int, int, int, int]], str]:
        if self.person_tracker is not None:
            ok, box = self.person_tracker.update(frame)
            if ok:
                x, y, w, h = [int(v) for v in box]
                self.person_bbox = (x, y, x + w, y + h)
            else:
                self.person_bbox = None

        if self.object_tracker is not None:
            ok, box = self.object_tracker.update(frame)
            if ok:
                x, y, w, h = [int(v) for v in box]
                self.object_bbox = (x, y, x + w, y + h)
            else:
                self.object_bbox = None

        return self.person_bbox, self.object_bbox, self.object_label

    def _update_yolo(
        self, frame: np.ndarray
    ) -> Tuple[Optional[Tuple[int, int, int, int]], Optional[Tuple[int, int, int, int]], str]:
        results = self.yolo_model.predict(
            frame, conf=config.YOLO_CONFIDENCE, verbose=False
        )
        best_person = None
        best_person_area = -1.0
        candidates: List[Tuple[Tuple[int, int, int, int], str, float]] = []

        if results and len(results) > 0 and results[0].boxes is not None:
            names = results[0].names
            for b in results[0].boxes:
                cls_id = int(b.cls[0].item())
                conf = float(b.conf[0].item())
                label = str(names.get(cls_id, cls_id))
                x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
                area = float(max(1, (x2 - x1) * (y2 - y1)))
                if label == "person":
                    if area > best_person_area:
                        best_person_area = area
                        best_person = (x1, y1, x2, y2)
                else:
                    candidates.append(((x1, y1, x2, y2), label, conf))

        self.person_bbox = best_person
        self.yolo_candidates = candidates

        chosen_bbox = None
        chosen_label = self.locked_object_class or "Objek Pilihan"

        if candidates:
            if self.locked_object_class is not None:
                matched = [c for c in candidates if c[1] == self.locked_object_class]
                if matched:
                    chosen_bbox, chosen_label, _ = max(matched, key=lambda c: c[2])
            if chosen_bbox is None:
                idx = min(self.selected_obj_index, len(candidates) - 1)
                chosen_bbox, chosen_label, _ = candidates[idx]
                if self.locked_object_class is None:
                    self.locked_object_class = chosen_label
        elif self.object_tracker is not None:
            # Fallback jika user memilih objek manual di tengah mode YOLO
            ok, box = self.object_tracker.update(frame)
            if ok:
                x, y, w, h = [int(v) for v in box]
                chosen_bbox = (x, y, x + w, y + h)

        self.object_bbox = chosen_bbox
        self.object_label = chosen_label
        return self.person_bbox, self.object_bbox, self.object_label


def _fmt_cm(val: Optional[float], unit: str = "cm") -> str:
    if val is None or not np.isfinite(val):
        return "N/A"
    return f"{val:.1f} {unit}"


def _draw_target_box(
    canvas: np.ndarray,
    bbox: Optional[Tuple[int, int, int, int]],
    title: str,
    res: MeasurementResult,
    color: Tuple[int, int, int],
) -> None:
    if bbox is None:
        return
    x1, y1, x2, y2 = bbox
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

    lines = [
        title,
        f"Jarak: {_fmt_cm(res.jarak_cm)} | T: {_fmt_cm(res.tinggi_cm)}",
        f"L: {_fmt_cm(res.lebar_cm)} | P: {_fmt_cm(res.panjang_cm)}",
    ]
    box_w = 290
    box_h = 62
    lx = max(6, min(canvas.shape[1] - box_w - 6, x1))
    ly = max(box_h + 6, y1)
    cv2.rectangle(canvas, (lx, ly - box_h), (lx + box_w, ly), (15, 20, 30), -1)
    cv2.rectangle(canvas, (lx, ly - box_h), (lx + box_w, ly), color, 1)
    for i, text in enumerate(lines):
        cv2.putText(
            canvas,
            text,
            (lx + 8, ly - box_h + 18 + i * 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255) if i > 0 else color,
            1 if i > 0 else 2,
            cv2.LINE_AA,
        )


def draw_measurement_hud(
    left_rect: np.ndarray,
    disp_vis: np.ndarray,
    person_bbox: Optional[Tuple[int, int, int, int]],
    object_bbox: Optional[Tuple[int, int, int, int]],
    object_label: str,
    person_stereo: MeasurementResult,
    person_single: MeasurementResult,
    object_stereo: MeasurementResult,
    object_single: MeasurementResult,
    fps_total: float,
    fps_stereo: float,
    fps_single: float,
    is_recording: bool,
    yolo_candidates: Optional[List[Tuple[Tuple[int, int, int, int], str, float]]] = None,
) -> np.ndarray:
    """Merender frame video akhir beserta perbandingan Stereo vs Single Kamera dan FPS."""
    cam_view = left_rect.copy()

    # Gambar kandidat objek lain secara tipis jika memakai YOLO
    if yolo_candidates:
        for cbbox, clabel, _ in yolo_candidates:
            if cbbox != object_bbox:
                cv2.rectangle(cam_view, (cbbox[0], cbbox[1]), (cbbox[2], cbbox[3]), (120, 120, 120), 1)
                cv2.putText(
                    cam_view,
                    clabel,
                    (cbbox[0], max(15, cbbox[1] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (180, 180, 180),
                    1,
                    cv2.LINE_AA,
                )

    _draw_target_box(cam_view, person_bbox, "INDIVIDU (MAHASISWA)", person_stereo, (0, 255, 170))
    _draw_target_box(cam_view, object_bbox, f"OBJEK: {object_label}", object_stereo, (0, 190, 255))

    # Top bar FPS & status rekam
    cv2.rectangle(cam_view, (0, 0), (cam_view.shape[1], 38), (12, 16, 24), -1)
    rec_text = "REC" if is_recording else "PREVIEW"
    rec_color = (0, 60, 255) if is_recording else (180, 180, 180)
    cv2.circle(cam_view, (18, 19), 6, rec_color, -1)
    cv2.putText(
        cam_view,
        f"{rec_text} | FPS: {fps_total:5.1f} (Stereo: {fps_stereo:4.1f} | Single: {fps_single:5.1f})",
        (32, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Panel kanan: Perbandingan Stereo vs Single Kamera + Mini Depth Map
    panel_w = 410
    h = cam_view.shape[0]
    panel = np.full((h, panel_w, 3), (18, 22, 32), dtype=np.uint8)

    def put(y: int, text: str, col=(235, 240, 245), scale=0.47, thick=1) -> None:
        cv2.putText(panel, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick, cv2.LINE_AA)

    put(28, "PERBANDINGAN STEREO vs SINGLE KAMERA", (0, 230, 255), 0.54, 2)
    cv2.line(panel, (12, 38), (panel_w - 12, 38), (60, 75, 95), 1)

    def diff_str(a: Optional[float], b: Optional[float]) -> str:
        if a is None or b is None or a == 0:
            return "N/A"
        return f"{((b - a) / a) * 100.0:+.1f}%"

    # Bagian Individu
    put(60, "1. INDIVIDU (MAHASISWA)", (0, 255, 170), 0.50, 2)
    put(80, "Metrik     | Stereo     | Single     | Selisih", (160, 175, 195), 0.42, 1)
    rows_person = [
        ("Jarak", person_stereo.jarak_cm, person_single.jarak_cm),
        ("Tinggi", person_stereo.tinggi_cm, person_single.tinggi_cm),
        ("Lebar", person_stereo.lebar_cm, person_single.lebar_cm),
        ("Panjang", person_stereo.panjang_cm, person_single.panjang_cm),
    ]
    for idx, (name, sv, mv) in enumerate(rows_person):
        y = 100 + idx * 20
        put(
            y,
            f"{name:<10} | {_fmt_cm(sv):<10} | {_fmt_cm(mv):<10} | {diff_str(sv, mv)}",
            (235, 240, 245),
            0.42,
        )

    cv2.line(panel, (12, 172), (panel_w - 12, 172), (50, 62, 80), 1)

    # Bagian Objek Pilihan
    put(194, f"2. OBJEK ({object_label[:20]})", (0, 190, 255), 0.50, 2)
    put(214, "Metrik     | Stereo     | Single     | Selisih", (160, 175, 195), 0.42, 1)
    rows_obj = [
        ("Jarak", object_stereo.jarak_cm, object_single.jarak_cm),
        ("Tinggi", object_stereo.tinggi_cm, object_single.tinggi_cm),
        ("Lebar", object_stereo.lebar_cm, object_single.lebar_cm),
        ("Panjang", object_stereo.panjang_cm, object_single.panjang_cm),
    ]
    for idx, (name, sv, mv) in enumerate(rows_obj):
        y = 234 + idx * 20
        put(
            y,
            f"{name:<10} | {_fmt_cm(sv):<10} | {_fmt_cm(mv):<10} | {diff_str(sv, mv)}",
            (235, 240, 245),
            0.42,
        )
    if object_single.note:
        put(314, f"Catatan Single: {object_single.note}", (180, 190, 210), 0.40)

    # Mini Depth Map di bawah panel jika muat
    thumb_y = 326
    avail_h = h - thumb_y - 28
    if avail_h >= 90:
        put(thumb_y, "PETA KEDALAMAN STEREO (DISPARITY)", (200, 215, 230), 0.43, 1)
        thumb_w = panel_w - 28
        thumb_h = min(avail_h, int(thumb_w * disp_vis.shape[0] / max(1, disp_vis.shape[1])))
        thumb = cv2.resize(disp_vis, (thumb_w, thumb_h))
        panel[thumb_y + 8 : thumb_y + 8 + thumb_h, 14 : 14 + thumb_w] = thumb

    put(h - 10, "[P] Orang  [O] Objek  [N] Ganti  [Q] Selesai", (140, 160, 185), 0.40)

    return np.hstack([cam_view, panel])


class AutoForegroundDetector:
    """
    Deteksi otomatis Individu + 1 Objek tanpa YOLO memakai pemisahan latar belakang
    (static background frame) yang dipadukan dengan peta kedalaman stereo.
    Cocok ketika pengguna berdiri jauh dari laptop dan tidak bisa mengklik mouse.
    """

    def __init__(self) -> None:
        self.bg_blur: Optional[np.ndarray] = None

    def set_background(self, frames_bgr: List[np.ndarray]) -> None:
        if not frames_bgr:
            return
        acc = np.mean([cv2.GaussianBlur(f, (9, 9), 0).astype(np.float32) for f in frames_bgr], axis=0)
        self.bg_blur = acc.astype(np.uint8)

    def detect(
        self, frame_bgr: np.ndarray, depth_map_cm: Optional[np.ndarray] = None
    ) -> Tuple[Optional[Tuple[int, int, int, int]], Optional[Tuple[int, int, int, int]]]:
        if self.bg_blur is None:
            return None, None

        cur_blur = cv2.GaussianBlur(frame_bgr, (9, 9), 0)
        diff = cv2.absdiff(cur_blur, self.bg_blur)
        gray_diff = np.max(diff, axis=2)
        fg_mask = (gray_diff > 28).astype(np.uint8) * 255
        _ = depth_map_cm  # Disiapkan untuk pemfilteran lanjutan bila diperlukan

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        fg_mask = cv2.dilate(fg_mask, kernel, iterations=1)

        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h_img, w_img = frame_bgr.shape[:2]
        min_area = 0.0035 * float(w_img * h_img)

        boxes: List[Tuple[float, Tuple[int, int, int, int]]] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw < 16 or bh < 16:
                continue
            boxes.append((area, (x, y, x + bw, y + bh)))

        boxes.sort(key=lambda item: item[0], reverse=True)
        if not boxes:
            return None, None
        person_bbox = boxes[0][1]
        object_bbox = boxes[1][1] if len(boxes) >= 2 else None
        return person_bbox, object_bbox


class FPSMeter:
    """Penghitung FPS rata-rata bergerak."""

    def __init__(self, window: int = 15) -> None:
        self.timestamps: deque[float] = deque(maxlen=window)

    def tick(self) -> float:
        now = time.perf_counter()
        self.timestamps.append(now)
        if len(self.timestamps) < 2:
            return 0.0
        elapsed = self.timestamps[-1] - self.timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self.timestamps) - 1) / elapsed
