from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

import config

COMMON_CHESSBOARD_SIZES: List[Tuple[int, int]] = [
    (9, 6), (8, 6), (7, 6), (7, 5), (7, 7),
    (6, 5), (6, 4), (10, 7), (8, 5), (9, 7), (11, 8),
]


@dataclass
class MeasurementResult:
    jarak_cm: Optional[float]
    tinggi_cm: Optional[float]
    lebar_cm: Optional[float]
    panjang_cm: Optional[float]
    valid_ratio: float = 0.0
    note: str = ""


class EMAFilter:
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
            if not (self.cap_main.grab() and self.cap_right.grab()):
                return False, None, None
            ret1, left = self.cap_main.retrieve()
            ret2, right = self.cap_right.retrieve()
            if not (ret1 and ret2):
                return False, None, None
        else:
            ret, frame = self.cap_main.read()
            if not ret or frame is None or frame.shape[1] < 2:
                return False, None, None
            mid = frame.shape[1] // 2
            left = frame[:, :mid].copy()
            right = frame[:, mid : mid * 2].copy()

        if left.shape[:2] != right.shape[:2]:
            right = cv2.resize(right, (left.shape[1], left.shape[0]))
        if self.swap_left_right:
            left, right = right, left
        return True, left, right

    def get_source_fps(self) -> float:
        if self.cap_main is None:
            return float(config.TARGET_RECORD_FPS)
        fps = self.cap_main.get(cv2.CAP_PROP_FPS)
        return float(fps) if (fps and 5.0 <= fps <= 120.0) else float(config.TARGET_RECORD_FPS)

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
    flags_sb = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    found, corners = cv2.findChessboardCornersSB(gray, board_size, flags=flags_sb)
    if found and corners is not None:
        return True, corners.astype(np.float32)

    flags_std = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    found, corners = cv2.findChessboardCorners(gray, board_size, flags=flags_std)
    if found and corners is not None:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners_sub = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        return True, corners_sub.astype(np.float32)
    return False, None


def auto_detect_chessboard(
    gray: np.ndarray, candidates: Optional[List[Tuple[int, int]]] = None
) -> Tuple[Optional[Tuple[int, int]], Optional[np.ndarray]]:
    for size in candidates or COMMON_CHESSBOARD_SIZES:
        found, corners = detect_chessboard_corners(gray, size)
        if found:
            return size, corners
    return None, None


def load_stereo_calibration(calib_path: str | os.PathLike = config.CALIB_FILE) -> Dict[str, np.ndarray]:
    if not os.path.exists(calib_path):
        raise FileNotFoundError(
            f"File kalibrasi tidak ditemukan: {calib_path}. Jalankan 01_kalibrasi_stereo.py dulu."
        )
    data = np.load(calib_path, allow_pickle=False)
    return {k: data[k] for k in data.files}


class DepthAndMeasurementEngine:
    def __init__(self, calib: Dict[str, np.ndarray]) -> None:
        self.K1, self.D1 = calib["K1"], calib["D1"]
        self.K2, self.D2 = calib["K2"], calib["D2"]
        self.R1, self.R2 = calib["R1"], calib["R2"]
        self.P1, self.P2 = calib["P1"], calib["P2"]
        self.Q, self.T = calib["Q"], calib["T"]

        img_size_arr = calib["image_size"]
        self.image_size = (int(img_size_arr[0]), int(img_size_arr[1]))

        self.mapLx, self.mapLy = cv2.initUndistortRectifyMap(
            self.K1, self.D1, self.R1, self.P1, self.image_size, cv2.CV_16SC2
        )
        self.mapRx, self.mapRy = cv2.initUndistortRectifyMap(
            self.K2, self.D2, self.R2, self.P2, self.image_size, cv2.CV_16SC2
        )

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
            P1=8 * block_size * block_size,
            P2=32 * block_size * block_size,
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=32,
            preFilterCap=63,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

    def rectify_pair(self, left: np.ndarray, right: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        tw, th = self.image_size
        if (left.shape[1], left.shape[0]) != (tw, th):
            left = cv2.resize(left, (tw, th))
        if (right.shape[1], right.shape[0]) != (tw, th):
            right = cv2.resize(right, (tw, th))
        return (
            cv2.remap(left, self.mapLx, self.mapLy, cv2.INTER_LINEAR),
            cv2.remap(right, self.mapRx, self.mapRy, cv2.INTER_LINEAR),
        )

    def compute_depth_map(
        self, left_rect: np.ndarray, right_rect: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        gray_l = cv2.cvtColor(left_rect, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(right_rect, cv2.COLOR_BGR2GRAY)

        if self.sgbm_scale < 0.99:
            sw = max(64, int(round(gray_l.shape[1] * self.sgbm_scale)))
            sh = max(64, int(round(gray_l.shape[0] * self.sgbm_scale)))
            gl_in = cv2.resize(gray_l, (sw, sh), interpolation=cv2.INTER_AREA)
            gr_in = cv2.resize(gray_r, (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            gl_in, gr_in = gray_l, gray_r

        disp_raw = self.sgbm.compute(gl_in, gr_in).astype(np.float32) / 16.0
        if self.sgbm_scale < 0.99:
            disp_full = cv2.resize(
                disp_raw / self.sgbm_scale,
                (left_rect.shape[1], left_rect.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        else:
            disp_full = disp_raw

        points_3d = cv2.reprojectImageTo3D(disp_full, self.Q)
        z_map = points_3d[:, :, 2]

        valid_disp = disp_full > max(1.0, float(config.MIN_DISPARITY) + 0.5)
        if np.any(valid_disp) and float(np.median(z_map[valid_disp])) < 0:
            z_map = -z_map

        valid_mask = (
            valid_disp
            & np.isfinite(z_map)
            & (z_map >= float(config.MIN_DEPTH_CM))
            & (z_map <= float(config.MAX_DEPTH_CM))
        )
        depth_map_cm = np.where(valid_mask, z_map, np.nan).astype(np.float32)

        disp_norm = np.clip(disp_full / max(16.0, float(config.NUM_DISPARITIES)), 0.0, 1.0)
        disp_vis = cv2.applyColorMap((disp_norm * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
        disp_vis[~valid_disp] = (20, 20, 20)
        return depth_map_cm, disp_vis

    def measure_stereo_box(
        self, bbox: Tuple[int, int, int, int], depth_map_cm: np.ndarray
    ) -> MeasurementResult:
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

        bh, bw = y2 - y1, x2 - x1
        cy1, cy2 = int(bh * 0.2), max(int(bh * 0.2) + 1, int(bh * 0.8))
        cx1, cx2 = int(bw * 0.2), max(int(bw * 0.2) + 1, int(bw * 0.8))
        center_valid = roi_z[cy1:cy2, cx1:cx2]
        center_valid = center_valid[np.isfinite(center_valid)]
        all_valid = roi_z[valid]

        seed_pool = center_valid if center_valid.size >= 20 else all_valid
        z_fg_seed = float(np.percentile(seed_pool, 30))
        tol_cm = max(18.0, 0.18 * z_fg_seed)
        fg_mask = valid & (np.abs(roi_z - z_fg_seed) <= tol_cm)
        fg_vals = roi_z[fg_mask]
        if fg_vals.size < 20:
            fg_vals = all_valid
            fg_mask = valid

        jarak_cm = float(np.median(fg_vals))
        ys, xs = np.where(fg_mask)
        if xs.size >= 30:
            fg_w = float(np.percentile(xs, 97) - np.percentile(xs, 3))
            fg_h = float(np.percentile(ys, 97) - np.percentile(ys, 3))
            w_px = fg_w if fg_w >= 0.45 * bw else float(bw)
            h_px = fg_h if fg_h >= 0.45 * bh else float(bh)
        else:
            w_px, h_px = float(bw), float(bh)

        lebar_cm = (w_px * jarak_cm) / self.fx_rect
        tinggi_cm = (h_px * jarak_cm) / self.fy_rect
        panjang_cm = float(max(0.5, np.percentile(fg_vals, 90) - np.percentile(fg_vals, 10)))

        return MeasurementResult(jarak_cm, tinggi_cm, lebar_cm, panjang_cm, valid_ratio, "3D Stereo")

    def measure_single_camera(
        self,
        bbox: Tuple[int, int, int, int],
        is_person: bool,
        person_mono_depth_cm: Optional[float] = None,
    ) -> MeasurementResult:
        x1, y1, x2, y2 = [float(v) for v in bbox]
        w_px = max(2.0, x2 - x1)
        h_px = max(2.0, y2 - y1)

        if is_person:
            ref_h = float(config.KNOWN_PERSON_HEIGHT_CM)
            jarak_cm = (ref_h * self.fy_mono) / h_px
            return MeasurementResult(
                jarak_cm, ref_h, (w_px * jarak_cm) / self.fx_mono, None, note="Ref Tinggi"
            )

        if config.KNOWN_OBJECT_WIDTH_CM is not None:
            ref_w = float(config.KNOWN_OBJECT_WIDTH_CM)
            jarak_cm = (ref_w * self.fx_mono) / w_px
            return MeasurementResult(
                jarak_cm, (h_px * jarak_cm) / self.fy_mono, ref_w, None, note="Ref Lebar"
            )

        if person_mono_depth_cm is not None and np.isfinite(person_mono_depth_cm):
            jarak_cm = float(person_mono_depth_cm)
            return MeasurementResult(
                jarak_cm,
                (h_px * jarak_cm) / self.fy_mono,
                (w_px * jarak_cm) / self.fx_mono,
                None,
                note="Asumsi Z=Orang",
            )

        return MeasurementResult(None, None, None, None, note="Perlu Ref")


def _create_cv_tracker():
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
    raise RuntimeError("Tracker OpenCV tidak tersedia.")


def select_targets_single_window(
    frame_or_video: np.ndarray | Path,
    initial_person: Optional[Tuple[int, int, int, int]] = None,
    initial_object: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[int, Optional[Tuple[int, int, int, int]], Optional[Tuple[int, int, int, int]]]:
    """
    Seleksi efisien dalam 1 jendela:
    - Jika input adalah file video, menyediakan slider Frame untuk lompat cepat ke frame terbaik.
    - Drag mouse pertama langsung mengisi kotak ORANG (hijau), drag kedua mengisi kotak OBJEK (kuning).
    - Tekan [P] ulang orang, [O] ulang objek, [R] ulang semua, [ENTER]/[SPACE] mulai, [Q] batal.
    """
    is_video = isinstance(frame_or_video, (str, Path))
    cap = cv2.VideoCapture(str(frame_or_video)) if is_video else None
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap is not None else 1
    total_frames = max(1, total_frames)

    state = {
        "frame_idx": 0,
        "base_frame": None if is_video else frame_or_video.copy(),
        "person": initial_person,
        "object": initial_object,
        "active": "person" if initial_person is None else "object",
        "drawing": False,
        "pt0": (0, 0),
        "pt1": (0, 0),
    }

    def load_frame(idx: int) -> None:
        if cap is None:
            return
        idx = max(0, min(total_frames - 1, idx))
        state["frame_idx"] = idx
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, stacked = cap.read()
        if ret and stacked is not None:
            mid = stacked.shape[1] // 2
            state["base_frame"] = stacked[:, :mid].copy()

    if is_video:
        load_frame(0)

    win = "Pilih Frame & Target (1 Jendela)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    if is_video and total_frames > 1:
        cv2.createTrackbar("Frame", win, 0, total_frames - 1, lambda v: load_frame(v))

    def on_mouse(event, x, y, flags, param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            state["drawing"] = True
            state["pt0"] = (x, y)
            state["pt1"] = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and state["drawing"]:
            state["pt1"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and state["drawing"]:
            state["drawing"] = False
            x1, y1 = min(state["pt0"][0], x), min(state["pt0"][1], y)
            x2, y2 = max(state["pt0"][0], x), max(state["pt0"][1], y)
            if (x2 - x1) >= 12 and (y2 - y1) >= 12:
                if state["active"] == "person":
                    state["person"] = (x1, y1, x2, y2)
                    if state["object"] is None:
                        state["active"] = "object"
                else:
                    state["object"] = (x1, y1, x2, y2)

    cv2.setMouseCallback(win, on_mouse)

    try:
        while True:
            base = state["base_frame"]
            if base is None:
                return -1, None, None
            vis = base.copy()

            if state["person"] is not None:
                px1, py1, px2, py2 = state["person"]
                cv2.rectangle(vis, (px1, py1), (px2, py2), (0, 255, 170), 2)
                cv2.putText(vis, "ORANG", (px1, max(22, py1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 170), 2)

            if state["object"] is not None:
                ox1, oy1, ox2, oy2 = state["object"]
                cv2.rectangle(vis, (ox1, oy1), (ox2, oy2), (0, 190, 255), 2)
                cv2.putText(vis, "OBJEK", (ox1, max(22, oy1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 190, 255), 2)

            if state["drawing"]:
                col = (0, 255, 170) if state["active"] == "person" else (0, 190, 255)
                cv2.rectangle(vis, state["pt0"], state["pt1"], col, 2)

            if state["person"] is None:
                step_msg = "Drag kotak ORANG lalu lepas mouse"
            elif state["object"] is None:
                step_msg = "Drag kotak 1 OBJEK lalu lepas mouse"
            else:
                step_msg = "SIAP! Tekan ENTER/SPACE untuk mulai | [P] Ulang Orang  [O] Ulang Objek"

            cv2.rectangle(vis, (0, 0), (vis.shape[1], 36), (15, 22, 34), -1)
            cv2.putText(vis, step_msg, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow(win, vis)
            key = cv2.waitKey(20) & 0xFF
            if key == ord("q"):
                return -1, None, None
            if key == ord("p"):
                state["person"] = None
                state["active"] = "person"
            elif key == ord("o"):
                state["object"] = None
                state["active"] = "object"
            elif key == ord("r"):
                state["person"] = None
                state["object"] = None
                state["active"] = "person"
            elif key in (13, ord(" ")):
                if state["person"] is not None and state["object"] is not None:
                    return state["frame_idx"], state["person"], state["object"]
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyWindow(win)


class ObjectTrackerManager:
    def __init__(self, mode: Optional[str] = None) -> None:
        use_mode = mode if mode is not None else config.DETECTION_MODE
        self.yolo_model = None
        self.backend = "manual"
        if use_mode == "auto":
            try:
                from ultralytics import YOLO  # type: ignore

                self.yolo_model = YOLO(config.YOLO_MODEL_NAME)
                self.backend = "yolo"
                print(f"[INFO] Detektor: YOLOv8 ({config.YOLO_MODEL_NAME})")
            except Exception:
                self.backend = "manual"

        self.person_tracker = None
        self.object_tracker = None
        self.person_bbox: Optional[Tuple[int, int, int, int]] = None
        self.object_bbox: Optional[Tuple[int, int, int, int]] = None
        self.object_label: str = "Objek Pilihan"
        self.yolo_candidates: List[Tuple[Tuple[int, int, int, int], str, float]] = []
        self.selected_obj_index: int = 0
        self.locked_object_class: Optional[str] = None

    def set_manual_box(
        self, frame: np.ndarray, target: str, bbox: Tuple[int, int, int, int]
    ) -> None:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        tracker = _create_cv_tracker()
        tracker.init(frame, (x1, y1, max(10, x2 - x1), max(10, y2 - y1)))
        if target == "person":
            self.person_tracker = tracker
            self.person_bbox = (x1, y1, x2, y2)
        else:
            self.object_tracker = tracker
            self.object_bbox = (x1, y1, x2, y2)
            self.object_label = "Objek Pilihan"

    def cycle_yolo_object(self) -> None:
        if not self.yolo_candidates:
            return
        self.selected_obj_index = (self.selected_obj_index + 1) % len(self.yolo_candidates)
        _, label, _ = self.yolo_candidates[self.selected_obj_index]
        self.locked_object_class = label

    def pick_yolo_object_at_point(self, px: int, py: int) -> None:
        for idx, (bbox, label, _) in enumerate(self.yolo_candidates):
            if bbox[0] <= px <= bbox[2] and bbox[1] <= py <= bbox[3]:
                self.selected_obj_index = idx
                self.locked_object_class = label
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
            self.person_bbox = (
                (int(box[0]), int(box[1]), int(box[0] + box[2]), int(box[1] + box[3])) if ok else None
            )
        if self.object_tracker is not None:
            ok, box = self.object_tracker.update(frame)
            self.object_bbox = (
                (int(box[0]), int(box[1]), int(box[0] + box[2]), int(box[1] + box[3])) if ok else None
            )
        return self.person_bbox, self.object_bbox, self.object_label

    def _update_yolo(
        self, frame: np.ndarray
    ) -> Tuple[Optional[Tuple[int, int, int, int]], Optional[Tuple[int, int, int, int]], str]:
        results = self.yolo_model.predict(frame, conf=config.YOLO_CONFIDENCE, verbose=False)
        best_person, best_area = None, -1.0
        candidates: List[Tuple[Tuple[int, int, int, int], str, float]] = []

        if results and results[0].boxes is not None:
            names = results[0].names
            for b in results[0].boxes:
                label = str(names.get(int(b.cls[0].item()), "obj"))
                conf = float(b.conf[0].item())
                x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
                area = float(max(1, (x2 - x1) * (y2 - y1)))
                if label == "person":
                    if area > best_area:
                        best_area, best_person = area, (x1, y1, x2, y2)
                else:
                    candidates.append(((x1, y1, x2, y2), label, conf))

        self.person_bbox = best_person
        self.yolo_candidates = candidates
        chosen_bbox, chosen_label = None, self.locked_object_class or "Objek Pilihan"

        if candidates:
            if self.locked_object_class is not None:
                matched = [c for c in candidates if c[1] == self.locked_object_class]
                if matched:
                    chosen_bbox, chosen_label, _ = max(matched, key=lambda c: c[2])
            if chosen_bbox is None:
                idx = min(self.selected_obj_index, len(candidates) - 1)
                chosen_bbox, chosen_label, _ = candidates[idx]
                self.locked_object_class = self.locked_object_class or chosen_label
        elif self.object_tracker is not None:
            ok, box = self.object_tracker.update(frame)
            if ok:
                chosen_bbox = (int(box[0]), int(box[1]), int(box[0] + box[2]), int(box[1] + box[3]))

        self.object_bbox = chosen_bbox
        self.object_label = chosen_label
        return self.person_bbox, self.object_bbox, self.object_label


def _fmt_cm(val: Optional[float], unit: str = "cm") -> str:
    return f"{val:.1f} {unit}" if (val is not None and np.isfinite(val)) else "N/A"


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
        f"J:{_fmt_cm(res.jarak_cm)} | T:{_fmt_cm(res.tinggi_cm)}",
        f"L:{_fmt_cm(res.lebar_cm)} | P:{_fmt_cm(res.panjang_cm)}",
    ]
    bw, bh = 215, 46
    lx = max(4, min(canvas.shape[1] - bw - 4, x1))
    # Tempatkan label di bawah kotak (atau di dalam bagian bawah kotak bila mepet bawah layar)
    bottom_limit = canvas.shape[0] - 28
    if y2 + bh + 4 <= bottom_limit:
        ly_top = y2 + 2
    else:
        ly_top = max(4, min(bottom_limit - bh, y2 - bh - 2))
    cv2.rectangle(canvas, (lx, ly_top), (lx + bw, ly_top + bh), (15, 20, 30), -1)
    cv2.rectangle(canvas, (lx, ly_top), (lx + bw, ly_top + bh), color, 1)
    for i, text in enumerate(lines):
        cv2.putText(
            canvas, text, (lx + 6, ly_top + 14 + i * 14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255) if i > 0 else color,
            1, cv2.LINE_AA,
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
    cam_view = left_rect.copy()

    if yolo_candidates:
        for cbbox, clabel, _ in yolo_candidates:
            if cbbox != object_bbox:
                cv2.rectangle(cam_view, (cbbox[0], cbbox[1]), (cbbox[2], cbbox[3]), (120, 120, 120), 1)
                cv2.putText(cam_view, clabel, (cbbox[0], max(14, cbbox[1] - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.36, (180, 180, 180), 1, cv2.LINE_AA)

    _draw_target_box(cam_view, person_bbox, "INDIVIDU", person_stereo, (0, 255, 170))
    _draw_target_box(cam_view, object_bbox, f"OBJEK: {object_label[:14]}", object_stereo, (0, 190, 255))

    # Bar REC & FPS diperkecil dan dipindah ke bagian bawah frame kamera
    h, w = cam_view.shape[:2]
    bar_h = 24
    cv2.rectangle(cam_view, (0, h - bar_h), (w, h), (12, 16, 24), -1)
    rec_text = "REC" if is_recording else "PRV"
    rec_color = (0, 60, 255) if is_recording else (170, 170, 170)
    cv2.circle(cam_view, (12, h - bar_h // 2), 4, rec_color, -1)
    sg_txt = f"{fps_single:.0f}" if fps_single < 9999 else "9999+"
    cv2.putText(
        cam_view,
        f"{rec_text} | FPS:{fps_total:4.1f} (St:{fps_stereo:4.1f} | Sg:{sg_txt}) | [P/O] Target [R] Rec [Q] Keluar",
        (22, h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (235, 240, 245), 1, cv2.LINE_AA,
    )

    panel_w = 345
    panel = np.full((h, panel_w, 3), (18, 22, 32), dtype=np.uint8)

    def put(y: int, text: str, col=(235, 240, 245), scale=0.40, thick=1) -> None:
        cv2.putText(panel, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick, cv2.LINE_AA)

    def diff_str(a: Optional[float], b: Optional[float]) -> str:
        return f"{((b - a) / a) * 100.0:+.1f}%" if (a and b is not None) else "N/A"

    put(22, "STEREO vs SINGLE KAMERA", (0, 230, 255), 0.46, 1)
    cv2.line(panel, (10, 30), (panel_w - 10, 30), (60, 75, 95), 1)

    put(48, "1. INDIVIDU", (0, 255, 170), 0.42, 1)
    put(64, "Metrik   | Stereo    | Single    | Selisih", (160, 175, 195), 0.36, 1)
    for idx, (name, sv, mv) in enumerate([
        ("Jarak", person_stereo.jarak_cm, person_single.jarak_cm),
        ("Tinggi", person_stereo.tinggi_cm, person_single.tinggi_cm),
        ("Lebar", person_stereo.lebar_cm, person_single.lebar_cm),
        ("Panjang", person_stereo.panjang_cm, person_single.panjang_cm),
    ]):
        put(81 + idx * 17, f"{name:<8} | {_fmt_cm(sv):<9} | {_fmt_cm(mv):<9} | {diff_str(sv, mv)}", (235, 240, 245), 0.36)

    cv2.line(panel, (10, 144), (panel_w - 10, 144), (50, 62, 80), 1)
    put(162, f"2. OBJEK ({object_label[:18]})", (0, 190, 255), 0.42, 1)
    put(178, "Metrik   | Stereo    | Single    | Selisih", (160, 175, 195), 0.36, 1)
    for idx, (name, sv, mv) in enumerate([
        ("Jarak", object_stereo.jarak_cm, object_single.jarak_cm),
        ("Tinggi", object_stereo.tinggi_cm, object_single.tinggi_cm),
        ("Lebar", object_stereo.lebar_cm, object_single.lebar_cm),
        ("Panjang", object_stereo.panjang_cm, object_single.panjang_cm),
    ]):
        put(195 + idx * 17, f"{name:<8} | {_fmt_cm(sv):<9} | {_fmt_cm(mv):<9} | {diff_str(sv, mv)}", (235, 240, 245), 0.36)

    if object_single.note:
        put(266, f"Single: {object_single.note}", (180, 190, 210), 0.35)

    thumb_y = 282
    avail_h = h - thumb_y - 12
    if avail_h >= 80:
        put(thumb_y, "PETA KEDALAMAN (DISPARITY)", (190, 205, 220), 0.37, 1)
        tw = panel_w - 20
        th = min(avail_h - 6, int(tw * disp_vis.shape[0] / max(1, disp_vis.shape[1])))
        panel[thumb_y + 6 : thumb_y + 6 + th, 10 : 10 + tw] = cv2.resize(disp_vis, (tw, th))

    return np.hstack([cam_view, panel])


class AutoForegroundDetector:
    def __init__(self) -> None:
        self.bg_blur: Optional[np.ndarray] = None

    def set_background(self, frames_bgr: List[np.ndarray]) -> None:
        if not frames_bgr:
            return
        self.bg_blur = np.mean(
            [cv2.GaussianBlur(f, (9, 9), 0).astype(np.float32) for f in frames_bgr], axis=0
        ).astype(np.uint8)

    def detect(
        self, frame_bgr: np.ndarray, depth_map_cm: Optional[np.ndarray] = None
    ) -> Tuple[Optional[Tuple[int, int, int, int]], Optional[Tuple[int, int, int, int]]]:
        if self.bg_blur is None:
            return None, None
        _ = depth_map_cm
        diff = cv2.absdiff(cv2.GaussianBlur(frame_bgr, (9, 9), 0), self.bg_blur)
        fg_mask = (np.max(diff, axis=2) > 28).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        fg_mask = cv2.dilate(fg_mask, kernel, iterations=1)

        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h_img, w_img = frame_bgr.shape[:2]
        min_area = 0.0035 * float(w_img * h_img)
        boxes = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw >= 16 and bh >= 16:
                boxes.append((area, (x, y, x + bw, y + bh)))

        boxes.sort(key=lambda item: item[0], reverse=True)
        if not boxes:
            return None, None
        return boxes[0][1], (boxes[1][1] if len(boxes) >= 2 else None)


class FPSMeter:
    def __init__(self, window: int = 15) -> None:
        self.timestamps: deque[float] = deque(maxlen=window)

    def tick(self) -> float:
        now = time.perf_counter()
        self.timestamps.append(now)
        if len(self.timestamps) < 2:
            return 0.0
        elapsed = self.timestamps[-1] - self.timestamps[0]
        return ((len(self.timestamps) - 1) / elapsed) if elapsed > 0 else 0.0
