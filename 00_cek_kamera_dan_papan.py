"""
Langkah 0A: Cek Kamera Stereo & Deteksi Ukuran Papan Catur Otomatis.
Jalankan skrip ini terlebih dahulu di Spyder untuk memastikan:
1. Mode kamera terbaca dengan benar (side_by_side vs dual_index).
2. Kamera Kiri & Kanan tidak tertukar.
3. Jumlah inner corners papan catur Anda terdeteksi otomatis.
"""

from __future__ import annotations

import json
import os
from typing import List, Tuple

import cv2
import numpy as np

import config
from stereo_utils import auto_detect_chessboard


def scan_available_cameras(max_idx: int = 4) -> List[Tuple[int, int, int]]:
    """Memindai index kamera USB yang aktif."""
    found: List[Tuple[int, int, int]] = []
    for idx in range(max_idx + 1):
        if os.name == "nt" and config.USE_DSHOW:
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                h, w = frame.shape[:2]
                found.append((idx, w, h))
        cap.release()
    return found


def main() -> None:
    print("=" * 60)
    print("CEK KAMERA STEREO & PAPAN CATUR (KOTAK = 2.5 CM)")
    print("=" * 60)

    cams = scan_available_cameras(4)
    if not cams:
        print("[ERROR] Tidak ada kamera USB yang terdeteksi! Periksa koneksi USB.")
        return

    print("Kamera terdeteksi:")
    for idx, w, h in cams:
        print(f"  - Index {idx}: resolusi default {w} x {h}")

    # Tentukan mode awal dari jumlah kamera atau resolusi lebar (aspek rasio >= 2.2)
    mode = config.CAMERA_MODE
    sbs_id = config.SIDE_BY_SIDE_CAM_ID
    left_id = config.LEFT_CAM_ID
    right_id = config.RIGHT_CAM_ID
    sbs_w, sbs_h = config.SIDE_BY_SIDE_WIDTH, config.SIDE_BY_SIDE_HEIGHT
    dual_w, dual_h = config.DUAL_WIDTH, config.DUAL_HEIGHT
    swap_lr = config.SWAP_LEFT_RIGHT

    if len(cams) == 1:
        mode = "side_by_side"
        sbs_id = cams[0][0]
        # Coba resolusi stereo umum (1280x480 atau 2560x720) jika default masih sempit
        if cams[0][1] / max(1, cams[0][2]) < 2.0:
            sbs_w, sbs_h = 1280, 480
        else:
            sbs_w, sbs_h = cams[0][1], cams[0][2]
    elif len(cams) >= 2 and mode == "side_by_side":
        # Cek apakah kamera 0 sendiri adalah side-by-side (aspek rasio >= 2.2)
        if cams[0][1] / max(1, cams[0][2]) >= 2.2:
            mode = "side_by_side"
            sbs_id = cams[0][0]
            sbs_w, sbs_h = cams[0][1], cams[0][2]
        else:
            print(
                "\n[INFO] Terdeteksi 2+ kamera. Jika kamera stereo Anda memiliki 2 ID USB,\n"
                "Anda dapat menekan tombol [M] di jendela preview untuk berganti ke mode 'dual_index'."
            )

    def open_caps():
        if mode == "side_by_side":
            c1 = cv2.VideoCapture(sbs_id, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
            c1.set(cv2.CAP_PROP_FRAME_WIDTH, sbs_w)
            c1.set(cv2.CAP_PROP_FRAME_HEIGHT, sbs_h)
            return c1, None
        c1 = cv2.VideoCapture(left_id, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
        c2 = cv2.VideoCapture(right_id, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
        c1.set(cv2.CAP_PROP_FRAME_WIDTH, dual_w)
        c1.set(cv2.CAP_PROP_FRAME_HEIGHT, dual_h)
        c2.set(cv2.CAP_PROP_FRAME_WIDTH, dual_w)
        c2.set(cv2.CAP_PROP_FRAME_HEIGHT, dual_h)
        return c1, c2

    cap1, cap2 = open_caps()
    detected_board = config.CHESSBOARD_SIZE

    print("\nKontrol di jendela preview:")
    print("  - Arahkan papan catur ke kamera untuk auto-deteksi ukuran inner corners.")
    print("  - [M] Ganti mode (side_by_side <-> dual_index)")
    print("  - [X] Tukar posisi Kamera Kiri <-> Kanan")
    print("  - [S] Simpan profil kamera & papan catur lalu keluar")
    print("  - [Q] Keluar tanpa menyimpan\n")

    try:
        while True:
            if mode == "side_by_side":
                ret, frame = cap1.read()
                if not ret or frame is None:
                    continue
                mid = frame.shape[1] // 2
                left, right = frame[:, :mid].copy(), frame[:, mid : mid * 2].copy()
            else:
                ret1, left = cap1.read()
                ret2, right = cap2.read() if cap2 is not None else (False, None)
                if not ret1 or not ret2 or left is None or right is None:
                    continue
                if left.shape[:2] != right.shape[:2]:
                    right = cv2.resize(right, (left.shape[1], left.shape[0]))

            if swap_lr:
                left, right = right, left

            gray_l = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
            board, corners = auto_detect_chessboard(gray_l)
            vis_l = left.copy()
            vis_r = right.copy()
            if board is not None and corners is not None:
                detected_board = board
                cv2.drawChessboardCorners(vis_l, board, corners, True)

            cv2.putText(vis_l, f"KIRI ({vis_l.shape[1]}x{vis_l.shape[0]})", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 170), 2)
            cv2.putText(vis_r, f"KANAN ({vis_r.shape[1]}x{vis_r.shape[0]})", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 190, 255), 2)

            combined = np.hstack([vis_l, vis_r])
            status = (
                f"Mode: {mode} | Swap: {swap_lr} | Papan catur terdeteksi: {detected_board} | "
                "[M] Mode  [X] Swap  [S] Simpan  [Q] Keluar"
            )
            cv2.rectangle(combined, (0, combined.shape[0] - 34), (combined.shape[1], combined.shape[0]), (15, 20, 30), -1)
            cv2.putText(combined, status, (10, combined.shape[0] - 11),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow("Cek Kamera Stereo & Papan Catur", combined)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("x"):
                swap_lr = not swap_lr
                print(f"[INFO] SWAP_LEFT_RIGHT = {swap_lr}")
            if key == ord("m") and len(cams) >= 2:
                cap1.release()
                if cap2 is not None:
                    cap2.release()
                if mode == "side_by_side":
                    mode = "dual_index"
                    left_id, right_id = cams[0][0], cams[1][0]
                else:
                    mode = "side_by_side"
                    sbs_id = cams[0][0]
                cap1, cap2 = open_caps()
                print(f"[INFO] Mode diganti ke: {mode}")
            if key == ord("s"):
                profile = {
                    "camera_mode": mode,
                    "side_by_side_cam_id": sbs_id,
                    "side_by_side_width": sbs_w,
                    "side_by_side_height": sbs_h,
                    "left_cam_id": left_id,
                    "right_cam_id": right_id,
                    "dual_width": dual_w,
                    "dual_height": dual_h,
                    "swap_left_right": swap_lr,
                    "chessboard_size": [detected_board[0], detected_board[1]],
                }
                config.CAMERA_PROFILE_FILE.write_text(
                    json.dumps(profile, indent=2), encoding="utf-8"
                )
                print(f"\n[SUKSES] Profil tersimpan ke: {config.CAMERA_PROFILE_FILE}")
                print(json.dumps(profile, indent=2))
                break
    finally:
        cap1.release()
        if cap2 is not None:
            cap2.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
