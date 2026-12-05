"""
Langkah 0B: Kalibrasi Stereo Kamera dengan Papan Catur (1 kotak = 2.5 cm).
Mengajari program matriks intrinsik tiap kamera (K1, D1, K2, D2) serta
posisi relatif stereo (R, T, R1, R2, P1, P2, Q) untuk menghitung jarak & ukuran 3D.
"""

from __future__ import annotations

import time
from typing import List, Tuple

import cv2
import numpy as np

import config
from stereo_utils import StereoCameraReader, detect_chessboard_corners


def calibrate_from_image_pairs(
    left_images: List[np.ndarray],
    right_images: List[np.ndarray],
    board_size: Tuple[int, int],
    square_size_cm: float,
) -> dict:
    """Melakukan kalibrasi monocular (K1, K2) lalu stereoCalibrate & stereoRectify."""
    objp = np.zeros((board_size[0] * board_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0 : board_size[0], 0 : board_size[1]].T.reshape(-1, 2)
    objp *= float(square_size_cm)

    objpoints: List[np.ndarray] = []
    imgpoints_l: List[np.ndarray] = []
    imgpoints_r: List[np.ndarray] = []
    image_size = (left_images[0].shape[1], left_images[0].shape[0])

    for idx, (img_l, img_r) in enumerate(zip(left_images, right_images), start=1):
        gray_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)
        ok_l, corners_l = detect_chessboard_corners(gray_l, board_size)
        ok_r, corners_r = detect_chessboard_corners(gray_r, board_size)
        if ok_l and ok_r and corners_l is not None and corners_r is not None:
            # Pastikan urutan corner Kiri & Kanan searah (mencegah flip 180 derajat pada papan simetris)
            v_l = (corners_l[-1] - corners_l[0]).reshape(-1)
            v_r = (corners_r[-1] - corners_r[0]).reshape(-1)
            if float(np.dot(v_l, v_r)) < 0.0:
                corners_r = corners_r[::-1].copy()
            objpoints.append(objp)
            imgpoints_l.append(corners_l)
            imgpoints_r.append(corners_r)
        else:
            print(f"[SKIP] Pasangan #{idx} gagal dideteksi di kedua lensa.")

    if len(objpoints) < 8:
        raise RuntimeError(
            f"Pasangan kalibrasi valid hanya {len(objpoints)} (minimal 8, disarankan 15-20)."
        )

    print(f"\n[INFO] Memproses kalibrasi dari {len(objpoints)} pasangan valid...")
    rms_l, K1, D1, _, _ = cv2.calibrateCamera(objpoints, imgpoints_l, image_size, None, None)
    rms_r, K2, D2, _, _ = cv2.calibrateCamera(objpoints, imgpoints_r, image_size, None, None)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    rms_stereo, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        objpoints,
        imgpoints_l,
        imgpoints_r,
        K1,
        D1,
        K2,
        D2,
        image_size,
        criteria=criteria,
        flags=cv2.CALIB_FIX_INTRINSIC,
    )

    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K1, D1, K2, D2, image_size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=-1
    )

    baseline_cm = float(np.linalg.norm(T))
    print("\n" + "=" * 60)
    print("HASIL KALIBRASI STEREO KAMERA")
    print("=" * 60)
    print(f"Ukuran kotak papan catur : {square_size_cm:.2f} cm")
    print(f"Inner corners papan      : {board_size}")
    print(f"Resolusi per kamera      : {image_size[0]} x {image_size[1]}")
    print(f"RMS Error Kamera Kiri    : {rms_l:.4f} px")
    print(f"RMS Error Kamera Kanan   : {rms_r:.4f} px")
    print(f"RMS Error Stereo         : {rms_stereo:.4f} px")
    print(f"Baseline antar lensa     : {baseline_cm:.2f} cm (Tx = {float(T[0, 0]):.2f} cm)")
    print(f"Focal length rektifikasi : fx={P1[0, 0]:.2f} px, fy={P1[1, 1]:.2f} px")

    if float(T[0, 0]) > 0:
        print(
            "[PERINGATAN] Nilai Tx positif! Kemungkinan posisi kamera Kiri & Kanan tertukar. "
            "Jika hasil depth nanti bermasalah, ubah SWAP_LEFT_RIGHT = True di config.py."
        )
    if rms_stereo <= 0.6:
        print("Kualitas Kalibrasi       : SANGAT BAIK")
    elif rms_stereo <= 1.2:
        print("Kualitas Kalibrasi       : BAIK")
    else:
        print("Kualitas Kalibrasi       : CUKUP/KURANG (disarankan ulangi dgn sudut papan lebih variatif)")

    return {
        "K1": K1,
        "D1": D1,
        "K2": K2,
        "D2": D2,
        "R": R,
        "T": T,
        "E": E,
        "F": F,
        "R1": R1,
        "R2": R2,
        "P1": P1,
        "P2": P2,
        "Q": Q,
        "roi1": np.array(roi1, dtype=np.int32),
        "roi2": np.array(roi2, dtype=np.int32),
        "image_size": np.array(image_size, dtype=np.int32),
        "square_size_cm": np.array([square_size_cm], dtype=np.float32),
        "rms_stereo": np.array([rms_stereo], dtype=np.float32),
    }


def save_rectification_preview(
    img_l: np.ndarray, img_r: np.ndarray, calib: dict
) -> None:
    """Menyimpan gambar pembuktian rektifikasi dengan garis epipolar horizontal."""
    w, h = int(calib["image_size"][0]), int(calib["image_size"][1])
    mapLx, mapLy = cv2.initUndistortRectifyMap(
        calib["K1"], calib["D1"], calib["R1"], calib["P1"], (w, h), cv2.CV_16SC2
    )
    mapRx, mapRy = cv2.initUndistortRectifyMap(
        calib["K2"], calib["D2"], calib["R2"], calib["P2"], (w, h), cv2.CV_16SC2
    )
    rect_l = cv2.remap(img_l, mapLx, mapLy, cv2.INTER_LINEAR)
    rect_r = cv2.remap(img_r, mapRx, mapRy, cv2.INTER_LINEAR)
    pair = np.hstack([rect_l, rect_r])
    for y in range(30, pair.shape[0], 35):
        cv2.line(pair, (0, y), (pair.shape[1], y), (0, 255, 0), 1)
    out_path = config.OUTPUT_DIR / "verifikasi_rektifikasi.png"
    cv2.imwrite(str(out_path), pair)
    print(f"[INFO] Gambar verifikasi epipolar disimpan ke: {out_path}")


def main() -> None:
    config.load_camera_profile_overrides()
    print("=" * 60)
    print("KALIBRASI STEREO KAMERA (PAPAN CATUR 2.5 CM)")
    print("=" * 60)
    print(f"Mode kamera     : {config.CAMERA_MODE}")
    print(f"Inner corners   : {config.CHESSBOARD_SIZE}")
    print(f"Ukuran kotak    : {config.SQUARE_SIZE_CM} cm")
    print(f"Target pasangan : {config.TARGET_CALIB_IMAGES}")
    print("\nKontrol:")
    print("  [SPACE] Ambil 1 pasangan gambar secara manual")
    print("  [A]     Toggle mode AUTO-CAPTURE (ambil otomatis tiap 1.5 detik)")
    print("  [C]     Mulai proses kalibrasi sekarang (minimal 8 gambar)")
    print("  [Q]     Keluar\n")

    reader = StereoCameraReader()
    if not reader.open():
        print("[ERROR] Gagal membuka kamera stereo. Jalankan 00_cek_kamera_dan_papan.py dulu.")
        return

    # Hapus gambar kalibrasi lama di folder sesi baru hanya saat menyimpan gambar baru pertama
    left_list: List[np.ndarray] = []
    right_list: List[np.ndarray] = []
    auto_mode = False
    last_capture_t = 0.0

    try:
        while True:
            ok, left, right = reader.read()
            if not ok or left is None or right is None:
                continue

            gray_l = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
            gray_r = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
            ok_l, corners_l = detect_chessboard_corners(gray_l, config.CHESSBOARD_SIZE)
            ok_r, corners_r = detect_chessboard_corners(gray_r, config.CHESSBOARD_SIZE)
            both_ok = ok_l and ok_r

            vis_l = left.copy()
            vis_r = right.copy()
            if ok_l and corners_l is not None:
                cv2.drawChessboardCorners(vis_l, config.CHESSBOARD_SIZE, corners_l, True)
            if ok_r and corners_r is not None:
                cv2.drawChessboardCorners(vis_r, config.CHESSBOARD_SIZE, corners_r, True)

            now = time.perf_counter()
            should_auto = auto_mode and both_ok and (now - last_capture_t >= 1.5)

            preview = np.hstack([vis_l, vis_r])
            bar_color = (0, 140, 60) if both_ok else (30, 35, 50)
            cv2.rectangle(preview, (0, 0), (preview.shape[1], 38), bar_color, -1)
            cv2.putText(
                preview,
                (
                    f"Terkumpul: {len(left_list)}/{config.TARGET_CALIB_IMAGES} | "
                    f"Deteksi: {'SIAP (2 Lensa)' if both_ok else 'Gerakkan Papan'} | "
                    f"Auto: {'ON' if auto_mode else 'OFF'} | [SPACE] Ambil [A] Auto [C] Kalibrasi"
                ),
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow("Kalibrasi Stereo Kamera", preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("[INFO] Dibatalkan oleh pengguna.")
                return
            if key == ord("a"):
                auto_mode = not auto_mode
                print(f"[INFO] Auto-capture = {auto_mode}")

            if (key == ord(" ") and both_ok) or should_auto:
                idx = len(left_list) + 1
                left_list.append(left.copy())
                right_list.append(right.copy())
                cv2.imwrite(str(config.CALIB_IMG_DIR / f"left_{idx:02d}.png"), left)
                cv2.imwrite(str(config.CALIB_IMG_DIR / f"right_{idx:02d}.png"), right)
                last_capture_t = now
                print(f"[CAPTURE] Pasangan #{idx} tersimpan.")

                if len(left_list) >= config.TARGET_CALIB_IMAGES:
                    print("[INFO] Target pasangan gambar tercapai! Memulai kalibrasi...")
                    break

            if key == ord("c"):
                if len(left_list) >= 8:
                    break
                print(f"[PERINGATAN] Baru ada {len(left_list)} gambar (minimal 8 gambar).")
    finally:
        reader.release()
        cv2.destroyAllWindows()

    if len(left_list) < 8:
        return

    calib = calibrate_from_image_pairs(
        left_list, right_list, config.CHESSBOARD_SIZE, config.SQUARE_SIZE_CM
    )
    np.savez(str(config.CALIB_FILE), **calib)
    print(f"\n[SUKSES] Parameter kalibrasi tersimpan di: {config.CALIB_FILE}")
    save_rectification_preview(left_list[0], right_list[0], calib)


if __name__ == "__main__":
    main()
