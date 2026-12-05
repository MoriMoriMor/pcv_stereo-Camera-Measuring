from __future__ import annotations

import time
from typing import List, Tuple

import cv2
import numpy as np

import config
from stereo_utils import StereoCameraReader, detect_chessboard_corners


def evaluate_calibration_quality(calib: dict) -> Tuple[bool, List[str]]:
    rms = float(calib["rms_stereo"][0])
    epi = float(calib["epipolar_err"][0])
    tx = float(calib["T"][0, 0])
    baseline = float(np.linalg.norm(calib["T"]))
    fx = float(calib["P1"][0, 0])

    issues: List[str] = []
    if rms > 1.2:
        issues.append(f"RMS tinggi ({rms:.2f} > 1.2 px)")
    if epi > 1.5:
        issues.append(f"Epipolar Y-err tinggi ({epi:.2f} > 1.5 px)")
    if tx >= 0:
        issues.append(f"Tx positif ({tx:.2f}) -> Kiri/Kanan tertukar")
    if baseline < 1.0 or fx < 100.0:
        issues.append("Baseline/focal length tidak wajar")
    return len(issues) == 0, issues


def calibrate_from_image_pairs(
    left_images: List[np.ndarray],
    right_images: List[np.ndarray],
    board_size: Tuple[int, int],
    square_size_cm: float,
) -> dict:
    objp = np.zeros((board_size[0] * board_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0 : board_size[0], 0 : board_size[1]].T.reshape(-1, 2)
    objp *= float(square_size_cm)

    objpoints: List[np.ndarray] = []
    imgpoints_l: List[np.ndarray] = []
    imgpoints_r: List[np.ndarray] = []
    image_size = (left_images[0].shape[1], left_images[0].shape[0])

    for img_l, img_r in zip(left_images, right_images):
        ok_l, cl = detect_chessboard_corners(cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY), board_size)
        ok_r, cr = detect_chessboard_corners(cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY), board_size)
        if ok_l and ok_r and cl is not None and cr is not None:
            # Pastikan urutan corner Kiri & Kanan searah
            if float(np.dot((cl[-1] - cl[0]).reshape(-1), (cr[-1] - cr[0]).reshape(-1))) < 0.0:
                cr = cr[::-1].copy()
            objpoints.append(objp)
            imgpoints_l.append(cl)
            imgpoints_r.append(cr)

    if len(objpoints) < 8:
        raise RuntimeError(f"Pasangan valid hanya {len(objpoints)} (minimal 8).")

    rms_l, K1, D1, _, _ = cv2.calibrateCamera(objpoints, imgpoints_l, image_size, None, None)
    rms_r, K2, D2, _, _ = cv2.calibrateCamera(objpoints, imgpoints_r, image_size, None, None)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    rms_stereo, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        objpoints, imgpoints_l, imgpoints_r, K1, D1, K2, D2, image_size,
        criteria=criteria, flags=cv2.CALIB_FIX_INTRINSIC,
    )
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K1, D1, K2, D2, image_size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=-1
    )

    epi_errs = []
    for cl, cr in zip(imgpoints_l, imgpoints_r):
        pl = cv2.undistortPoints(cl, K1, D1, R=R1, P=P1).reshape(-1, 2)
        pr = cv2.undistortPoints(cr, K2, D2, R=R2, P=P2).reshape(-1, 2)
        epi_errs.append(float(np.mean(np.abs(pl[:, 1] - pr[:, 1]))))
    epipolar_err = float(np.mean(epi_errs))

    calib = {
        "K1": K1, "D1": D1, "K2": K2, "D2": D2,
        "R": R, "T": T, "E": E, "F": F,
        "R1": R1, "R2": R2, "P1": P1, "P2": P2, "Q": Q,
        "roi1": np.array(roi1, dtype=np.int32),
        "roi2": np.array(roi2, dtype=np.int32),
        "image_size": np.array(image_size, dtype=np.int32),
        "square_size_cm": np.array([square_size_cm], dtype=np.float32),
        "rms_stereo": np.array([rms_stereo], dtype=np.float32),
        "epipolar_err": np.array([epipolar_err], dtype=np.float32),
    }

    calib_ok, issues = evaluate_calibration_quality(calib)
    calib["calib_valid"] = np.array([1 if calib_ok else 0], dtype=np.int32)
    baseline_cm = float(np.linalg.norm(T))

    print(
        f"\n[HASIL] Valid: {len(objpoints)} pasang | RMS Kiri/Kanan: {rms_l:.3f}/{rms_r:.3f} px | "
        f"RMS Stereo: {rms_stereo:.3f} px | Epipolar Y-Err: {epipolar_err:.3f} px | "
        f"Baseline: {baseline_cm:.2f} cm (Tx={float(T[0,0]):.2f})"
    )
    if calib_ok:
        print("[STATUS] KALIBRASI BERHASIL & VALID")
    else:
        print("[STATUS] KALIBRASI PERLU ULANG -> " + "; ".join(issues))
    return calib


def build_verification_image(img_l: np.ndarray, img_r: np.ndarray, calib: dict) -> np.ndarray:
    w, h = int(calib["image_size"][0]), int(calib["image_size"][1])
    mapLx, mapLy = cv2.initUndistortRectifyMap(
        calib["K1"], calib["D1"], calib["R1"], calib["P1"], (w, h), cv2.CV_16SC2
    )
    mapRx, mapRy = cv2.initUndistortRectifyMap(
        calib["K2"], calib["D2"], calib["R2"], calib["P2"], (w, h), cv2.CV_16SC2
    )
    pair = np.hstack([
        cv2.remap(img_l, mapLx, mapLy, cv2.INTER_LINEAR),
        cv2.remap(img_r, mapRx, mapRy, cv2.INTER_LINEAR),
    ])
    for y in range(44, pair.shape[0], 35):
        cv2.line(pair, (0, y), (pair.shape[1], y), (0, 255, 0), 1)

    calib_ok, issues = evaluate_calibration_quality(calib)
    rms = float(calib["rms_stereo"][0])
    epi = float(calib["epipolar_err"][0])
    base = float(np.linalg.norm(calib["T"]))

    bar_col = (0, 145, 55) if calib_ok else (0, 35, 195)
    status_txt = (
        f"KALIBRASI BERHASIL & VALID | RMS:{rms:.2f}px | EpiY:{epi:.2f}px | Baseline:{base:.1f}cm"
        if calib_ok
        else f"KALIBRASI PERLU ULANG: {'; '.join(issues)}"
    )
    cv2.rectangle(pair, (0, 0), (pair.shape[1], 40), bar_col, -1)
    cv2.putText(pair, status_txt, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)
    return pair


def main() -> None:
    config.load_camera_profile_overrides()
    reader = StereoCameraReader()
    if not reader.open():
        print("[ERROR] Gagal membuka kamera. Jalankan 00_cek_kamera_dan_papan.py dulu.")
        return

    left_list: List[np.ndarray] = []
    right_list: List[np.ndarray] = []
    auto_mode = False
    last_capture_t = 0.0

    try:
        while True:
            ok, left, right = reader.read()
            if not ok or left is None or right is None:
                continue

            ok_l, cl = detect_chessboard_corners(cv2.cvtColor(left, cv2.COLOR_BGR2GRAY), config.CHESSBOARD_SIZE)
            ok_r, cr = detect_chessboard_corners(cv2.cvtColor(right, cv2.COLOR_BGR2GRAY), config.CHESSBOARD_SIZE)
            both_ok = ok_l and ok_r

            vis_l, vis_r = left.copy(), right.copy()
            if ok_l and cl is not None:
                cv2.drawChessboardCorners(vis_l, config.CHESSBOARD_SIZE, cl, True)
            if ok_r and cr is not None:
                cv2.drawChessboardCorners(vis_r, config.CHESSBOARD_SIZE, cr, True)

            now = time.perf_counter()
            should_auto = auto_mode and both_ok and (now - last_capture_t >= 1.5)

            preview = np.hstack([vis_l, vis_r])
            cv2.rectangle(preview, (0, 0), (preview.shape[1], 36), (0, 140, 60) if both_ok else (30, 35, 50), -1)
            cv2.putText(
                preview,
                f"{len(left_list)}/{config.TARGET_CALIB_IMAGES} | {'SIAP' if both_ok else 'Arahkan papan'} | Auto:{'ON' if auto_mode else 'OFF'} | [SPACE]Ambil [A]Auto [C]Kalibrasi [Q]Keluar",
                (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA,
            )
            cv2.imshow("Kalibrasi Stereo", preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                return
            if key == ord("a"):
                auto_mode = not auto_mode
            if (key == ord(" ") and both_ok) or should_auto:
                idx = len(left_list) + 1
                left_list.append(left.copy())
                right_list.append(right.copy())
                cv2.imwrite(str(config.CALIB_IMG_DIR / f"left_{idx:02d}.png"), left)
                cv2.imwrite(str(config.CALIB_IMG_DIR / f"right_{idx:02d}.png"), right)
                last_capture_t = now
                print(f"[CAPTURE] {idx}/{config.TARGET_CALIB_IMAGES}")
                if len(left_list) >= config.TARGET_CALIB_IMAGES:
                    break
            if key == ord("c") and len(left_list) >= 8:
                break
    finally:
        reader.release()
        cv2.destroyAllWindows()

    if len(left_list) < 8:
        return

    calib = calibrate_from_image_pairs(
        left_list, right_list, config.CHESSBOARD_SIZE, config.SQUARE_SIZE_CM
    )
    np.savez(str(config.CALIB_FILE), **calib)

    verif_img = build_verification_image(left_list[0], right_list[0], calib)
    out_path = config.OUTPUT_DIR / "verifikasi_rektifikasi.png"
    cv2.imwrite(str(out_path), verif_img)
    print(f"[SUKSES] Disimpan: {config.CALIB_FILE} & {out_path}")

    cv2.imshow("Indikator Hasil Kalibrasi (Tekan tombol apa saja untuk tutup)", verif_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
