"""
Langkah 1, 2, dan 3: Pengukuran Jarak, Tinggi, Lebar, Panjang (Stereo Kamera)
untuk Individu (Mahasiswa) + 1 Objek Pilihan, Menampilkan FPS,
serta Perbandingan dengan Single Kamera dan Merekam Video Hasil Akhir.

Mendukung 3 alur penggunaan (termasuk saat Anda sendiri & berdiri jauh dari laptop):
  [1] Rekam Video Stereo Dulu (Hitung Mundur 5 detik) -> Pilih Kotak di Laptop -> Proses
  [2] Live Auto-Deteksi Foreground (Tanpa Mouse! Kosongkan frame 3 detik -> masuk bersama 1 objek)
  [3] Live Manual (Pilih kotak langsung dengan mouse)
"""

from __future__ import annotations

import csv
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

import config
from stereo_utils import (
    AutoForegroundDetector,
    DepthAndMeasurementEngine,
    EMAFilter,
    FPSMeter,
    MeasurementResult,
    ObjectTrackerManager,
    StereoCameraReader,
    draw_measurement_hud,
    load_stereo_calibration,
)


def _apply_ema(
    ema: EMAFilter, prefix: str, res: MeasurementResult
) -> MeasurementResult:
    return MeasurementResult(
        jarak_cm=ema.update(f"{prefix}_jarak", res.jarak_cm),
        tinggi_cm=ema.update(f"{prefix}_tinggi", res.tinggi_cm),
        lebar_cm=ema.update(f"{prefix}_lebar", res.lebar_cm),
        panjang_cm=ema.update(f"{prefix}_panjang", res.panjang_cm),
        valid_ratio=res.valid_ratio,
        note=res.note,
    )


def _estimate_writer_fps(
    reader: StereoCameraReader, engine: DepthAndMeasurementEngine
) -> float:
    """Mengukur FPS aktual singkat agar kecepatan putar video rekaman sesuai real-time."""
    if reader.is_video_file:
        return reader.get_source_fps()
    t0 = time.perf_counter()
    count = 0
    for _ in range(6):
        ok, left, right = reader.read()
        if not ok or left is None or right is None:
            continue
        lr, rr = engine.rectify_pair(left, right)
        engine.compute_depth_map(lr, rr)
        count += 1
    dt = time.perf_counter() - t0
    if count >= 2 and dt > 0:
        return float(np.clip(count / dt, 8.0, 30.0))
    return float(config.TARGET_RECORD_FPS)


def _choose_operation_mode(reader: StereoCameraReader, engine: DepthAndMeasurementEngine) -> str:
    """Menampilkan menu pemilihan mode langsung di jendela OpenCV."""
    win = "Pilih Mode Pengukuran"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    try:
        while True:
            ok, left, right = reader.read()
            if not ok or left is None or right is None:
                cv2.waitKey(10)
                continue
            lr, _ = engine.rectify_pair(left, right)
            vis = lr.copy()
            h, w = vis.shape[:2]
            overlay = vis.copy()
            cv2.rectangle(overlay, (16, 16), (w - 16, min(h - 16, 250)), (15, 20, 32), -1)
            vis = cv2.addWeighted(overlay, 0.82, vis, 0.18, 0)

            lines = [
                ("PILIH MODE PENGUKURAN (Tekan 1 / 2 / 3 di keyboard):", (0, 230, 255), 0.58, 2),
                ("[1] REKAM DULU (Countdown 5s) -> Pilih Kotak di Laptop -> Proses", (0, 255, 170), 0.48, 2),
                ("    (Direkomendasikan jika Anda sendiri & jauh dari laptop!)", (200, 215, 230), 0.43, 1),
                ("[2] LIVE AUTO-DETEKSI (Tanpa Mouse, kosongkan frame 3 detik)", (0, 190, 255), 0.48, 2),
                ("    (Anda + 1 objek terpisah masuk frame, otomatis terdeteksi)", (200, 215, 230), 0.43, 1),
                ("[3] LIVE MANUAL (Langsung drag kotak dengan mouse sekarang)", (240, 240, 240), 0.48, 1),
                ("[Q] Keluar", (180, 180, 195), 0.45, 1),
            ]
            for i, (txt, col, sc, th) in enumerate(lines):
                cv2.putText(vis, txt, (28, 48 + i * 28), cv2.FONT_HERSHEY_SIMPLEX, sc, col, th, cv2.LINE_AA)

            cv2.imshow(win, vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("1"):
                return "record_first"
            if key == ord("2"):
                return "live_auto"
            if key == ord("3"):
                return "live_manual"
            if key == ord("q"):
                return "quit"
    finally:
        cv2.destroyWindow(win)


def _record_raw_stereo_with_countdown(
    reader: StereoCameraReader, engine: DepthAndMeasurementEngine, countdown_sec: int = 5
) -> Tuple[Optional[Path], float]:
    """
    Hitung mundur agar user sempat berjalan ke depan kamera bersama objeknya,
    lalu merekam pasangan frame ter-rektifikasi (Kiri|Kanan) sampai user menekan SPACE/Q.
    """
    win = "Rekam Video Stereo Mentah"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    t_start_cd = time.perf_counter()

    try:
        while True:
            ok, left, right = reader.read()
            if not ok or left is None or right is None:
                continue
            lr, _ = engine.rectify_pair(left, right)
            rem = countdown_sec - (time.perf_counter() - t_start_cd)
            if rem <= 0:
                break
            vis = lr.copy()
            h, w = vis.shape[:2]
            sec_int = int(np.ceil(rem))
            cv2.rectangle(vis, (0, 0), (w, 46), (20, 30, 50), -1)
            cv2.putText(
                vis,
                "BERSIAP! Berdiri di depan kamera bersama 1 objek...",
                (14, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                vis,
                str(sec_int),
                (w // 2 - 40, h // 2 + 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                4.2,
                (0, 220, 255),
                8,
                cv2.LINE_AA,
            )
            cv2.imshow(win, vis)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                return None, float(config.TARGET_RECORD_FPS)

        raw_path = config.OUTPUT_DIR / f"raw_stereo_{datetime.now().strftime('%Y%m%d_%H%M%S')}.avi"
        est_fps = 15.0
        w_eye, h_eye = engine.image_size
        writer = cv2.VideoWriter(
            str(raw_path), cv2.VideoWriter_fourcc(*"MJPG"), est_fps, (w_eye * 2, h_eye)
        )
        t_rec0 = time.perf_counter()
        n_frames = 0

        print("\n[REKAM] Perekaman video mentah dimulai! Silakan berpose bersama 1 objek.")
        print("[REKAM] Setelah selesai, kembali ke laptop lalu tekan [SPACE] atau [Q] untuk berhenti.\n")

        while True:
            ok, left, right = reader.read()
            if not ok or left is None or right is None:
                continue
            lr, rr = engine.rectify_pair(left, right)
            writer.write(np.hstack([lr, rr]))
            n_frames += 1

            elapsed = time.perf_counter() - t_rec0
            vis = lr.copy()
            cv2.rectangle(vis, (0, 0), (vis.shape[1], 44), (20, 20, 40), -1)
            cv2.circle(vis, (20, 22), 7, (0, 40, 255), -1)
            cv2.putText(
                vis,
                f"MEREKAM MENTAH ({elapsed:.1f}s) | Kembali ke laptop & tekan [SPACE]/[Q] saat selesai",
                (36, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow(win, vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord(" "), ord("q")):
                break

        writer.release()
        total_dt = max(0.5, time.perf_counter() - t_rec0)
        actual_fps = float(np.clip(n_frames / total_dt, 8.0, 30.0))
        print(f"[INFO] Rekaman mentah tersimpan: {raw_path} ({n_frames} frame, {actual_fps:.1f} FPS)")
        return raw_path, actual_fps
    finally:
        cv2.destroyWindow(win)


def _capture_live_background(
    reader: StereoCameraReader, engine: DepthAndMeasurementEngine, prep_sec: int = 3
) -> Optional[AutoForegroundDetector]:
    """Hitung mundur agar user keluar frame sejenak, lalu rekam latar belakang statis."""
    win = "Kalibrasi Latar Belakang (Mode Auto)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    t0 = time.perf_counter()

    try:
        while True:
            ok, left, right = reader.read()
            if not ok or left is None or right is None:
                continue
            lr, _ = engine.rectify_pair(left, right)
            rem = prep_sec - (time.perf_counter() - t0)
            if rem <= 0:
                break
            vis = lr.copy()
            h, w = vis.shape[:2]
            cv2.rectangle(vis, (0, 0), (w, 46), (20, 30, 50), -1)
            cv2.putText(
                vis,
                f"KOSONGKAN FRAME DULU ({int(np.ceil(rem))}s)... Jangan ada orang/objek bergerak",
                (14, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(win, vis)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                return None

        bg_frames: List[np.ndarray] = []
        for _ in range(15):
            ok, left, right = reader.read()
            if ok and left is not None and right is not None:
                lr, _ = engine.rectify_pair(left, right)
                bg_frames.append(lr)
                vis = lr.copy()
                cv2.putText(
                    vis,
                    "MENGAMBIL LATAR BELAKANG...",
                    (14, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 170),
                    2,
                )
                cv2.imshow(win, vis)
                cv2.waitKey(1)

        detector = AutoForegroundDetector()
        detector.set_background(bg_frames)
        print("[INFO] Latar belakang terekam! Silakan masuk ke frame bersama 1 objek terpisah.")
        return detector
    finally:
        cv2.destroyWindow(win)


def _pick_start_frame_from_video(video_path: Path) -> Tuple[int, Optional[np.ndarray]]:
    """Memilih frame awal yang pas di video rekaman sebelum menggambar kotak Individu & Objek."""
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    idx = 0
    win = "Pilih Frame Awal (Saat Anda & Objek Sudah Siap)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    try:
        while True:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret or frame is None:
                return 0, None
            mid = frame.shape[1] // 2
            left_rect = frame[:, :mid].copy()

            vis = left_rect.copy()
            cv2.rectangle(vis, (0, 0), (vis.shape[1], 44), (15, 23, 42), -1)
            cv2.putText(
                vis,
                f"Frame {idx + 1}/{total} | [D/F] Maju  [A/B] Mundur  [SPACE/ENTER] Pilih Frame Ini",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow(win, vis)
            key = cv2.waitKey(0) & 0xFF
            if key in (ord(" "), 13):
                return idx, left_rect
            if key == ord("d"):
                idx = min(total - 1, idx + 5)
            elif key == ord("f"):
                idx = min(total - 1, idx + 1)
            elif key == ord("a"):
                idx = max(0, idx - 5)
            elif key == ord("b"):
                idx = max(0, idx - 1)
            elif key == ord("q"):
                return -1, None
    finally:
        cap.release()
        cv2.destroyWindow(win)


def main() -> None:
    config.load_camera_profile_overrides()
    print("=" * 66)
    print("PENGUKURAN 3D STEREO KAMERA vs SINGLE KAMERA + FPS")
    print("=" * 66)

    calib = load_stereo_calibration(config.CALIB_FILE)
    engine = DepthAndMeasurementEngine(calib)
    tracker_mgr = ObjectTrackerManager(config.DETECTION_MODE)
    reader = StereoCameraReader()

    if not reader.open():
        print("[ERROR] Gagal membuka kamera/video sumber.")
        return

    print(f"Baseline Stereo  : {engine.baseline_cm:.2f} cm")
    print(f"Resolusi / Lensa : {engine.image_size[0]} x {engine.image_size[1]}")
    print(f"Ref Tinggi Orang : {config.KNOWN_PERSON_HEIGHT_CM:.1f} cm (untuk Single Kamera)")

    raw_video_reader: Optional[cv2.VideoCapture] = None
    auto_fg_detector: Optional[AutoForegroundDetector] = None
    is_offline_recorded = False
    writer_fps = float(config.TARGET_RECORD_FPS)

    try:
        if reader.is_video_file:
            op_mode = "video_file"
            writer_fps = reader.get_source_fps()
        else:
            op_mode = _choose_operation_mode(reader, engine)
            if op_mode == "quit":
                return

        if op_mode == "record_first":
            raw_path, actual_fps = _record_raw_stereo_with_countdown(reader, engine, countdown_sec=5)
            reader.release()
            if raw_path is None:
                return
            start_idx, start_left = _pick_start_frame_from_video(raw_path)
            if start_idx < 0 or start_left is None:
                return
            if tracker_mgr.backend == "manual":
                print("\n[SELEKSI] 1. Drag kotak INDIVIDU (Mahasiswa), tekan ENTER/SPACE.")
                tracker_mgr.select_roi_interactive(start_left, "person")
                print("[SELEKSI] 2. Drag kotak 1 OBJEK PILIHAN, tekan ENTER/SPACE.")
                tracker_mgr.select_roi_interactive(start_left, "object")
            raw_video_reader = cv2.VideoCapture(str(raw_path))
            raw_video_reader.set(cv2.CAP_PROP_POS_FRAMES, start_idx)
            writer_fps = actual_fps
            is_offline_recorded = True

        elif op_mode == "video_file":
            # Ambil frame awal dari VIDEO_SOURCE untuk seleksi manual
            ok0, l0, r0 = reader.read()
            if not ok0 or l0 is None or r0 is None:
                print("[ERROR] Gagal membaca video input.")
                return
            lr0, _ = engine.rectify_pair(l0, r0)
            if tracker_mgr.backend == "manual":
                tracker_mgr.select_roi_interactive(lr0, "person")
                tracker_mgr.select_roi_interactive(lr0, "object")

        elif op_mode == "live_auto":
            auto_fg_detector = _capture_live_background(reader, engine, prep_sec=3)
            if auto_fg_detector is None:
                return
            writer_fps = _estimate_writer_fps(reader, engine)

        elif op_mode == "live_manual":
            left_rect0 = None
            for _ in range(10):
                ok, l0, r0 = reader.read()
                if ok and l0 is not None and r0 is not None:
                    left_rect0, _ = engine.rectify_pair(l0, r0)
                    break
            if left_rect0 is None:
                print("[ERROR] Tidak dapat membaca frame dari kamera.")
                return
            if tracker_mgr.backend == "manual":
                tracker_mgr.select_roi_interactive(left_rect0, "person")
                tracker_mgr.select_roi_interactive(left_rect0, "object")
            writer_fps = _estimate_writer_fps(reader, engine)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        video_out_path = config.OUTPUT_DIR / f"hasil_pengukuran_{timestamp}.mp4"
        csv_out_path = config.OUTPUT_DIR / f"perbandingan_stereo_vs_single_{timestamp}.csv"

        video_writer: Optional[cv2.VideoWriter] = None
        is_recording = bool(config.AUTO_RECORD_OUTPUT)
        ema = EMAFilter(alpha=config.EMA_ALPHA)
        fps_total_meter = FPSMeter(15)

        win_name = "Pengukuran Stereo vs Single Kamera"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

        def on_mouse(event, x, y, flags, param) -> None:
            if event == cv2.EVENT_LBUTTONDOWN and tracker_mgr.backend == "yolo":
                tracker_mgr.pick_yolo_object_at_point(x, y)

        cv2.setMouseCallback(win_name, on_mouse)

        print("\nKontrol selama pemrosesan:")
        print("  [P] Pilih ulang kotak INDIVIDU (Mahasiswa)")
        print("  [O] Pilih ulang kotak 1 OBJEK")
        print("  [N] Ganti 1 OBJEK kandidat lain (khusus mode YOLO)")
        print("  [R] Mulai / Jeda perekaman video hasil")
        print("  [Q] Selesai, simpan video & laporan CSV\n")

        records: List[Dict[str, object]] = []
        frame_idx = 0
        t_start = time.perf_counter()

        try:
            while True:
                if raw_video_reader is not None:
                    ret, stacked = raw_video_reader.read()
                    if not ret or stacked is None:
                        print("[INFO] Pemrosesan rekaman selesai.")
                        break
                    mid = stacked.shape[1] // 2
                    left_rect = stacked[:, :mid].copy()
                    right_rect = stacked[:, mid : mid * 2].copy()
                    already_rectified = True
                else:
                    ok, left, right = reader.read()
                    if not ok or left is None or right is None:
                        if reader.is_video_file:
                            print("[INFO] Video input selesai diproses.")
                        break
                    already_rectified = False

                frame_idx += 1

                # --- PIPELINE STEREO ---
                t_s0 = time.perf_counter()
                if not already_rectified:
                    left_rect, right_rect = engine.rectify_pair(left, right)
                depth_map_cm, disp_vis = engine.compute_depth_map(left_rect, right_rect)

                if auto_fg_detector is not None and tracker_mgr.person_tracker is None and tracker_mgr.object_tracker is None:
                    person_bbox, object_bbox = auto_fg_detector.detect(left_rect, depth_map_cm)
                    object_label = "Objek Pilihan"
                else:
                    person_bbox, object_bbox, object_label = tracker_mgr.update(left_rect)

                raw_p_stereo = (
                    engine.measure_stereo_box(person_bbox, depth_map_cm)
                    if person_bbox is not None
                    else MeasurementResult(None, None, None, None)
                )
                raw_o_stereo = (
                    engine.measure_stereo_box(object_bbox, depth_map_cm)
                    if object_bbox is not None
                    else MeasurementResult(None, None, None, None)
                )
                person_stereo = _apply_ema(ema, "p_st", raw_p_stereo)
                object_stereo = _apply_ema(ema, "o_st", raw_o_stereo)
                dt_stereo = max(1e-5, time.perf_counter() - t_s0)

                # --- PIPELINE SINGLE KAMERA (MONOCULAR) ---
                t_m0 = time.perf_counter()
                raw_p_single = (
                    engine.measure_single_camera(person_bbox, is_person=True)
                    if person_bbox is not None
                    else MeasurementResult(None, None, None, None)
                )
                person_single = _apply_ema(ema, "p_sg", raw_p_single)

                raw_o_single = (
                    engine.measure_single_camera(
                        object_bbox,
                        is_person=False,
                        person_mono_depth_cm=person_single.jarak_cm,
                    )
                    if object_bbox is not None
                    else MeasurementResult(None, None, None, None)
                )
                object_single = _apply_ema(ema, "o_sg", raw_o_single)
                dt_single = max(1e-5, time.perf_counter() - t_m0)

                fps_total = fps_total_meter.tick()
                fps_stereo = ema.update("fps_st", 1.0 / dt_stereo) or (1.0 / dt_stereo)
                fps_single = ema.update("fps_sg", 1.0 / dt_single) or (1.0 / dt_single)

                hud = draw_measurement_hud(
                    left_rect=left_rect,
                    disp_vis=disp_vis,
                    person_bbox=person_bbox,
                    object_bbox=object_bbox,
                    object_label=object_label,
                    person_stereo=person_stereo,
                    person_single=person_single,
                    object_stereo=object_stereo,
                    object_single=object_single,
                    fps_total=fps_total,
                    fps_stereo=fps_stereo,
                    fps_single=fps_single,
                    is_recording=is_recording,
                    yolo_candidates=tracker_mgr.yolo_candidates if tracker_mgr.backend == "yolo" else None,
                )

                if is_recording:
                    if video_writer is None:
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        video_writer = cv2.VideoWriter(
                            str(video_out_path),
                            fourcc,
                            writer_fps,
                            (hud.shape[1], hud.shape[0]),
                        )
                    video_writer.write(hud)

                records.append(
                    {
                        "frame": frame_idx,
                        "time_s": round(time.perf_counter() - t_start, 3),
                        "fps_total": round(fps_total, 2),
                        "fps_stereo": round(fps_stereo, 2),
                        "fps_single": round(fps_single, 2),
                        "object_label": object_label,
                        "p_stereo_jarak_cm": _round_opt(person_stereo.jarak_cm),
                        "p_stereo_tinggi_cm": _round_opt(person_stereo.tinggi_cm),
                        "p_stereo_lebar_cm": _round_opt(person_stereo.lebar_cm),
                        "p_stereo_panjang_cm": _round_opt(person_stereo.panjang_cm),
                        "p_single_jarak_cm": _round_opt(person_single.jarak_cm),
                        "p_single_tinggi_cm": _round_opt(person_single.tinggi_cm),
                        "p_single_lebar_cm": _round_opt(person_single.lebar_cm),
                        "o_stereo_jarak_cm": _round_opt(object_stereo.jarak_cm),
                        "o_stereo_tinggi_cm": _round_opt(object_stereo.tinggi_cm),
                        "o_stereo_lebar_cm": _round_opt(object_stereo.lebar_cm),
                        "o_stereo_panjang_cm": _round_opt(object_stereo.panjang_cm),
                        "o_single_jarak_cm": _round_opt(object_single.jarak_cm),
                        "o_single_tinggi_cm": _round_opt(object_single.tinggi_cm),
                        "o_single_lebar_cm": _round_opt(object_single.lebar_cm),
                    }
                )

                cv2.imshow(win_name, hud)
                wait_ms = 1 if not is_offline_recorded else 1
                key = cv2.waitKey(wait_ms) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("p"):
                    ema.reset("p_")
                    auto_fg_detector = None
                    tracker_mgr.select_roi_interactive(left_rect, "person")
                elif key == ord("o"):
                    ema.reset("o_")
                    auto_fg_detector = None
                    tracker_mgr.select_roi_interactive(left_rect, "object")
                elif key == ord("n") and tracker_mgr.backend == "yolo":
                    ema.reset("o_")
                    tracker_mgr.cycle_yolo_object()
                elif key == ord("r"):
                    is_recording = not is_recording
                    print(f"[INFO] Perekaman video = {'AKTIF' if is_recording else 'JEDA'}")
        finally:
            if video_writer is not None:
                video_writer.release()
            cv2.destroyAllWindows()

        if records:
            with open(csv_out_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
                writer.writeheader()
                writer.writerows(records)
            print(f"\n[SUKSES] Data perbandingan disimpan ke: {csv_out_path}")

        if video_writer is not None:
            print(f"[SUKSES] Video hasil akhir disimpan ke  : {video_out_path}")

        _print_summary(records)
    finally:
        reader.release()
        if raw_video_reader is not None:
            raw_video_reader.release()
        cv2.destroyAllWindows()


def _round_opt(val: Optional[float]) -> str:
    if val is None or not np.isfinite(val):
        return ""
    return f"{val:.2f}"


def _mean_col(records: List[Dict[str, object]], col: str) -> Optional[float]:
    vals = []
    for r in records:
        v = r.get(col, "")
        if v != "" and v is not None:
            vals.append(float(v))
    return float(np.mean(vals)) if vals else None


def _print_summary(records: List[Dict[str, object]]) -> None:
    if not records:
        return
    print("\n" + "=" * 66)
    print("RINGKASAN RATA-RATA PENGUKURAN (STEREO vs SINGLE KAMERA)")
    print("=" * 66)
    print(f"Total frame diproses : {len(records)}")
    print(f"Rata-rata FPS Total  : {_mean_col(records, 'fps_total') or 0:.1f} FPS")
    print(f"Rata-rata FPS Stereo : {_mean_col(records, 'fps_stereo') or 0:.1f} FPS")
    print(f"Rata-rata FPS Single : {_mean_col(records, 'fps_single') or 0:.1f} FPS")
    for title, prefix in [("INDIVIDU (MAHASISWA)", "p"), ("OBJEK PILIHAN", "o")]:
        print(f"\n-- {title} --")
        for metric in ("jarak_cm", "tinggi_cm", "lebar_cm", "panjang_cm"):
            sv = _mean_col(records, f"{prefix}_stereo_{metric}")
            mv = _mean_col(records, f"{prefix}_single_{metric}") if metric != "panjang_cm" else None
            s_str = f"{sv:.1f} cm" if sv is not None else "N/A"
            m_str = f"{mv:.1f} cm" if mv is not None else "N/A"
            print(f"  {metric.replace('_cm', '').capitalize():<10}: Stereo = {s_str:<10} | Single = {m_str}")


if __name__ == "__main__":
    main()
