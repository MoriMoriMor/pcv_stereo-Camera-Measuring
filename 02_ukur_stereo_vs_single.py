"""
Langkah 1, 2, dan 3: Pengukuran Jarak, Tinggi, Lebar, Panjang (Stereo Kamera)
untuk Individu (Mahasiswa) + 1 Objek Pilihan, Menampilkan FPS,
serta Perbandingan dengan Single Kamera dan Merekam Video Hasil Akhir.
"""

from __future__ import annotations

import csv
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

import config
from stereo_utils import (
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

    # Ambil frame awal untuk seleksi ROI jika mode manual
    left_rect0 = None
    for _ in range(10):
        ok, l0, r0 = reader.read()
        if ok and l0 is not None and r0 is not None:
            left_rect0, _ = engine.rectify_pair(l0, r0)
            break

    if left_rect0 is None:
        print("[ERROR] Tidak dapat membaca frame dari sumber stereo.")
        reader.release()
        return

    if tracker_mgr.backend == "manual":
        print("\n[PANDUAN SELEKSI AWAL]")
        print("1. Gambar kotak pada INDIVIDU (Mahasiswa), lalu tekan ENTER/SPACE.")
        tracker_mgr.select_roi_interactive(left_rect0, "person")
        print("2. Gambar kotak pada 1 OBJEK SELAIN ORANG, lalu tekan ENTER/SPACE.")
        tracker_mgr.select_roi_interactive(left_rect0, "object")

    writer_fps = _estimate_writer_fps(reader, engine)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_out_path = config.OUTPUT_DIR / f"hasil_pengukuran_{timestamp}.mp4"
    csv_out_path = config.OUTPUT_DIR / f"perbandingan_stereo_vs_single_{timestamp}.csv"

    video_writer: Optional[cv2.VideoWriter] = None
    is_recording = bool(config.AUTO_RECORD_OUTPUT)

    ema = EMAFilter(alpha=config.EMA_ALPHA)
    fps_total_meter = FPSMeter(15)
    fps_stereo_meter = FPSMeter(15)
    fps_single_meter = FPSMeter(15)

    win_name = "Pengukuran Stereo vs Single Kamera"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    def on_mouse(event, x, y, flags, param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and tracker_mgr.backend == "yolo":
            tracker_mgr.pick_yolo_object_at_point(x, y)

    cv2.setMouseCallback(win_name, on_mouse)

    print("\nKontrol selama berjalan:")
    print("  [P] Pilih ulang kotak INDIVIDU (Mahasiswa)")
    print("  [O] Pilih ulang kotak 1 OBJEK (manual drag)")
    print("  [N] Ganti 1 OBJEK kandidat lain (khusus mode YOLO)")
    print("  [R] Mulai / Jeda perekaman video")
    print("  [Q] Selesai, simpan video & laporan CSV\n")

    records: List[Dict[str, object]] = []
    frame_idx = 0
    t_start = time.perf_counter()

    try:
        while True:
            ok, left, right = reader.read()
            if not ok or left is None or right is None:
                if reader.is_video_file:
                    print("[INFO] Video input selesai diproses.")
                break

            frame_idx += 1

            # --- PIPELINE STEREO ---
            t_s0 = time.perf_counter()
            left_rect, right_rect = engine.rectify_pair(left, right)
            depth_map_cm, disp_vis = engine.compute_depth_map(left_rect, right_rect)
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
            fps_stereo_inst = 1.0 / dt_stereo
            fps_single_inst = 1.0 / dt_single
            # Haluskan tampilan FPS pipeline
            fps_stereo = ema.update("fps_st", fps_stereo_inst) or fps_stereo_inst
            fps_single = ema.update("fps_sg", fps_single_inst) or fps_single_inst
            _ = fps_stereo_meter, fps_single_meter  # disiapkan bila butuh window terpisah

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
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("p"):
                ema.reset("p_")
                tracker_mgr.select_roi_interactive(left_rect, "person")
            elif key == ord("o"):
                ema.reset("o_")
                tracker_mgr.select_roi_interactive(left_rect, "object")
            elif key == ord("n") and tracker_mgr.backend == "yolo":
                ema.reset("o_")
                tracker_mgr.cycle_yolo_object()
            elif key == ord("r"):
                is_recording = not is_recording
                print(f"[INFO] Perekaman video = {'AKTIF' if is_recording else 'JEDA'}")
    finally:
        reader.release()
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
