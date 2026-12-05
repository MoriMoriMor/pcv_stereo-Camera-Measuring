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
    select_targets_single_window,
)


def _apply_ema(ema: EMAFilter, prefix: str, res: MeasurementResult) -> MeasurementResult:
    return MeasurementResult(
        jarak_cm=ema.update(f"{prefix}_jarak", res.jarak_cm),
        tinggi_cm=ema.update(f"{prefix}_tinggi", res.tinggi_cm),
        lebar_cm=ema.update(f"{prefix}_lebar", res.lebar_cm),
        panjang_cm=ema.update(f"{prefix}_panjang", res.panjang_cm),
        valid_ratio=res.valid_ratio,
        note=res.note,
    )


def _estimate_writer_fps(reader: StereoCameraReader, engine: DepthAndMeasurementEngine) -> float:
    if reader.is_video_file:
        return reader.get_source_fps()
    t0, count = time.perf_counter(), 0
    for _ in range(6):
        ok, left, right = reader.read()
        if not ok or left is None or right is None:
            continue
        lr, rr = engine.rectify_pair(left, right)
        engine.compute_depth_map(lr, rr)
        count += 1
    dt = time.perf_counter() - t0
    return float(np.clip(count / dt, 8.0, 30.0)) if (count >= 2 and dt > 0) else float(config.TARGET_RECORD_FPS)


def _choose_mode(reader: StereoCameraReader, engine: DepthAndMeasurementEngine) -> str:
    win = "Pengukuran Stereo vs Single Kamera"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    try:
        while True:
            ok, left, right = reader.read()
            if not ok or left is None or right is None:
                cv2.waitKey(10)
                continue
            lr, _ = engine.rectify_pair(left, right)
            vis = lr.copy()
            cv2.rectangle(vis, (14, 14), (vis.shape[1] - 14, 155), (15, 20, 32), -1)
            for i, (txt, col) in enumerate([
                ("[SPACE / 1] Rekam dulu (5s countdown) -> Pilih di 1 jendela", (0, 255, 170)),
                ("[2] Live Auto-Deteksi (kosongkan frame 3s -> masuk + 1 objek)", (0, 190, 255)),
                ("[3] Live Manual (langsung drag kotak di layar)", (235, 240, 245)),
                ("[Q] Keluar", (175, 180, 195)),
            ]):
                cv2.putText(vis, txt, (26, 46 + i * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1 if i > 0 else 2, cv2.LINE_AA)
            cv2.imshow(win, vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord(" "), ord("1")):
                return "record_first"
            if key == ord("2"):
                return "live_auto"
            if key == ord("3"):
                return "live_manual"
            if key == ord("q"):
                return "quit"
    finally:
        cv2.destroyWindow(win)


def _record_raw_with_countdown(
    reader: StereoCameraReader, engine: DepthAndMeasurementEngine, countdown_sec: int = 5
) -> Tuple[Optional[Path], float]:
    win = "Rekam Video Stereo"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    t_cd = time.perf_counter()
    try:
        while True:
            ok, left, right = reader.read()
            if not ok or left is None or right is None:
                continue
            lr, _ = engine.rectify_pair(left, right)
            rem = countdown_sec - (time.perf_counter() - t_cd)
            if rem <= 0:
                break
            vis = lr.copy()
            h, w = vis.shape[:2]
            cv2.putText(vis, str(int(np.ceil(rem))), (w // 2 - 40, h // 2 + 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 4.0, (0, 220, 255), 8, cv2.LINE_AA)
            cv2.imshow(win, vis)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                return None, float(config.TARGET_RECORD_FPS)

        raw_path = config.OUTPUT_DIR / f"raw_stereo_{datetime.now().strftime('%Y%m%d_%H%M%S')}.avi"
        w_eye, h_eye = engine.image_size
        writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"MJPG"), 15.0, (w_eye * 2, h_eye))
        t_rec0, n_frames = time.perf_counter(), 0

        while True:
            ok, left, right = reader.read()
            if not ok or left is None or right is None:
                continue
            lr, rr = engine.rectify_pair(left, right)
            writer.write(np.hstack([lr, rr]))
            n_frames += 1

            vis = lr.copy()
            cv2.rectangle(vis, (0, 0), (vis.shape[1], 38), (20, 20, 40), -1)
            cv2.circle(vis, (18, 19), 6, (0, 40, 255), -1)
            cv2.putText(
                vis, f"MEREKAM ({time.perf_counter() - t_rec0:.1f}s) | Tekan [SPACE]/[Q] saat selesai",
                (32, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA,
            )
            cv2.imshow(win, vis)
            if (cv2.waitKey(1) & 0xFF) in (ord(" "), ord("q")):
                break

        writer.release()
        actual_fps = float(np.clip(n_frames / max(0.5, time.perf_counter() - t_rec0), 8.0, 30.0))
        return raw_path, actual_fps
    finally:
        cv2.destroyWindow(win)


def _capture_live_background(
    reader: StereoCameraReader, engine: DepthAndMeasurementEngine, prep_sec: int = 3
) -> Optional[AutoForegroundDetector]:
    win = "Latar Belakang (Auto)"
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
            cv2.putText(vis, f"Kosongkan frame ({int(np.ceil(rem))}s)...", (14, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow(win, vis)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                return None

        bg_frames = []
        for _ in range(15):
            ok, left, right = reader.read()
            if ok and left is not None and right is not None:
                lr, _ = engine.rectify_pair(left, right)
                bg_frames.append(lr)
        det = AutoForegroundDetector()
        det.set_background(bg_frames)
        return det
    finally:
        cv2.destroyWindow(win)


def main() -> None:
    config.load_camera_profile_overrides()
    calib = load_stereo_calibration(config.CALIB_FILE)
    engine = DepthAndMeasurementEngine(calib)
    tracker_mgr = ObjectTrackerManager(config.DETECTION_MODE)
    reader = StereoCameraReader()

    if not reader.open():
        print("[ERROR] Gagal membuka kamera/video.")
        return

    raw_video_reader: Optional[cv2.VideoCapture] = None
    auto_fg_detector: Optional[AutoForegroundDetector] = None
    writer_fps = float(config.TARGET_RECORD_FPS)

    try:
        if reader.is_video_file:
            op_mode = "video_file"
            writer_fps = reader.get_source_fps()
        else:
            op_mode = _choose_mode(reader, engine)
            if op_mode == "quit":
                return

        if op_mode == "record_first":
            raw_path, actual_fps = _record_raw_with_countdown(reader, engine, countdown_sec=5)
            reader.release()
            if raw_path is None:
                return
            start_idx, p_box, o_box = select_targets_single_window(raw_path)
            if start_idx < 0 or p_box is None or o_box is None:
                return
            raw_video_reader = cv2.VideoCapture(str(raw_path))
            raw_video_reader.set(cv2.CAP_PROP_POS_FRAMES, start_idx)
            ret_s, stacked0 = raw_video_reader.read()
            if not ret_s or stacked0 is None:
                return
            lr0 = stacked0[:, : stacked0.shape[1] // 2].copy()
            if tracker_mgr.backend == "manual":
                tracker_mgr.set_manual_box(lr0, "person", p_box)
                tracker_mgr.set_manual_box(lr0, "object", o_box)
            raw_video_reader.set(cv2.CAP_PROP_POS_FRAMES, start_idx)
            writer_fps = actual_fps

        elif op_mode == "video_file":
            ok0, l0, r0 = reader.read()
            if not ok0 or l0 is None or r0 is None:
                return
            lr0, _ = engine.rectify_pair(l0, r0)
            if tracker_mgr.backend == "manual":
                _, p_box, o_box = select_targets_single_window(lr0)
                if p_box is None or o_box is None:
                    return
                tracker_mgr.set_manual_box(lr0, "person", p_box)
                tracker_mgr.set_manual_box(lr0, "object", o_box)

        elif op_mode == "live_auto":
            auto_fg_detector = _capture_live_background(reader, engine, prep_sec=3)
            if auto_fg_detector is None:
                return
            writer_fps = _estimate_writer_fps(reader, engine)

        elif op_mode == "live_manual":
            lr0 = None
            for _ in range(10):
                ok, l0, r0 = reader.read()
                if ok and l0 is not None and r0 is not None:
                    lr0, _ = engine.rectify_pair(l0, r0)
                    break
            if lr0 is None:
                return
            if tracker_mgr.backend == "manual":
                _, p_box, o_box = select_targets_single_window(lr0)
                if p_box is None or o_box is None:
                    return
                tracker_mgr.set_manual_box(lr0, "person", p_box)
                tracker_mgr.set_manual_box(lr0, "object", o_box)
            writer_fps = _estimate_writer_fps(reader, engine)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        video_out_path = config.OUTPUT_DIR / f"hasil_pengukuran_{timestamp}.mp4"
        csv_out_path = config.OUTPUT_DIR / f"perbandingan_stereo_vs_single_{timestamp}.csv"

        video_writer: Optional[cv2.VideoWriter] = None
        is_recording = bool(config.AUTO_RECORD_OUTPUT)
        ema = EMAFilter(alpha=config.EMA_ALPHA)
        fps_total_meter = FPSMeter(15)

        win_name = "Hasil Pengukuran (Stereo vs Single)"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(
            win_name,
            lambda e, x, y, f, p: tracker_mgr.pick_yolo_object_at_point(x, y)
            if (e == cv2.EVENT_LBUTTONDOWN and tracker_mgr.backend == "yolo") else None,
        )

        records: List[Dict[str, object]] = []
        frame_idx = 0
        t_start = time.perf_counter()

        try:
            while True:
                if raw_video_reader is not None:
                    ret, stacked = raw_video_reader.read()
                    if not ret or stacked is None:
                        break
                    mid = stacked.shape[1] // 2
                    left_rect, right_rect = stacked[:, :mid].copy(), stacked[:, mid : mid * 2].copy()
                    already_rectified = True
                else:
                    ok, left, right = reader.read()
                    if not ok or left is None or right is None:
                        break
                    already_rectified = False

                frame_idx += 1

                t_s0 = time.perf_counter()
                if not already_rectified:
                    left_rect, right_rect = engine.rectify_pair(left, right)
                depth_map_cm, disp_vis = engine.compute_depth_map(left_rect, right_rect)

                if auto_fg_detector is not None and tracker_mgr.person_tracker is None and tracker_mgr.object_tracker is None:
                    person_bbox, object_bbox = auto_fg_detector.detect(left_rect, depth_map_cm)
                    object_label = "Objek Pilihan"
                else:
                    person_bbox, object_bbox, object_label = tracker_mgr.update(left_rect)

                person_stereo = _apply_ema(
                    ema, "p_st",
                    engine.measure_stereo_box(person_bbox, depth_map_cm) if person_bbox else MeasurementResult(None, None, None, None),
                )
                object_stereo = _apply_ema(
                    ema, "o_st",
                    engine.measure_stereo_box(object_bbox, depth_map_cm) if object_bbox else MeasurementResult(None, None, None, None),
                )
                dt_stereo = max(1e-5, time.perf_counter() - t_s0)

                t_m0 = time.perf_counter()
                person_single = _apply_ema(
                    ema, "p_sg",
                    engine.measure_single_camera(person_bbox, is_person=True) if person_bbox else MeasurementResult(None, None, None, None),
                )
                object_single = _apply_ema(
                    ema, "o_sg",
                    engine.measure_single_camera(object_bbox, is_person=False, person_mono_depth_cm=person_single.jarak_cm)
                    if object_bbox else MeasurementResult(None, None, None, None),
                )
                dt_single = max(1e-5, time.perf_counter() - t_m0)

                fps_total = fps_total_meter.tick()
                fps_stereo = ema.update("fps_st", 1.0 / dt_stereo) or (1.0 / dt_stereo)
                fps_single = ema.update("fps_sg", 1.0 / dt_single) or (1.0 / dt_single)

                hud = draw_measurement_hud(
                    left_rect, disp_vis, person_bbox, object_bbox, object_label,
                    person_stereo, person_single, object_stereo, object_single,
                    fps_total, fps_stereo, fps_single, is_recording,
                    tracker_mgr.yolo_candidates if tracker_mgr.backend == "yolo" else None,
                )

                if is_recording:
                    if video_writer is None:
                        video_writer = cv2.VideoWriter(
                            str(video_out_path), cv2.VideoWriter_fourcc(*"mp4v"), writer_fps, (hud.shape[1], hud.shape[0])
                        )
                    video_writer.write(hud)

                records.append({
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
                })

                cv2.imshow(win_name, hud)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key in (ord("p"), ord("o")):
                    ema.reset()
                    auto_fg_detector = None
                    _, p_box, o_box = select_targets_single_window(
                        left_rect,
                        None if key == ord("p") else person_bbox,
                        None if key == ord("o") else object_bbox,
                    )
                    if p_box is not None:
                        tracker_mgr.set_manual_box(left_rect, "person", p_box)
                    if o_box is not None:
                        tracker_mgr.set_manual_box(left_rect, "object", o_box)
                elif key == ord("n") and tracker_mgr.backend == "yolo":
                    ema.reset("o_")
                    tracker_mgr.cycle_yolo_object()
                elif key == ord("r"):
                    is_recording = not is_recording
        finally:
            if video_writer is not None:
                video_writer.release()
            cv2.destroyAllWindows()

        if records:
            with open(csv_out_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
                writer.writeheader()
                writer.writerows(records)
            print(f"[SUKSES] CSV: {csv_out_path}")
        if video_writer is not None:
            print(f"[SUKSES] Video: {video_out_path}")
        _print_summary(records)
    finally:
        reader.release()
        if raw_video_reader is not None:
            raw_video_reader.release()
        cv2.destroyAllWindows()


def _round_opt(val: Optional[float]) -> str:
    return f"{val:.2f}" if (val is not None and np.isfinite(val)) else ""


def _mean_col(records: List[Dict[str, object]], col: str) -> Optional[float]:
    vals = [float(r[col]) for r in records if r.get(col) not in ("", None)]
    return float(np.mean(vals)) if vals else None


def _print_summary(records: List[Dict[str, object]]) -> None:
    if not records:
        return
    print(f"\n[RINGKASAN] Frame: {len(records)} | FPS Total: {_mean_col(records, 'fps_total') or 0:.1f} | Stereo: {_mean_col(records, 'fps_stereo') or 0:.1f} | Single: {_mean_col(records, 'fps_single') or 0:.1f}")
    for title, prefix in [("INDIVIDU", "p"), ("OBJEK", "o")]:
        parts = []
        for metric in ("jarak_cm", "tinggi_cm", "lebar_cm", "panjang_cm"):
            sv = _mean_col(records, f"{prefix}_stereo_{metric}")
            mv = _mean_col(records, f"{prefix}_single_{metric}") if metric != "panjang_cm" else None
            parts.append(f"{metric[:-3]}={sv:.1f}/{mv:.1f}" if (sv is not None and mv is not None) else f"{metric[:-3]}={sv:.1f}/N/A" if sv is not None else f"{metric[:-3]}=N/A")
        print(f"  {title:<8} (Stereo/Single cm): " + ", ".join(parts))


if __name__ == "__main__":
    main()
