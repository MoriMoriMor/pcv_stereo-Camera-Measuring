"""
Pengujian otomatis end-to-end menggunakan pasangan kalibrasi papan catur sintetis
dan adegan stereo sintetis dengan ground-truth jarak & ukuran yang diketahui.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from stereo_utils import (
    AutoForegroundDetector,
    DepthAndMeasurementEngine,
    MeasurementResult,
    draw_measurement_hud,
)

# Import 01_kalibrasi_stereo dan 03_analisis_dan_grafik secara dinamis
spec_cal = importlib.util.spec_from_file_location("kalib", ROOT / "01_kalibrasi_stereo.py")
kalib_mod = importlib.util.module_from_spec(spec_cal)
assert spec_cal and spec_cal.loader
spec_cal.loader.exec_module(kalib_mod)

spec_ana = importlib.util.spec_from_file_location("analisis", ROOT / "03_analisis_dan_grafik.py")
ana_mod = importlib.util.module_from_spec(spec_ana)
assert spec_ana and spec_ana.loader
spec_ana.loader.exec_module(ana_mod)


def _make_chessboard_texture(cols_sq: int, rows_sq: int, px_per_sq: int = 40) -> np.ndarray:
    board = np.full((rows_sq * px_per_sq, cols_sq * px_per_sq, 3), 240, dtype=np.uint8)
    for r in range(rows_sq):
        for c in range(cols_sq):
            if (r + c) % 2 == 1:
                y0, y1 = r * px_per_sq, (r + 1) * px_per_sq
                x0, x1 = c * px_per_sq, (c + 1) * px_per_sq
                board[y0:y1, x0:x1] = (20, 20, 20)
    return board


def _render_synthetic_calib_pair(
    board_img: np.ndarray,
    board_size: tuple[int, int],
    square_cm: float,
    K: np.ndarray,
    baseline_cm: float,
    rvec: np.ndarray,
    tvec_left: np.ndarray,
    img_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    cols_sq = board_size[0] + 1
    rows_sq = board_size[1] + 1
    # Sudut tekstur papan dalam koordinat dunia (diperbesar 1 kotak border)
    total_w_cm = cols_sq * square_cm
    total_h_cm = rows_sq * square_cm
    world_quad = np.array(
        [
            [-square_cm, -square_cm, 0.0],
            [total_w_cm - square_cm, -square_cm, 0.0],
            [total_w_cm - square_cm, total_h_cm - square_cm, 0.0],
            [-square_cm, total_h_cm - square_cm, 0.0],
        ],
        dtype=np.float32,
    )
    src_quad = np.array(
        [
            [0, 0],
            [board_img.shape[1] - 1, 0],
            [board_img.shape[1] - 1, board_img.shape[0] - 1],
            [0, board_img.shape[0] - 1],
        ],
        dtype=np.float32,
    )

    R_mat, _ = cv2.Rodrigues(rvec)
    tvec_right = tvec_left + np.array([[-baseline_cm], [0.0], [0.0]], dtype=np.float32)

    out = []
    for tvec in (tvec_left, tvec_right):
        proj, _ = cv2.projectPoints(world_quad, rvec, tvec, K, np.zeros(5))
        dst_quad = proj.reshape(-1, 2).astype(np.float32)
        H, _ = cv2.findHomography(src_quad, dst_quad)
        canvas = np.full((img_size[1], img_size[0], 3), 180, dtype=np.uint8)
        warped = cv2.warpPerspective(board_img, H, img_size, borderValue=(180, 180, 180))
        mask = cv2.warpPerspective(
            np.full(board_img.shape[:2], 255, dtype=np.uint8), H, img_size
        )
        canvas[mask > 0] = warped[mask > 0]
        _ = R_mat
        out.append(canvas)
    return out[0], out[1]


def test_calibration_and_measurement() -> None:
    board_size = (7, 5)
    square_cm = 2.5
    img_size = (640, 480)
    baseline_cm = 10.0
    K_true = np.array([[550.0, 0.0, 320.0], [0.0, 550.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    tex = _make_chessboard_texture(board_size[0] + 1, board_size[1] + 1, 45)
    rng = np.random.default_rng(42)

    left_imgs, right_imgs = [], []
    for i in range(12):
        rvec = np.array(
            [
                rng.uniform(-0.32, 0.32),
                rng.uniform(-0.32, 0.32),
                rng.uniform(-0.20, 0.20),
            ],
            dtype=np.float32,
        )
        tvec = np.array(
            [
                [rng.uniform(-14.0, -4.0)],
                [rng.uniform(-10.0, -3.0)],
                [rng.uniform(42.0, 68.0)],
            ],
            dtype=np.float32,
        )
        l_img, r_img = _render_synthetic_calib_pair(
            tex, board_size, square_cm, K_true, baseline_cm, rvec, tvec, img_size
        )
        left_imgs.append(l_img)
        right_imgs.append(r_img)

    calib = kalib_mod.calibrate_from_image_pairs(left_imgs, right_imgs, board_size, square_cm)
    calib_ok, issues = kalib_mod.evaluate_calibration_quality(calib)
    est_baseline = float(np.linalg.norm(calib["T"]))
    rms = float(calib["rms_stereo"][0])
    epi = float(calib["epipolar_err"][0])
    print(f"[TEST] RMS={rms:.4f} px, EpiY={epi:.4f} px, Baseline={est_baseline:.2f} cm, Valid={calib_ok}")
    assert calib_ok, f"Kalibrasi tidak valid: {issues}"
    assert rms < 1.0 and abs(est_baseline - baseline_cm) < 0.8
    verif = kalib_mod.build_verification_image(left_imgs[0], right_imgs[0], calib)
    assert verif.shape[0] == 480 and verif.shape[1] == 1280

    # Uji DepthAndMeasurementEngine dengan adegan bertekstur sintetis
    engine = DepthAndMeasurementEngine(calib)
    rng2 = np.random.default_rng(7)
    bg = rng2.integers(30, 80, (480, 640, 3), dtype=np.uint8)
    # Buat tekstur acak agar SGBM punya fitur kuat
    left_scene = bg.copy()
    right_scene = np.roll(bg, -int(round(550.0 * baseline_cm / 400.0)), axis=1)

    # Orang sintetis di Z = 200 cm -> disp = fx * B / Z = 550 * 10 / 200 = 27.5 px
    p_disp = int(round(K_true[0, 0] * baseline_cm / 200.0))
    p_tex = rng2.integers(90, 230, (360, 120, 3), dtype=np.uint8)
    px1, py1, px2, py2 = 120, 60, 240, 420
    left_scene[py1:py2, px1:px2] = p_tex
    right_scene[py1:py2, px1 - p_disp : px2 - p_disp] = p_tex

    # Objek sintetis di Z = 100 cm -> disp = 550 * 10 / 100 = 55 px
    o_disp = int(round(K_true[0, 0] * baseline_cm / 100.0))
    o_tex = rng2.integers(120, 255, (140, 90, 3), dtype=np.uint8)
    ox1, oy1, ox2, oy2 = 420, 200, 510, 340
    left_scene[oy1:oy2, ox1:ox2] = o_tex
    right_scene[oy1:oy2, ox1 - o_disp : ox2 - o_disp] = o_tex

    lr, rr = engine.rectify_pair(left_scene, right_scene)
    depth_map, disp_vis = engine.compute_depth_map(lr, rr)

    p_st = engine.measure_stereo_box((px1, py1, px2, py2), depth_map)
    o_st = engine.measure_stereo_box((ox1, oy1, ox2, oy2), depth_map)
    p_sg = engine.measure_single_camera((px1, py1, px2, py2), is_person=True)
    o_sg = engine.measure_single_camera((ox1, oy1, ox2, oy2), is_person=False, person_mono_depth_cm=p_sg.jarak_cm)

    print(f"[TEST] Person Stereo: {p_st}")
    print(f"[TEST] Object Stereo: {o_st}")
    print(f"[TEST] Object Single: {o_sg}")

    assert p_st.jarak_cm is not None and abs(p_st.jarak_cm - 200.0) < 20.0
    assert o_st.jarak_cm is not None and abs(o_st.jarak_cm - 100.0) < 15.0

    hud = draw_measurement_hud(
        lr,
        disp_vis,
        (px1, py1, px2, py2),
        (ox1, oy1, ox2, oy2),
        "Botol",
        p_st,
        p_sg,
        o_st,
        o_sg,
        18.5,
        19.2,
        120.0,
        True,
    )
    assert hud.shape[0] == 480 and hud.shape[1] == 640 + 345

    # Uji pembuatan grafik PNG dari baris sampel
    sample_rows = [
        {
            "fps_total": "18.5",
            "fps_stereo": "19.2",
            "fps_single": "120.0",
            "p_stereo_jarak_cm": f"{p_st.jarak_cm:.1f}",
            "p_stereo_tinggi_cm": f"{p_st.tinggi_cm:.1f}",
            "p_stereo_lebar_cm": f"{p_st.lebar_cm:.1f}",
            "p_stereo_panjang_cm": f"{p_st.panjang_cm:.1f}",
            "p_single_jarak_cm": f"{p_sg.jarak_cm:.1f}",
            "p_single_tinggi_cm": f"{p_sg.tinggi_cm:.1f}",
            "p_single_lebar_cm": f"{p_sg.lebar_cm:.1f}",
            "o_stereo_jarak_cm": f"{o_st.jarak_cm:.1f}",
            "o_stereo_tinggi_cm": f"{o_st.tinggi_cm:.1f}",
            "o_stereo_lebar_cm": f"{o_st.lebar_cm:.1f}",
            "o_stereo_panjang_cm": f"{o_st.panjang_cm:.1f}",
            "o_single_jarak_cm": f"{o_sg.jarak_cm:.1f}",
            "o_single_tinggi_cm": f"{o_sg.tinggi_cm:.1f}",
            "o_single_lebar_cm": f"{o_sg.lebar_cm:.1f}",
        }
    ]
    tmp_chart = ROOT / "output" / "_test_chart.png"
    ana_mod.generate_comparison_chart(sample_rows, tmp_chart)
    assert tmp_chart.exists()
    tmp_chart.unlink()

    # Uji AutoForegroundDetector dengan latar belakang statis + 2 target terpisah
    det = AutoForegroundDetector()
    det.set_background([bg])
    p_auto, o_auto = det.detect(left_scene, depth_map)
    assert p_auto is not None and o_auto is not None, "AutoForegroundDetector gagal mendeteksi 2 target"
    print(f"[TEST] AutoForegroundDetector: person={p_auto}, obj={o_auto}")
    print("[TEST] SEMUA PENGUJIAN PIPELINE LULUS!")


if __name__ == "__main__":
    test_calibration_and_measurement()
