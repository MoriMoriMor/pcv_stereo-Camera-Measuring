"""
Langkah 4 (Opsional untuk Laporan): Analisis CSV hasil pengukuran dan buat
grafik perbandingan Stereo vs Single Kamera dalam bentuk gambar PNG.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

import config


def find_latest_csv(output_dir: Path = config.OUTPUT_DIR) -> Optional[Path]:
    files = sorted(output_dir.glob("perbandingan_stereo_vs_single_*.csv"))
    return files[-1] if files else None


def load_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def mean_col(rows: List[Dict[str, str]], col: str) -> float:
    vals = [float(r[col]) for r in rows if r.get(col)]
    return float(np.mean(vals)) if vals else 0.0


def generate_comparison_chart(rows: List[Dict[str, str]], out_png: Path) -> None:
    w, h = 1100, 620
    canvas = np.full((h, w, 3), (20, 24, 34), dtype=np.uint8)

    cv2.putText(
        canvas,
        "GRAFIK PERBANDINGAN: STEREO KAMERA vs SINGLE KAMERA",
        (30, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (0, 230, 255),
        2,
        cv2.LINE_AA,
    )

    metrics = [
        ("Org Jarak", "p_stereo_jarak_cm", "p_single_jarak_cm"),
        ("Org Tinggi", "p_stereo_tinggi_cm", "p_single_tinggi_cm"),
        ("Org Lebar", "p_stereo_lebar_cm", "p_single_lebar_cm"),
        ("Org Panjang", "p_stereo_panjang_cm", None),
        ("Obj Jarak", "o_stereo_jarak_cm", "o_single_jarak_cm"),
        ("Obj Tinggi", "o_stereo_tinggi_cm", "o_single_tinggi_cm"),
        ("Obj Lebar", "o_stereo_lebar_cm", "o_single_lebar_cm"),
        ("Obj Panjang", "o_stereo_panjang_cm", None),
    ]

    vals_s = [mean_col(rows, s) for _, s, _ in metrics]
    vals_m = [mean_col(rows, m) if m else 0.0 for _, _, m in metrics]
    max_val = max(10.0, max(vals_s + vals_m) * 1.15)

    chart_x0, chart_y0 = 70, 95
    chart_w, chart_h = 980, 390
    cv2.rectangle(canvas, (chart_x0, chart_y0), (chart_x0 + chart_w, chart_y0 + chart_h), (45, 55, 75), 1)

    group_w = chart_w // len(metrics)
    bar_w = max(18, group_w // 3)

    for i, ((label, _, _), sv, mv) in enumerate(zip(metrics, vals_s, vals_m)):
        gx = chart_x0 + i * group_w + 18
        sh = int((sv / max_val) * (chart_h - 30))
        mh = int((mv / max_val) * (chart_h - 30))
        base_y = chart_y0 + chart_h

        cv2.rectangle(canvas, (gx, base_y - sh), (gx + bar_w, base_y), (0, 220, 160), -1)
        cv2.putText(canvas, f"{sv:.1f}", (gx, max(chart_y0 + 16, base_y - sh - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 190), 1)

        bx2 = gx + bar_w + 6
        if mv > 0:
            cv2.rectangle(canvas, (bx2, base_y - mh), (bx2 + bar_w, base_y), (255, 160, 40), -1)
            cv2.putText(canvas, f"{mv:.1f}", (bx2, max(chart_y0 + 16, base_y - mh - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 195, 110), 1)
        else:
            cv2.putText(canvas, "N/A", (bx2, base_y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 150, 160), 1)

        cv2.putText(canvas, label, (gx, base_y + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (230, 235, 240), 1, cv2.LINE_AA)

    fps_st = mean_col(rows, "fps_stereo")
    fps_sg = mean_col(rows, "fps_single")
    fps_tot = mean_col(rows, "fps_total")

    # Legenda & ringkasan FPS
    cv2.rectangle(canvas, (70, 535), (92, 555), (0, 220, 160), -1)
    cv2.putText(canvas, "Stereo Kamera (cm)", (100, 551), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 240, 245), 1)
    cv2.rectangle(canvas, (300, 535), (322, 555), (255, 160, 40), -1)
    cv2.putText(canvas, "Single Kamera (cm)", (330, 551), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 240, 245), 1)

    cv2.putText(
        canvas,
        f"Rata-rata FPS -> Total: {fps_tot:.1f} FPS | Stereo: {fps_st:.1f} FPS | Single: {fps_sg:.1f} FPS",
        (70, 592),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    cv2.imwrite(str(out_png), canvas)
    print(f"[SUKSES] Grafik perbandingan disimpan ke: {out_png}")


def main() -> None:
    csv_path = find_latest_csv()
    if csv_path is None:
        print("[ERROR] Belum ada file CSV di folder output/. Jalankan 02_ukur_stereo_vs_single.py dulu.")
        return
    rows = load_csv(csv_path)
    if not rows:
        print("[ERROR] File CSV kosong.")
        return
    out_png = config.OUTPUT_DIR / f"grafik_{csv_path.stem}.png"
    generate_comparison_chart(rows, out_png)


if __name__ == "__main__":
    main()
