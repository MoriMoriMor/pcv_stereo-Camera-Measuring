from __future__ import annotations

import json
import os
from typing import List, Tuple

import cv2
import numpy as np

import config
from stereo_utils import auto_detect_chessboard


def scan_available_cameras(max_idx: int = 5) -> List[Tuple[int, int, int]]:
    found: List[Tuple[int, int, int]] = []
    for idx in range(max_idx + 1):
        cap = (
            cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if (os.name == "nt" and config.USE_DSHOW)
            else cv2.VideoCapture(idx)
        )
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                found.append((idx, frame.shape[1], frame.shape[0]))
        cap.release()
    return found


def main() -> None:
    cams = scan_available_cameras(5)
    if not cams:
        print("[ERROR] Kamera tidak terdeteksi.")
        return

    cam_ids = [c[0] for c in cams]
    print("Kamera terdeteksi:", [(i, f"{w}x{h}") for i, w, h in cams])

    mode = config.CAMERA_MODE
    sbs_id = config.SIDE_BY_SIDE_CAM_ID
    left_id, right_id = config.LEFT_CAM_ID, config.RIGHT_CAM_ID
    sbs_w, sbs_h = config.SIDE_BY_SIDE_WIDTH, config.SIDE_BY_SIDE_HEIGHT
    dual_w, dual_h = config.DUAL_WIDTH, config.DUAL_HEIGHT
    swap_lr = config.SWAP_LEFT_RIGHT

    if len(cams) >= 3:
        mode = "dual_index"
        left_id, right_id = cam_ids[1], cam_ids[2]
    elif len(cams) == 2:
        if cams[0][1] / max(1, cams[0][2]) >= 2.2:
            mode, sbs_id, sbs_w, sbs_h = "side_by_side", cam_ids[0], cams[0][1], cams[0][2]
        else:
            mode, left_id, right_id = "dual_index", cam_ids[0], cam_ids[1]
    else:
        mode, sbs_id = "side_by_side", cam_ids[0]
        sbs_w, sbs_h = (1280, 480) if (cams[0][1] / max(1, cams[0][2]) < 2.0) else (cams[0][1], cams[0][2])

    def open_caps():
        backend = cv2.CAP_DSHOW if (os.name == "nt" and config.USE_DSHOW) else cv2.CAP_ANY
        if mode == "side_by_side":
            c1 = cv2.VideoCapture(sbs_id, backend)
            c1.set(cv2.CAP_PROP_FRAME_WIDTH, sbs_w)
            c1.set(cv2.CAP_PROP_FRAME_HEIGHT, sbs_h)
            return c1, None
        c1 = cv2.VideoCapture(left_id, backend)
        c2 = cv2.VideoCapture(right_id, backend)
        c1.set(cv2.CAP_PROP_FRAME_WIDTH, dual_w)
        c1.set(cv2.CAP_PROP_FRAME_HEIGHT, dual_h)
        c2.set(cv2.CAP_PROP_FRAME_WIDTH, dual_w)
        c2.set(cv2.CAP_PROP_FRAME_HEIGHT, dual_h)
        return c1, c2

    def next_cam_id(cur: int, other: int) -> int:
        if len(cam_ids) <= 1:
            return cur
        pos = cam_ids.index(cur) if cur in cam_ids else 0
        for step in range(1, len(cam_ids) + 1):
            cand = cam_ids[(pos + step) % len(cam_ids)]
            if cand != other:
                return cand
        return cur

    cap1, cap2 = open_caps()
    detected_board = config.CHESSBOARD_SIZE

    try:
        while True:
            if mode == "side_by_side":
                ret, frame = cap1.read()
                if not ret or frame is None:
                    cv2.waitKey(10)
                    continue
                mid = frame.shape[1] // 2
                left, right = frame[:, :mid].copy(), frame[:, mid : mid * 2].copy()
                id_l_str, id_r_str = f"ID={sbs_id}(L)", f"ID={sbs_id}(R)"
            else:
                if not ((cap1 is not None and cap1.grab()) and (cap2 is not None and cap2.grab())):
                    cv2.waitKey(10)
                    continue
                r1, left = cap1.retrieve()
                r2, right = cap2.retrieve()
                if not r1 or not r2 or left is None or right is None:
                    continue
                if left.shape[:2] != right.shape[:2]:
                    right = cv2.resize(right, (left.shape[1], left.shape[0]))
                id_l_str = f"ID={right_id if swap_lr else left_id}"
                id_r_str = f"ID={left_id if swap_lr else right_id}"

            if swap_lr:
                left, right = right, left

            board, corners = auto_detect_chessboard(cv2.cvtColor(left, cv2.COLOR_BGR2GRAY))
            vis_l, vis_r = left.copy(), right.copy()
            if board is not None and corners is not None:
                detected_board = board
                cv2.drawChessboardCorners(vis_l, board, corners, True)

            cv2.putText(vis_l, f"KIRI [{id_l_str}]", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 170), 2)
            cv2.putText(vis_r, f"KANAN [{id_r_str}]", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 190, 255), 2)

            combined = np.hstack([vis_l, vis_r])
            status = f"Mode:{mode} | Papan:{detected_board} | [1]Kiri [2]Kanan [X]Swap [M]Mode [S]Simpan [Q]Keluar"
            cv2.rectangle(combined, (0, combined.shape[0] - 32), (combined.shape[1], combined.shape[0]), (15, 20, 30), -1)
            cv2.putText(combined, status, (10, combined.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow("Cek Kamera & Papan Catur", combined)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("x"):
                swap_lr = not swap_lr
            elif key == ord("1") and len(cam_ids) >= 2:
                cap1.release()
                if cap2 is not None:
                    cap2.release()
                if mode == "dual_index":
                    left_id = next_cam_id(left_id, right_id)
                else:
                    sbs_id = next_cam_id(sbs_id, -1)
                cap1, cap2 = open_caps()
            elif key == ord("2") and mode == "dual_index" and len(cam_ids) >= 2:
                cap1.release()
                if cap2 is not None:
                    cap2.release()
                right_id = next_cam_id(right_id, left_id)
                cap1, cap2 = open_caps()
            elif key == ord("m") and len(cams) >= 2:
                cap1.release()
                if cap2 is not None:
                    cap2.release()
                if mode == "side_by_side":
                    mode = "dual_index"
                    left_id, right_id = (cam_ids[1], cam_ids[2]) if len(cam_ids) >= 3 else (cam_ids[0], cam_ids[1])
                else:
                    mode, sbs_id = "side_by_side", cam_ids[0]
                cap1, cap2 = open_caps()
            elif key == ord("s"):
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
                config.CAMERA_PROFILE_FILE.write_text(json.dumps(profile, indent=2), encoding="utf-8")
                print(f"[SUKSES] Profil disimpan: {config.CAMERA_PROFILE_FILE}")
                break
    finally:
        if cap1 is not None:
            cap1.release()
        if cap2 is not None:
            cap2.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
