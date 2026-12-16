"""
Stage 3: Sobel / Canny Edge, Hough Circle Plate, ISO ID-1 Card, 4-pt Homography & Ruler Calibration.
"""
from __future__ import annotations

from typing import Any
import cv2
import numpy as np

ATM_CARD_WIDTH_CM = 8.56
ATM_CARD_HEIGHT_CM = 5.398
ATM_ASPECT_RATIO = ATM_CARD_WIDTH_CM / ATM_CARD_HEIGHT_CM


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).flatten()
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def warp_perspective_4pt(
    img_bgr: np.ndarray,
    points_norm: list[list[float]],
    out_aspect: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    h, w = img_bgr.shape[:2]
    pts_px = np.array([[p[0] * w, p[1] * h] for p in points_norm], dtype=np.float32)
    src = order_quad_points(pts_px)
    tl, tr, br, bl = src

    width_a = float(np.linalg.norm(br - bl))
    width_b = float(np.linalg.norm(tr - tl))
    max_w = max(64, int(round(max(width_a, width_b))))

    height_a = float(np.linalg.norm(tr - br))
    height_b = float(np.linalg.norm(tl - bl))
    max_h = max(64, int(round(max(height_a, height_b))))

    if out_aspect and out_aspect > 0:
        max_h = max(64, int(round(max_w / out_aspect)))

    scale = min(1.0, 960.0 / float(max(max_w, max_h)))
    dst_w = max(64, int(round(max_w * scale)))
    dst_h = max(64, int(round(max_h * scale)))

    dst = np.array(
        [[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]],
        dtype=np.float32,
    )
    H_mat = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(img_bgr, H_mat, (dst_w, dst_h), flags=cv2.INTER_CUBIC)

    return warped, {
        "applied": True,
        "output_width": dst_w,
        "output_height": dst_h,
        "homography_matrix": [[round(float(v), 5) for v in row] for row in H_mat],
    }


def compute_edges(img_bgr: np.ndarray, canny_low: int = 55, canny_high: int = 150) -> dict[str, Any]:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 1.0)

    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    mag_u8 = np.clip(mag / (float(mag.max()) + 1e-6) * 255.0, 0, 255).astype(np.uint8)
    sobel_bgr = cv2.applyColorMap(mag_u8, cv2.COLORMAP_MAGMA)

    low = int(np.clip(canny_low, 5, 250))
    high = int(np.clip(max(canny_high, low + 10), 15, 255))
    canny = cv2.Canny(blur, low, high)
    canny_vis = np.zeros_like(img_bgr)
    canny_vis[canny > 0] = (245, 215, 56)

    edge_density = float((canny > 0).mean()) * 100.0
    return {
        "canny_mask": canny,
        "canny_bgr": canny_vis,
        "sobel_bgr": sobel_bgr,
        "edge_density_pct": round(edge_density, 2),
        "canny_low": low,
        "canny_high": high,
    }


def detect_plate_and_card(img_bgr: np.ndarray, canny_mask: np.ndarray | None = None) -> dict[str, Any]:
    h, w = img_bgr.shape[:2]
    min_dim = min(h, w)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 2.0)
    vis = img_bgr.copy()

    min_r = max(40, int(min_dim * 0.28))
    max_r = max(min_r + 10, int(min_dim * 0.49))
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(30, min_dim // 3),
        param1=100,
        param2=42,
        minRadius=min_r,
        maxRadius=max_r,
    )

    best_circle = None
    if circles is not None and len(circles[0]) > 0:
        cx_img, cy_img = w * 0.5, h * 0.5
        scored = []
        for c in circles[0]:
            cx, cy, r = float(c[0]), float(c[1]), float(c[2])
            dist_center = float(np.hypot(cx - cx_img, cy - cy_img)) / max(1.0, min_dim)
            score = (r / min_dim) - 0.8 * dist_center
            scored.append((score, cx, cy, r))
        scored.sort(key=lambda x: -x[0])
        _, cx, cy, r = scored[0]
        best_circle = {
            "cx": round(cx, 1),
            "cy": round(cy, 1),
            "radius_px": round(r, 1),
            "diameter_px": round(2.0 * r, 1),
        }
        cv2.circle(vis, (int(round(cx)), int(round(cy))), int(round(r)), (56, 215, 245), 3, cv2.LINE_AA)
        cv2.circle(vis, (int(round(cx)), int(round(cy))), 5, (56, 215, 245), -1)
        cv2.putText(
            vis,
            f"Hough D={2*r:.0f}px",
            (max(10, int(cx - r * 0.5)), max(28, int(cy - r - 10))),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (56, 215, 245),
            2,
            cv2.LINE_AA,
        )

    edges = canny_mask if canny_mask is not None else cv2.Canny(blurred, 50, 150)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k)

    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    _, otsu_l = cv2.threshold(cv2.GaussianBlur(lab[:, :, 0], (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, otsu_b = cv2.threshold(cv2.GaussianBlur(lab[:, :, 2], (5, 5), 0), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    candidate_contours = []
    for src_bin in (closed_edges, otsu_l, otsu_b):
        c_list, _ = cv2.findContours(src_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidate_contours.extend(c_list)

    img_area = float(h * w)
    card_candidate = None
    best_card_score = 999.0

    for c in candidate_contours:
        area = cv2.contourArea(c)
        if area < img_area * 0.008 or area > img_area * 0.20:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.03 * peri, True)
        if not (4 <= len(approx) <= 8):
            continue
        rect = cv2.minAreaRect(c)
        rw, rh = rect[1]
        if rw < 24 or rh < 16:
            continue
        long_s, short_s = max(rw, rh), min(rw, rh)
        ratio = long_s / max(1.0, short_s)
        rect_fill = area / max(1.0, rw * rh)
        if not (1.38 <= ratio <= 1.82 and rect_fill >= 0.84):
            continue

        cmask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(cmask, [c], -1, 1, -1)
        inner_std = float(gray[cmask > 0].std()) if np.any(cmask > 0) else 99.0
        if inner_std > 32.0:
            continue

        score = abs(ratio - ATM_ASPECT_RATIO) + (1.0 - rect_fill) + (inner_std / 100.0)
        if score < best_card_score:
            best_card_score = score
            box_pts = cv2.boxPoints(rect).astype(np.int32)
            card_candidate = {
                "width_px": round(float(long_s), 1),
                "height_px": round(float(short_s), 1),
                "aspect_ratio": round(float(ratio), 3),
                "cm_per_px": round(ATM_CARD_WIDTH_CM / float(long_s), 5),
                "box_pts": box_pts.tolist(),
            }

    if card_candidate is not None:
        pts = np.array(card_candidate["box_pts"], dtype=np.int32)
        cv2.drawContours(vis, [pts], -1, (94, 197, 34), 3, cv2.LINE_AA)
        cv2.putText(
            vis,
            f"ATM {card_candidate['width_px']:.0f}px ({card_candidate['cm_per_px']:.4f} cm/px)",
            (int(pts[0][0]), max(24, int(pts[0][1]) - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (94, 197, 34),
            2,
            cv2.LINE_AA,
        )

    return {
        "hough_circle": best_circle,
        "ref_card": card_candidate,
        "geometry_vis_bgr": vis,
    }


def compute_calibration_scale(
    img_shape: tuple[int, ...],
    ruler_points_norm: list[list[float]] | None = None,
    ruler_known_cm: float = ATM_CARD_WIDTH_CM,
    dish_diameter_cm: float = 0.0,
    hough_circle: dict[str, Any] | None = None,
    ref_card: dict[str, Any] | None = None,
    manual_cm_per_px: float = 0.0,
) -> dict[str, Any]:
    h, w = img_shape[:2]

    if ruler_points_norm and len(ruler_points_norm) == 2 and ruler_known_cm > 0:
        p1, p2 = ruler_points_norm[0], ruler_points_norm[1]
        dist_px = float(np.hypot((p2[0] - p1[0]) * w, (p2[1] - p1[1]) * h))
        if dist_px >= 5.0:
            cm_per_px = float(ruler_known_cm) / dist_px
            return {
                "cm_per_px": round(cm_per_px, 5),
                "source": f"Thước đo ({ruler_known_cm:g} cm / {dist_px:.1f} px)",
                "pixel_span": round(dist_px, 1),
            }

    if manual_cm_per_px and manual_cm_per_px > 0:
        return {
            "cm_per_px": round(float(manual_cm_per_px), 5),
            "source": "Nhập thủ công (cm/px)",
            "pixel_span": None,
        }

    if ref_card is not None and ref_card.get("cm_per_px", 0) > 0:
        return {
            "cm_per_px": float(ref_card["cm_per_px"]),
            "source": f"Thẻ ATM ({ref_card['width_px']} px)",
            "pixel_span": ref_card["width_px"],
        }

    if dish_diameter_cm > 0 and hough_circle is not None and hough_circle.get("diameter_px", 0) > 20:
        cm_per_px = float(dish_diameter_cm) / float(hough_circle["diameter_px"])
        return {
            "cm_per_px": round(cm_per_px, 5),
            "source": f"Hough Ø {dish_diameter_cm:g} cm / {hough_circle['diameter_px']} px",
            "pixel_span": hough_circle["diameter_px"],
        }

    if dish_diameter_cm > 0:
        return {
            "cm_per_px": 0.0,
            "source": f"BBox Ø {dish_diameter_cm:g} cm",
            "pixel_span": None,
        }

    return {
        "cm_per_px": 0.0,
        "source": "Khẩu phần chuẩn tự động",
        "pixel_span": None,
    }
