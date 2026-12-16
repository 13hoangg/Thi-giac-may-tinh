"""
Stage 5: Đặc trưng Hình học (Shape Descriptors + 7 Hu Moments) & Đặc trưng Kết cấu (GLCM, Uniform LBP, HOG)
Thuần Vectorized NumPy + OpenCV — không cần cài đặt scikit-image, tương thích 100% Python 3.14.
"""
from __future__ import annotations

from typing import Any
import cv2
import numpy as np

IDEAL_CIRCLE_GB = 4.0 / np.pi


def _build_uniform_lbp_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.uint8)
    for code in range(256):
        bits = [(code >> p) & 1 for p in range(8)]
        transitions = sum(bits[p] != bits[(p + 1) % 8] for p in range(8))
        lut[code] = sum(bits) if transitions <= 2 else 9
    return lut


_UNIFORM_LBP_LUT = _build_uniform_lbp_lut()


def _compute_glcm_stats(quant: np.ndarray, levels: int = 32) -> dict[str, float]:
    h, w = quant.shape
    ii, jj = np.ogrid[0:levels, 0:levels]
    diff_sq = ((ii - jj) ** 2).astype(np.float64)
    diff_abs = np.abs(ii - jj).astype(np.float64)
    hom_w = 1.0 / (1.0 + diff_sq)
    idx_f = np.arange(levels, dtype=np.float64)

    contrasts, dissims, homogs, energies, corrs = [], [], [], [], []
    offsets = []
    for d in (1, 3):
        offsets.extend([(0, d), (-d, d), (-d, 0), (-d, -d)])

    for dy, dx in offsets:
        y0_a = max(0, -dy)
        y1_a = min(h, h - dy)
        x0_a = max(0, -dx)
        x1_a = min(w, w - dx)
        if y1_a <= y0_a or x1_a <= x0_a:
            continue

        a = quant[y0_a:y1_a, x0_a:x1_a].astype(np.int32).ravel()
        b = quant[y0_a + dy:y1_a + dy, x0_a + dx:x1_a + dx].astype(np.int32).ravel()

        counts = np.bincount(a * levels + b, minlength=levels * levels).reshape(levels, levels).astype(np.float64)
        sym = counts + counts.T
        total = float(sym.sum())
        if total <= 0:
            continue
        p = sym / total

        contrasts.append(float(np.sum(p * diff_sq)))
        dissims.append(float(np.sum(p * diff_abs)))
        homogs.append(float(np.sum(p * hom_w)))
        energies.append(float(np.sqrt(np.sum(p * p))))

        pi = p.sum(axis=1)
        pj = p.sum(axis=0)
        mu_i = float(np.sum(pi * idx_f))
        mu_j = float(np.sum(pj * idx_f))
        sig_i = float(np.sqrt(np.sum(pi * ((idx_f - mu_i) ** 2))))
        sig_j = float(np.sqrt(np.sum(pj * ((idx_f - mu_j) ** 2))))
        if sig_i * sig_j > 1e-12:
            cov = float(np.sum(p * np.outer(idx_f - mu_i, idx_f - mu_j)))
            corrs.append(cov / (sig_i * sig_j))
        else:
            corrs.append(1.0)

    return {
        "contrast": round(float(np.mean(contrasts)) if contrasts else 0.0, 3),
        "dissimilarity": round(float(np.mean(dissims)) if dissims else 0.0, 3),
        "homogeneity": round(float(np.mean(homogs)) if homogs else 0.0, 4),
        "energy": round(float(np.mean(energies)) if energies else 0.0, 4),
        "correlation": round(float(np.mean(corrs)) if corrs else 0.0, 4),
    }


def _compute_uniform_lbp(gray: np.ndarray) -> np.ndarray:
    g = np.pad(gray.astype(np.float32), 1, mode="edge")
    c = g[1:-1, 1:-1]
    s = 0.70710678
    n0 = g[1:-1, 2:]
    n2 = g[:-2, 1:-1]
    n4 = g[1:-1, :-2]
    n6 = g[2:, 1:-1]

    def interp(dy: float, dx: float) -> np.ndarray:
        fy = 1.0 - abs(dy)
        fx = 1.0 - abs(dx)
        sy = 0 if dy < 0 else 2
        sx = 0 if dx < 0 else 2
        return (
            fy * fx * c
            + fy * (1.0 - fx) * g[1:-1, sx:sx + c.shape[1]]
            + (1.0 - fy) * fx * g[sy:sy + c.shape[0], 1:-1]
            + (1.0 - fy) * (1.0 - fx) * g[sy:sy + c.shape[0], sx:sx + c.shape[1]]
        )

    neighbors = [n0, interp(-s, +s), n2, interp(-s, -s), n4, interp(+s, -s), n6, interp(+s, +s)]
    code = np.zeros(c.shape, dtype=np.uint8)
    for p, nb in enumerate(neighbors):
        code |= ((nb >= c - 1e-5).astype(np.uint8) << p)

    return _UNIFORM_LBP_LUT[code]


def _compute_hog(gray_192: np.ndarray, cell_size: int = 12, n_bins: int = 9) -> tuple[np.ndarray, np.ndarray]:
    img_f = gray_192.astype(np.float32) / 255.0
    gx = cv2.Sobel(img_f, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(img_f, cv2.CV_32F, 0, 1, ksize=1)
    mag = cv2.magnitude(gx, gy)
    ang = (np.rad2deg(np.arctan2(gy, gx)) + 180.0) % 180.0

    n_cells = gray_192.shape[0] // cell_size
    bin_width = 180.0 / n_bins
    bin_idx = np.clip((ang / bin_width).astype(np.int32), 0, n_bins - 1)

    cell_hist = np.zeros((n_cells, n_cells, n_bins), dtype=np.float32)
    for b in range(n_bins):
        weighted = np.where(bin_idx == b, mag, 0.0)
        cell_hist[:, :, b] = weighted.reshape(n_cells, cell_size, n_cells, cell_size).mean(axis=(1, 3))

    blocks = []
    for cy in range(n_cells - 1):
        for cx in range(n_cells - 1):
            blk = cell_hist[cy:cy + 2, cx:cx + 2, :].ravel()
            norm = float(np.sqrt(np.sum(blk * blk) + 1e-10))
            blk = np.minimum(blk / norm, 0.2)
            norm2 = float(np.sqrt(np.sum(blk * blk) + 1e-10))
            blocks.append(blk / norm2)
    hog_vec = np.concatenate(blocks) if blocks else np.zeros(1, dtype=np.float32)

    hog_img = np.zeros(gray_192.shape, dtype=np.float32)
    radius = cell_size * 0.44
    max_cell = max(1e-6, float(cell_hist.max()))
    for cy in range(n_cells):
        yc = cy * cell_size + cell_size * 0.5
        for cx in range(n_cells):
            xc = cx * cell_size + cell_size * 0.5
            for b in range(n_bins):
                strength = float(cell_hist[cy, cx, b]) / max_cell
                if strength < 0.06:
                    continue
                theta = np.deg2rad((b + 0.5) * bin_width + 90.0)
                dx = float(np.cos(theta)) * radius
                dy = float(np.sin(theta)) * radius
                p1 = (int(round(xc - dx)), int(round(yc - dy)))
                p2 = (int(round(xc + dx)), int(round(yc + dy)))
                cv2.line(hog_img, p1, p2, float(strength), 1, cv2.LINE_AA)

    return hog_vec, hog_img


def extract_shape_features(img_bgr: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    m_u8 = (mask > 0).astype(np.uint8)
    vis = img_bgr.copy()

    cnts, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return {
            "found": False,
            "bbox": [0, 0, 0, 0],
            "bbox_x": 0.0,
            "bbox_y": 0.0,
            "bbox_area": 0.0,
            "cnt_area": 0.0,
            "perimeter": 0.0,
            "circularity": 0.0,
            "solidity": 0.0,
            "extent": 0.0,
            "aspect_ratio": 1.0,
            "eccentricity": 0.0,
            "g_b": round(IDEAL_CIRCLE_GB, 4),
            "hu_moments": [0.0] * 7,
            "shape_vis_bgr": vis,
        }

    main_cnt = max(cnts, key=cv2.contourArea)
    cnt_area = float(sum(cv2.contourArea(c) for c in cnts))
    perimeter = float(sum(cv2.arcLength(c, True) for c in cnts))

    ys, xs = np.where(m_u8 > 0)
    x_min, y_min = int(xs.min()), int(ys.min())
    x_max, y_max = int(xs.max()) + 1, int(ys.max()) + 1
    bbox_x = float(max(1, x_max - x_min))
    bbox_y = float(max(1, y_max - y_min))
    bbox_area = float(bbox_x * bbox_y)

    area_ratio = cnt_area / max(1.0, bbox_area)
    aspect_ratio = max(bbox_x, bbox_y) / max(1.0, min(bbox_x, bbox_y))
    g_b = aspect_ratio / max(1e-4, area_ratio)

    circularity = float(np.clip(4.0 * np.pi * cnt_area / max(1e-5, perimeter * perimeter), 0.0, 1.0))

    hull = cv2.convexHull(main_cnt)
    hull_area = float(cv2.contourArea(hull))
    main_area = float(cv2.contourArea(main_cnt))
    solidity = float(main_area / max(1e-5, hull_area))

    eccentricity = 0.0
    ellipse_info = None
    if len(main_cnt) >= 5:
        try:
            el = cv2.fitEllipse(main_cnt)
            (_, _), (ma, MA), _ = el
            a_axis = max(ma, MA) * 0.5
            b_axis = min(ma, MA) * 0.5
            if a_axis > 1e-3:
                eccentricity = float(np.sqrt(max(0.0, 1.0 - (b_axis / a_axis) ** 2)))
            ellipse_info = el
        except Exception:
            ellipse_info = None

    moments = cv2.moments(m_u8)
    hu_raw = cv2.HuMoments(moments).flatten()
    hu_log = [
        0.0 if abs(float(val)) < 1e-30 else round(float(-np.sign(val) * np.log10(abs(float(val)))), 3)
        for val in hu_raw
    ]

    cv2.drawContours(vis, cnts, -1, (240, 215, 50), 2, cv2.LINE_AA)
    cv2.drawContours(vis, [hull], -1, (40, 215, 255), 2, cv2.LINE_AA)
    cv2.rectangle(vis, (x_min, y_min), (x_max, y_max), (60, 120, 250), 2)
    if ellipse_info is not None:
        cv2.ellipse(vis, ellipse_info, (235, 95, 195), 2, cv2.LINE_AA)

    cv2.rectangle(vis, (10, 10), (315, 94), (15, 23, 42), -1)
    cv2.putText(vis, "Contour (Cyan) | Hull (Amber)", (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (240, 245, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, "BBox (Orange)  | Ellipse (Pink)", (18, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (240, 245, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, f"Circ={circularity:.3f} | Solid={solidity:.3f} | g_b={g_b:.3f}", (18, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (120, 240, 190), 1, cv2.LINE_AA)

    return {
        "found": True,
        "bbox": [x_min, y_min, x_max, y_max],
        "bbox_x": round(bbox_x, 1),
        "bbox_y": round(bbox_y, 1),
        "bbox_area": round(bbox_area, 1),
        "cnt_area": round(cnt_area, 1),
        "perimeter": round(perimeter, 1),
        "circularity": round(circularity, 4),
        "solidity": round(solidity, 4),
        "extent": round(area_ratio, 4),
        "aspect_ratio": round(aspect_ratio, 4),
        "eccentricity": round(eccentricity, 4),
        "g_b": round(float(g_b), 4),
        "hu_moments": hu_log,
        "shape_vis_bgr": vis,
    }


def extract_texture_features(img_bgr: np.ndarray, mask: np.ndarray | None = None) -> dict[str, Any]:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    if mask is not None and np.any(mask > 0):
        ys, xs = np.where(mask > 0)
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        roi_gray = gray[y1:y2, x1:x2]
        roi_mask = (mask[y1:y2, x1:x2] > 0)
    else:
        roi_gray = gray
        roi_mask = np.ones_like(gray, dtype=bool)

    if roi_gray.size < 64:
        roi_gray = gray
        roi_mask = np.ones_like(gray, dtype=bool)

    rh, rw = roi_gray.shape[:2]
    scale = min(1.0, 256.0 / float(max(rh, rw)))
    sh, sw = max(32, int(round(rh * scale))), max(32, int(round(rw * scale)))
    gray_s = cv2.resize(roi_gray, (sw, sh), interpolation=cv2.INTER_AREA)
    mask_s = cv2.resize(roi_mask.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0

    quant = (gray_s // 8).astype(np.uint8)
    glcm_stats = _compute_glcm_stats(quant, levels=32)

    lbp = _compute_uniform_lbp(gray_s)
    lbp_vals = lbp[mask_s] if np.any(mask_s) else lbp.ravel()
    lbp_hist, _ = np.histogram(lbp_vals, bins=np.arange(0, 11), range=(0, 10))
    lbp_hist_pct = lbp_hist.astype(np.float64) / max(1.0, float(lbp_hist.sum())) * 100.0

    lbp_u8 = np.clip((lbp.astype(np.float32) / 9.0) * 255.0, 0, 255).astype(np.uint8)
    lbp_vis = cv2.applyColorMap(lbp_u8, cv2.COLORMAP_TWILIGHT_SHIFTED)
    if np.any(mask_s):
        lbp_vis[~mask_s] = (lbp_vis[~mask_s] * 0.25).astype(np.uint8)

    hog_in = cv2.resize(gray_s, (192, 192), interpolation=cv2.INTER_AREA)
    hog_vec, hog_image = _compute_hog(hog_in, cell_size=12, n_bins=9)
    hog_norm = np.clip(hog_image / max(1e-5, float(hog_image.max())) * 255.0, 0, 255).astype(np.uint8)
    hog_vis = cv2.applyColorMap(hog_norm, cv2.COLORMAP_INFERNO)

    if glcm_stats["homogeneity"] >= 0.45:
        texture_profile = "Bề mặt mịn / đồng nhất"
    elif glcm_stats["contrast"] >= 18.0:
        texture_profile = "Kết cấu chi tiết dày"
    else:
        texture_profile = "Kết cấu trung bình / phân lớp"

    return {
        "glcm": glcm_stats,
        "lbp_hist": [round(float(x), 2) for x in lbp_hist_pct],
        "hog_mean_magnitude": round(float(np.mean(hog_vec)), 4),
        "hog_std_magnitude": round(float(np.std(hog_vec)), 4),
        "texture_profile": texture_profile,
        "lbp_vis_bgr": lbp_vis,
        "hog_vis_bgr": hog_vis,
    }
