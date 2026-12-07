import random
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from ultralytics import SAM

ROOT = Path("data/selected/Train")
N_PER_CLASS = 3            # số ảnh thử mỗi món
MIN_AREA, MAX_AREA = 0.03, 0.85   # lọc mask theo tỉ lệ diện tích ảnh
TOP_K = 4                  # vẽ tối đa 4 mask lớn nhất sau khi lọc
TILE_W = 420

random.seed(42)
model = SAM("mobile_sam.pt")   # lần đầu sẽ tự tải về (~40 MB), cần internet
COLORS = [(255, 0, 0), (0, 200, 0), (0, 120, 255), (255, 165, 0)]

out_dir = Path("outputs/sam_trial")
out_dir.mkdir(parents=True, exist_ok=True)


def poly_area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


for cls_dir in sorted(p for p in ROOT.iterdir() if p.is_dir()):
    files = [f for f in cls_dir.iterdir()
             if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
    pick = random.sample(files, min(N_PER_CLASS, len(files)))
    tiles = []

    for f in pick:
        img = Image.open(f).convert("RGB")
        W, H = img.size
        t0 = time.time()
        res = model(img, verbose=False)[0]          # chế độ "segment everything"
        dt = time.time() - t0

        polys = []
        if res.masks is not None:
            for p in res.masks.xy:
                if len(p) >= 3:
                    ratio = poly_area(p) / (W * H)
                    if MIN_AREA <= ratio <= MAX_AREA:
                        polys.append((ratio, p))
        polys.sort(key=lambda t: -t[0])
        polys = polys[:TOP_K]

        draw = ImageDraw.Draw(img)
        for i, (ratio, p) in enumerate(polys):
            pts = [tuple(map(float, q)) for q in p]
            draw.line(pts + [pts[0]], fill=COLORS[i % 4], width=max(3, W // 150))
            draw.text(tuple(map(float, p[0])), str(i + 1), fill=COLORS[i % 4])

        img.thumbnail((TILE_W, TILE_W))
        tiles.append(img)
        print(f"{cls_dir.name} | {f.name} | {len(polys)} mask | {dt:.1f}s")

    sheet = Image.new("RGB", (TILE_W * len(tiles), TILE_W), "white")
    for i, t in enumerate(tiles):
        sheet.paste(t, (i * TILE_W, 0))
    sheet.save(out_dir / f"{cls_dir.name.replace(' ', '_')}.jpg", quality=90)

print("\nXong. Xem cac anh trong outputs/sam_trial/")