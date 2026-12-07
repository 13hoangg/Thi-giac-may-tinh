from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("data/selected")

# (ảnh để xem = A, bản trùng = B)
PAIRS = [
    ("Test\\Bun rieu\\275.jpg",    "Test\\Bun bo Hue\\471.jpg"),
    ("Train\\Banh mi\\1174.jpg",   "Test\\Goi cuon\\770.jpg"),
    ("Train\\Bun bo Hue\\1262.jpg","Test\\Banh cuon\\162.jpg"),
    ("Train\\Bun bo Hue\\64.jpg",  "Test\\Bun rieu\\786.jpg"),
    ("Train\\Bun bo Hue\\812.jpg", "Test\\Bun rieu\\725.jpg"),
    ("Train\\Bun rieu\\179.jpg",   "Train\\Bun bo Hue\\1292.jpg"),
    ("Train\\Bun rieu\\625.jpg",   "Train\\Bun bo Hue\\663.jpg"),
    ("Train\\Pho\\406.jpg",        "Test\\Bun bo Hue\\884.jpg"),
    ("Train\\Pho\\441.jpg",        "Train\\Bun bo Hue\\40.jpg"),
    ("Train\\Pho\\722.jpg",        "Train\\Bun bo Hue\\1204.jpg"),
]

T, COLS, LABEL_H = 380, 5, 50
rows = (len(PAIRS) + COLS - 1) // COLS
sheet = Image.new("RGB", (COLS * T, rows * (T + LABEL_H)), "white")
draw = ImageDraw.Draw(sheet)
try:
    font = ImageFont.load_default(size=20)
except TypeError:
    font = ImageFont.load_default()

for i, (a, b) in enumerate(PAIRS, 1):
    p = ROOT / a
    x, y = ((i - 1) % COLS) * T, ((i - 1) // COLS) * (T + LABEL_H)
    if p.exists():
        im = Image.open(p).convert("RGB")
        im.thumbnail((T - 4, T - 4))
        sheet.paste(im, (x + 2, y + 2))
    else:
        draw.text((x + 10, y + 10), "KHONG THAY FILE", fill="red", font=font)
    draw.text((x + 6, y + T + 2), f"{i}", fill="red", font=font)
    draw.text((x + 40, y + T + 2), f"A={Path(a).parts[1]}", fill="black", font=font)
    draw.text((x + 40, y + T + 24), f"B={Path(b).parts[1]}", fill="black", font=font)

Path("outputs").mkdir(exist_ok=True)
sheet.save("outputs/conflicts.jpg", quality=90)
print("Da luu outputs/conflicts.jpg")