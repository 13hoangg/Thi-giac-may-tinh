import shutil
from pathlib import Path

ROOT = Path("data/selected")
OUT = Path("data/removed_duplicates")
OUT.mkdir(parents=True, exist_ok=True)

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

# ====== SỬA Ở ĐÂY: A, B hoặc X cho từng cặp (? = chưa quyết, bỏ qua) ======
DECISION = {
    1: "B", 2: "B", 3: "A", 4: "X", 5: "B",
    6: "A", 7: "A", 8: "X", 9: "A", 10: "B",
}
# =========================================================================

for i, (a, b) in enumerate(PAIRS, 1):
    d = DECISION[i].upper()
    if d == "A":
        to_move = [b]
    elif d == "B":
        to_move = [a]
    elif d == "X":
        to_move = [a, b]
    else:
        print(f"Cap {i}: chua quyet dinh, bo qua")
        continue

    for rel in to_move:
        src = ROOT / rel
        dest = OUT / ("_".join(Path(rel).parts))
        if src.exists():
            shutil.move(str(src), str(dest))
            print(f"Cap {i}: da chuyen {rel}")
        else:
            print(f"Cap {i}: khong thay {rel} (co the da chuyen roi)")