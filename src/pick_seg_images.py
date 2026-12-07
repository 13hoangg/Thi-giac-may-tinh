import random
import shutil
from pathlib import Path

SRC = Path("data/selected/Train")     # lấy từ Train, để Test gốc dành cho đánh giá phân loại
DST = Path("data/seg_labeling")
N_PER_CLASS = 10                      # 10 ảnh mỗi món, tổng 100 ảnh
EXTS = {".jpg", ".jpeg", ".png", ".webp"}

random.seed(7)
DST.mkdir(parents=True, exist_ok=True)

for cls_dir in sorted(p for p in SRC.iterdir() if p.is_dir()):
    files = sorted(f for f in cls_dir.iterdir() if f.suffix.lower() in EXTS)
    for f in random.sample(files, N_PER_CLASS):
        shutil.copy(f, DST / f"{cls_dir.name.replace(' ', '_')}__{f.name}")
    print("Xong:", cls_dir.name)

print("\nAnh nam trong:", DST)