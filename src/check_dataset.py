from pathlib import Path
from PIL import Image
import imagehash
import pandas as pd

ROOT = Path("data/selected")          # chứa Train/ và Test/
EXTS = {".jpg", ".jpeg", ".png", ".webp"}

rows, bad_files, issues = [], [], []
seen = {}   # hash -> (split, mon, duong_dan)

for split_dir in sorted(p for p in ROOT.iterdir() if p.is_dir()):
    for cls_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        total = small = dup_same = dup_cross = 0
        for f in cls_dir.rglob("*"):
            if f.suffix.lower() not in EXTS:
                continue
            try:
                with Image.open(f) as im:
                    im.verify()
                with Image.open(f) as im:
                    w, h = im.size
                    hsh = str(imagehash.phash(im))
            except Exception:
                bad_files.append(str(f))
                continue

            total += 1
            if min(w, h) < 224:
                small += 1

            if hsh in seen:
                s0, c0, p0 = seen[hsh]
                if s0 == split_dir.name and c0 == cls_dir.name:
                    dup_same += 1
                    kind = "trung trong cung tap"
                elif c0 != cls_dir.name:
                    dup_cross += 1
                    kind = "TRUNG KHAC MON (nhan xung dot)"
                else:
                    dup_cross += 1
                    kind = "TRUNG GIUA TRAIN VA TEST (ro ri)"
                issues.append((kind, str(f), p0))
            else:
                seen[hsh] = (split_dir.name, cls_dir.name, str(f))

        rows.append({"tap": split_dir.name, "mon": cls_dir.name,
                     "tong_anh": total, "anh_nho(<224px)": small,
                     "trung_cung_tap": dup_same, "trung_khac_tap_hoac_mon": dup_cross})

df = pd.DataFrame(rows)
print(df.to_string(index=False))
print("\nTong anh:", df["tong_anh"].sum())
print("Anh hong:", len(bad_files))
print("Cap anh trung / nghi van:", len(issues))

Path("outputs").mkdir(exist_ok=True)
df.to_csv("outputs/dataset_summary.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(issues, columns=["loai", "anh", "giong_anh"]).to_csv(
    "outputs/duplicates.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(bad_files, columns=["anh_hong"]).to_csv(
    "outputs/bad_files.csv", index=False, encoding="utf-8-sig")