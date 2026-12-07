import csv
import shutil
from pathlib import Path

OUT = Path("data/removed_duplicates")
OUT.mkdir(parents=True, exist_ok=True)

moved, manual = 0, []
with open("outputs/duplicates.csv", encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        loai, anh, giong = row["loai"], Path(row["anh"]), row["giong_anh"]
        if loai.startswith("TRUNG KHAC MON"):
            manual.append((anh, giong))
            continue
        if anh.exists():
            # đổi tên kèm tập + món để tránh trùng tên file
            dest = OUT / f"{anh.parts[-3]}_{anh.parts[-2]}_{anh.name}"
            shutil.move(str(anh), str(dest))
            moved += 1

print(f"Da chuyen {moved} anh trung sang {OUT}")
print(f"\nCan xem tay {len(manual)} cap NHAN XUNG DOT:")
for a, g in manual:
    print(" -", a)
    print("   giong:", g)