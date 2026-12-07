import sys
from ultralytics import YOLO

model = YOLO("models/food_cls.pt")
r = model(sys.argv[1], verbose=False)[0]
for i, c in zip(r.probs.top5, r.probs.top5conf):
    print(f"{r.names[i]:12s} {float(c):.1%}")