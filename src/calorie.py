# src/calorie.py
"""
Bảng dinh dưỡng 10 món (đọc từ nutrition_vn.csv) và bộ tính calo / BMI / TDEE / gợi ý dinh dưỡng.
LƯU Ý: số liệu trong nutrition_vn.csv đang ở trạng thái "tam_tinh" (ước tính tham khảo),
cần đối chiếu nguồn (Bảng thành phần thực phẩm Việt Nam, USDA) trước khi đưa vào báo cáo.
"""
import csv
import re
import unicodedata
from pathlib import Path

ACTIVITY_LEVELS = {
    "Ít vận động (ngồi nhiều)": 1.2,
    "Vận động nhẹ (1–3 buổi/tuần)": 1.375,
    "Vận động vừa (3–5 buổi/tuần)": 1.55,
    "Vận động nhiều (6–7 buổi/tuần)": 1.725,
}
GOALS = {
    "Giữ cân (Duy trì)": 1.00,
    "Giảm cân (-15% Calo)": 0.85,
    "Tăng cơ (+12% Calo)": 1.12,
    # Giữ tương thích ngược với nhãn cũ
    "Duy trì cân nặng": 1.00,
    "Giảm cân nhẹ": 0.85,
    "Tăng cân": 1.10,
}

# Khoảng hợp lý cho MỘT bữa chính – nguồn duy nhất cho cả gợi ý lẫn bảng đánh giá trên giao diện.
MEAL_TARGETS = {
    "calories":  {"label": "🔥 Năng lượng", "unit": "kcal", "low": 400, "high": 750},
    "protein_g": {"label": "🥩 Protein",    "unit": "g",    "low": 15,  "high": 40},
    "carbs_g":   {"label": "🍚 Carbs",      "unit": "g",    "low": 40,  "high": 80},
    "fat_g":     {"label": "🧈 Fat",        "unit": "g",    "low": 10,  "high": 30},
}


def evaluate_level(key, value):
    """'low' / 'ok' / 'high' của một chỉ số so với MEAL_TARGETS."""
    t = MEAL_TARGETS[key]
    if value < t["low"]:
        return "low"
    if value > t["high"]:
        return "high"
    return "ok"


def normalize_key(name):
    """'Bun bo Hue' -> 'bun_bo_hue' (bỏ dấu, thường hóa, nối bằng gạch dưới)."""
    s = unicodedata.normalize("NFD", str(name))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    s = s.replace("đ", "d").replace("Đ", "D")
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def calculate_bmi(weight_kg, height_cm):
    """Tính BMI và phân loại thể trạng (ngưỡng WHO cho người trưởng thành)."""
    h_m = max(0.5, float(height_cm) / 100.0)
    bmi = float(weight_kg) / (h_m * h_m)
    if bmi < 18.5:
        cat, color = "Thiếu cân", "#F59E0B"
    elif bmi < 23.0:
        cat, color = "Bình thường (Chuẩn)", "#10B981"
    elif bmi < 25.0:
        cat, color = "Thừa cân nhẹ", "#F97316"
    else:
        cat, color = "Thừa cân / Béo phì", "#EF4444"
    return {"bmi": round(bmi, 1), "category": cat, "color": color}


def estimate_daily_energy(sex, age, weight_kg, height_cm, activity, goal):
    """Mifflin-St Jeor: BMR -> TDEE (nhân hệ số vận động) -> mục tiêu theo goal + BMI."""
    bmr = 10 * weight_kg + 6.25 * height_cm - 5 * age + (5 if sex == "Nam" else -161)
    tdee = bmr * ACTIVITY_LEVELS.get(activity, 1.2)
    target = tdee * GOALS.get(goal, 1.0)
    bmi_info = calculate_bmi(weight_kg, height_cm)
    return {
        "bmr": round(bmr),
        "tdee": round(tdee),
        "target_kcal": round(target),
        "bmi": bmi_info["bmi"],
        "bmi_category": bmi_info["category"],
        "bmi_color": bmi_info["color"],
    }


_NUM_COLS = ["unit_mass_g", "kcal_100g", "protein_100g", "carbs_100g",
             "fat_100g", "density_g_cm3", "height_cm"]

DEFAULT_ROW = {
    "key": "default", "name_vi": "Thực phẩm chung", "mode": "area", "unit_vi": "phần",
    "unit_mass_g": 300.0, "kcal_100g": 150.0, "protein_100g": 8.0, "carbs_100g": 18.0,
    "fat_100g": 5.0, "density_g_cm3": 0.9, "height_cm": 1.5, "status": "mac_dinh",
    "source_note": "Giá trị mặc định cho món chưa có trong bảng",
}


class CalorieCalculator:
    def __init__(self, csv_path=None):
        path = Path(csv_path) if csv_path else Path(__file__).resolve().parent / "nutrition_vn.csv"
        if not path.exists():
            raise FileNotFoundError(f"Không tìm thấy bảng dinh dưỡng: {path}")
        self.db = {}
        with open(path, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                for c in _NUM_COLS:
                    row[c] = float(row[c])
                self.db[row["key"]] = row

    def get_info(self, class_name):
        key = normalize_key(class_name)
        if key in self.db:
            return self.db[key]
        info = dict(DEFAULT_ROW)
        info["name_vi"] = str(class_name)
        return info

    def dish_names_vi(self):
        """Danh sách tên món tiếng Việt (theo thứ tự trong CSV) – dùng cho ô chọn sửa tên món."""
        return [row["name_vi"] for row in self.db.values()]

    def key_from_name_vi(self, name_vi):
        for k, row in self.db.items():
            if row["name_vi"] == name_vi:
                return k
        return normalize_key(name_vi)

    def calculate_item_nutrition(self, class_name, weight_g, volume_cm3=None):
        """Tính dinh dưỡng của một đối tượng từ KHỐI LƯỢNG weight_g (g) đã ước lượng."""
        info = self.get_info(class_name)
        w_g = float(weight_g)
        factor = w_g / 100.0
        cal = round(info["kcal_100g"] * factor, 1)
        return {
            "class_name": class_name,
            "name_vi": info["name_vi"],
            "unit_vi": info["unit_vi"],
            "kcal_100g": info["kcal_100g"],
            "density_g_cm3": info["density_g_cm3"],
            "volume_cm3": None if volume_cm3 is None else round(float(volume_cm3), 1),
            "weight_g": round(w_g, 1),
            "mass_g": round(w_g, 1),
            "calories": cal,
            "Total_Calorie": cal,
            "protein_g": round(info["protein_100g"] * factor, 1),
            "carbs_g": round(info["carbs_100g"] * factor, 1),
            "fat_g": round(info["fat_100g"] * factor, 1),
        }

    def accumulate_total_calories(self, items):
        """Tích lũy Total_Calorie từ danh sách các món ăn đã tính dinh dưỡng."""
        return round(sum(float(it.get("calories", 0.0)) for it in items if float(it.get("units", 1.0)) > 0), 1)

    def generate_recommendation(self, total_calories, total_carbs, total_protein, total_fat):
        """
        Đưa ra gợi ý dinh dưỡng dạng quy tắc (Rule-based) dựa trên tổng số liệu bữa ăn.
        """
        recommendations = []
        kcal_t, carb_t = MEAL_TARGETS["calories"], MEAL_TARGETS["carbs_g"]
        pro_t, fat_t = MEAL_TARGETS["protein_g"], MEAL_TARGETS["fat_g"]

        # Đánh giá tổng calo
        if total_calories > kcal_t["high"]:
            recommendations.append(
                f"⚠️ Bữa ăn có năng lượng khá cao (>{kcal_t['high']} kcal). "
                "Nếu bạn đang trong chế độ giảm cân, hãy cân nhắc giảm bớt phần tinh bột hoặc chất béo."
            )
        elif total_calories < kcal_t["low"]:
            recommendations.append(
                f"ℹ️ Bữa ăn có vẻ hơi ít năng lượng (<{kcal_t['low']} kcal), "
                "có thể chưa cung cấp đủ năng lượng cho một bữa chính."
            )
        else:
            recommendations.append(
                "✅ Năng lượng tổng thể của bữa ăn ở mức cân đối hợp lý cho một bữa chính "
                f"({kcal_t['low']}–{kcal_t['high']} kcal)."
            )

        # Đánh giá carbs
        if total_carbs > carb_t["high"]:
            recommendations.append(
                f"⚠️ Lượng đường bột (Carbs) khá cao (>{carb_t['high']}g), bạn nên bổ sung thêm "
                "rau xanh hoặc chất xơ để cân bằng đường huyết."
            )

        # Đánh giá protein
        if total_protein < pro_t["low"]:
            recommendations.append(
                f"💡 Lượng đạm (Protein) hơi thấp (<{pro_t['low']}g), nên tăng cường thêm thịt, "
                "cá, trứng hoặc các sản phẩm từ đậu."
            )
        elif total_protein > pro_t["high"]:
            recommendations.append(
                f"✅ Lượng đạm (Protein) tốt (>{pro_t['high']}g), đảm bảo đủ nhu cầu xây dựng và phục hồi cơ."
            )

        # Đánh giá fat
        if total_fat > fat_t["high"]:
            recommendations.append(
                f"⚠️ Lượng chất béo (Fat) khá cao (>{fat_t['high']}g). Hạn chế thức ăn chiên rán "
                "trong bữa tiếp theo để cân bằng."
            )

        # Tỷ lệ macro
        total_macro = total_carbs + total_protein + total_fat
        if total_macro > 0:
            carb_pct = (total_carbs / total_macro) * 100
            if carb_pct > 70:
                recommendations.append(
                    "💡 Tỷ lệ tinh bột chiếm >70% tổng chất dinh dưỡng đa lượng. "
                    "Cân nhắc cân bằng hơn với protein và chất béo lành mạnh."
                )

        return recommendations


if __name__ == "__main__":
    calc = CalorieCalculator()
    for k in ["Pho", "Bun bo Hue", "Banh beo", "Banh mi"]:
        info = calc.get_info(k)
        print(k, calc.calculate_item_nutrition(k, info["unit_mass_g"]))
