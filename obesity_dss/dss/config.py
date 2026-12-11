# -*- coding: utf-8 -*-
"""Các tham số và giả định của hệ thống. Chỉnh tại đây, không cần sửa code khác."""
import os

AGE_MIN, AGE_MAX = 18, 65

# Hệ số vận động (nhân với BMR để ra TDEE) - nguồn: Harris-Benedict/FAO-WHO-UNU
ACTIVITY_LEVELS = {
    "Ít vận động (dân văn phòng, ít tập thể thao)": 1.2,
    "Vận động nhẹ (tập 1-3 ngày/tuần)": 1.375,
    "Vận động vừa (tập 3-5 ngày/tuần)": 1.55,
    "Vận động cao (tập 6-7 ngày/tuần)": 1.725,
}

# Điều chỉnh năng lượng theo mục tiêu (kcal/ngày)
DEFICIT_KCAL = 500
SURPLUS_KCAL = 300
KCAL_PER_KG_WEIGHT_CHANGE = 7700

# Mức năng lượng tối thiểu an toàn cho người trưởng thành
MIN_KCAL = {"Nam": 1500, "Nữ": 1200}

# Tỉ lệ năng lượng từ đa lượng (% kcal) - theo khoảng AMDR của WHO/FAO
MACRO_PCT = {
    "protein": (0.15, 0.30),
    "fat": (0.20, 0.35),
    "carb": (0.45, 0.60),
}

# Chất xơ tối thiểu (g/ngày) và cholesterol tối đa (mg/ngày)
FIBER_MIN_G = {"Nam": 30, "Nữ": 25}
CHOLESTEROL_MAX_MG = 300

# Cho phép lệch so với năng lượng mục tiêu
ENERGY_TOLERANCE = 0.05

# Từ khóa món ít lành mạnh được loại mặc định
AVOID_KEYWORDS = ("chiên", "rán", "quay", "nướng mỡ")

# Đa dạng thực đơn
MIN_ITEMS = 4
MIN_GROUPS = 3
MAIN_MEALS_PER_DAY = 3

# Đường dẫn linh hoạt (hỗ trợ cả môi trường sandbox, local và docker)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE_DIR) if os.path.basename(BASE_DIR) == "dss" else BASE_DIR

DATA_DIR = os.path.join(ROOT, "data")
FOOD_MATERIALS_PATH = os.path.join(DATA_DIR, "food_materials.csv")
MON_AN_PATH = os.path.join(DATA_DIR, "MonAn.csv")
FAVORITE_PATH = os.path.join(DATA_DIR, "Favorite.csv")
CONG_THUC_PATH = os.path.join(DATA_DIR, "ChiTietCongThuc.csv")
PERSONAL_PATH = os.path.join(DATA_DIR, "personal.csv")
CATALOG_PATH = FOOD_MATERIALS_PATH
MODELS_DIR = os.path.join(ROOT, "models")
