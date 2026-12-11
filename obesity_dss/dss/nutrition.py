# -*- coding: utf-8 -*-
"""Tính BMI, BMR, TDEE, mục tiêu năng lượng và chỉ tiêu dinh dưỡng."""
try:
    from . import config as C
except (ImportError, ValueError):
    import config as C


def bmi(weight_kg: float, height_cm: float) -> float:
    if height_cm <= 0:
        return 0.0
    return weight_kg / ((height_cm / 100) ** 2)


def goal_from_weights(current_weight: float, target_weight: float) -> str:
    """Xác định mục tiêu dựa trên cân nặng hiện tại và cân nặng mục tiêu."""
    difference = target_weight - current_weight
    if abs(difference) < 0.5:
        return "Duy trì cân nặng"
    return "Tăng cân" if difference > 0 else "Giảm cân"


def bmi_category(value: float):
    """Phân loại BMI theo ngưỡng dùng trong ứng dụng gốc (WHO châu Á)."""
    if value < 18.5:
        return "Thiếu cân", "Thấp"
    if value < 23.0:
        return "Bình thường", "Trung bình"
    if value < 25.0:
        return "Thừa cân / tiền béo phì", "Tăng nhẹ"
    if value < 30.0:
        return "Béo phì độ I", "Cao"
    return "Béo phì độ II", "Rất cao"


def bmr_mifflin(sex: str, weight_kg: float, height_cm: float, age: int) -> float:
    """Mifflin-St Jeor (1990): công thức ước tính năng lượng nghỉ cơ bản."""
    base = 10 * weight_kg + 6.25 * height_cm - 5 * age
    is_male = str(sex).strip().lower() in ["nam", "male", "m"]
    return base + 5 if is_male else base - 161


def build_targets(sex, age, height_cm, weight_kg, activity_label, goal) -> dict:
    """Trả về nhu cầu năng lượng và chỉ tiêu đa lượng (gam/ngày) cho mục tiêu đã chọn."""
    is_male = str(sex).strip().lower() in ["nam", "male", "m"]
    sex_key = "Nam" if is_male else "Nữ"
    
    bmr = bmr_mifflin(sex_key, weight_kg, height_cm, age)
    act_factor = C.ACTIVITY_LEVELS.get(activity_label, 1.375) if C else 1.375
    tdee = bmr * act_factor

    adjust = {
        "Duy trì cân nặng": 0,
        "Giảm cân": -getattr(C, "DEFICIT_KCAL", 500),
        "Tăng cân": getattr(C, "SURPLUS_KCAL", 300)
    }.get(goal, 0)
    
    raw_kcal = tdee + adjust
    floor = C.MIN_KCAL.get(sex_key, 1200) if C else (1500 if is_male else 1200)
    kcal = max(raw_kcal, floor)

    macro_pct = getattr(C, "MACRO_PCT", {
        "protein": (0.15, 0.30),
        "fat": (0.20, 0.35),
        "carb": (0.45, 0.60)
    }) if C else {
        "protein": (0.15, 0.30),
        "fat": (0.20, 0.35),
        "carb": (0.45, 0.60)
    }

    p_lo, p_hi = macro_pct["protein"]
    f_lo, f_hi = macro_pct["fat"]
    c_lo, c_hi = macro_pct["carb"]

    fiber_min = C.FIBER_MIN_G.get(sex_key, 25) if C else (30 if is_male else 25)
    chol_max = getattr(C, "CHOLESTEROL_MAX_MG", 300) if C else 300

    return {
        "goal": goal,
        "bmr": round(bmr),
        "tdee": round(tdee),
        "kcal_raw": round(raw_kcal),
        "kcal": round(kcal),
        "floored": raw_kcal < floor,
        "protein_min": round(kcal * p_lo / 4, 1),   # 1 g protein ~ 4 kcal
        "protein_max": round(kcal * p_hi / 4, 1),
        "fat_min": round(kcal * f_lo / 9, 1),       # 1 g chất béo ~ 9 kcal
        "fat_max": round(kcal * f_hi / 9, 1),
        "carb_min": round(kcal * c_lo / 4, 1),      # 1 g carb ~ 4 kcal
        "carb_max": round(kcal * c_hi / 4, 1),
        "fiber_min": fiber_min,
        "chol_max": chol_max,
    }


def check_age_eligibility(age: int):
    """Kiểm tra độ tuổi được hỗ trợ."""
    age_min = getattr(C, "AGE_MIN", 18) if C else 18
    age_max = getattr(C, "AGE_MAX", 65) if C else 65

    if age < age_min or age > age_max:
        return False, f"Hệ thống chỉ hỗ trợ người từ {age_min} đến {age_max} tuổi."
    return True, "Đủ điều kiện áp dụng hệ thống."
