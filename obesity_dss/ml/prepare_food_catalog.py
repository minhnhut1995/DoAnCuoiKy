# -*- coding: utf-8 -*-
"""Chuẩn hóa và phân loại thực phẩm trước khi lưu vào data/food_materials.csv."""
import argparse
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
FOOD_MATERIALS_PATH = os.path.join(DATA_DIR, "food_materials.csv")
RECIPE_PATH = os.path.join(DATA_DIR, "ChiTietCongThuc.csv")

CATEGORY_MAP = {
    'ngũ cốc và sản phẩm chế biến từ chúng': 'Ngũ cốc & khoai củ',
    'khoai củ và các sản phẩm chế biến từ chúng': 'Ngũ cốc & khoai củ',
    'hạt, quả giàu protein, chất béo và chế phẩm': 'Đạm & béo',
    'thịt và sản phẩm chế biến': 'Đạm & béo',
    'thủy sản và sản phẩm chế biến': 'Đạm & béo',
    'trứng và sản phẩm chế biến': 'Đạm & béo',
    'sữa và sản phẩm chế biến': 'Sữa & sản phẩm từ sữa',
    'đồ hộp': 'Đồ ngọt & chế biến sẵn',
    'đồ ngọt (đường, bánh, mứt, kẹo)': 'Đồ ngọt & chế biến sẵn',
    'gia vị, nước chấm': 'Gia vị & nước giải khát',
    'nước giải khát': 'Gia vị & nước giải khát',
    'rau củ quả (bổ sung)': 'Rau củ & trái cây',
}

INGREDIENT_GROUP_KEYWORDS = ("thịt", "thủy sản", "ngũ cốc", "khoai củ", "trứng", "gia vị")


def to_float(s):
    return pd.to_numeric(pd.Series(s).astype(str).str.replace(',', '.', regex=False), errors='coerce')

def build_catalog(raw: pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame({
        'food_name': raw['TÊN THỨC ĂN'].astype(str).str.strip(),
        'calories': to_float(raw['Calories (kcal)']),
        'protein': to_float(raw['Protein (g)']),
        'fat': to_float(raw['Fat (g)']),
        'carbohydrates': to_float(raw['Carbonhydrates (g)']),
        'fiber': to_float(raw['Chất xơ (g)']),
        'cholesterol': to_float(raw['Cholesterol (mg)']),
        'raw_category': raw['Loại'].astype(str).str.strip().str.lower(),
    })
    df['source_group'] = df['raw_category']          # nhóm gốc, dùng để loại trừ (vd: thủy sản)
    df['category'] = df['raw_category'].map(CATEGORY_MAP)
    df = df.dropna(subset=['calories', 'protein', 'fat', 'carbohydrates', 'fiber', 'category'])
    df = df.drop(columns=['raw_category']).reset_index(drop=True)
    df['source_group'] = df['source_group'].str.capitalize()
    return df


def classify_material_role(row):
    source_group = str(row.get("source_group", "")).strip().casefold()
    if "nước giải khát" in source_group:
        return "Giải khát"
    if row.get("food_type") == "Nguyên liệu chế biến":
        return "Nguyên liệu"
    return "Món phụ"


def classify_catalog(catalog: pd.DataFrame, ingredient_names=()) -> pd.DataFrame:
    """Gắn nhãn nguyên liệu/ăn trực tiếp và vai trò cho các dòng food materials."""
    names = {str(name).strip() for name in ingredient_names}
    classified = catalog.drop(
        columns=["price_vnd_per_100g", "price_is_placeholder", "source_note"],
        errors="ignore",
    ).copy()
    classified["food_type"] = classified.apply(
        lambda row: (
            "Nguyên liệu chế biến"
            if str(row.get("food_name", "")).strip() in names
            or any(
                keyword in str(row.get("source_group", "")).casefold()
                for keyword in INGREDIENT_GROUP_KEYWORDS
            )
            else "Thực phẩm ăn trực tiếp"
        ),
        axis=1,
    )
    classified["meal_role"] = classified.apply(classify_material_role, axis=1)
    return classified


def classify_dish_role(name, portion_g, recipe_groups, main_source_group):
    """Phân loại món có công thức thành món chính, món phụ hoặc giải khát."""
    name_lower = str(name).strip().casefold()
    if "nước giải khát" in str(main_source_group).casefold() or any(
        name_lower.startswith(prefix)
        for prefix in ("nước ép", "nước ngọt", "nước dừa", "sinh tố", "trà ", "bia ", "rượu ")
    ):
        return "Giải khát"
    if any(word in name_lower for word in ("chè", "kem", "bánh ngọt", "mứt", "kẹo")):
        return "Món phụ"

    groups = {group.casefold() for group in recipe_groups}
    has_staple = any("ngũ cốc" in group or "khoai củ" in group for group in groups)
    has_protein = any(
        word in group
        for group in groups
        for word in ("thịt", "thủy sản", "trứng", "sữa", "hạt")
    )
    if portion_g >= 150 and (has_staple or has_protein):
        return "Món chính"
    return "Món phụ"


def add_extra_foods(df: pd.DataFrame, extra_path: str) -> pd.DataFrame:
    """Bổ sung thực phẩm từ data/extra_foods.csv (rau củ quả, ...)."""
    if not os.path.exists(extra_path):
        return df
    extra = pd.read_csv(extra_path, encoding='utf-8-sig')
    out = pd.concat([df, extra[df.columns.intersection(extra.columns)]], ignore_index=True)
    return out

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument(
        '--input',
        help='CSV nguồn gốc (nếu bỏ trống, cập nhật phân loại cho food_materials.csv hiện tại)',
    )
    p.add_argument('--output', default=FOOD_MATERIALS_PATH)
    a = p.parse_args()
    cat = (
        build_catalog(pd.read_csv(a.input, encoding='utf-8-sig'))
        if a.input
        else pd.read_csv(a.output, encoding='utf-8-sig')
    )
    cat = add_extra_foods(cat, os.path.join(DATA_DIR, 'extra_foods.csv'))
    ingredient_names = ()
    if os.path.exists(RECIPE_PATH):
        recipes = pd.read_csv(RECIPE_PATH, encoding='utf-8-sig')
        if "ten_nguyen_lieu" in recipes.columns:
            ingredient_names = recipes["ten_nguyen_lieu"].dropna().astype(str).str.strip()
    cat = classify_catalog(cat, ingredient_names)
    cat.to_csv(a.output, index=False, encoding='utf-8-sig')
    print(f"Đã lưu {len(cat)} món -> {a.output}")
