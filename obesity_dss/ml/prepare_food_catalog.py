# -*- coding: utf-8 -*-
"""
Làm sạch bộ dữ liệu thực phẩm (food_dataset.csv) -> data/food_catalog.csv
Chạy một lần:  python ml/prepare_food_catalog.py --input food_dataset.csv
Giá trị dinh dưỡng là trên 100 g phần ăn được.
"""
import argparse, os
import pandas as pd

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

# Giá ước tính (VND / 100 g) theo nhóm - PLACEHOLDER, cần thay bằng giá thực tế khi khảo sát
PLACEHOLDER_PRICE = {
    'Ngũ cốc & khoai củ': 8000,
    'Đạm & béo': 25000,
    'Sữa & sản phẩm từ sữa': 12000,
    'Đồ ngọt & chế biến sẵn': 10000,
    'Gia vị & nước giải khát': 5000,
}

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
    df['price_vnd_per_100g'] = df['category'].map(PLACEHOLDER_PRICE)
    df['price_is_placeholder'] = True
    df = df.drop(columns=['raw_category']).reset_index(drop=True)
    df['source_group'] = df['source_group'].str.capitalize()
    df['source_note'] = 'Bộ dữ liệu gốc (food_dataset.csv)'
    df['price_vnd_per_100g'] = df['price_vnd_per_100g'].astype(float)
    return df


def add_extra_foods(df: pd.DataFrame, extra_path: str) -> pd.DataFrame:
    """Bổ sung món từ data/extra_foods.csv (rau củ quả, ...). Giá trị cần đối chiếu nguồn."""
    if not os.path.exists(extra_path):
        return df
    extra = pd.read_csv(extra_path, encoding='utf-8-sig')
    extra['price_is_placeholder'] = True
    out = pd.concat([df, extra[df.columns.intersection(extra.columns)]], ignore_index=True)
    return out

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--input', default='food_dataset.csv')
    p.add_argument('--output', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'food_catalog.csv'))
    a = p.parse_args()
    raw = pd.read_csv(a.input)
    cat = build_catalog(raw)
    cat = add_extra_foods(cat, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'extra_foods.csv'))
    cat.to_csv(a.output, index=False, encoding='utf-8-sig')
    print(f"Đã lưu {len(cat)} món -> {a.output}")
