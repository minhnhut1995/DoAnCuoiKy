# -*- coding: utf-8 -*-
"""Đọc và xử lý CSDL món ăn & nguyên liệu dinh dưỡng (không chứa mục giá/chi phí)."""
import os
import pandas as pd

try:
    from . import config as C
except (ImportError, ValueError):
    import config as C


def _resolve_path(filename: str, preferred_path: str = None) -> str:
    """Tìm đường dẫn file thực tế trong hệ thống (kiểm tra data_dir và /workspace/knowledge/)."""
    if preferred_path and os.path.exists(preferred_path):
        return preferred_path
    
    candidates = [
        os.path.join(C.DATA_DIR, filename) if C else filename,
        os.path.join(C.ROOT, filename) if C else filename,
        os.path.join("/workspace/knowledge", filename),
        filename
    ]
    for cand in candidates:
        if os.path.exists(cand):
            return cand
    return preferred_path or filename


def load_catalog(path: str = None) -> pd.DataFrame:
    """Đọc danh mục nguyên liệu/thực phẩm từ file CSV và chuẩn hóa các trường số."""
    target_path = path or (C.FOOD_MATERIALS_PATH if C else "food_materials.csv")
    actual_path = _resolve_path("food_materials.csv", target_path)
    
    if not os.path.exists(actual_path):
        cols = ["food_name", "calories", "protein", "fat", "carbohydrates", "fiber", "cholesterol", 
                "source_group", "category", "khoi_luong_1_phan"]
        return pd.DataFrame(columns=cols)

    df = pd.read_csv(actual_path, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    
    numeric_cols = ["calories", "protein", "fat", "carbohydrates", "fiber", "cholesterol"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
            
    if "khoi_luong_1_phan" not in df.columns:
        df["khoi_luong_1_phan"] = 100.0  # Mặc định 100g cho nguyên liệu
        
    if "category" not in df.columns and "source_group" in df.columns:
        df["category"] = df["source_group"]
        
    # Loại bỏ các cột liên quan đến giá nếu có trong CSV
    price_cols = [c for c in df.columns if "price" in c.lower() or "cost" in c.lower()]
    if price_cols:
        df = df.drop(columns=price_cols)
        
    return df.reset_index(drop=True)


def load_recipes(raw_materials=None):
    """
    Đọc MonAn.csv và ChiTietCongThuc.csv, trả về (recipes_dict, df_mon).
    recipes_dict[ten_mon_an] = {'khoi_luong_1_phan': float, 'ingredients': [...]}
    """
    if raw_materials is None:
        raw_materials = load_catalog()
        
    path_mon_an = _resolve_path("MonAn.csv", C.MON_AN_PATH if C else None)
    path_cong_thuc = _resolve_path("ChiTietCongThuc.csv", C.CONG_THUC_PATH if C else None)
    
    recipes_dict = {}
    df_mon = pd.DataFrame()
    
    if os.path.exists(path_mon_an) and os.path.exists(path_cong_thuc) and not raw_materials.empty:
        try:
            df_mon = pd.read_csv(path_mon_an, encoding="utf-8-sig")
            df_mon.columns = [c.strip() for c in df_mon.columns]
            df_ct = pd.read_csv(path_cong_thuc, encoding="utf-8-sig")
            df_ct.columns = [c.strip() for c in df_ct.columns]
            
            mat_dict = raw_materials.set_index("food_name").to_dict("index")
            
            for _, r_mon in df_mon.iterrows():
                ma = r_mon["ma_mon_an"]
                ten = r_mon["ten_mon_an"]
                kl = float(r_mon.get("khoi_luong_1_phan", 100.0))
                items = df_ct[df_ct["ma_mon_an"] == ma]
                ing_list = []
                for _, r_item in items.iterrows():
                    iname = r_item["ten_nguyen_lieu"]
                    ig = float(r_item["khoi_luong_nguyen_lieu"])
                    minfo = mat_dict.get(iname, {})
                    ratio = ig / 100.0
                    ing_list.append({
                        "ten_nguyen_lieu": iname,
                        "khoi_luong_g": ig,
                        "calories": round(minfo.get("calories", 0.0) * ratio, 1),
                        "protein": round(minfo.get("protein", 0.0) * ratio, 1),
                        "fat": round(minfo.get("fat", 0.0) * ratio, 1),
                        "carb": round(minfo.get("carbohydrates", 0.0) * ratio, 1),
                        "fiber": round(minfo.get("fiber", 0.0) * ratio, 1),
                        "cholesterol": round(minfo.get("cholesterol", 0.0) * ratio, 1),
                    })
                recipes_dict[ten] = {
                    "khoi_luong_1_phan": kl,
                    "ingredients": ing_list
                }
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Không thể đọc công thức từ {path_mon_an} và {path_cong_thuc}: {exc}"
            ) from exc
            
    return recipes_dict, df_mon


def load_catalog_and_materials(data_dir: str = None):
    """
    Đọc và kết hợp dữ liệu từ 3 file 3NF: MonAn.csv, ChiTietCongThuc.csv và food_materials.csv.
    Trả về 4-tuple: (combined_catalog, raw_materials, recipes_dict, df_mon).
    """
    raw_materials = load_catalog()
    recipes_dict, df_mon = load_recipes(raw_materials)
    
    path_mon_an = _resolve_path("MonAn.csv", C.MON_AN_PATH if C else None)
    path_cong_thuc = _resolve_path("ChiTietCongThuc.csv", C.CONG_THUC_PATH if C else None)
    
    if os.path.exists(path_mon_an) and os.path.exists(path_cong_thuc) and not raw_materials.empty:
        try:
            df_ct = pd.read_csv(path_cong_thuc, encoding="utf-8-sig")
            df_ct.columns = [c.strip() for c in df_ct.columns]
            mat_dict = raw_materials.set_index("food_name").to_dict("index")
            dishes = []
            
            for _, row_mon in df_mon.iterrows():
                ma_mon = row_mon["ma_mon_an"]
                ten_mon = row_mon["ten_mon_an"]
                kl_1_phan = float(row_mon.get("khoi_luong_1_phan", 100.0))
                
                recipe_items = df_ct[df_ct["ma_mon_an"] == ma_mon]
                
                cal, prot, fat, carb, fib, chol = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
                main_ing_g = -1.0
                source_group = "Khác"
                category = "Khác"
                
                if not recipe_items.empty:
                    for _, r_item in recipe_items.iterrows():
                        ing_name = r_item["ten_nguyen_lieu"]
                        ing_g = float(r_item["khoi_luong_nguyen_lieu"])
                        if ing_name in mat_dict:
                            m_info = mat_dict[ing_name]
                            ratio = ing_g / 100.0
                            cal += m_info.get("calories", 0.0) * ratio
                            prot += m_info.get("protein", 0.0) * ratio
                            fat += m_info.get("fat", 0.0) * ratio
                            carb += m_info.get("carbohydrates", 0.0) * ratio
                            fib += m_info.get("fiber", 0.0) * ratio
                            chol += m_info.get("cholesterol", 0.0) * ratio
                            if ing_g > main_ing_g:
                                main_ing_g = ing_g
                                source_group = m_info.get("source_group", "Khác")
                                category = m_info.get("category", source_group)
                
                scale_100g = 100.0 / kl_1_phan if kl_1_phan > 0 else 1.0
                dishes.append({
                    "food_name": ten_mon,
                    "source_group": source_group,
                    "category": category,
                    "khoi_luong_1_phan": kl_1_phan,
                    "calories": round(cal * scale_100g, 1),
                    "protein": round(prot * scale_100g, 1),
                    "fat": round(fat * scale_100g, 1),
                    "carbohydrates": round(carb * scale_100g, 1),
                    "fiber": round(fib * scale_100g, 1),
                    "cholesterol": round(chol * scale_100g, 1),
                })
                
            catalog_dishes = pd.DataFrame(dishes)
            combined_catalog = pd.concat([catalog_dishes, raw_materials], ignore_index=True).drop_duplicates(subset=["food_name"])
            return combined_catalog.reset_index(drop=True), raw_materials, recipes_dict, df_mon
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Không thể tạo danh mục món ăn từ {path_mon_an} và {path_cong_thuc}: {exc}"
            ) from exc
            
    return raw_materials, raw_materials, recipes_dict, df_mon
