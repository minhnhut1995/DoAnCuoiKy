# -*- coding: utf-8 -*-
"""Đọc và xử lý CSDL món ăn & nguyên liệu dinh dưỡng (không chứa mục giá/chi phí)."""
import os
import tempfile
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


def _annotate_materials(raw_materials, ingredient_names=()):
    ingredient_names = {str(name).strip() for name in ingredient_names}
    ingredient_groups = ("thịt", "thủy sản", "ngũ cốc", "khoai củ", "trứng", "gia vị")
    classified = raw_materials.copy()
    classified["food_type"] = classified.apply(
        lambda row: (
            "Nguyên liệu chế biến"
            if str(row.get("food_name", "")).strip() in ingredient_names
            or any(
                keyword in str(row.get("source_group", "")).casefold()
                for keyword in ingredient_groups
            )
            else "Thực phẩm ăn trực tiếp"
        ),
        axis=1,
    )
    classified["meal_role"] = classified.apply(
        lambda row: _classify_material_role(row), axis=1
    )
    return classified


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

    details_path = _resolve_path("ChiTietCongThuc.csv", C.CONG_THUC_PATH if C else None)
    ingredient_names = ()
    if os.path.exists(details_path):
        details = pd.read_csv(details_path, encoding="utf-8-sig")
        if "ten_nguyen_lieu" in details.columns:
            ingredient_names = details["ten_nguyen_lieu"].dropna().astype(str).str.strip()
    return _annotate_materials(df.reset_index(drop=True), ingredient_names)


def load_recipes(raw_materials=None):
    """
    Đọc MonAn.csv, Favorite.csv và ChiTietCongThuc.csv, trả về (recipes_dict, df_mon).
    recipes_dict[ten_mon_an] = {'khoi_luong_1_phan': float, 'ingredients': [...]}
    """
    if raw_materials is None:
        raw_materials = load_catalog()
        
    path_mon_an = _resolve_path("MonAn.csv", C.MON_AN_PATH if C else None)
    path_favorite = _resolve_path("Favorite.csv", C.FAVORITE_PATH if C else None)
    path_cong_thuc = _resolve_path("ChiTietCongThuc.csv", C.CONG_THUC_PATH if C else None)
    
    recipes_dict = {}
    df_mon = pd.DataFrame()
    
    if os.path.exists(path_mon_an) and os.path.exists(path_cong_thuc) and not raw_materials.empty:
        try:
            df_mon = pd.read_csv(path_mon_an, encoding="utf-8-sig")
            df_mon.columns = [c.strip() for c in df_mon.columns]
            if os.path.exists(path_favorite):
                df_favorite = pd.read_csv(path_favorite, encoding="utf-8-sig")
                df_favorite.columns = [c.strip() for c in df_favorite.columns]
                if list(df_favorite.columns) != list(df_mon.columns):
                    raise ValueError("Favorite.csv phải có cùng cấu trúc cột với MonAn.csv.")
                df_mon = pd.concat([df_mon, df_favorite], ignore_index=True)
            df_ct = pd.read_csv(path_cong_thuc, encoding="utf-8-sig")
            df_ct.columns = [c.strip() for c in df_ct.columns]
            
            mat_dict = raw_materials.set_index("food_name").to_dict("index")
            
            for _, r_mon in df_mon.iterrows():
                ma = r_mon["ma_mon_an"]
                ten = r_mon["ten_mon_an"]
                kl = float(r_mon.get("khoi_luong_1_phan", 100.0))
                items = df_ct[df_ct["ma_mon_an"].astype(str) == str(ma)]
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


def _write_csv_updates(updates):
    original_contents = {}
    temporary_paths = {}
    replaced_paths = []
    try:
        for path, frame in updates.items():
            with open(path, "rb") as source:
                original_contents[path] = source.read()
            fd, temp_path = tempfile.mkstemp(
                prefix=".favorite-", suffix=".csv", dir=os.path.dirname(path) or "."
            )
            temporary_paths[path] = temp_path
            with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as output:
                frame.to_csv(output, index=False)
        for path, temp_path in temporary_paths.items():
            os.replace(temp_path, path)
            replaced_paths.append(path)
    except OSError:
        for path in replaced_paths:
            fd, restore_path = tempfile.mkstemp(
                prefix=".favorite-restore-", suffix=".csv", dir=os.path.dirname(path) or "."
            )
            with os.fdopen(fd, "wb") as backup:
                backup.write(original_contents[path])
            os.replace(restore_path, path)
        raise
    finally:
        for temp_path in temporary_paths.values():
            if os.path.exists(temp_path):
                os.unlink(temp_path)


def _next_favorite_id(favorites):
    numbers = pd.to_numeric(
        favorites["ma_mon_an"].astype(str).str.extract(r"^FAV-(\d+)$")[0],
        errors="coerce",
    )
    return f"FAV-{(int(numbers.max()) if numbers.notna().any() else 0) + 1:06d}"


def add_existing_dish_to_favorites(
    dish_id, favorite_path=None, mon_an_path=None, recipe_path=None
):
    """Copy an existing MonAn row and its recipe into Favorite with a distinct ID."""
    favorite_path = favorite_path or (C.FAVORITE_PATH if C else "Favorite.csv")
    mon_an_path = mon_an_path or (C.MON_AN_PATH if C else "MonAn.csv")
    recipe_path = recipe_path or (C.CONG_THUC_PATH if C else "ChiTietCongThuc.csv")
    dishes = pd.read_csv(mon_an_path, encoding="utf-8-sig")
    favorites = pd.read_csv(favorite_path, encoding="utf-8-sig")
    recipes = pd.read_csv(recipe_path, encoding="utf-8-sig")
    if list(favorites.columns) != list(dishes.columns):
        raise ValueError("Favorite.csv phải có cùng cấu trúc cột với MonAn.csv.")

    source_rows = dishes[dishes["ma_mon_an"].astype(str) == str(dish_id)]
    if source_rows.empty:
        raise ValueError(f"Không tìm thấy món ăn có mã '{dish_id}' trong MonAn.")
    source = source_rows.iloc[0].copy()
    name = str(source["ten_mon_an"]).strip()
    existing_names = favorites["ten_mon_an"].astype(str).str.strip().str.casefold()
    if name.casefold() in set(existing_names):
        raise ValueError(f"Món ăn '{name}' đã có trong Favorite.")

    source_recipe = recipes[recipes["ma_mon_an"].astype(str) == str(dish_id)]
    if source_recipe.empty:
        raise ValueError(f"Không tìm thấy công thức chi tiết cho món '{name}'.")
    favorite_id = _next_favorite_id(favorites)
    source["ma_mon_an"] = favorite_id
    favorites = pd.concat([favorites, source.to_frame().T], ignore_index=True)
    source_recipe = source_recipe.copy()
    source_recipe["ma_mon_an"] = favorite_id
    recipes = pd.concat([recipes, source_recipe], ignore_index=True)
    _write_csv_updates({favorite_path: favorites, recipe_path: recipes})
    return favorite_id


def update_favorite_in_csv(
    favorite_id, dish_name, portion_g, favorite_path=None, mon_an_path=None
):
    """Update a Favorite dish's name and portion, without changing its recipe."""
    favorite_path = favorite_path or (C.FAVORITE_PATH if C else "Favorite.csv")
    mon_an_path = mon_an_path or (C.MON_AN_PATH if C else "MonAn.csv")
    name = str(dish_name).strip()
    portion = float(portion_g)
    if not name:
        raise ValueError("Tên món ăn không được để trống.")
    if portion <= 0:
        raise ValueError("Khối lượng món ăn phải lớn hơn 0.")

    favorites = pd.read_csv(favorite_path, encoding="utf-8-sig")
    dishes = pd.read_csv(mon_an_path, encoding="utf-8-sig")
    selected = favorites["ma_mon_an"].astype(str) == str(favorite_id)
    if not selected.any():
        raise ValueError(f"Không tìm thấy món có mã '{favorite_id}' trong Favorite.")
    current_name = str(favorites.loc[selected, "ten_mon_an"].iloc[0]).strip()
    if (
        name.casefold() != current_name.casefold()
        and name.casefold() in set(dishes["ten_mon_an"].astype(str).str.strip().str.casefold())
    ):
        raise ValueError(f"Tên món '{name}' đã tồn tại trong MonAn.")
    other_favorites = favorites.loc[~selected, "ten_mon_an"].astype(str).str.strip().str.casefold()
    if name.casefold() in set(other_favorites):
        raise ValueError(f"Tên món '{name}' đã tồn tại trong Favorite.")

    favorites.loc[selected, "ten_mon_an"] = name
    favorites.loc[selected, "khoi_luong_1_phan"] = portion
    _write_csv_updates({favorite_path: favorites})


def delete_favorite_from_csv(favorite_id, favorite_path=None, recipe_path=None):
    """Delete a Favorite row and all recipe rows linked to its Favorite ID."""
    favorite_path = favorite_path or (C.FAVORITE_PATH if C else "Favorite.csv")
    recipe_path = recipe_path or (C.CONG_THUC_PATH if C else "ChiTietCongThuc.csv")
    favorites = pd.read_csv(favorite_path, encoding="utf-8-sig")
    recipes = pd.read_csv(recipe_path, encoding="utf-8-sig")
    selected = favorites["ma_mon_an"].astype(str) == str(favorite_id)
    if not selected.any():
        raise ValueError(f"Không tìm thấy món có mã '{favorite_id}' trong Favorite.")
    favorites = favorites.loc[~selected].reset_index(drop=True)
    recipes = recipes.loc[
        recipes["ma_mon_an"].astype(str) != str(favorite_id)
    ].reset_index(drop=True)
    _write_csv_updates({favorite_path: favorites, recipe_path: recipes})


def save_recipe_to_csv(
    dish_name, portion_g, ingredients, mon_an_path=None, recipe_path=None, favorite_path=None
):
    """Append a user-created dish to Favorite.csv and its ingredients to ChiTietCongThuc.csv."""
    mon_an_path = mon_an_path or (C.MON_AN_PATH if C else "MonAn.csv")
    recipe_path = recipe_path or (C.CONG_THUC_PATH if C else "ChiTietCongThuc.csv")
    favorite_path = favorite_path or (C.FAVORITE_PATH if C else "Favorite.csv")
    name = str(dish_name).strip()
    portion = float(portion_g)
    if not name:
        raise ValueError("Tên món ăn không được để trống.")
    if portion <= 0:
        raise ValueError("Khối lượng món ăn phải lớn hơn 0.")
    if not ingredients:
        raise ValueError("Công thức phải có ít nhất một nguyên liệu.")

    dishes = pd.read_csv(mon_an_path, encoding="utf-8-sig")
    favorites = pd.read_csv(favorite_path, encoding="utf-8-sig")
    recipes = pd.read_csv(recipe_path, encoding="utf-8-sig")
    if list(favorites.columns) != list(dishes.columns):
        raise ValueError("Favorite.csv phải có cùng cấu trúc cột với MonAn.csv.")
    existing_names = dishes["ten_mon_an"].astype(str).str.strip().str.casefold()
    if name.casefold() in set(existing_names):
        raise ValueError(f"Món ăn '{name}' đã tồn tại trong MonAn.")
    favorite_names = favorites["ten_mon_an"].astype(str).str.strip().str.casefold()
    if name.casefold() in set(favorite_names):
        raise ValueError(f"Món ăn '{name}' đã tồn tại trong Favorite.")

    ingredient_ids = {}
    for _, row in recipes.drop_duplicates("ten_nguyen_lieu").iterrows():
        ingredient_ids[str(row["ten_nguyen_lieu"])] = int(row["ma_nguyen_lieu"])
    max_ingredient_id = pd.to_numeric(recipes["ma_nguyen_lieu"], errors="coerce").max()
    next_ingredient_id = int(max_ingredient_id) if pd.notna(max_ingredient_id) else 0
    next_dish_id = _next_favorite_id(favorites)

    recipe_rows = []
    seen_ingredients = set()
    for item in ingredients:
        ingredient_name = str(item.get("ten_nguyen_lieu", "")).strip()
        grams = float(item.get("khoi_luong_g", 0.0))
        if not ingredient_name or grams <= 0:
            raise ValueError("Mỗi nguyên liệu phải có tên và khối lượng lớn hơn 0.")
        if ingredient_name in seen_ingredients:
            raise ValueError(f"Nguyên liệu '{ingredient_name}' bị lặp trong công thức.")
        seen_ingredients.add(ingredient_name)
        if ingredient_name not in ingredient_ids:
            next_ingredient_id += 1
            ingredient_ids[ingredient_name] = next_ingredient_id
        recipe_rows.append({
            "ma_mon_an": next_dish_id,
            "ma_nguyen_lieu": ingredient_ids[ingredient_name],
            "ten_nguyen_lieu": ingredient_name,
            "khoi_luong_nguyen_lieu": grams,
        })

    favorites = pd.concat([
        favorites,
        pd.DataFrame([{
            "ma_mon_an": next_dish_id,
            "ten_mon_an": name,
            "khoi_luong_1_phan": portion,
        }]),
    ], ignore_index=True)
    recipes = pd.concat([recipes, pd.DataFrame(recipe_rows, columns=recipes.columns)], ignore_index=True)

    _write_csv_updates({favorite_path: favorites, recipe_path: recipes})
    return next_dish_id


def load_catalog_and_materials(data_dir: str = None):
    """
    Đọc và kết hợp MonAn.csv, Favorite.csv, ChiTietCongThuc.csv và food_materials.csv.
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
            ingredient_names = set(
                df_ct["ten_nguyen_lieu"].dropna().astype(str).str.strip()
            )
            raw_materials = _annotate_materials(raw_materials, ingredient_names)
            dishes = []
            
            for _, row_mon in df_mon.iterrows():
                ma_mon = row_mon["ma_mon_an"]
                ten_mon = row_mon["ten_mon_an"]
                kl_1_phan = float(row_mon.get("khoi_luong_1_phan", 100.0))
                
                recipe_items = df_ct[df_ct["ma_mon_an"].astype(str) == str(ma_mon)]
                
                cal, prot, fat, carb, fib, chol = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
                main_ing_g = -1.0
                source_group = "Khác"
                category = "Khác"
                recipe_groups = set()
                
                if not recipe_items.empty:
                    for _, r_item in recipe_items.iterrows():
                        ing_name = r_item["ten_nguyen_lieu"]
                        ing_g = float(r_item["khoi_luong_nguyen_lieu"])
                        if ing_name in mat_dict:
                            m_info = mat_dict[ing_name]
                            recipe_groups.add(str(m_info.get("source_group", "")))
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
                meal_role = _classify_dish_role(
                    ten_mon, kl_1_phan, recipe_groups, source_group
                )
                dishes.append({
                    "food_name": ten_mon,
                    "source_group": source_group,
                    "category": category,
                    "food_type": "Món chế biến",
                    "meal_role": meal_role,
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


def _classify_material_role(row):
    source_group = str(row.get("source_group", "")).strip().casefold()
    category = str(row.get("category", "")).strip().casefold()
    if "nước giải khát" in source_group:
        return "Giải khát"
    if row.get("food_type") == "Nguyên liệu chế biến":
        return "Nguyên liệu"
    if "đồ ngọt" in source_group or "đồ ngọt" in category:
        return "Món phụ"
    return "Món phụ"


def _classify_dish_role(name, portion_g, recipe_groups, main_source_group):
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
