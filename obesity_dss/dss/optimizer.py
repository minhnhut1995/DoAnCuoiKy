# -*- coding: utf-8 -*-
"""Bài toán tối ưu thực đơn 1 ngày (Integer Linear Programming, PuLP + CBC) - Không có mục giá/chi phí."""
import numpy as np
import pandas as pd
import pulp

try:
    from . import config as C
except (ImportError, ValueError):
    try:
        import config as C
    except ImportError:
        C = None


ENERGY_TOLERANCE = getattr(C, "ENERGY_TOLERANCE", 0.05) if C else 0.05
MIN_ITEMS = getattr(C, "MIN_ITEMS", 4) if C else 4
MIN_GROUPS = getattr(C, "MIN_GROUPS", 3) if C else 3

STEP_G = 5
K = STEP_G / 100.0

MAX_G = 300
SPICE_MAX_G = 15
DRINK_MAX_G = 200
MIN_G_IF_CHOSEN = 25

GROUP_MAX_G = {
    "Đồ ngọt & chế biến sẵn": 100,
}

PRESETS = {
    "Cân bằng dinh dưỡng": {"energy": 1.0, "macros": 0.5},
    "Sát mục tiêu calories": {"energy": 1.0, "macros": 0.05},
}

BLOCKS = ["energy", "macro", "fiber", "cholesterol", "diversity", "meal_roles"]
BLOCK_NAMES_VI = {
    "energy": "năng lượng mục tiêu",
    "macro": "tỉ lệ đạm/béo/carb",
    "fiber": "chất xơ tối thiểu",
    "cholesterol": "cholesterol tối đa",
    "diversity": "đa dạng món/nhóm",
    "meal_roles": "số lượng món chính",
}


def filter_foods(catalog, excluded_foods=(), excluded_groups=()):
    if catalog is None or catalog.empty:
        return catalog
    
    cat_col = "source_group" if "source_group" in catalog.columns else ("category" if "category" in catalog.columns else None)
    
    mask = ~catalog["food_name"].isin(list(excluded_foods))
    if "food_type" in catalog.columns:
        mask &= catalog["food_type"] != "Nguyên liệu chế biến"
    if cat_col:
        mask &= ~catalog[cat_col].isin(list(excluded_groups))
        
    return catalog[mask].reset_index(drop=True)


def _item_caps_units(df):
    """Số bước 5 g tối đa cho từng món, xử lý an toàn khi nhóm có giá trị khuyết (NaN)."""
    cat_col = "source_group" if "source_group" in df.columns else ("category" if "category" in df.columns else None)
    sg = df[cat_col].astype(str).str.lower() if cat_col else pd.Series([""] * len(df))
    
    caps_g = np.full(len(df), MAX_G, dtype=float)
    caps_g[sg.str.startswith("gia vị", na=False).values] = SPICE_MAX_G
    caps_g[sg.str.startswith("nước giải khát", na=False).values] = DRINK_MAX_G
    return (caps_g // STEP_G).astype(int)


def _solve(
    df,
    t,
    min_items,
    min_groups,
    max_items=None,
    weights=1.0,
    skip=(),
    no_goods=(),
    time_limit=20,
    main_meals=None,
    min_main_dishes=0,
):
    n = len(df)
    if n == 0:
        return None

    cat_col = "category" if "category" in df.columns else ("source_group" if "source_group" in df.columns else None)

    kcal = df["calories"].values * K
    prot = df["protein"].values * K
    fat = df["fat"].values * K
    carb = df["carbohydrates"].values * K
    fib = df["fiber"].values * K
    chol = df["cholesterol"].values * K
    caps = _item_caps_units(df)
    min_units = MIN_G_IF_CHOSEN // STEP_G

    prob = pulp.LpProblem("menu", pulp.LpMinimize)

    y = [pulp.LpVariable(f"y_{i}", 0, 1, pulp.LpBinary) for i in range(n)]
    x = [pulp.LpVariable(f"x_{i}", 0, int(caps[i]), pulp.LpInteger) for i in range(n)]

    for i in range(n):
        prob += x[i] <= int(caps[i]) * y[i]
        prob += x[i] >= min_units * y[i]

    E = pulp.lpSum(kcal[i] * x[i] for i in range(n))
    dp = pulp.LpVariable("dev_pos", 0, None, pulp.LpContinuous)
    dm = pulp.LpVariable("dev_neg", 0, None, pulp.LpContinuous)
    prob += E - t["kcal"] == dp - dm

    if "energy" not in skip:
        tol = getattr(C, "ENERGY_TOLERANCE", ENERGY_TOLERANCE) if C else ENERGY_TOLERANCE
        prob += E >= t["kcal"] * (1 - tol)
        prob += E <= t["kcal"] * (1 + tol)

    macro_penalty = 0
    if "macro" not in skip:
        P = pulp.lpSum(prot[i] * x[i] for i in range(n))
        F = pulp.lpSum(fat[i] * x[i] for i in range(n))
        Cb = pulp.lpSum(carb[i] * x[i] for i in range(n))
        prob += P >= t["protein_min"]
        prob += P <= t["protein_max"]
        prob += F >= t["fat_min"]
        prob += F <= t["fat_max"]
        prob += Cb >= t["carb_min"]
        prob += Cb <= t["carb_max"]
        p_mid = (t["protein_min"] + t["protein_max"]) / 2
        f_mid = (t["fat_min"] + t["fat_max"]) / 2
        c_mid = (t["carb_min"] + t["carb_max"]) / 2
        p_dev = pulp.LpVariable("protein_deviation", 0, None, pulp.LpContinuous)
        f_dev = pulp.LpVariable("fat_deviation", 0, None, pulp.LpContinuous)
        c_dev = pulp.LpVariable("carb_deviation", 0, None, pulp.LpContinuous)
        prob += P - p_mid <= p_dev
        prob += p_mid - P <= p_dev
        prob += F - f_mid <= f_dev
        prob += f_mid - F <= f_dev
        prob += Cb - c_mid <= c_dev
        prob += c_mid - Cb <= c_dev
        macro_penalty = 4 * (p_dev + c_dev) + 9 * f_dev

    if "fiber" not in skip:
        prob += pulp.lpSum(fib[i] * x[i] for i in range(n)) >= t["fiber_min"]

    if "cholesterol" not in skip:
        prob += pulp.lpSum(chol[i] * x[i] for i in range(n)) <= t["chol_max"]

    if cat_col:
        for g, cap_g in GROUP_MAX_G.items():
            idx = df.index[df[cat_col] == g].tolist()
            if idx:
                prob += pulp.lpSum(x[i] for i in idx) <= cap_g / STEP_G

    if "diversity" not in skip:
        prob += pulp.lpSum(y) >= min_items
        if max_items is not None:
            prob += pulp.lpSum(y) <= max_items
        if cat_col:
            groups = sorted(df[cat_col].unique())
            zs = []
            for gi, g in enumerate(groups):
                z = pulp.LpVariable(f"z_{gi}", 0, 1, pulp.LpBinary)
                idx = df.index[df[cat_col] == g].tolist()
                prob += pulp.lpSum(y[i] for i in idx) >= z
                zs.append(z)
            prob += pulp.lpSum(zs) >= min(min_groups, len(groups))

    if (
        (main_meals is not None or min_main_dishes > 0)
        and "meal_roles" not in skip
    ):
        if "meal_role" not in df.columns:
            return None
        main_indices = df.index[df["meal_role"] == "Món chính"].tolist()
        main_dish_count = pulp.lpSum(y[i] for i in main_indices)
        if main_meals is not None:
            prob += main_dish_count == int(main_meals)
        prob += main_dish_count >= int(min_main_dishes)

    # Loại các phương án đã tìm (no-good cut)
    for S in no_goods:
        Sset = set(S)
        prob += (pulp.lpSum(y[i] for i in S)
                 - pulp.lpSum(y[i] for i in range(n) if i not in Sset)) <= len(S) - 1

    if isinstance(weights, dict):
        energy_weight = weights.get("energy", 1.0)
        macro_weight = weights.get("macros", 0.0)
    else:
        energy_weight = float(weights)
        macro_weight = 0.0
    prob += energy_weight * (dp + dm) + macro_weight * macro_penalty

    prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit))
    if pulp.LpStatus[prob.status] != "Optimal":
        return None

    chosen = [i for i in range(n)
              if y[i].value() is not None and y[i].value() > 0.5 and x[i].value() > 0.5]

    items = []
    totals = {"kcal": 0.0, "protein": 0.0, "fat": 0.0, "carb": 0.0, "fiber": 0.0, "chol": 0.0}
    for i in chosen:
        grams = int(round(x[i].value())) * STEP_G
        f = grams / 100
        row = df.iloc[i]
        item = {
            "index": i,
            "food": row["food_name"],
            "group": row[cat_col] if cat_col else "Khác",
            "meal_role": row.get("meal_role", "Món chính"),
            "grams": grams,
            "kcal": round(row["calories"] * f),
            "protein": round(row["protein"] * f, 1),
            "fat": round(row["fat"] * f, 1),
            "carb": round(row["carbohydrates"] * f, 1),
            "fiber": round(row["fiber"] * f, 1),
            "chol": round(row["cholesterol"] * f, 1),
        }
        items.append(item)
        totals["kcal"] += row["calories"] * f
        totals["protein"] += row["protein"] * f
        totals["fat"] += row["fat"] * f
        totals["carb"] += row["carbohydrates"] * f
        totals["fiber"] += row["fiber"] * f
        totals["chol"] += row["cholesterol"] * f

    totals = {k: round(v, 1) for k, v in totals.items()}
    return {
        "items": items,
        "totals": totals,
        "indices": chosen,
        "main_dish_count": sum(item["meal_role"] == "Món chính" for item in items),
        "main_meals": int(main_meals) if main_meals is not None else None,
    }


def _diagnose(
    df,
    t,
    min_items,
    min_groups,
    max_items=None,
    weights=1.0,
    main_meals=None,
    min_main_dishes=0,
    time_limit=20,
):
    culprits = []
    for block in BLOCKS:
        if _solve(
            df,
            t,
            min_items,
            min_groups,
            max_items,
            weights,
            skip=(block,),
            main_meals=main_meals,
            min_main_dishes=min_main_dishes,
            time_limit=time_limit,
        ) is not None:
            culprits.append(block)

    return {"culprits": culprits}


def solve_menus(
    catalog,
    targets,
    excluded_foods=(),
    excluded_groups=(),
    preset="Cân bằng dinh dưỡng",
    n_alternatives=3,
    min_items=None,
    min_groups=None,
    min_main_dishes=0,
    max_items=None,
    allow_fiber_shortfall=False,
    main_meals=None,
    time_limit=20,
    excluded_menus=(),
    **kwargs,
):
    default_min_items = getattr(C, "MIN_ITEMS", MIN_ITEMS) if C else MIN_ITEMS
    default_min_groups = getattr(C, "MIN_GROUPS", MIN_GROUPS) if C else MIN_GROUPS
    if min_items is None:
        min_items = default_min_items
    if min_groups is None:
        min_groups = default_min_groups
    if max_items is not None:
        min_items = min(min_items, max_items)

    df = filter_foods(catalog, excluded_foods, excluded_groups)
    if df.empty:
        return {"feasible": False, "alternatives": [], "diagnosis": {"culprits": ["diversity"]}}

    cat_col = "category" if "category" in df.columns else ("source_group" if "source_group" in df.columns else None)
    num_cats = df[cat_col].nunique() if cat_col else 1
    min_groups = min(min_groups, num_cats)

    if len(df) < min_items:
        return {"feasible": False, "alternatives": [], "diagnosis": {"culprits": ["diversity"]}}

    order = [preset] + [p for p in PRESETS if p != preset]
    index_by_food = {
        food: index for index, food in enumerate(df["food_name"].astype(str))
    }
    initial_no_goods = [
        tuple(index_by_food[food] for food in menu)
        for menu in excluded_menus
        if menu and all(food in index_by_food for food in menu)
    ]
    alternatives, goods = [], list(initial_no_goods)
    for name in order[:n_alternatives]:
        w = PRESETS.get(name, 1.0)
        sol = _solve(
            df, targets, min_items, min_groups, max_items, w,
            no_goods=goods, main_meals=main_meals,
            min_main_dishes=min_main_dishes,
            time_limit=time_limit,
        )
        if sol is None:
            continue
        sol["preset"] = name
        alternatives.append(sol)
        goods.append(sol["indices"])

    if alternatives:
        return {"feasible": True, "alternatives": alternatives, "diagnosis": None}

    if allow_fiber_shortfall:
        relaxed_alternatives, goods = [], list(initial_no_goods)
        for name in order[:n_alternatives]:
            weights = PRESETS.get(name, 1.0)
            sol = _solve(df, targets, min_items, min_groups, max_items, weights,
                         skip=("fiber",), no_goods=goods, main_meals=main_meals,
                         min_main_dishes=min_main_dishes, time_limit=time_limit)
            if sol is None:
                continue
            sol["preset"] = name
            relaxed_alternatives.append(sol)
            goods.append(sol["indices"])
        if relaxed_alternatives:
            return {
                "feasible": True,
                "alternatives": relaxed_alternatives,
                "diagnosis": None,
                "warnings": ["Phương án chưa đạt mục tiêu chất xơ tối thiểu."],
            }

    diag = _diagnose(
        df,
        targets,
        min_items,
        min_groups,
        max_items,
        PRESETS.get(preset, 1.0),
        main_meals=main_meals,
        min_main_dishes=min_main_dishes,
        time_limit=time_limit,
    )
    return {"feasible": False, "alternatives": [], "diagnosis": diag}
