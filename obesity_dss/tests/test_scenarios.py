# -*- coding: utf-8 -*-
"""
Các trường hợp thử nghiệm: chứng minh hệ thống thay đổi khuyến nghị khi nhu cầu/ràng buộc thay đổi.
Chạy:  python -m tests.test_scenarios   (hoặc: pytest tests/)
Yêu cầu: đã cài pulp và đã chạy ml/prepare_food_catalog.py
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dss.food_data import load_catalog
from dss.nutrition import build_targets, check_eligibility
from dss.optimizer import solve_menus

SEAFOOD = "Thủy sản và sản phẩm chế biến"
CATALOG = load_catalog()
PROFILE = dict(sex="Nam", age=32, height=168, weight=76.5, activity="Vận động nhẹ (tập 1-3 ngày/tuần)")


def targets(goal):
    return build_targets(PROFILE["sex"], PROFILE["age"], PROFILE["height"], PROFILE["weight"],
                         PROFILE["activity"], goal)


def case_1_budget_whatif():
    """Giảm ngân sách 120k -> 80k: kịch bản 120k phải khả thi, 80k phải báo thiếu ngân sách."""
    t = targets("Giảm cân")
    a = solve_menus(CATALOG, t, budget=120000, n_alternatives=1)
    b = solve_menus(CATALOG, t, budget=80000, n_alternatives=1)
    assert a["feasible"], "120k phải khả thi"
    assert not b["feasible"], "80k phải vô nghiệm"
    assert b["diagnosis"]["min_budget"] > 80000, "phải gợi ý ngân sách tối thiểu lớn hơn 80k"
    return f"120k: khả thi | 80k: không khả thi, cần tối thiểu {b['diagnosis']['min_budget']:,} VNĐ"


def case_2_exclude_seafood():
    """Không ăn hải sản: không món nào thuộc nhóm thủy sản trong thực đơn."""
    t = targets("Duy trì cân nặng")
    r = solve_menus(CATALOG, t, budget=120000, excluded_groups=[SEAFOOD], n_alternatives=1)
    assert r["feasible"], "phải khả thi với 120k"
    foods = {it["food"] for it in r["alternatives"][0]["items"]}
    seafood_foods = set(CATALOG.loc[CATALOG["source_group"] == SEAFOOD, "food_name"])
    assert not (foods & seafood_foods), "thực đơn chứa thủy sản dù đã loại trừ"
    return "Không chứa thủy sản"


def case_3_goal_changes_menu():
    """Đổi mục tiêu giảm cân -> tăng cân: mục tiêu kcal và tổng calories của thực đơn phải thay đổi."""
    lose, gain = targets("Giảm cân"), targets("Tăng cân")
    assert gain["kcal"] > lose["kcal"], "tăng cân phải có mục tiêu kcal cao hơn"
    r_lose = solve_menus(CATALOG, lose, budget=120000, n_alternatives=1)
    r_gain = solve_menus(CATALOG, gain, budget=120000, n_alternatives=1)
    if r_lose["feasible"] and r_gain["feasible"]:
        assert r_gain["alternatives"][0]["totals"]["kcal"] > r_lose["alternatives"][0]["totals"]["kcal"]
    return f"Giảm: {lose['kcal']} kcal | Tăng: {gain['kcal']} kcal"


def case_4_eligibility():
    """Đối tượng ngoài phạm vi đồ án không được đề xuất chế độ ăn."""
    assert not check_eligibility(30, pregnant=True, condition=False)[0]
    assert not check_eligibility(30, pregnant=False, condition=True)[0]
    assert check_eligibility(30, pregnant=False, condition=False)[0]
    return "Mang thai / bệnh lý bị chặn"


def case_5_fiber_and_cholesterol_respected():
    """Mọi thực đơn khả thi phải thỏa chất xơ tối thiểu và cholesterol tối đa."""
    t = targets("Giảm cân")
    r = solve_menus(CATALOG, t, budget=120000, n_alternatives=3)
    if r["feasible"]:
        for alt in r["alternatives"]:
            assert alt["totals"]["fiber"] >= t["fiber_min"] - 0.5
            assert alt["totals"]["chol"] <= t["chol_max"] + 1
    return f"{len(r['alternatives'])} phương án đều đạt chất xơ/cholesterol"


CASES = [case_1_budget_whatif, case_2_exclude_seafood, case_3_goal_changes_menu,
         case_4_eligibility, case_5_fiber_and_cholesterol_respected]


def test_all():
    for c in CASES:
        c()


if __name__ == "__main__":
    for c in CASES:
        print(f"[PASS] {c.__name__}: {c()}")
