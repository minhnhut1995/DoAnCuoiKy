# -*- coding: utf-8 -*-
"""
Các trường hợp thử nghiệm: chứng minh hệ thống thay đổi khuyến nghị khi nhu cầu/ràng buộc thay đổi.
Chạy:  python -m tests.test_scenarios   (hoặc: pytest tests/)
Yêu cầu: đã cài pulp và đã chạy ml/prepare_food_catalog.py
"""
import json
import os
import shutil
import sys
import tempfile
from contextlib import contextmanager
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import sklearn
from dss.classifier import LABELS, LABELS_VI, load_bundle, predict, probabilities_in_label_order
from dss.food_data import load_catalog, load_catalog_and_materials, save_recipe_to_csv
from ml.prepare_food_catalog import build_catalog, classify_catalog
from dss.nutrition import (
    build_targets,
    check_age_eligibility,
    daily_kcal_adjustment_for_duration,
    goal_from_weights,
    minimum_safe_duration_weeks,
)
from dss.optimizer import filter_foods, solve_menus

SEAFOOD = "Thủy sản và sản phẩm chế biến"
CATALOG = load_catalog()
PROFILE = dict(sex="Nam", age=32, height=168, weight=76.5, activity="Vận động nhẹ (tập 1-3 ngày/tuần)")


@contextmanager
def temporary_personal_csv():
    from dss import config

    original_path = config.PERSONAL_PATH
    original_schedule_path = config.OPTIMIZED_SCHEDULE_PATH
    with tempfile.TemporaryDirectory() as data_dir:
        config.PERSONAL_PATH = os.path.join(data_dir, "personal.csv")
        config.OPTIMIZED_SCHEDULE_PATH = os.path.join(
            data_dir, "LichTrinhToiUu.csv"
        )
        try:
            yield
        finally:
            config.PERSONAL_PATH = original_path
            config.OPTIMIZED_SCHEDULE_PATH = original_schedule_path


def targets(goal):
    return build_targets(PROFILE["sex"], PROFILE["age"], PROFILE["height"], PROFILE["weight"],
                         PROFILE["activity"], goal)


def case_1_menu_matches_energy_target():
    """Thực đơn món chế biến khả thi phải nằm trong khoảng năng lượng cho phép."""
    t = targets("Giảm cân")
    catalog, _, _, dishes = load_catalog_and_materials()
    dish_catalog = catalog[catalog["food_name"].isin(dishes["ten_mon_an"])]
    result = solve_menus(
        dish_catalog,
        t,
        n_alternatives=1,
        allow_fiber_shortfall=True,
    )
    assert result["feasible"], "phải tìm được thực đơn khả thi"
    kcal = result["alternatives"][0]["totals"]["kcal"]
    assert t["kcal"] * 0.95 <= kcal <= t["kcal"] * 1.05
    return f"Mục tiêu {t['kcal']} kcal | thực đơn {kcal} kcal"


def case_2_exclude_seafood():
    """Không ăn hải sản: không món nào thuộc nhóm thủy sản trong thực đơn."""
    t = targets("Duy trì cân nặng")
    catalog, _, _, dishes = load_catalog_and_materials()
    dish_catalog = catalog[catalog["food_name"].isin(dishes["ten_mon_an"])]
    r = solve_menus(
        dish_catalog, t, excluded_groups=[SEAFOOD], n_alternatives=1
    )
    assert r["feasible"], "phải tìm được thực đơn khả thi khi loại hải sản"
    foods = {it["food"] for it in r["alternatives"][0]["items"]}
    seafood_foods = set(CATALOG.loc[CATALOG["source_group"] == SEAFOOD, "food_name"])
    assert not (foods & seafood_foods), "thực đơn chứa thủy sản dù đã loại trừ"
    return "Không chứa thủy sản"


def case_3_goal_changes_menu():
    """Đổi mục tiêu giảm cân -> tăng cân: mục tiêu kcal và tổng calories của thực đơn phải thay đổi."""
    lose, gain = targets("Giảm cân"), targets("Tăng cân")
    assert gain["kcal"] > lose["kcal"], "tăng cân phải có mục tiêu kcal cao hơn"
    r_lose = solve_menus(CATALOG, lose, n_alternatives=1)
    r_gain = solve_menus(CATALOG, gain, n_alternatives=1)
    if r_lose["feasible"] and r_gain["feasible"]:
        assert r_gain["alternatives"][0]["totals"]["kcal"] > r_lose["alternatives"][0]["totals"]["kcal"]
    return f"Giảm: {lose['kcal']} kcal | Tăng: {gain['kcal']} kcal"


def case_4_age_eligibility():
    """Chỉ độ tuổi ngoài phạm vi đồ án bị chặn."""
    assert not check_age_eligibility(17)[0]
    assert check_age_eligibility(30)[0]
    assert not check_age_eligibility(66)[0]
    return "Độ tuổi ngoài phạm vi bị chặn"


def case_5_fiber_and_cholesterol_respected():
    """Mọi thực đơn khả thi phải thỏa chất xơ tối thiểu và cholesterol tối đa."""
    t = targets("Giảm cân")
    r = solve_menus(CATALOG, t, n_alternatives=3)
    if r["feasible"]:
        for alt in r["alternatives"]:
            assert alt["totals"]["fiber"] >= t["fiber_min"] - 0.5
            assert alt["totals"]["chol"] <= t["chol_max"] + 1
    return f"{len(r['alternatives'])} phương án đều đạt chất xơ/cholesterol"


def case_6_recipe_group_exclusion():
    """Loại nhóm thực phẩm cũng phải loại các món nấu từ nhóm đó."""
    catalog, _, _, dishes = load_catalog_and_materials()
    assert not dishes.empty, "phải nạp được danh mục món ăn"
    seafood_dishes = catalog[
        catalog["food_name"].isin(dishes["ten_mon_an"])
        & (catalog["source_group"] == SEAFOOD)
    ]
    assert not seafood_dishes.empty, "nhóm nguyên liệu chính phải được giữ cho món ăn"
    filtered = filter_foods(catalog, excluded_groups=[SEAFOOD])
    assert not (filtered["source_group"] == SEAFOOD).any()
    return "Loại trừ nhóm áp dụng cho cả nguyên liệu và món ăn"


def case_7_incompatible_model_falls_back():
    """Model không tương thích phải trả về fallback thay vì làm app dừng."""
    with tempfile.TemporaryDirectory() as models_dir:
        for filename in ("model_full.joblib", "model_no_hw.joblib"):
            with open(os.path.join(models_dir, filename), "wb"):
                pass
        with open(os.path.join(models_dir, "meta.json"), "w", encoding="utf-8") as meta_file:
            json.dump({"sklearn_version": "0.0.0"}, meta_file)

        assert load_bundle(models_dir) is None

        with open(os.path.join(models_dir, "meta.json"), "w", encoding="utf-8") as meta_file:
            json.dump({"sklearn_version": sklearn.__version__}, meta_file)
        assert load_bundle(models_dir) is None
    return "Model không tương thích/hỏng không làm app dừng"


def case_8_numeric_model_labels_are_translated():
    """Nhãn số của mô hình đã huấn luyện phải đổi thành nhãn phân loại."""
    class FixedProbabilityModel:
        classes_ = list(range(len(LABELS)))

        def predict_proba(self, features):
            return [[1.0] + [0.0] * (len(LABELS) - 1)]

    model = FixedProbabilityModel()
    result = predict({"full": model, "no_hw": model}, {})
    assert result["label"] == LABELS[0]
    assert result["label_vi"] == "Thiếu cân"
    return "Nhãn số được chuyển thành nhãn tiếng Việt"


def case_9_target_weight_goal():
    """Cân nặng mục tiêu nhỏ hơn/lớn hơn/bằng cân nặng hiện tại đổi mục tiêu tương ứng."""
    assert goal_from_weights(76.5, 70.0) == "Giảm cân"
    assert goal_from_weights(76.5, 80.0) == "Tăng cân"
    assert goal_from_weights(76.5, 76.5) == "Duy trì cân nặng"
    return "Tự đổi mục tiêu theo cân nặng mục tiêu"


def case_10_probability_chart_uses_seven_classifier_labels():
    """Biểu đồ giữ bảy nhãn theo đúng thứ tự hiển thị tiếng Việt."""
    expected_labels = list(LABELS_VI.values())
    scrambled = {label: index / 10 for index, label in enumerate(reversed(expected_labels), 1)}
    ordered = probabilities_in_label_order(scrambled)
    assert list(ordered) == expected_labels
    assert len(ordered) == 7
    assert list(ordered.values()) == [scrambled[label] for label in expected_labels]
    return "Biểu đồ theo đúng thứ tự LABELS_VI"

def case_11_dish_menu_has_three_or_four_items():
    """Danh mục món ăn phải có đúng số món chính và 3–4 món tổng cộng."""
    catalog, raw_materials, _, dishes = load_catalog_and_materials()
    dish_catalog = catalog[catalog["food_name"].isin(dishes["ten_mon_an"])]
    result = solve_menus(
        dish_catalog,
        targets("Giảm cân"),
        n_alternatives=1,
        min_items=3,
        min_groups=3,
        max_items=4,
        allow_fiber_shortfall=True,
        main_meals=3,
        min_main_dishes=3,
    )
    assert result["feasible"], "phải tạo được phương án từ danh mục món ăn"
    alternative = result["alternatives"][0]
    items = alternative["items"]
    assert 3 <= len(items) <= 4, "thực đơn phải có 3–4 món"
    assert alternative["main_dish_count"] == 3
    assert alternative["main_meals"] == 3
    assert sum(item["meal_role"] == "Món chính" for item in items) == 3
    assert not any(item["food"] in set(raw_materials["food_name"]) for item in items)
    if result.get("warnings"):
        assert alternative["totals"]["fiber"] < targets("Giảm cân")["fiber_min"]
    distinct_result = solve_menus(
        dish_catalog,
        targets("Giảm cân"),
        n_alternatives=1,
        min_items=3,
        min_groups=3,
        max_items=4,
        allow_fiber_shortfall=True,
        main_meals=3,
        min_main_dishes=3,
        excluded_menus=[[item["food"] for item in items]],
    )
    assert distinct_result["feasible"], "phải tìm được thực đơn khác khi có lựa chọn"
    assert {
        item["food"] for item in distinct_result["alternatives"][0]["items"]
    } != {item["food"] for item in items}
    return f"{len(items)} món, đúng {alternative['main_dish_count']} món chính"


def case_16_food_materials_and_dishes_are_classified():
    """Nguyên liệu theo công thức, món ăn trực tiếp và vai trò món được phân biệt."""
    catalog, raw_materials, _, _ = load_catalog_and_materials()
    material_roles = raw_materials.set_index("food_name")
    assert material_roles.loc["Bánh phở", "food_type"] == "Nguyên liệu chế biến"
    assert material_roles.loc["Thịt thỏ", "food_type"] == "Nguyên liệu chế biến"
    assert material_roles.loc["táo", "food_type"] == "Thực phẩm ăn trực tiếp"
    assert material_roles.loc["CocaCola", "meal_role"] == "Giải khát"
    dish_roles = catalog.set_index("food_name")["meal_role"]
    assert dish_roles["Phở bò"] == "Món chính"
    assert dish_roles["Chè đậu đen"] == "Món phụ"
    return "Phân loại đúng nguyên liệu, thực phẩm trực tiếp và vai trò món ăn"


def case_17_food_catalog_excludes_unused_metadata():
    """Danh mục hiện tại và danh mục được tạo lại không có cột giá/ghi chú."""
    unused_columns = {
        "price_vnd_per_100g",
        "price_is_placeholder",
        "source_note",
    }
    loaded_catalog = load_catalog()
    assert not unused_columns.intersection(loaded_catalog.columns)
    assert {"food_type", "meal_role"}.issubset(loaded_catalog.columns)

    raw = pd.DataFrame([{
        "TÊN THỨC ĂN": "Thực phẩm kiểm thử",
        "Calories (kcal)": "100",
        "Protein (g)": "5",
        "Fat (g)": "2",
        "Carbonhydrates (g)": "10",
        "Chất xơ (g)": "1",
        "Cholesterol (mg)": "0",
        "Loại": "thịt và sản phẩm chế biến",
    }])
    built_catalog = build_catalog(raw)
    built_catalog["price_vnd_per_100g"] = 100
    built_catalog["price_is_placeholder"] = True
    built_catalog["source_note"] = "old metadata"
    built_catalog = classify_catalog(built_catalog)
    assert not unused_columns.intersection(built_catalog.columns)
    assert built_catalog.loc[0, "food_type"] == "Nguyên liệu chế biến"
    assert built_catalog.loc[0, "meal_role"] == "Nguyên liệu"
    return "Database và script tạo danh mục lưu nhãn phân loại, không có metadata giá"


def case_18_duration_controls_safe_daily_calories():
    """Lộ trình đáp ứng giới hạn kcal và đổi calories/macro theo số tuần."""
    activity = PROFILE["activity"]
    minimum_loss_weeks = minimum_safe_duration_weeks(
        "Nam", 32, 168, 80, 70, activity
    )
    assert minimum_loss_weeks == 22
    minimum_loss_adjustment = daily_kcal_adjustment_for_duration(
        80, 70, minimum_loss_weeks
    )
    assert abs(minimum_loss_adjustment) <= 500
    assert abs(daily_kcal_adjustment_for_duration(80, 70, minimum_loss_weeks - 1)) > 500

    shorter_target = build_targets(
        "Nam", 32, 168, 80, activity, "Giảm cân",
        daily_kcal_adjustment=minimum_loss_adjustment,
    )
    longer_adjustment = daily_kcal_adjustment_for_duration(
        80, 70, minimum_loss_weeks * 2
    )
    longer_target = build_targets(
        "Nam", 32, 168, 80, activity, "Giảm cân",
        daily_kcal_adjustment=longer_adjustment,
    )
    assert longer_target["kcal"] > shorter_target["kcal"]
    assert longer_target["protein_min"] > shorter_target["protein_min"]
    assert longer_target["fat_min"] > shorter_target["fat_min"]

    minimum_gain_weeks = minimum_safe_duration_weeks(
        "Nam", 32, 168, 80, 85, activity
    )
    assert minimum_gain_weeks == 19
    assert daily_kcal_adjustment_for_duration(80, 85, minimum_gain_weeks) <= 300

    assert minimum_safe_duration_weeks(
        "Nữ", 65, 150, 45, 40, "Ít vận động (dân văn phòng, ít tập thể thao)"
    ) is None
    return "Calories và đa lượng được tính theo thời gian trong giới hạn năng lượng"


def case_19_short_ui_duration_is_automatically_extended():
    """Giao diện tự tăng thời lượng ngắn và cập nhật mục tiêu dinh dưỡng."""
    from streamlit.testing.v1 import AppTest

    profile = {
        "Age": 32,
        "Gender": "Nam",
        "Height_cm": 168.0,
        "Weight": 76.5,
        "waist": 88.0,
        "hip": 100.0,
        "activity": PROFILE["activity"],
    }
    with temporary_personal_csv():
        at = AppTest.from_file(os.path.join(ROOT, "app.py"))
        at.session_state["profile"] = profile
        at.session_state["target_weight"] = 70.0
        at.session_state["target_weight_input"] = 70.0
        at.session_state["target_duration_weeks"] = 1
        at.run()

        minimum_weeks = minimum_safe_duration_weeks(
            "Nam", 32, 168.0, 76.5, 70.0, PROFILE["activity"]
        )
        assert minimum_weeks is not None
        assert at.session_state["target_duration_weeks_input"] == minimum_weeks
        assert any("Đã tự điều chỉnh" in warning.value for warning in at.warning)
        adjustment = daily_kcal_adjustment_for_duration(76.5, 70.0, minimum_weeks)
        expected = build_targets(
            "Nam", 32, 168.0, 76.5, PROFILE["activity"], "Giảm cân",
            daily_kcal_adjustment=adjustment,
        )
        kcal_metric = next(metric for metric in at.metric if metric.label == "Mục tiêu Calo")
        assert kcal_metric.value == f"{expected['kcal']} kcal"
    return "Giao diện tự điều chỉnh số tuần và cập nhật calories/đa lượng"


def case_20_weekly_schedule_adds_database_dishes_and_shows_tracking_controls():
    """Lịch tuần chọn ngày, thêm món từ MonAn/Favorite và cung cấp tick biểu đồ."""
    from datetime import date, timedelta
    from streamlit.testing.v1 import AppTest
    from dss import config as app_config
    from dss.schedule_data import load_schedule

    profile = {
        "Age": 32,
        "Gender": "Nam",
        "Height_cm": 168.0,
        "Weight": 76.5,
        "waist": 88.0,
        "hip": 100.0,
        "activity": PROFILE["activity"],
    }
    with temporary_personal_csv():
        at = AppTest.from_file(os.path.join(ROOT, "app.py"))
        at.session_state["profile"] = profile
        at.session_state["target_weight"] = 76.5
        at.session_state["target_weight_input"] = 76.5
        plan_start = date.today() + timedelta(days=1)
        at.session_state["target_start_date"] = plan_start
        at.session_state["target_duration_weeks"] = 2
        at.run()
        at.radio[0].set_value("3. Lịch trình dinh dưỡng theo tuần")
        at.run()

        assert not at.exception
        assert at.selectbox[0].label == "Chọn tuần theo dõi"
        assert at.selectbox[1].label == "Món ăn (MonAn và Favorite)"
        assert all(
            any(name in button.label for button in at.button)
            for name in ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật"]
        )
        assert "Cholesterol (mg)" in [checkbox.label for checkbox in at.checkbox]

        selected_dish = at.selectbox[1].value
        combined_catalog, _, _, _ = load_catalog_and_materials()
        expected_portion = float(
            combined_catalog.loc[
                combined_catalog["food_name"] == selected_dish, "khoi_luong_1_phan"
            ].iloc[0]
        )
        portion_input = next(
            number_input
            for number_input in at.number_input
            if number_input.label == "Khối lượng phần ăn (g)"
        )
        assert portion_input.value == expected_portion
        add_button = next(button for button in at.button if button.label == "Thêm món")
        add_button.click()
        at.run()

        day_key = plan_start.isoformat()
        added_items = load_schedule(app_config.OPTIMIZED_SCHEDULE_PATH)[day_key][
            "planned"
        ]
        assert added_items[0]["food"] == selected_dish
        assert added_items[0]["grams"] == expected_portion
        at.radio[0].set_value("2. Tối ưu thực đơn theo ngày")
        at.run()
        assert not at.exception
        assert "Loại bỏ món chiên/rán" not in [
            checkbox.label for checkbox in at.checkbox
        ]
        assert any(
            slider.label == "Số món chính tối thiểu trong ngày"
            for slider in at.slider
        )
        assert any(
            slider.label == "Tần suất lặp lại món ăn trong tuần"
            for slider in at.slider
        )
        assert any(
            checkbox.label == "Không có ngày nào trùng thực đơn"
            for checkbox in at.checkbox
        )
        assert any(
            number_input.label == "Số ngày liên tục không trùng món ăn"
            for number_input in at.number_input
        )
    return "Lịch tuần thêm món đúng khẩu phần và có lựa chọn chỉ số theo dõi"


def case_21_confirmed_personal_data_persists_and_loads_from_csv():
    """Khảo sát và mục tiêu xác nhận được lưu, rồi nạp lại từ personal.csv."""
    from datetime import date
    from streamlit.testing.v1 import AppTest

    from dss import config as app_config
    from dss.personal_data import load_personal, load_personal_csv, save_personal

    profile = {
        "Age": 32,
        "Gender": "Nam",
        "Height_cm": 168.0,
        "Weight": 80.0,
        "waist": 88.0,
        "hip": 100.0,
        "activity": PROFILE["activity"],
        "FCVC": 2,
        "NCP": 3,
        "CH2O": 2,
        "FAF": 1,
        "TUE": 1,
        "FAVC": "no",
        "CAEC": "Sometimes",
        "CALC": "Sometimes",
        "SMOKE": "no",
        "SCC": "no",
        "MTRANS": "Public_Transportation",
        "family_history_with_overweight": "yes",
    }
    initial_targets = build_targets(
        "Nam", 32, 168.0, 80.0, PROFILE["activity"], "Duy trì cân nặng"
    )
    with tempfile.TemporaryDirectory() as data_dir:
        personal_path = os.path.join(data_dir, "personal.csv")
        previous_path = app_config.PERSONAL_PATH
        app_config.PERSONAL_PATH = personal_path
        try:
            save_personal(
                personal_path,
                profile,
                80.0,
                "Duy trì cân nặng",
                date.today(),
                2,
                initial_targets,
            )
            with open(personal_path, "rb") as exported_file:
                imported_csv = load_personal_csv(exported_file.read())
            assert imported_csv["profile"] == profile
            assert imported_csv["targets"]["kcal"] == initial_targets["kcal"]
            at = AppTest.from_file(os.path.join(ROOT, "app.py"))
            at.run()
            assert at.session_state["profile"]["Weight"] == 80.0
            assert at.session_state["targets"]["kcal"] == initial_targets["kcal"]
            assert any(
                uploader.label == "📤 Tải lên" for uploader in at.file_uploader
            )

            next(
                widget
                for widget in at.number_input
                if widget.label == "Cân nặng để tính mục tiêu (kg)"
            ).set_value(75.0)
            at.run()
            next(
                button
                for button in at.button
                if button.label == "✅ Xác nhận mục tiêu"
            ).click()
            at.run()

            persisted = load_personal(personal_path)
            assert persisted["profile"] == profile
            assert persisted["target_weight"] == 75.0
            assert persisted["goal"] == "Giảm cân"
            assert persisted["targets"]["kcal"] == at.session_state["targets"]["kcal"]
            next(
                button
                for button in at.button
                if button.label == "🔄 Nhập lại thông tin khảo sát"
            ).click()
            at.run()
            assert not at.exception
            assert next(
                widget for widget in at.number_input if widget.label == "Cân nặng (kg)"
            ).value == 80.0
            assert any(
                uploader.label == "📤 Tải lên personal.csv"
                for uploader in at.file_uploader
            )
            return "personal.csv nạp lại hồ sơ và lưu mục tiêu/dinh dưỡng đã xác nhận"
        finally:
            app_config.PERSONAL_PATH = previous_path


def case_22_weekly_optimizer_caps_repeat_and_persists_daily_menus():
    """Giới hạn lặp món tính theo tuần; kế hoạch và thực tế cùng lưu bền vững."""
    from datetime import date

    import dss.schedule_planner as planner
    from dss.schedule_data import (
        delete_day_item,
        load_schedule,
        replace_planned_schedule,
        save_actual_day,
        set_planned_day,
        update_day_item,
    )

    dishes = [f"Món {letter}" for letter in "ABCDEFG"]
    calls = []
    menu_calls = []

    def fake_solver(catalog, targets, **kwargs):
        excluded = set(kwargs["excluded_foods"])
        excluded_menus = [set(menu) for menu in kwargs.get("excluded_menus", ())]
        calls.append(excluded)
        menu_calls.append(excluded_menus)
        available = next(
            (
                dish
                for dish in dishes
                if dish not in excluded
                and {dish} not in excluded_menus
            ),
            None,
        )
        if available is None:
            return {"feasible": False, "alternatives": [], "diagnosis": {"culprits": ["diversity"]}}
        item = {
            "food": available,
            "meal_role": "Món chính",
            "grams": 100,
            "kcal": 100,
            "protein": 10,
            "fat": 2,
            "carb": 10,
            "fiber": 2,
            "chol": 5,
        }
        return {
            "feasible": True,
            "alternatives": [{"items": [item], "totals": {"kcal": 100}}],
        }

    original_solver = planner.solve_menus
    planner.solve_menus = fake_solver
    try:
        result = planner.optimize_schedule(
            pd.DataFrame({"food_name": dishes}),
            {},
            date(2026, 12, 7),
            2,
            max_repeats_per_week=1,
        )
    finally:
        planner.solve_menus = original_solver

    assert result["feasible"]
    assert len(result["plans"]) == 14
    assert calls[1] == {"Món A"}
    assert calls[2] == {"Món A", "Món B"}
    assert calls[6] == set(f"Món {letter}" for letter in "ABCDEF")
    assert calls[7] == set()
    assert result["plans"]["2026-12-14"][0]["food"] == "Món A"

    calls.clear()
    menu_calls.clear()
    planner.solve_menus = fake_solver
    try:
        repeated_menu_result = planner.optimize_schedule(
            pd.DataFrame({"food_name": dishes}),
            {},
            date(2026, 12, 7),
            2,
            max_repeats_per_week=7,
            avoid_same_menus=True,
        )
        assert not repeated_menu_result["feasible"]
        assert repeated_menu_result["failed_date"] == date(2026, 12, 14)
        assert menu_calls[1] == [{"Món A"}]

        calls.clear()
        menu_calls.clear()
        consecutive_result = planner.optimize_schedule(
            pd.DataFrame({"food_name": dishes}),
            {},
            date(2026, 12, 7),
            1,
            max_repeats_per_week=7,
            consecutive_days_without_repeat=2,
        )
    finally:
        planner.solve_menus = original_solver
    assert consecutive_result["feasible"]
    assert calls[1] == {"Món A"}
    assert calls[2] == {"Món A", "Món B"}
    assert calls[3] == {"Món B", "Món C"}

    with tempfile.TemporaryDirectory() as data_dir:
        schedule_path = os.path.join(data_dir, "LichTrinhToiUu.csv")
        replace_planned_schedule(schedule_path, result["plans"])
        day = "2026-12-07"
        optimized_food = result["plans"][day][0]["food"]
        actual = dict(result["plans"][day][0], grams=125, kcal=125)
        save_actual_day(schedule_path, day, [actual])
        set_planned_day(schedule_path, day, [actual])
        records = load_schedule(schedule_path)
        assert records[day]["planned"][0]["food"] == optimized_food
        assert records[day]["actual"][0]["grams"] == 125
        updated_planned = dict(records[day]["planned"][0], grams=175, kcal=175)
        update_day_item(schedule_path, day, "planned", 0, updated_planned)
        records = load_schedule(schedule_path)
        assert records[day]["planned"][0]["grams"] == 175
        delete_day_item(schedule_path, day, "actual", 0)
        records = load_schedule(schedule_path)
        assert records[day]["has_actual"]
        assert records[day]["actual"] == []
        save_actual_day(schedule_path, day, [])
        records = load_schedule(schedule_path)
        assert records[day]["has_actual"]
        assert records[day]["actual"] == []
        assert records[day]["planned"]
    return "Lịch theo ngày lưu bền vững, giới hạn lặp theo tuần và cập nhật thực tế"


def case_23_actual_day_editor_keeps_optimized_plan():
    """Nút cập nhật thực tế ghi số liệu thật nhưng không xóa kế hoạch tối ưu."""
    from datetime import date
    from streamlit.testing.v1 import AppTest

    from dss import config
    from dss.nutrition import build_targets
    from dss.personal_data import save_personal
    from dss.schedule_data import load_schedule, set_planned_day

    profile = {
        "Age": 32,
        "Gender": "Nam",
        "Height_cm": 168.0,
        "Weight": 76.5,
        "waist": 88.0,
        "hip": 100.0,
        "activity": PROFILE["activity"],
        "FCVC": 2,
        "NCP": 3,
        "CH2O": 2,
        "FAF": 1,
        "TUE": 1,
        "FAVC": "no",
        "CAEC": "Sometimes",
        "CALC": "Sometimes",
        "SMOKE": "no",
        "SCC": "no",
        "MTRANS": "Public_Transportation",
        "family_history_with_overweight": "yes",
    }
    with temporary_personal_csv():
        day = date.today()
        save_personal(
            config.PERSONAL_PATH,
            profile,
            76.5,
            "Duy trì cân nặng",
            day,
            2,
            build_targets("Nam", 32, 168.0, 76.5, PROFILE["activity"], "Duy trì cân nặng"),
        )
        set_planned_day(
            config.OPTIMIZED_SCHEDULE_PATH,
            day.isoformat(),
            [
                {
                    "food": "Phở bò",
                    "meal_role": "Món chính",
                    "grams": 300,
                    "kcal": 300,
                    "protein": 20,
                    "fat": 5,
                    "carb": 30,
                    "fiber": 2,
                    "chol": 5,
                }
            ],
        )
        at = AppTest.from_file(os.path.join(ROOT, "app.py"))
        at.run()
        at.radio[0].set_value("3. Lịch trình dinh dưỡng theo tuần")
        at.run()
        next(
            button
            for button in at.button
            if button.label == "✏️ Chỉnh sửa"
        ).click()
        at.run()
        food_widget = next(
            widget
            for widget in at.selectbox
            if widget.key.startswith("schedule_item_form_")
        )
        replacement_food = next(
            food for food in food_widget.options if food != "Phở bò"
        )
        food_widget.set_value(replacement_food)
        next(
            widget
            for widget in at.number_input
            if widget.key.endswith("_grams")
        ).set_value(350.0)
        next(button for button in at.button if button.label == "💾 Lưu").click()
        at.run()

        updated_plan = load_schedule(config.OPTIMIZED_SCHEDULE_PATH)[day.isoformat()]
        assert updated_plan["planned"][0]["food"] == replacement_food
        assert updated_plan["planned"][0]["grams"] == 350

        next(button for button in at.button if button.label == "✏️ Cập nhật thực tế").click()
        at.run()
        assert len(at.data_editor) == 1
        next(
            button
            for button in at.button
            if button.label == "💾 Lưu cập nhật thực tế"
        ).click()
        at.run()

        day_records = load_schedule(config.OPTIMIZED_SCHEDULE_PATH)[day.isoformat()]
        assert day_records["has_actual"]
        assert day_records["actual"][0]["food"] == replacement_food
        assert day_records["actual"][0]["kcal"] != 300
        assert day_records["planned"][0]["kcal"] != 300
        assert not at.exception
    return "Cập nhật món thực tế lưu độc lập, giữ nguyên món trong kế hoạch"


def case_12_custom_recipe_is_saved_to_csv_database():
    """Món mới vào Favorite với ID riêng và công thức dùng đúng ID đó."""
    from dss import config
    from dss.food_data import load_recipes
    from dss.config import CONG_THUC_PATH, FAVORITE_PATH, MON_AN_PATH

    with tempfile.TemporaryDirectory() as data_dir:
        mon_an_path = os.path.join(data_dir, "MonAn.csv")
        favorite_path = os.path.join(data_dir, "Favorite.csv")
        recipe_path = os.path.join(data_dir, "ChiTietCongThuc.csv")
        shutil.copyfile(MON_AN_PATH, mon_an_path)
        shutil.copyfile(FAVORITE_PATH, favorite_path)
        shutil.copyfile(CONG_THUC_PATH, recipe_path)
        original_recipes = pd.read_csv(recipe_path, encoding="utf-8-sig")
        original_dishes = pd.read_csv(mon_an_path, encoding="utf-8-sig")
        previous_max_ingredient_id = original_recipes["ma_nguyen_lieu"].max()

        dish_id = save_recipe_to_csv(
            "Món thử nghiệm",
            200,
            [
                {"ten_nguyen_lieu": "Cá hồi", "khoi_luong_g": 125},
                {"ten_nguyen_lieu": "Bánh phở", "khoi_luong_g": 75},
            ],
            mon_an_path=mon_an_path,
            recipe_path=recipe_path,
            favorite_path=favorite_path,
        )
        dishes = pd.read_csv(mon_an_path, encoding="utf-8-sig")
        favorites = pd.read_csv(favorite_path, encoding="utf-8-sig")
        recipes = pd.read_csv(recipe_path, encoding="utf-8-sig")
        saved_recipe = recipes[recipes["ma_mon_an"].astype(str) == dish_id]
        assert dish_id.startswith("FAV-")
        assert len(dishes) == len(original_dishes)
        assert favorites.iloc[-1]["ten_mon_an"] == "Món thử nghiệm"
        assert favorites.iloc[-1]["ma_mon_an"] == dish_id
        assert len(saved_recipe) == 2
        assert saved_recipe.loc[saved_recipe["ten_nguyen_lieu"] == "Cá hồi", "ma_nguyen_lieu"].iloc[0] > previous_max_ingredient_id
        assert saved_recipe.loc[saved_recipe["ten_nguyen_lieu"] == "Bánh phở", "ma_nguyen_lieu"].iloc[0] == 8
        assert list(favorites.columns) == list(dishes.columns)
        original_paths = (config.MON_AN_PATH, config.FAVORITE_PATH, config.CONG_THUC_PATH)
        try:
            config.MON_AN_PATH = mon_an_path
            config.FAVORITE_PATH = favorite_path
            config.CONG_THUC_PATH = recipe_path
            loaded_recipes, loaded_dishes = load_recipes()
            assert "Món thử nghiệm" in loaded_recipes
            assert loaded_dishes.iloc[-1]["ma_mon_an"] == dish_id
        finally:
            config.MON_AN_PATH, config.FAVORITE_PATH, config.CONG_THUC_PATH = original_paths
        try:
            save_recipe_to_csv(
                str(dishes.iloc[0]["ten_mon_an"]),
                200,
                [{"ten_nguyen_lieu": "Cá hồi", "khoi_luong_g": 200}],
                mon_an_path=mon_an_path,
                recipe_path=recipe_path,
                favorite_path=favorite_path,
            )
        except ValueError as exc:
            assert "MonAn" in str(exc)
        else:
            raise AssertionError("Không được lưu món trùng tên MonAn")
    return "Món được ghi vào Favorite với mã riêng và công thức liên kết chính xác"


def case_13_favorites_support_persistent_crud():
    """Món MonAn được sao chép, cập nhật, và xóa trực tiếp khỏi Favorite."""
    from dss.config import CONG_THUC_PATH, FAVORITE_PATH, MON_AN_PATH
    from dss.food_data import (
        add_existing_dish_to_favorites,
        delete_favorite_from_csv,
        update_favorite_in_csv,
    )

    with tempfile.TemporaryDirectory() as data_dir:
        mon_an_path = os.path.join(data_dir, "MonAn.csv")
        favorite_path = os.path.join(data_dir, "Favorite.csv")
        recipe_path = os.path.join(data_dir, "ChiTietCongThuc.csv")
        shutil.copyfile(MON_AN_PATH, mon_an_path)
        shutil.copyfile(FAVORITE_PATH, favorite_path)
        shutil.copyfile(CONG_THUC_PATH, recipe_path)
        dishes_before = pd.read_csv(mon_an_path, encoding="utf-8-sig")
        source = dishes_before.iloc[0]

        favorite_id = add_existing_dish_to_favorites(
            source["ma_mon_an"],
            favorite_path=favorite_path,
            mon_an_path=mon_an_path,
            recipe_path=recipe_path,
        )
        favorites = pd.read_csv(favorite_path, encoding="utf-8-sig")
        recipes = pd.read_csv(recipe_path, encoding="utf-8-sig")
        favorite_recipe = recipes[recipes["ma_mon_an"].astype(str) == favorite_id]
        source_recipe = recipes[
            recipes["ma_mon_an"].astype(str) == str(source["ma_mon_an"])
        ]
        assert favorite_id.startswith("FAV-")
        assert favorites.iloc[0]["ten_mon_an"] == source["ten_mon_an"]
        assert len(favorite_recipe) == len(source_recipe) > 0
        assert len(pd.read_csv(mon_an_path, encoding="utf-8-sig")) == len(dishes_before)

        updated_name = "Món yêu thích đã sửa"
        update_favorite_in_csv(
            favorite_id,
            updated_name,
            250,
            favorite_path=favorite_path,
            mon_an_path=mon_an_path,
        )
        favorites = pd.read_csv(favorite_path, encoding="utf-8-sig")
        updated = favorites[favorites["ma_mon_an"].astype(str) == favorite_id].iloc[0]
        assert updated["ten_mon_an"] == updated_name
        assert float(updated["khoi_luong_1_phan"]) == 250

        delete_favorite_from_csv(
            favorite_id, favorite_path=favorite_path, recipe_path=recipe_path
        )
        favorites = pd.read_csv(favorite_path, encoding="utf-8-sig")
        recipes = pd.read_csv(recipe_path, encoding="utf-8-sig")
        assert favorite_id not in favorites["ma_mon_an"].astype(str).tolist()
        assert favorite_id not in recipes["ma_mon_an"].astype(str).tolist()
    return "Favorite thêm/sửa/xóa trực tiếp; MonAn không thay đổi"


def case_14_deleting_favorite_clears_row_selection():
    """Xóa món cuối bảng không tái sử dụng chỉ số chọn cũ khi bảng thu nhỏ."""
    from streamlit.testing.v1 import AppTest
    import streamlit as st
    from dss import config
    from dss.food_data import add_existing_dish_to_favorites

    with tempfile.TemporaryDirectory() as data_dir:
        original_paths = (
            config.MON_AN_PATH,
            config.FAVORITE_PATH,
            config.CONG_THUC_PATH,
            config.FOOD_MATERIALS_PATH,
        )
        temporary_paths = tuple(
            os.path.join(data_dir, os.path.basename(path)) for path in original_paths
        )
        try:
            for source, target in zip(original_paths, temporary_paths):
                shutil.copyfile(source, target)
            (
                config.MON_AN_PATH,
                config.FAVORITE_PATH,
                config.CONG_THUC_PATH,
                config.FOOD_MATERIALS_PATH,
            ) = temporary_paths
            dishes = pd.read_csv(config.MON_AN_PATH, encoding="utf-8-sig")
            add_existing_dish_to_favorites(dishes.iloc[0]["ma_mon_an"])
            add_existing_dish_to_favorites(dishes.iloc[1]["ma_mon_an"])
            st.cache_data.clear()

            profile = {
                "Age": 32, "Gender": "Nam", "Height_cm": 168.0, "Weight": 76.5,
                "waist": 88.0, "hip": 100.0,
                "activity": "Vận động nhẹ (tập 1-3 ngày/tuần)",
                "FCVC": 2, "NCP": 3, "CH2O": 2, "FAF": 1, "TUE": 1,
                "FAVC": "no", "CAEC": "Sometimes", "CALC": "Sometimes",
                "SMOKE": "no", "SCC": "no", "MTRANS": "Public_Transportation",
                "family_history_with_overweight": "yes",
            }
            at = AppTest.from_file(os.path.join(config.ROOT, "app.py"), default_timeout=60)
            at.session_state["profile"] = profile
            at.session_state["targets"] = build_targets(
                "Nam", 32, 168, 76.5, profile["activity"], "Giảm cân"
            )
            at.run()
            at.sidebar.radio[0].set_value("2. Tối ưu thực đơn theo ngày").run()
            table = next(
                widget for widget in at.dataframe
                if widget.key.startswith("favorite_dish_table_")
            )
            at.session_state[table.key] = {
                "selection": {"rows": [1], "columns": [], "cells": []}
            }
            at.run()
            next(
                button for button in at.button
                if button.label == "Xóa món khỏi danh sách yêu thích"
            ).click().run()
            assert not at.exception, at.exception
            favorites = pd.read_csv(config.FAVORITE_PATH, encoding="utf-8-sig")
            assert len(favorites) == 1
            remaining_table = next(
                widget for widget in at.dataframe
                if widget.key.startswith("favorite_dish_table_")
            )
            assert remaining_table.key != table.key
        finally:
            (
                config.MON_AN_PATH,
                config.FAVORITE_PATH,
                config.CONG_THUC_PATH,
                config.FOOD_MATERIALS_PATH,
            ) = original_paths
            st.cache_data.clear()
    return "Xóa món cuối bảng không gây lỗi chỉ số chọn cũ"


def case_15_deleting_new_recipe_removes_linked_details():
    """Xóa món tạo từ Công thức mới cũng xóa mọi dòng ChiTietCongThuc liên kết."""
    from dss.config import CONG_THUC_PATH, FAVORITE_PATH, MON_AN_PATH
    from dss.food_data import delete_favorite_from_csv

    with tempfile.TemporaryDirectory() as data_dir:
        mon_an_path = os.path.join(data_dir, "MonAn.csv")
        favorite_path = os.path.join(data_dir, "Favorite.csv")
        recipe_path = os.path.join(data_dir, "ChiTietCongThuc.csv")
        shutil.copyfile(MON_AN_PATH, mon_an_path)
        shutil.copyfile(FAVORITE_PATH, favorite_path)
        shutil.copyfile(CONG_THUC_PATH, recipe_path)
        original_dishes = pd.read_csv(mon_an_path, encoding="utf-8-sig")
        original_recipes = pd.read_csv(recipe_path, encoding="utf-8-sig")

        favorite_id = save_recipe_to_csv(
            "Món cần xóa",
            180,
            [
                {"ten_nguyen_lieu": "Cá hồi", "khoi_luong_g": 100},
                {"ten_nguyen_lieu": "Bánh phở", "khoi_luong_g": 80},
            ],
            mon_an_path=mon_an_path,
            recipe_path=recipe_path,
            favorite_path=favorite_path,
        )
        recipes = pd.read_csv(recipe_path, encoding="utf-8-sig")
        assert len(recipes[recipes["ma_mon_an"].astype(str) == favorite_id]) == 2

        delete_favorite_from_csv(
            favorite_id,
            favorite_path=favorite_path,
            recipe_path=recipe_path,
        )
        favorites = pd.read_csv(favorite_path, encoding="utf-8-sig")
        recipes = pd.read_csv(recipe_path, encoding="utf-8-sig")
        dishes = pd.read_csv(mon_an_path, encoding="utf-8-sig")
        assert favorite_id not in favorites["ma_mon_an"].astype(str).tolist()
        assert favorite_id not in recipes["ma_mon_an"].astype(str).tolist()
        assert len(recipes) == len(original_recipes)
        assert len(dishes) == len(original_dishes)
    return "Xóa món tự tạo đã xóa sạch công thức liên kết và giữ nguyên dữ liệu khác"


CASES = [case_1_menu_matches_energy_target, case_2_exclude_seafood, case_3_goal_changes_menu,
         case_4_age_eligibility, case_5_fiber_and_cholesterol_respected, case_6_recipe_group_exclusion,
         case_7_incompatible_model_falls_back, case_8_numeric_model_labels_are_translated,
         case_9_target_weight_goal, case_10_probability_chart_uses_seven_classifier_labels,
         case_11_dish_menu_has_three_or_four_items, case_12_custom_recipe_is_saved_to_csv_database,
         case_13_favorites_support_persistent_crud, case_14_deleting_favorite_clears_row_selection,
         case_15_deleting_new_recipe_removes_linked_details,
         case_16_food_materials_and_dishes_are_classified,
         case_17_food_catalog_excludes_unused_metadata,
         case_18_duration_controls_safe_daily_calories,
         case_19_short_ui_duration_is_automatically_extended,
         case_20_weekly_schedule_adds_database_dishes_and_shows_tracking_controls,
         case_21_confirmed_personal_data_persists_and_loads_from_csv,
         case_22_weekly_optimizer_caps_repeat_and_persists_daily_menus,
         case_23_actual_day_editor_keeps_optimized_plan]


def test_all():
    for c in CASES:
        c()


if __name__ == "__main__":
    for c in CASES:
        print(f"[PASS] {c.__name__}: {c()}")
