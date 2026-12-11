"""Ứng dụng Streamlit: Hệ hỗ trợ quyết định dinh dưỡng (Đã loại bỏ toàn bộ mục giá/chi phí)."""
import hashlib
import json
from datetime import date, timedelta
import altair as alt
import pandas as pd
import streamlit as st

try:
    from dss import config as C
    from dss.food_data import (
        add_existing_dish_to_favorites,
        delete_favorite_from_csv,
        load_catalog_and_materials,
        save_recipe_to_csv,
        update_favorite_in_csv,
    )
    from dss.nutrition import (
        bmi,
        bmi_category,
        build_targets,
        check_age_eligibility,
        daily_kcal_adjustment_for_duration,
        goal_from_weights,
        minimum_safe_duration_weeks,
    )
    from dss.classifier import load_bundle, predict, probabilities_in_label_order, risk_factors
    from dss.optimizer import solve_menus, PRESETS, BLOCK_NAMES_VI
    from dss.personal_data import load_personal, load_personal_csv, save_personal
    from dss.schedule_data import (
        clear_planned_day,
        delete_day_item,
        load_schedule,
        replace_planned_schedule,
        save_actual_day,
        set_planned_day,
        update_day_item,
    )
    from dss.schedule_planner import optimize_schedule
except ImportError:
    import config as C
    from food_data import (
        add_existing_dish_to_favorites,
        delete_favorite_from_csv,
        load_catalog_and_materials,
        save_recipe_to_csv,
        update_favorite_in_csv,
    )
    from nutrition import (
        bmi,
        bmi_category,
        build_targets,
        check_age_eligibility,
        daily_kcal_adjustment_for_duration,
        goal_from_weights,
        minimum_safe_duration_weeks,
    )
    from classifier import load_bundle, predict, probabilities_in_label_order, risk_factors
    from optimizer import solve_menus, PRESETS, BLOCK_NAMES_VI
    from personal_data import load_personal, load_personal_csv, save_personal
    from schedule_data import (
        clear_planned_day,
        delete_day_item,
        load_schedule,
        replace_planned_schedule,
        save_actual_day,
        set_planned_day,
        update_day_item,
    )
    from schedule_planner import optimize_schedule


### ---------------------------------------------------------\n### STYLING & PAGE CONFIG\n### ---------------------------------------------------------\
st.set_page_config(
    page_title="Hệ hỗ trợ quyết định dinh dưỡng",
    page_icon="🥗",
    layout="wide"
)

MEMBERS = [
    ("Bùi Lê Minh Nhựt", "25TH0015"),
    ("Phạm Thị Minh Thuyết", "25TH0035"),
    ("Phan Minh Lãm", "25TH0029"),
]

WEEKDAYS = ["T2", "T3", "T4", "T5", "T6", "T7", "CN"]
WEEKDAY_NAMES = [
    "Thứ Hai",
    "Thứ Ba",
    "Thứ Tư",
    "Thứ Năm",
    "Thứ Sáu",
    "Thứ Bảy",
    "Chủ Nhật",
]

### ---------------------------------------------------------\n### TẢI DỮ LIỆU CSDL (MonAn + Favorite + ChiTietCongThuc + food_materials)\n### ---------------------------------------------------------\
@st.cache_data
def get_catalog_and_materials_cached():
    return load_catalog_and_materials()

@st.cache_resource
def get_models():
    return load_bundle()

base_catalog, raw_materials, recipes_dict, df_mon = get_catalog_and_materials_cached()
bundle = get_models()
favorite_database_mask = (
    df_mon["ma_mon_an"].astype(str).str.startswith("FAV-")
    if not df_mon.empty and "ma_mon_an" in df_mon.columns
    else pd.Series(False, index=df_mon.index)
)
favorite_database = {}
if not df_mon.empty and {"ma_mon_an", "ten_mon_an", "khoi_luong_1_phan"}.issubset(df_mon.columns):
    favorite_database = {
        str(row["ma_mon_an"]): {
            "ma_mon_an": str(row["ma_mon_an"]),
            "ten_mon_an": row["ten_mon_an"],
            "khoi_luong_1_phan": float(row["khoi_luong_1_phan"]),
        }
        for _, row in df_mon.loc[favorite_database_mask].iterrows()
    }

### ---------------------------------------------------------\n### DEFAULTS & SESSION STATE\n### ---------------------------------------------------------\n
DEFAULT_PROFILE = {
    "Age": 32,
    "Gender": "Nam",
    "Height_cm": 168.0,
    "Weight": 76.5,
    "waist": 88.0,
    "hip": 100.0,
    "activity": "Vận động nhẹ (tập 1-3 ngày/tuần)",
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

CAEC_OPTS = {"Không bao giờ": "no", "Thỉnh thoảng": "Sometimes", "Thường xuyên": "Frequently", "Luôn luôn": "Always"}
MTRANS_OPTS = {"Xe buýt/tàu điện": "Public_Transportation", "Đi bộ": "Walking", "Ô tô": "Automobile", "Xe máy": "Motorbike", "Xe đạp": "Bike"}
FAF_OPTS = {"Không tập": 0, "1–2 ngày/tuần": 1, "3–4 ngày/tuần": 2, "5 ngày trở lên": 3}
TUE_OPTS = {"0–2 giờ/ngày": 0, "3–5 giờ/ngày": 1, "Trên 5 giờ/ngày": 2}
CH2O_OPTS = {"Dưới 1 lít": 1, "1–2 lít": 2, "Trên 2 lít": 3}
FCVC_OPTS = {"Hiếm khi": 1, "Thỉnh thoảng": 2, "Thường xuyên": 3}
persisted_personal = load_personal(C.PERSONAL_PATH)
st.session_state.setdefault(
    "profile", persisted_personal["profile"] if persisted_personal else None
)
st.session_state.setdefault("assessment", None)
st.session_state.setdefault(
    "targets", persisted_personal["targets"] if persisted_personal else None
)
st.session_state.setdefault(
    "goal", persisted_personal["goal"] if persisted_personal else "Giảm cân"
)
st.session_state.setdefault("menu_result", None)
st.session_state.setdefault("schedule", {})
st.session_state.setdefault("approved_plan", None)
st.session_state.setdefault("custom_dishes", {})  # Lưu trữ các món ăn cá nhân hóa do người dùng tự thêm
st.session_state.setdefault("favorite_dishes", {})
st.session_state["favorite_dishes"] = {
    item["ten_mon_an"]: item for item in favorite_database.values()
}
st.session_state.setdefault(
    "target_weight",
    persisted_personal["target_weight"] if persisted_personal else None,
)
st.session_state.setdefault(
    "target_weight_input",
    float(
        st.session_state["target_weight"]
        or (persisted_personal["profile"]["Weight"] if persisted_personal else DEFAULT_PROFILE["Weight"])
    ),
)
st.session_state.setdefault(
    "target_start_date",
    persisted_personal["target_start_date"] if persisted_personal else date.today(),
)
st.session_state.setdefault(
    "target_duration_weeks",
    persisted_personal["target_duration_weeks"] if persisted_personal else 1,
)
st.session_state.setdefault("target_start_date_input", st.session_state["target_start_date"])
st.session_state.setdefault(
    "target_duration_weeks_input", st.session_state["target_duration_weeks"]
)
st.session_state.setdefault("target_duration_warning", None)
st.session_state.setdefault("_personal_initialized", False)
st.session_state.setdefault("excluded_material_names", [])
st.session_state.setdefault("excluded_dish_names", [])

def migrate_legacy_schedule():
    """Giữ lại lịch cũ theo thứ bằng cách chuyển vào tuần hiện tại."""
    schedule = st.session_state["schedule"]
    legacy_days = [day for day in WEEKDAYS if day in schedule]
    if not legacy_days:
        return
    monday = date.today() - timedelta(days=date.today().weekday())
    for day in legacy_days:
        iso_day = (monday + timedelta(days=WEEKDAYS.index(day))).isoformat()
        schedule.setdefault(iso_day, []).extend(schedule.pop(day))

migrate_legacy_schedule()

def yn(v):
    return "yes" if v == "Có" else "no"

def option_index(options, value, default=0):
    return next(
        (index for index, option_value in enumerate(options.values()) if option_value == value),
        default,
    )

def get_current_catalog():
    """Tổng hợp catalog gốc và danh sách món ăn cá nhân hóa do người dùng thêm."""
    custom = st.session_state.get("custom_dishes", {})
    if not custom:
        return base_catalog
    custom_df = pd.DataFrame(list(custom.values()))
    combined = pd.concat([custom_df, base_catalog], ignore_index=True).drop_duplicates(subset=["food_name"])
    return combined.reset_index(drop=True)

def persist_confirmed_personal_data():
    save_personal(
        C.PERSONAL_PATH,
        st.session_state["profile"],
        st.session_state["target_weight"],
        st.session_state["goal"],
        st.session_state["target_start_date"],
        st.session_state["target_duration_weeks"],
        st.session_state["targets"],
    )

def apply_personal_record(personal):
    profile = personal["profile"]
    st.session_state["profile"] = profile
    st.session_state["target_weight"] = personal["target_weight"]
    st.session_state["target_weight_input"] = personal["target_weight"]
    st.session_state["goal"] = personal["goal"]
    st.session_state["target_start_date"] = personal["target_start_date"]
    st.session_state["target_start_date_input"] = personal["target_start_date"]
    st.session_state["target_duration_weeks"] = personal["target_duration_weeks"]
    st.session_state["target_duration_weeks_input"] = personal[
        "target_duration_weeks"
    ]
    st.session_state["target_duration_warning"] = None
    st.session_state["menu_result"] = None
    st.session_state["approved_plan"] = None
    process_profile_submission(profile)

def process_profile_submission(p_dict):
    if not isinstance(p_dict, dict):
        return
    pr = {key: value for key, value in p_dict.items() if key in DEFAULT_PROFILE}
    st.session_state["profile"] = pr
    if st.session_state["target_weight"] is None:
        st.session_state["target_weight"] = float(pr.get("Weight", 76.5))
        st.session_state["target_weight_input"] = st.session_state["target_weight"]
    st.session_state["goal"] = goal_from_weights(
        float(pr.get("Weight", 76.5)),
        float(st.session_state["target_weight"]),
    )
    minimum_weeks = minimum_safe_duration_weeks(
        pr.get("Gender", "Nam"),
        pr.get("Age", 32),
        pr.get("Height_cm", 168.0),
        float(pr.get("Weight", 76.5)),
        float(st.session_state["target_weight"]),
        pr.get("activity", "Vận động nhẹ (tập 1-3 ngày/tuần)"),
    )
    duration_weeks = int(st.session_state["target_duration_weeks"])
    if minimum_weeks is not None and duration_weeks < minimum_weeks:
        duration_weeks = minimum_weeks
        st.session_state["target_duration_weeks"] = minimum_weeks
        st.session_state["target_duration_weeks_input"] = minimum_weeks
        st.session_state["target_duration_warning"] = minimum_weeks
    eligible, _ = check_age_eligibility(int(pr.get("Age", 32)))
    
    ml_user = {
        "Age": pr.get("Age", 32),
        "Gender": "Male" if pr.get("Gender", "Nam") == "Nam" else "Female",
        "Height": pr.get("Height_cm", 168.0) / 100,
        "Weight": pr.get("Weight", 76.5),
        "FCVC": pr.get("FCVC", 2),
        "NCP": pr.get("NCP", 3),
        "CH2O": pr.get("CH2O", 2),
        "FAF": pr.get("FAF", 1),
        "TUE": pr.get("TUE", 1),
        "FAVC": pr.get("FAVC", "no"),
        "CAEC": pr.get("CAEC", "Sometimes"),
        "SMOKE": pr.get("SMOKE", "no"),
        "SCC": pr.get("SCC", "no"),
        "CALC": pr.get("CALC", "Sometimes"),
        "MTRANS": pr.get("MTRANS", "Public_Transportation"),
        "family_history_with_overweight": pr.get("family_history_with_overweight", "yes"),
    }
    
    h_cm = pr.get("Height_cm", 168.0)
    w_kg = pr.get("Weight", 76.5)
    waist = pr.get("waist", 88.0)
    hip = pr.get("hip", 100.0)
    
    bmi_val = bmi(w_kg, h_cm)
    bmi_cat, _ = bmi_category(bmi_val)
    
    st.session_state["assessment"] = {
        "bmi": bmi_val,
        "bmi_cat": bmi_cat,
        "whr": waist / hip if hip > 0 else 0.88,
        "ml": predict(bundle, ml_user) if bundle is not None else None,
        "risks": risk_factors(ml_user),
    }
    
    if eligible:
        activity = pr.get("activity", "Vận động nhẹ (tập 1-3 ngày/tuần)")
        daily_kcal_adjustment = (
            daily_kcal_adjustment_for_duration(
                w_kg,
                float(st.session_state["target_weight"]),
                duration_weeks,
            )
            if minimum_weeks is not None
            else 0
        )
        t = build_targets(
            pr.get("Gender", "Nam"),
            pr.get("Age", 32),
            h_cm,
            w_kg,
            activity,
            st.session_state["goal"],
            daily_kcal_adjustment=daily_kcal_adjustment,
        )
        st.session_state["targets"] = t
    else:
        st.session_state["targets"] = None
    persist_confirmed_personal_data()
    st.session_state["_personal_initialized"] = True

if (
    st.session_state["profile"] is not None
    and not st.session_state["_personal_initialized"]
):
    process_profile_submission(st.session_state["profile"])
    st.session_state["_personal_initialized"] = True

def day_totals(items):
    keys = ["kcal", "protein", "fat", "carb", "fiber", "chol"]
    if not items:
        return {k: 0.0 for k in keys}
    return {k: round(sum(it.get(k, 0.0) for it in items), 1) for k in keys}

def manual_item(row, grams):
    f = grams / 100.0
    return {
        "food": row["food_name"],
        "meal_role": row.get("meal_role", ""),
        "grams": grams,
        "kcal": round(row["calories"] * f, 1),
        "protein": round(row["protein"] * f, 1),
        "fat": round(row["fat"] * f, 1),
        "carb": round(row.get("carbohydrates", row.get("carb", 0)) * f, 1),
        "fiber": round(row["fiber"] * f, 1),
        "chol": round(row["cholesterol"] * f, 1),
    }

def add_items(day_iso, items):
    set_planned_day(C.OPTIMIZED_SCHEDULE_PATH, day_iso, items)


def risk_chart_data(proba):
    """Sắp xếp xác suất theo đúng thứ tự nhãn của bộ phân loại."""
    return pd.Series(probabilities_in_label_order(proba), name="Xác suất")


def render_assessment(a):
    ml = a.get("ml")
    st.markdown("### Kết quả dự đoán & đánh giá thể trạng")
    if ml is None:
        st.info("Chưa nạp mô hình học máy, hiển thị phân loại BMI tiêu chuẩn.")
    else:
        st.markdown(f"## Phân loại thể trạng: **{ml['label_vi']}**")
        st.progress(ml["confidence"], text=f"Độ tin cậy của mô hình: {ml['confidence']*100:.0f}%")
        st.markdown(f"👉 **Chỉ dựa trên thói quen**: **{ml['habits_only_label_vi']}** ({ml['habits_only_confidence']*100:.0f}%)")
        with st.expander("📊 Xác suất các nhóm nguy cơ"):
            chart_data = risk_chart_data(ml["proba"]).rename_axis("label").reset_index(name="Xác suất")
            chart = alt.Chart(chart_data).mark_bar().encode(
                x=alt.X(
                    "label:N",
                    sort=chart_data["label"].tolist(),
                    axis=alt.Axis(labelAngle=0),
                ),
                y=alt.Y("Xác suất:Q", title="Xác suất", axis=alt.Axis(format=".0%")),
                tooltip=[
                    "label:N",
                    alt.Tooltip("Xác suất:Q", title="Xác suất", format=".1%"),
                ],
            )
            st.altair_chart(chart, use_container_width=True)

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Chỉ số BMI", f"{a['bmi']:.1f} kg/m²")
        st.metric("Tỉ lệ eo/mông (WHR)", f"{a['whr']:.2f}")
        st.markdown(f"**Phân loại theo BMI:** {a['bmi_cat']}")
    with c2:
        st.markdown("##### Các yếu tố nguy cơ từ thói quen")
        if a.get("risks"):
            for r in a["risks"]:
                st.write(f"- ⚠️ {r}")
        else:
            st.write("- ✅ Chưa ghi nhận yếu tố nguy cơ nổi bật từ thói quen.")

# ---------------------------------------------------------
# GIAO DIỆN CHÍNH
# ---------------------------------------------------------
catalog = get_current_catalog()

if st.session_state["profile"] is None:
    st.markdown("## 📋 Khảo Sát Thông Tin Cá Nhân & Dinh Dưỡng")
    st.info("💡 Điền khảo sát hoặc tải lên personal.csv để khôi phục hồ sơ đã lưu.")

    tab_input, tab_upload = st.tabs(["📝 Điền thông tin khảo sát trực tiếp", "📤 Tải lên hồ sơ"])

    with tab_input:
        saved_profile = persisted_personal["profile"] if persisted_personal else {}
        p = {**DEFAULT_PROFILE, **saved_profile}
        with st.form("initial_survey_form"):
            c1, c2 = st.columns(2)
            with c1:
                st.subheader("1. Thông tin nhân trắc")
                age = st.slider("Tuổi", C.AGE_MIN, C.AGE_MAX, p["Age"])
                gender = st.selectbox(
                    "Giới tính",
                    ["Nam", "Nữ"],
                    index=0 if p["Gender"] == "Nam" else 1,
                )
                height = st.number_input("Chiều cao (cm)", 120.0, 220.0, float(p["Height_cm"]), 0.5)
                weight = st.number_input("Cân nặng (kg)", 30.0, 200.0, float(p["Weight"]), 0.5)
                waist = st.number_input("Vòng eo (cm)", 50.0, 150.0, float(p["waist"]), 0.5)
                hip = st.number_input("Vòng mông (cm)", 60.0, 160.0, float(p["hip"]), 0.5)
                activity_options = list(C.ACTIVITY_LEVELS)
                activity = st.selectbox(
                    "Mức độ vận động",
                    activity_options,
                    index=activity_options.index(p["activity"])
                    if p["activity"] in activity_options
                    else 1,
                )
            with c2:
                st.subheader("2. Thói quen sinh hoạt")
                fcvc_options = list(FCVC_OPTS)
                fcvc_lbl = st.radio(
                    "Tần suất ăn rau xanh",
                    fcvc_options,
                    index=option_index(FCVC_OPTS, p["FCVC"], 1),
                    horizontal=True,
                )
                ncp = st.select_slider("Số bữa chính mỗi ngày", options=[1, 2, 3, 4], value=int(p["NCP"]))
                ch2o_options = list(CH2O_OPTS)
                ch2o_lbl = st.radio(
                    "Lượng nước uống mỗi ngày",
                    ch2o_options,
                    index=option_index(CH2O_OPTS, p["CH2O"], 1),
                    horizontal=True,
                )
                faf_options = list(FAF_OPTS)
                faf_lbl = st.selectbox(
                    "Tần suất vận động thể chất",
                    faf_options,
                    index=option_index(FAF_OPTS, p["FAF"], 1),
                )
                tue_options = list(TUE_OPTS)
                tue_lbl = st.selectbox(
                    "Thời gian dùng thiết bị điện tử",
                    tue_options,
                    index=option_index(TUE_OPTS, p["TUE"], 1),
                )
                favc = st.radio(
                    "Thường ăn đồ nhiều calo?",
                    ["Không", "Có"],
                    index=1 if p["FAVC"] == "yes" else 0,
                    horizontal=True,
                )
                caec_options = list(CAEC_OPTS)
                caec_lbl = st.selectbox(
                    "Tần suất ăn vặt",
                    caec_options,
                    index=option_index(CAEC_OPTS, p["CAEC"], 1),
                )
                calc_lbl = st.selectbox(
                    "Tần suất uống rượu bia",
                    caec_options,
                    index=option_index(CAEC_OPTS, p["CALC"], 1),
                )
                smoke = st.radio(
                    "Hút thuốc lá?",
                    ["Không", "Có"],
                    index=1 if p["SMOKE"] == "yes" else 0,
                    horizontal=True,
                )
                scc = st.radio(
                    "Chủ động theo dõi calo?",
                    ["Không", "Có"],
                    index=1 if p["SCC"] == "yes" else 0,
                    horizontal=True,
                )
                mtrans_options = list(MTRANS_OPTS)
                mtrans_lbl = st.selectbox(
                    "Phương tiện di chuyển chính",
                    mtrans_options,
                    index=option_index(MTRANS_OPTS, p["MTRANS"], 0),
                )
                family = st.radio(
                    "Tiền sử gia đình béo phì?",
                    ["Không", "Có"],
                    index=1 if p["family_history_with_overweight"] == "yes" else 0,
                    horizontal=True,
                )

            submitted = st.form_submit_button("🚀 Submit & Chuyển Sang Đánh Giá Dinh Dưỡng", type="primary", use_container_width=True)

        if submitted:
            new_profile = {
                "Age": age, "Gender": gender, "Height_cm": height, "Weight": weight, "waist": waist, "hip": hip,
                "activity": activity, "FCVC": FCVC_OPTS[fcvc_lbl], "NCP": ncp, "CH2O": CH2O_OPTS[ch2o_lbl],
                "FAF": FAF_OPTS[faf_lbl], "TUE": TUE_OPTS[tue_lbl], "FAVC": yn(favc), "CAEC": CAEC_OPTS[caec_lbl],
                "CALC": CAEC_OPTS[calc_lbl], "SMOKE": yn(smoke), "SCC": yn(scc), "MTRANS": MTRANS_OPTS[mtrans_lbl],
                "family_history_with_overweight": yn(family),
            }
            process_profile_submission(new_profile)
            st.success("✅ Đã ghi nhận thông tin khảo sát!")
            st.rerun()

    with tab_upload:
        st.write("Tải lên personal.csv đã xuất từ ứng dụng để nạp và đồng bộ hồ sơ.")
        uploaded_file = st.file_uploader(
            "📤 Tải lên personal.csv",
            type=["csv"],
            key="initial_personal_csv_uploader",
        )
        if uploaded_file is None:
            st.session_state.pop("_initial_personal_csv_signature", None)
        else:
            uploaded_bytes = uploaded_file.getvalue()
            upload_signature = hashlib.sha256(uploaded_bytes).hexdigest()
            already_imported = (
                st.session_state.get("_initial_personal_csv_signature")
                == upload_signature
            )
        if uploaded_file is not None and not already_imported:
            try:
                personal = load_personal_csv(uploaded_bytes, uploaded_file.name)
                if personal is None:
                    raise ValueError("File CSV không có hồ sơ cá nhân.")
                apply_personal_record(personal)
                st.session_state["_initial_personal_csv_signature"] = upload_signature
                st.success("🎉 Đã nạp hồ sơ và đồng bộ vào personal.csv.")
                st.rerun()
            except (OSError, ValueError) as e:
                st.error(f"Không thể nạp hồ sơ CSV: {e}")

else:
    st.sidebar.title("🥗 Menu Chức Năng")
    eligible, eligibility_message = check_age_eligibility(
        int(st.session_state["profile"].get("Age", 32))
    )
    if eligible:
        page = st.sidebar.radio(
            "Lựa chọn chức năng:",
            [
                "1. Nhu cầu dinh dưỡng & mục tiêu",
                "2. Tối ưu thực đơn theo ngày",
                "3. Lịch trình dinh dưỡng theo tuần"
            ]
        )
    else:
        page = "ngoài phạm vi"
        st.sidebar.warning(eligibility_message)

    pr = st.session_state["profile"]
    st.sidebar.markdown("---")
    st.sidebar.markdown("##### 👤 Hồ sơ người dùng")
    st.sidebar.write(f"- **Giới tính:** {pr.get('Gender', 'Nam')} | **Tuổi:** {pr.get('Age', 32)}")
    st.sidebar.write(f"- **Chiều cao:** {pr.get('Height_cm', 168.0)} cm | **Cân nặng:** {pr.get('Weight', 76.5)} kg")
    st.sidebar.write(f"- **Mục tiêu:** {st.session_state['goal']}")

    if st.sidebar.button("🔄 Nhập lại thông tin khảo sát", use_container_width=True):
        st.session_state["profile"] = None
        st.session_state["target_weight"] = None
        st.session_state["goal"] = "Giảm cân"
        st.session_state["targets"] = None
        st.rerun()

    st.sidebar.markdown("---")
    with st.sidebar.expander("💾 Lưu trữ thông tin cá nhân"):
        with open(C.PERSONAL_PATH, "rb") as personal_file:
            personal_csv = personal_file.read()
        export_col, upload_col = st.columns(2)
        with export_col:
            st.download_button(
                label="📥 Xuất file",
                data=personal_csv,
                file_name="personal.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with upload_col:
            up_file = st.file_uploader(
                "📤 Tải lên",
                type=["csv"],
                key="sb_personal_csv_uploader",
            )
        already_imported = False
        if up_file is None:
            st.session_state.pop("_personal_csv_import_signature", None)
        else:
            upload_bytes = up_file.getvalue()
            upload_signature = hashlib.sha256(upload_bytes).hexdigest()
            already_imported = (
                st.session_state.get("_personal_csv_import_signature")
                == upload_signature
            )
        if up_file is not None and not already_imported:
            try:
                personal = load_personal_csv(upload_bytes, up_file.name)
                if personal is None:
                    raise ValueError("File CSV không có hồ sơ cá nhân.")
                apply_personal_record(personal)
                st.session_state["_personal_csv_import_signature"] = upload_signature
                st.success("🎉 Đã nạp hồ sơ và đồng bộ vào personal.csv.")
                st.rerun()
            except (OSError, ValueError) as e:
                st.error(f"Không thể nạp hồ sơ CSV: {e}")

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Thành viên Nhóm 9**")
    for name, mssv in MEMBERS:
        st.sidebar.markdown(f"- {name} – {mssv}")

    duration_warning = st.session_state.get("target_duration_warning")
    if duration_warning is not None:
        st.warning(
            f"Thời gian lộ trình ngắn hơn mức an toàn tối thiểu ước tính "
            f"({duration_warning} tuần). Đã tự điều chỉnh lên {duration_warning} tuần "
            "để tính calories và các chất dinh dưỡng hằng ngày."
        )
        st.session_state["target_duration_warning"] = None

    # CHỨC NĂNG 1
    if not eligible:
        st.warning(f"⚠️ {eligibility_message} Ứng dụng không cung cấp mục tiêu hoặc thực đơn dinh dưỡng cho hồ sơ này.")
        assessment = st.session_state.get("assessment")
        if assessment is not None:
            render_assessment(assessment)

    elif page.startswith("1."):
        st.markdown("## 🎯 Nhu Cầu Dinh Dưỡng & Mục Tiêu")
        a = st.session_state.get("assessment")
        if a is not None:
            render_assessment(a)

        st.markdown("---")
        st.subheader("⚙️ Thiết lập mục tiêu dinh dưỡng")
        c_w, c_g, c_start, c_duration = st.columns(4)
        with c_w:
            weight_goal = st.number_input(
                "Cân nặng để tính mục tiêu (kg)",
                30.0,
                200.0,
                step=0.5,
                key="target_weight_input",
            )
        suggested_goal = goal_from_weights(float(pr.get("Weight", 76.5)), float(weight_goal))
        with c_g:
            st.metric("Mục tiêu được xác định", suggested_goal)
        current_weight = float(pr.get("Weight", 76.5))
        target_weight = float(weight_goal)
        activity = pr.get("activity", "Vận động nhẹ (tập 1-3 ngày/tuần)")
        minimum_weeks = minimum_safe_duration_weeks(
            pr.get("Gender", "Nam"),
            pr.get("Age", 32),
            pr.get("Height_cm", 168.0),
            current_weight,
            target_weight,
            activity,
        )
        duration_adjusted = False
        if minimum_weeks is not None:
            requested_weeks = int(st.session_state["target_duration_weeks_input"])
            if requested_weeks < minimum_weeks:
                st.session_state["target_duration_weeks_input"] = minimum_weeks
                duration_adjusted = True
        with c_start:
            st.date_input(
                "Thời gian bắt đầu",
                key="target_start_date_input",
            )
        with c_duration:
            st.number_input(
                "Thời gian lộ trình (tuần)",
                min_value=1,
                max_value=max(
                    1000,
                    minimum_weeks or 1000,
                    int(st.session_state["target_duration_weeks_input"]),
                ),
                step=1,
                key="target_duration_weeks_input",
            )
        if duration_adjusted:
            st.warning(
                f"Thời gian lộ trình ngắn hơn mức an toàn tối thiểu ước tính "
                f"({minimum_weeks} tuần). Đã tự điều chỉnh và dùng {minimum_weeks} tuần "
                "để tính calories và các chất dinh dưỡng hằng ngày."
            )
        if minimum_weeks is None:
            st.error(
                "Không thể lập lộ trình giảm cân an toàn với mục tiêu hiện tại vì "
                "TDEE không cao hơn mức năng lượng tối thiểu cho phép."
            )
        duration_weeks = int(st.session_state["target_duration_weeks_input"])
        daily_kcal_adjustment = (
            daily_kcal_adjustment_for_duration(
                current_weight, target_weight, duration_weeks
            )
            if minimum_weeks is not None
            else 0
        )
        if st.button(
            "✅ Xác nhận mục tiêu",
            type="primary",
            disabled=minimum_weeks is None,
        ):
            st.session_state["target_weight"] = float(weight_goal)
            st.session_state["goal"] = suggested_goal
            st.session_state["target_start_date"] = st.session_state[
                "target_start_date_input"
            ]
            st.session_state["target_duration_weeks"] = duration_weeks
            st.session_state["menu_result"] = None
            st.session_state["approved_plan"] = None
            confirmed_targets = build_targets(
                pr.get("Gender", "Nam"),
                pr.get("Age", 32),
                pr.get("Height_cm", 168.0),
                current_weight,
                activity,
                suggested_goal,
                daily_kcal_adjustment=daily_kcal_adjustment,
            )
            st.session_state["targets"] = confirmed_targets
            persist_confirmed_personal_data()
            st.success(
                f"Đã xác nhận: **{suggested_goal}** với cân nặng mục tiêu "
                f"**{weight_goal:.1f} kg** trong **{duration_weeks} tuần**."
            )
            st.rerun()

        goal = st.session_state["goal"]
        t = build_targets(
            pr.get("Gender", "Nam"),
            pr.get("Age", 32),
            pr.get("Height_cm", 168.0),
            current_weight,
            activity,
            goal,
            daily_kcal_adjustment=daily_kcal_adjustment,
        )
        st.markdown("##### Năng lượng & Vi/Đa lượng mục tiêu hằng ngày")
        st.caption(
            "Calories và đa lượng được ước tính theo mức thay đổi cân nặng trong "
            f"{duration_weeks} tuần; dùng quy đổi tĩnh xấp xỉ 7.700 kcal/kg, "
            "không thay thế tư vấn chuyên gia."
        )
        c1, c2, c3 = st.columns(3)
        c1.metric("BMR", f"{t['bmr']} kcal")
        c2.metric("TDEE", f"{t['tdee']} kcal")
        c3.metric("Mục tiêu Calo", f"{t['kcal']} kcal")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Protein (Đạm)", f"{t['protein_min']:.0f}–{t['protein_max']:.0f} g")
        m2.metric("Chất béo (Fat)", f"{t['fat_min']:.0f}–{t['fat_max']:.0f} g")
        m3.metric("Carbohydrate", f"{t['carb_min']:.0f}–{t['carb_max']:.0f} g")
        m4.metric("Chất xơ min", f"{t['fiber_min']} g")

    # CHỨC NĂNG 2
    elif page.startswith("2."):
        t = st.session_state.get("targets") or build_targets(pr.get("Gender", "Nam"), pr.get("Age", 32), pr.get("Height_cm", 168.0), pr.get("Weight", 76.5), pr.get("activity", "Vận động nhẹ (tập 1-3 ngày/tuần)"), st.session_state["goal"])
        st.markdown("## 🍽️ Tối Ưu Thực Đơn Theo Ngày")

        tab_opt, tab_cat = st.tabs(["🧩 Đề xuất thực đơn", "🥗 Danh mục món ăn"])
        
        # Tách món có sẵn khỏi món tự tạo trong Favorite.csv.
        monan_names = (
            sorted(df_mon.loc[~favorite_database_mask, "ten_mon_an"].tolist())
            if not df_mon.empty and "ten_mon_an" in df_mon.columns else []
        )
        custom_dishes_dict = st.session_state.get("custom_dishes", {})
        favorite_database = (
            df_mon.loc[favorite_database_mask]
            if not df_mon.empty else pd.DataFrame(columns=["ma_mon_an", "ten_mon_an", "khoi_luong_1_phan"])
        )
        favorite_dishes = {
            str(row["ten_mon_an"]): {
                "ma_mon_an": str(row["ma_mon_an"]),
                "ten_mon_an": str(row["ten_mon_an"]),
                "khoi_luong_1_phan": float(row["khoi_luong_1_phan"]),
            }
            for _, row in favorite_database.iterrows()
        }
        all_dish_options = sorted(list(set(
            monan_names + list(favorite_dishes) + list(custom_dishes_dict.keys())
        )))
        
        all_recipes_dict = dict(recipes_dict)
        for cname, cinfo in custom_dishes_dict.items():
            all_recipes_dict[cname] = {
                "khoi_luong_1_phan": cinfo.get("khoi_luong_1_phan", 100.0),
                "ingredients": cinfo.get("ingredients", [])
            }

        with tab_opt:
            material_col, dish_col = st.columns(2)
            with material_col:
                material_options = sorted(raw_materials["food_name"].dropna().unique().tolist()) if not raw_materials.empty else []
                st.markdown("##### Các loại thực phẩm không ăn")
                material_pick = st.selectbox(
                    "Chọn thực phẩm",
                    [""] + [name for name in material_options if name not in st.session_state["excluded_material_names"]],
                    key="excluded_material_pick",
                )
                if st.button("➕ Thêm thực phẩm không ăn", key="add_excluded_material"):
                    if material_pick:
                        st.session_state["excluded_material_names"].append(material_pick)
                        st.rerun()
                if st.session_state["excluded_material_names"]:
                    st.caption("Danh sách thực phẩm không ăn:")
                    for index, name in enumerate(st.session_state["excluded_material_names"]):
                        c_name, c_remove = st.columns([4, 1])
                        c_name.write(f"- {name}")
                        if c_remove.button("Xóa", key=f"remove_excluded_material_{index}"):
                            st.session_state["excluded_material_names"].pop(index)
                            st.rerun()
                else:
                    st.caption("Chưa chọn thực phẩm nào.")
            with dish_col:
                st.markdown("##### Món cụ thể không ăn")
                dish_pick = st.selectbox(
                    "Chọn món",
                    [""] + [name for name in all_dish_options if name not in st.session_state["excluded_dish_names"]],
                    key="excluded_dish_pick",
                )
                if st.button("➕ Thêm món không ăn", key="add_excluded_dish"):
                    if dish_pick:
                        st.session_state["excluded_dish_names"].append(dish_pick)
                        st.rerun()
                if st.session_state["excluded_dish_names"]:
                    st.caption("Danh sách món không ăn:")
                    for index, name in enumerate(st.session_state["excluded_dish_names"]):
                        c_name, c_remove = st.columns([4, 1])
                        c_name.write(f"- {name}")
                        if c_remove.button("Xóa", key=f"remove_excluded_dish_{index}"):
                            st.session_state["excluded_dish_names"].pop(index)
                            st.rerun()
                else:
                    st.caption("Chưa chọn món nào.")

            excluded_foods = st.session_state["excluded_material_names"] + st.session_state["excluded_dish_names"]
            excluded_groups = []
            left, right = st.columns(2)
            with left:
                use_favorites = st.checkbox("Sử dụng danh sách Món yêu thích")
            with right:
                preset = st.selectbox("Tiêu chí ưu tiên", list(PRESETS.keys()), index=0)
                min_groups = st.slider("Số nhóm tối thiểu", 2, 5, C.MIN_GROUPS if C else 3)
                main_meals = st.number_input(
                    "Số bữa chính trong ngày",
                    min_value=1,
                    max_value=4,
                    value=getattr(C, "MAIN_MEALS_PER_DAY", 3) if C else 3,
                    step=1,
                )
                max_main_dishes = int(main_meals)
                current_min_main_dishes = int(
                    st.session_state.get("minimum_main_dishes", max_main_dishes)
                )
                if not 1 <= current_min_main_dishes <= max_main_dishes:
                    st.session_state["minimum_main_dishes"] = min(
                        max_main_dishes, max(1, current_min_main_dishes)
                    )
                min_main_dishes = st.slider(
                    "Số món chính tối thiểu trong ngày",
                    min_value=1,
                    max_value=max_main_dishes,
                    value=min(max_main_dishes, max(1, current_min_main_dishes)),
                    key="minimum_main_dishes",
                )
                max_repeats_per_week = st.slider(
                    "Tần suất lặp lại món ăn trong tuần",
                    min_value=1,
                    max_value=7,
                    value=4,
                )
                st.caption("Số lần lặp lại tối đa một món ăn trong tuần")
                avoid_same_menus = st.checkbox(
                    "Không có ngày nào trùng thực đơn",
                    value=False,
                )
                consecutive_days_without_repeat = st.number_input(
                    "Số ngày liên tục không trùng món ăn",
                    min_value=0,
                    max_value=7,
                    value=1,
                    step=1,
                )
                st.caption(
                    "Không dùng lại món đã xuất hiện trong số ngày liền trước đã chọn; "
                    "0 để tắt."
                )

            if st.button("🚀 Tối ưu thực đơn", type="primary", use_container_width=True):
                if use_favorites and not favorite_dishes:
                    st.session_state["weekly_plan_result"] = None
                    st.error("Danh sách Món yêu thích đang trống. Hãy chọn món trong tab Tra cứu danh mục.")
                else:
                    dish_names = set(favorite_dishes) if use_favorites else set(monan_names)
                    menu_catalog = catalog[catalog["food_name"].isin(dish_names)].reset_index(drop=True)
                    plan_start = st.session_state["target_start_date"]
                    if isinstance(plan_start, str):
                        plan_start = date.fromisoformat(plan_start)
                    duration_weeks = int(st.session_state["target_duration_weeks"])
                    with st.spinner(
                        f"Đang tối ưu thực đơn cho {duration_weeks * 7} ngày..."
                    ):
                        plan_result = optimize_schedule(
                            menu_catalog,
                            t,
                            plan_start,
                            duration_weeks,
                            excluded_foods=excluded_foods,
                            excluded_groups=excluded_groups,
                            preset=preset,
                            min_groups=min_groups,
                            main_meals=int(main_meals),
                            min_main_dishes=min_main_dishes,
                            max_repeats_per_week=max_repeats_per_week,
                            avoid_same_menus=avoid_same_menus,
                            consecutive_days_without_repeat=(
                                consecutive_days_without_repeat
                            ),
                        )
                    st.session_state["weekly_plan_result"] = plan_result
                    if plan_result["feasible"]:
                        try:
                            replace_planned_schedule(
                                C.OPTIMIZED_SCHEDULE_PATH, plan_result["plans"]
                            )
                        except OSError as exc:
                            plan_result["saved"] = False
                            st.error(f"Không thể lưu lịch trình tối ưu: {exc}")
                        else:
                            plan_result["saved"] = True

            res = st.session_state.get("weekly_plan_result")
            if res:
                if not res["feasible"]:
                    failed_day = res["failed_date"].strftime("%d/%m/%Y")
                    st.error(
                        f"Không thể tạo đủ lịch trình: không tìm được thực đơn khả thi "
                        f"cho ngày {failed_day}. Lịch đã lưu trước đó được giữ nguyên."
                    )
                    if avoid_same_menus or consecutive_days_without_repeat:
                        st.info(
                            "Các ràng buộc không lặp thực đơn/món ăn có thể quá chặt. "
                            "Hãy tắt tùy chọn trùng thực đơn hoặc giảm số ngày liên tục "
                            "để tìm phương án khả thi."
                        )
                    diagnosis = res["result"].get("diagnosis") or {}
                    if diagnosis.get("culprits"):
                        st.info(
                            "Gợi ý: điều chỉnh các ràng buộc về "
                            + ", ".join(diagnosis["culprits"])
                        )
                else:
                    if res.get("saved"):
                        st.success(
                            f"Đã tối ưu và lưu {len(res['plans'])} ngày vào "
                            "LichTrinhToiUu.csv."
                        )
                    else:
                        st.error("Đã tính được lịch nhưng chưa thể lưu vào database.")
                    summary = pd.DataFrame(res["summaries"]).rename(
                        columns={
                            "date": "Ngày",
                            "foods": "Món ăn",
                            "kcal": "Calories (kcal)",
                            "protein": "Protein (g)",
                            "fat": "Chất béo (g)",
                            "carb": "Carbohydrate (g)",
                            "fiber": "Chất xơ (g)",
                            "chol": "Cholesterol (mg)",
                        }
                    )
                    st.dataframe(
                        summary,
                        hide_index=True,
                        use_container_width=True,
                    )

        with tab_cat:
            dish_tab, recipe_tab = st.tabs(["🍲 Món Ăn", "🧑‍🍳 Công thức mới"])

            with dish_tab:
                st.markdown("##### 🍲 Danh mục Món Ăn")
                title_col, search_col = st.columns([1, 1])
                with title_col:
                    st.markdown("###### ⭐ Danh sách món yêu thích")
                with search_col:
                    favorite_pick_options = [
                        name for name in monan_names if name not in favorite_dishes
                    ]
                    favorite_pick = st.selectbox(
                        "Tìm món ăn trong MonAn",
                        favorite_pick_options,
                        key="favorite_dish_search",
                        label_visibility="collapsed",
                        index=None,
                        placeholder="Nhập tên món ăn để tìm...",
                        accept_new_options=True,
                    )

                if favorite_pick:
                    if favorite_pick not in monan_names:
                        st.info("Món ăn chưa tồn tại, vui lòng thêm công thức thủ công")
                    elif st.button("⭐ Thêm vào yêu thích", key="add_favorite_dish"):
                        try:
                            source_id = df_mon.loc[
                                (~favorite_database_mask)
                                & (df_mon["ten_mon_an"] == favorite_pick),
                                "ma_mon_an",
                            ].iloc[0]
                            add_existing_dish_to_favorites(source_id)
                        except (IndexError, OSError, ValueError) as exc:
                            st.error(f"Không thể thêm món vào Favorite: {exc}")
                        else:
                            get_catalog_and_materials_cached.clear()
                            st.rerun()

                favorite_rows = []
                for _, favorite in favorite_database.iterrows():
                    dish_name = str(favorite["ten_mon_an"])
                    dish_info = catalog[catalog["food_name"] == dish_name]
                    portion = float(favorite.get("khoi_luong_1_phan", 100.0))
                    dish = dish_info.iloc[0] if not dish_info.empty else {}
                    recipe = all_recipes_dict.get(dish_name, {})
                    calories_per_100g = float(dish.get("calories", 0.0))
                    favorite_rows.append({
                        "Mã món ăn": str(favorite["ma_mon_an"]),
                        "Tên món ăn": dish_name,
                        "Khối lượng 1 phần (g)": portion,
                        "Calories (kcal)": round(
                            calories_per_100g * portion / 100.0
                            if calories_per_100g else
                            sum(float(item.get("calories", 0.0)) for item in recipe.get("ingredients", [])),
                            1,
                        ),
                    })

                favorites_col, recipe_col = st.columns([1, 1])
                selected_rows = []
                selected_favorite = None
                favorite_table_key = "favorite_dish_table_" + "_".join(
                    row["Mã món ăn"] for row in favorite_rows
                )
                with favorites_col:
                    favorite_table = pd.DataFrame(
                        [
                            {
                                "Tên món ăn": row["Tên món ăn"],
                                "Khối lượng 1 phần (g)": row["Khối lượng 1 phần (g)"],
                                "Calories (kcal)": row["Calories (kcal)"],
                            }
                            for row in favorite_rows
                        ],
                        columns=["Tên món ăn", "Khối lượng 1 phần (g)", "Calories (kcal)"],
                    )
                    favorite_selection = st.dataframe(
                        favorite_table,
                        hide_index=True,
                        use_container_width=True,
                        on_select="rerun",
                        selection_mode="single-row",
                        key=favorite_table_key,
                    )
                    selected_rows = favorite_selection.selection.rows
                    selected_index = selected_rows[0] if selected_rows else None
                    if selected_index is not None and 0 <= selected_index < len(favorite_rows):
                        selected_record = favorite_rows[selected_index]
                        selected_favorite = selected_record["Tên món ăn"]
                        if st.button("Xóa món khỏi danh sách yêu thích", key="remove_favorite_dish"):
                            try:
                                delete_favorite_from_csv(selected_record["Mã món ăn"])
                            except (OSError, ValueError) as exc:
                                st.error(f"Không thể xóa món khỏi Favorite: {exc}")
                            else:
                                get_catalog_and_materials_cached.clear()
                                st.rerun()

                        with st.form(f"edit_favorite_{selected_record['Mã món ăn']}"):
                            edited_name = st.text_input(
                                "Tên món ăn",
                                value=selected_record["Tên món ăn"],
                                key=f"favorite_name_{selected_record['Mã món ăn']}",
                            )
                            edited_portion = st.number_input(
                                "Khối lượng 1 phần (g)",
                                min_value=1.0,
                                max_value=10000.0,
                                value=float(selected_record["Khối lượng 1 phần (g)"]),
                                step=5.0,
                                key=f"favorite_portion_{selected_record['Mã món ăn']}",
                            )
                            if st.form_submit_button("Lưu thay đổi"):
                                try:
                                    update_favorite_in_csv(
                                        selected_record["Mã món ăn"],
                                        edited_name,
                                        edited_portion,
                                    )
                                except (OSError, ValueError) as exc:
                                    st.error(f"Không thể cập nhật món trong Favorite: {exc}")
                                else:
                                    get_catalog_and_materials_cached.clear()
                                    st.rerun()

                with recipe_col:
                    st.markdown("###### 📜 Công thức món ăn")
                    if selected_favorite:
                        recipe = all_recipes_dict.get(selected_favorite, {})
                        ingredients = recipe.get("ingredients", [])
                        if ingredients:
                            st.caption(
                                f"**{selected_favorite}** · Công thức cho "
                                f"{recipe.get('khoi_luong_1_phan', favorite_dishes[selected_favorite].get('khoi_luong_1_phan', 100.0))} g"
                            )
                            recipe_df = pd.DataFrame(ingredients)
                            recipe_columns = [
                                column for column in
                                ["ten_nguyen_lieu", "khoi_luong_g", "calories", "protein", "fat", "carb", "fiber"]
                                if column in recipe_df.columns
                            ]
                            st.dataframe(
                                recipe_df[recipe_columns].rename(columns={
                                    "ten_nguyen_lieu": "Nguyên liệu",
                                    "khoi_luong_g": "Khối lượng (g)",
                                    "calories": "Calories (kcal)",
                                    "protein": "Protein (g)",
                                    "fat": "Chất béo (g)",
                                    "carb": "Carbohydrate (g)",
                                    "fiber": "Chất xơ (g)",
                                }),
                                hide_index=True,
                                use_container_width=True,
                            )
                        else:
                            st.info("Món ăn này chưa có chi tiết công thức từng nguyên liệu.")
                    else:
                        st.caption("Chọn một món trong bảng để xem công thức.")

                st.caption("Bật tùy chọn sử dụng ở tab Đề xuất để tối ưu từ các món yêu thích.")
                
            with recipe_tab:
                st.markdown("##### 🧑‍🍳 Thêm công thức món ăn mới")
                new_dish_name = st.text_input(
                    "Tên món ăn mới",
                    placeholder="Ví dụ: Salad ức gà chanh dây",
                    key="new_dish_name",
                )
                mat_name_options = (
                    sorted(raw_materials["food_name"].dropna().unique().tolist())
                    if not raw_materials.empty else []
                )
                selected_ingredients = st.multiselect(
                    "Chọn các nguyên liệu thành phần trong công thức:",
                    mat_name_options,
                    key="new_recipe_ingredients",
                )
                material_lookup = (
                    raw_materials.set_index("food_name").to_dict("index")
                    if not raw_materials.empty else {}
                )
                weight_state = st.session_state.setdefault("new_recipe_weights", {})
                st.markdown("###### Bảng nguyên liệu và dinh dưỡng")
                table_columns = st.columns([2.0, 1.0, 1.05, 0.9, 0.95, 1.2, 0.9, 1.2])
                table_headers = [
                    "Nguyên liệu", "Khối lượng (g)", "Calories (kcal)", "Protein (g)",
                    "Chất béo (g)", "Carbohydrate (g)", "Chất xơ (g)", "Cholesterol (mg)",
                ]
                for column, header in zip(table_columns, table_headers):
                    column.markdown(f"**{header}**")

                totals = {
                    "Khối lượng (g)": 0.0,
                    "Calories (kcal)": 0.0,
                    "Protein (g)": 0.0,
                    "Chất béo (g)": 0.0,
                    "Carbohydrate (g)": 0.0,
                    "Chất xơ (g)": 0.0,
                    "Cholesterol (mg)": 0.0,
                }
                recipe_ingredients = []
                for ingredient in selected_ingredients:
                    material = material_lookup[ingredient]
                    amount_key = f"new_recipe_amount_{ingredient}"
                    if amount_key not in st.session_state:
                        st.session_state[amount_key] = float(weight_state.get(ingredient, 0.0))
                    row_columns = st.columns([2.0, 1.0, 1.05, 0.9, 0.95, 1.2, 0.9, 1.2])
                    row_columns[0].write(ingredient)
                    grams = row_columns[1].number_input(
                        "Khối lượng (g)",
                        min_value=0.0,
                        max_value=10000.0,
                        step=5.0,
                        key=amount_key,
                        label_visibility="collapsed",
                    )
                    weight_state[ingredient] = grams
                    factor = grams / 100.0
                    nutrients = {
                        "Calories (kcal)": round(float(material.get("calories", 0.0)) * factor, 1),
                        "Protein (g)": round(float(material.get("protein", 0.0)) * factor, 1),
                        "Chất béo (g)": round(float(material.get("fat", 0.0)) * factor, 1),
                        "Carbohydrate (g)": round(float(material.get("carbohydrates", 0.0)) * factor, 1),
                        "Chất xơ (g)": round(float(material.get("fiber", 0.0)) * factor, 1),
                        "Cholesterol (mg)": round(float(material.get("cholesterol", 0.0)) * factor, 1),
                    }
                    for column, nutrient in zip(row_columns[2:], nutrients.values()):
                        column.write(f"{nutrient:.1f}")
                    totals["Khối lượng (g)"] += grams
                    for column, value in nutrients.items():
                        totals[column] += value
                    if grams > 0:
                        recipe_ingredients.append({
                            "ten_nguyen_lieu": ingredient,
                            "khoi_luong_g": grams,
                            "calories": nutrients["Calories (kcal)"],
                            "protein": nutrients["Protein (g)"],
                            "fat": nutrients["Chất béo (g)"],
                            "carb": nutrients["Carbohydrate (g)"],
                            "fiber": nutrients["Chất xơ (g)"],
                            "cholesterol": nutrients["Cholesterol (mg)"],
                        })

                totals = {column: round(value, 1) for column, value in totals.items()}
                total_columns = st.columns([2.0, 1.0, 1.05, 0.9, 0.95, 1.2, 0.9, 1.2])
                total_columns[0].markdown("**TỔNG**")
                total_columns[1].markdown(f"**{totals['Khối lượng (g)']:.1f}**")
                for column, nutrient in zip(total_columns[2:], list(totals.values())[1:]):
                    column.markdown(f"**{nutrient:.1f}**")

                dish_name = new_dish_name.strip()
                name_conflict = (
                    dish_name.casefold()
                    in {str(name).strip().casefold() for name in monan_names}
                )
                if name_conflict:
                    st.warning("Tên món đã có trong danh mục MonAn. Vui lòng chọn tên khác.")
                if st.button("💾 Lưu món ăn", type="primary", key="save_new_recipe"):
                    if not dish_name:
                        st.error("Vui lòng nhập tên món ăn.")
                    elif not recipe_ingredients or totals["Khối lượng (g)"] <= 0:
                        st.error("Vui lòng chọn nguyên liệu và nhập khối lượng lớn hơn 0.")
                    elif name_conflict:
                        st.error("Tên món đã có trong danh mục MonAn. Vui lòng chọn tên khác.")
                    else:
                        total_weight = totals["Khối lượng (g)"]
                        try:
                            favorite_id = save_recipe_to_csv(
                                dish_name, total_weight, recipe_ingredients
                            )
                        except (OSError, ValueError) as exc:
                            st.error(f"Không thể lưu món ăn vào danh mục: {exc}")
                        else:
                            st.session_state["custom_dishes"].pop(dish_name, None)
                            st.session_state["favorite_dishes"][dish_name] = {
                                "ma_mon_an": favorite_id,
                                "ten_mon_an": dish_name,
                                "khoi_luong_1_phan": total_weight,
                            }
                            get_catalog_and_materials_cached.clear()
                            st.success(f"Đã lưu món ăn vào Favorite và công thức: **{dish_name}**.")
                            st.rerun()

    # CHỨC NĂNG 3
    elif page.startswith("3."):
        t = st.session_state.get("targets") or build_targets(pr.get("Gender", "Nam"), pr.get("Age", 32), pr.get("Height_cm", 168.0), pr.get("Weight", 76.5), pr.get("activity", "Vận động nhẹ (tập 1-3 ngày/tuần)"), st.session_state["goal"])
        st.markdown("## 📅 Lịch Trình Dinh Dưỡng Theo Tuần")
        st.info("Theo dõi món ăn và dinh dưỡng theo từng ngày trong lộ trình đã thiết lập.")

        plan_start = st.session_state["target_start_date"]
        if isinstance(plan_start, str):
            plan_start = date.fromisoformat(plan_start)
        plan_end = plan_start + timedelta(
            weeks=max(1, int(st.session_state["target_duration_weeks"]))
        ) - timedelta(days=1)
        first_week_monday = plan_start - timedelta(days=plan_start.weekday())
        last_week_monday = plan_end - timedelta(days=plan_end.weekday())
        week_starts = [
            first_week_monday + timedelta(weeks=index)
            for index in range((last_week_monday - first_week_monday).days // 7 + 1)
        ]
        if st.session_state.get("schedule_selected_week", 0) >= len(week_starts):
            st.session_state["schedule_selected_week"] = 0
        week_labels = [
            f"Tuần {index + 1} ({week_start.strftime('%d/%m')} – "
            f"{min(week_start + timedelta(days=6), plan_end).strftime('%d/%m/%Y')})"
            for index, week_start in enumerate(week_starts)
        ]
        selected_week_index = st.selectbox(
            "Chọn tuần theo dõi",
            options=range(len(week_starts)),
            format_func=lambda index: week_labels[index],
            key="schedule_selected_week",
        )
        selected_week_start = week_starts[selected_week_index]
        selected_week_end = selected_week_start + timedelta(days=6)

        day_options = [
            selected_week_start + timedelta(days=offset) for offset in range(7)
        ]
        saved_day = st.session_state.get("schedule_selected_date")
        if isinstance(saved_day, str):
            saved_day = date.fromisoformat(saved_day)
        if saved_day not in day_options or not plan_start <= saved_day <= plan_end:
            saved_day = next(
                (day for day in day_options if plan_start <= day <= plan_end),
                plan_start,
            )
            st.session_state["schedule_selected_date"] = saved_day
        st.markdown("#### Các ngày trong tuần")
        day_columns = st.columns(7)
        for index, (day, column) in enumerate(zip(day_options, day_columns)):
            in_plan = plan_start <= day <= plan_end
            with column:
                if st.button(
                    f"{WEEKDAY_NAMES[index]}\n{day.strftime('%d/%m')}",
                    key=f"schedule_day_{day.isoformat()}",
                    type="primary" if day == saved_day else "secondary",
                    disabled=not in_plan,
                    use_container_width=True,
                ):
                    st.session_state["schedule_selected_date"] = day
                    st.rerun()

        selected_day = st.session_state["schedule_selected_date"]
        schedule_key = selected_day.isoformat()
        day_title = selected_day.strftime("%d/%m/%Y")
        schedule_records = load_schedule(C.OPTIMIZED_SCHEDULE_PATH)
        day_record = schedule_records.get(
            schedule_key, {"planned": [], "actual": [], "has_actual": False}
        )
        is_actual_day = selected_day <= date.today()
        has_actual = day_record["has_actual"]
        day_schedule = (
            day_record["actual"]
            if is_actual_day and has_actual
            else day_record["planned"]
        )
        day_kind = (
            "Món đã ăn"
            if is_actual_day and has_actual
            else "Kế hoạch tối ưu (chưa cập nhật thực tế)"
            if is_actual_day
            else "Kế hoạch ăn uống"
        )
        st.markdown("---")
        st.subheader(f"{day_kind}: {WEEKDAY_NAMES[selected_day.weekday()]}, {day_title}")
        totals = day_totals(day_schedule)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Tổng Calo", f"{totals['kcal']} / {t['kcal']} kcal")
        m2.metric("Đạm (Protein)", f"{totals['protein']} g")
        m3.metric("Chất béo", f"{totals['fat']} g")
        m4.metric("Carb", f"{totals['carb']} g")
        m5.metric("Chất xơ", f"{totals['fiber']} g")

        if not day_schedule:
            st.write(f"Chưa có món ăn nào cho ngày {day_title}.")

        dish_names = (
            sorted(df_mon["ten_mon_an"].dropna().astype(str).unique().tolist())
            if not df_mon.empty and "ten_mon_an" in df_mon.columns
            else []
        )
        dish_catalog = (
            catalog[catalog["food_name"].isin(dish_names)]
            .drop_duplicates(subset=["food_name"])
            .set_index("food_name", drop=False)
            if dish_names and not catalog.empty
            else pd.DataFrame()
        )
        display_record_type = (
            "actual" if is_actual_day and has_actual else "planned"
        )
        if day_schedule:
            st.markdown("#### Danh sách món ăn")
            for item_index, item in enumerate(day_schedule):
                item_columns = st.columns([5, 1])
                with item_columns[0]:
                    st.write(
                        f"**{item['food']}** · {item.get('meal_role', '')} · "
                        f"{item['grams']:g} g · {item['kcal']:g} kcal"
                    )
                    st.caption(
                        f"Protein {item['protein']:g} g · "
                        f"Chất béo {item['fat']:g} g · "
                        f"Carbohydrate {item['carb']:g} g · "
                        f"Chất xơ {item['fiber']:g} g · "
                        f"Cholesterol {item['chol']:g} mg"
                    )
                with item_columns[1]:
                    if st.button(
                        "✏️ Chỉnh sửa",
                        key=(
                            f"schedule_item_edit_{schedule_key}_"
                            f"{display_record_type}_{item_index}"
                        ),
                        disabled=dish_catalog.empty,
                    ):
                        st.session_state["editing_schedule_item"] = {
                            "day": schedule_key,
                            "record_type": display_record_type,
                            "index": item_index,
                        }
                        st.rerun()

                editing_item = st.session_state.get("editing_schedule_item")
                if editing_item == {
                    "day": schedule_key,
                    "record_type": display_record_type,
                    "index": item_index,
                }:
                    options = sorted(
                        set(dish_catalog.index.tolist()) | {item["food"]}
                    )
                    form_key = (
                        f"schedule_item_form_{schedule_key}_"
                        f"{display_record_type}_{item_index}"
                    )
                    with st.form(form_key):
                        selected_food = st.selectbox(
                            "Món ăn",
                            options=options,
                            index=options.index(item["food"]),
                            key=f"{form_key}_food",
                        )
                        edited_grams = st.number_input(
                            "Khối lượng phần ăn (g)",
                            min_value=1.0,
                            max_value=10000.0,
                            value=max(1.0, float(item["grams"])),
                            step=10.0,
                            key=f"{form_key}_grams",
                        )
                        save_col, delete_col, cancel_col = st.columns(3)
                        save_item = save_col.form_submit_button("💾 Lưu")
                        delete_item = delete_col.form_submit_button("🗑️ Xóa món")
                        cancel_item = cancel_col.form_submit_button("Hủy")

                    if save_item:
                        try:
                            if selected_food not in dish_catalog.index:
                                raise ValueError(
                                    "Vui lòng chọn món có trong danh mục."
                                )
                            row = dish_catalog.loc[selected_food]
                            if isinstance(row, pd.DataFrame):
                                row = row.iloc[0]
                            updated_item = manual_item(row, edited_grams)
                            updated_item["meal_role"] = row.get("meal_role", "")
                            update_day_item(
                                C.OPTIMIZED_SCHEDULE_PATH,
                                schedule_key,
                                display_record_type,
                                item_index,
                                updated_item,
                            )
                        except (OSError, KeyError, TypeError, ValueError) as exc:
                            st.error(f"Không thể chỉnh sửa món ăn: {exc}")
                        else:
                            st.session_state.pop("editing_schedule_item", None)
                            st.rerun()
                    if delete_item:
                        try:
                            delete_day_item(
                                C.OPTIMIZED_SCHEDULE_PATH,
                                schedule_key,
                                display_record_type,
                                item_index,
                            )
                        except (OSError, ValueError) as exc:
                            st.error(f"Không thể xóa món ăn: {exc}")
                        else:
                            st.session_state.pop("editing_schedule_item", None)
                            st.rerun()
                    if cancel_item:
                        st.session_state.pop("editing_schedule_item", None)
                        st.rerun()

        if is_actual_day:
            if st.button(
                "✏️ Cập nhật thực tế",
                key=f"schedule_edit_actual_{schedule_key}",
                type="primary",
            ):
                st.session_state["editing_actual_day"] = schedule_key
                st.rerun()

            if st.session_state.get("editing_actual_day") == schedule_key:
                st.markdown("#### Cập nhật món đã ăn")
                editable_items = pd.DataFrame(
                    [
                        {"Món ăn": item["food"], "Khối lượng (g)": item["grams"]}
                        for item in day_schedule
                    ],
                    columns=["Món ăn", "Khối lượng (g)"],
                )
                edited_items = st.data_editor(
                    editable_items,
                    hide_index=True,
                    num_rows="dynamic",
                    use_container_width=True,
                    key=f"actual_editor_{schedule_key}",
                    column_config={
                        "Món ăn": st.column_config.SelectboxColumn(
                            "Món ăn",
                            options=sorted(dish_catalog.index.tolist()),
                            required=True,
                        ),
                        "Khối lượng (g)": st.column_config.NumberColumn(
                            "Khối lượng (g)",
                            min_value=1,
                            max_value=10000,
                            step=10,
                            required=True,
                        ),
                    },
                )
                save_col, cancel_col = st.columns(2)
                with save_col:
                    save_actual = st.button(
                        "💾 Lưu cập nhật thực tế",
                        key=f"save_actual_{schedule_key}",
                    )
                with cancel_col:
                    cancel_actual = st.button(
                        "Hủy",
                        key=f"cancel_actual_{schedule_key}",
                    )
                if save_actual:
                    try:
                        actual_items = []
                        for _, edited in edited_items.iterrows():
                            food_name = str(edited["Món ăn"]).strip()
                            grams = float(edited["Khối lượng (g)"])
                            if food_name not in dish_catalog.index or grams <= 0:
                                raise ValueError(
                                    "Chọn món hợp lệ và nhập khối lượng lớn hơn 0."
                                )
                            row = dish_catalog.loc[food_name]
                            if isinstance(row, pd.DataFrame):
                                row = row.iloc[0]
                            item = manual_item(row, grams)
                            item["meal_role"] = row.get("meal_role", "")
                            actual_items.append(item)
                        save_actual_day(
                            C.OPTIMIZED_SCHEDULE_PATH,
                            schedule_key,
                            actual_items,
                        )
                    except (OSError, KeyError, TypeError, ValueError) as exc:
                        st.error(f"Không thể cập nhật món thực tế: {exc}")
                    else:
                        st.session_state.pop("editing_actual_day", None)
                        st.rerun()
                if cancel_actual:
                    st.session_state.pop("editing_actual_day", None)
                    st.rerun()
        else:
            st.markdown("#### ➕ Thêm món vào kế hoạch")
        if not is_actual_day and dish_names and not dish_catalog.empty:
            add_col, portion_col, button_col = st.columns([3, 2, 1])
            with add_col:
                selected_dish = st.selectbox(
                    "Món ăn (MonAn và Favorite)",
                    options=[name for name in dish_names if name in dish_catalog.index],
                    key=f"schedule_food_{schedule_key}",
                )
            selected_row = dish_catalog.loc[selected_dish]
            if isinstance(selected_row, pd.DataFrame):
                selected_row = selected_row.iloc[0]
            default_portion = float(
                selected_row.get("khoi_luong_1_phan", 100.0)
            )
            default_portion = max(1.0, default_portion)
            with portion_col:
                portion_grams = st.number_input(
                    "Khối lượng phần ăn (g)",
                    min_value=1.0,
                    value=default_portion,
                    step=10.0,
                    key=f"schedule_portion_{schedule_key}_{selected_dish}",
                )
            with button_col:
                st.write("")
                st.write("")
                if st.button(
                    "Thêm món",
                    key=f"schedule_add_{schedule_key}",
                    type="primary",
                    use_container_width=True,
                ):
                    row = dish_catalog.loc[selected_dish]
                    if isinstance(row, pd.DataFrame):
                        row = row.iloc[0]
                    try:
                        add_items(
                            schedule_key,
                            [manual_item(row, portion_grams)],
                        )
                    except OSError as exc:
                        st.error(f"Không thể thêm món vào kế hoạch: {exc}")
                    else:
                        st.rerun()
        elif not dish_names or dish_catalog.empty:
            st.warning("Không tìm thấy món ăn trong MonAn.csv hoặc Favorite.csv.")

        if not is_actual_day and day_schedule and st.button(
            f"🗑️ Xóa toàn bộ món ngày {day_title}",
            key=f"schedule_clear_{schedule_key}",
        ):
            try:
                clear_planned_day(C.OPTIMIZED_SCHEDULE_PATH, schedule_key)
            except OSError as exc:
                st.error(f"Không thể xóa kế hoạch ngày {day_title}: {exc}")
            else:
                st.rerun()

        st.markdown("---")
        st.subheader("📈 Tiến độ dinh dưỡng trong toàn bộ lộ trình")
        chart_metrics = {
            "Calories (kcal)": "kcal",
            "Protein (g)": "protein",
            "Chất béo (g)": "fat",
            "Carbohydrate (g)": "carb",
            "Chất xơ (g)": "fiber",
            "Cholesterol (mg)": "chol",
        }
        chart_targets = {
            "Calories (kcal)": t["kcal"],
            "Protein (g)": (t["protein_min"] + t["protein_max"]) / 2,
            "Chất béo (g)": (t["fat_min"] + t["fat_max"]) / 2,
            "Carbohydrate (g)": (t["carb_min"] + t["carb_max"]) / 2,
            "Chất xơ (g)": t["fiber_min"],
            "Cholesterol (mg)": t["chol_max"],
        }
        st.caption("Chọn thành phần muốn theo dõi:")
        metric_columns = st.columns(3)
        selected_metrics = []
        for index, metric in enumerate(chart_metrics):
            with metric_columns[index % len(metric_columns)]:
                if st.checkbox(
                    metric,
                    value=metric == "Calories (kcal)",
                    key=f"schedule_chart_metric_{chart_metrics[metric]}",
                ):
                    selected_metrics.append(metric)
        chart_dates = [
            plan_start + timedelta(days=offset)
            for offset in range((plan_end - plan_start).days + 1)
        ]
        chart_data = pd.DataFrame(
            [
                {
                    "Ngày": day,
                    "Giá trị": day_totals(
                        (
                            schedule_records.get(day.isoformat(), {}).get("actual", [])
                            if day <= date.today()
                            and schedule_records.get(day.isoformat(), {}).get("has_actual")
                            else schedule_records.get(day.isoformat(), {}).get("planned", [])
                        )
                    )[chart_metrics[metric]],
                    "Thành phần": metric,
                }
                for metric in selected_metrics
                for day in chart_dates
            ]
        )
        if selected_metrics:
            charts = st.columns(min(3, len(selected_metrics)))
            for index, metric in enumerate(selected_metrics):
                metric_data = chart_data[chart_data["Thành phần"] == metric]
                actual_line = (
                    alt.Chart(metric_data)
                    .mark_line(point=True)
                    .encode(
                        x=alt.X("Ngày:T", title="Ngày"),
                        y=alt.Y("Giá trị:Q", title=metric),
                        color=alt.value("#2878B5"),
                        tooltip=[
                            alt.Tooltip("Ngày:T", title="Ngày"),
                            alt.Tooltip("Giá trị:Q", title=metric),
                        ],
                    )
                )
                target_line = (
                    alt.Chart(
                        pd.DataFrame({"Mục tiêu": [chart_targets[metric]]})
                    )
                    .mark_rule(color="#F1C40F", strokeWidth=2, strokeDash=[6, 3])
                    .encode(y=alt.Y("Mục tiêu:Q"))
                )
                chart = alt.layer(actual_line, target_line).properties(
                    title=metric,
                    height=260,
                )
                with charts[index % len(charts)]:
                    st.altair_chart(chart, use_container_width=True)
            st.caption("Đường xanh: lượng thực tế/kế hoạch · Đường vàng: mục tiêu.")
        else:
            st.caption("Chọn ít nhất một thành phần để hiển thị biểu đồ.")
