"""Ứng dụng Streamlit: Hệ hỗ trợ quyết định dinh dưỡng (Đã loại bỏ toàn bộ mục giá/chi phí)."""
import json
from datetime import date, timedelta
import pandas as pd
import streamlit as st

try:
    from dss import config as C
    from dss.food_data import load_catalog_and_materials
    from dss.nutrition import bmi, bmi_category, build_targets, check_age_eligibility, goal_from_weights
    from dss.classifier import load_bundle, predict, probabilities_in_label_order, risk_factors
    from dss.optimizer import solve_menus, PRESETS, BLOCK_NAMES_VI
except ImportError:
    import config as C
    from food_data import load_catalog_and_materials
    from nutrition import bmi, bmi_category, build_targets, check_age_eligibility, goal_from_weights
    from classifier import load_bundle, predict, probabilities_in_label_order, risk_factors
    from optimizer import solve_menus, PRESETS, BLOCK_NAMES_VI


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

### ---------------------------------------------------------\n### TẢI DỮ LIỆU CSDL (3NF: MonAn + ChiTietCongThuc + food_materials)\n### ---------------------------------------------------------\
@st.cache_data
def get_catalog_and_materials_cached():
    return load_catalog_and_materials()

@st.cache_resource
def get_models():
    return load_bundle()

base_catalog, raw_materials, recipes_dict, df_mon = get_catalog_and_materials_cached()
bundle = get_models()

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
st.session_state.setdefault("profile", None)
st.session_state.setdefault("assessment", None)
st.session_state.setdefault("targets", None)
st.session_state.setdefault("goal", "Giảm cân")
st.session_state.setdefault("menu_result", None)
st.session_state.setdefault("schedule", {})
st.session_state.setdefault("approved_plan", None)
st.session_state.setdefault("custom_dishes", {})  # Lưu trữ các món ăn cá nhân hóa do người dùng tự thêm
st.session_state.setdefault("favorite_dishes", {})
st.session_state.setdefault("target_weight", None)
st.session_state.setdefault(
    "target_weight_input",
    float(st.session_state["target_weight"] or DEFAULT_PROFILE["Weight"]),
)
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

def get_current_catalog():
    """Tổng hợp catalog gốc và danh sách món ăn cá nhân hóa do người dùng thêm."""
    custom = st.session_state.get("custom_dishes", {})
    if not custom:
        return base_catalog
    custom_df = pd.DataFrame(list(custom.values()))
    combined = pd.concat([custom_df, base_catalog], ignore_index=True).drop_duplicates(subset=["food_name"])
    return combined.reset_index(drop=True)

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
        t = build_targets(pr.get("Gender", "Nam"), pr.get("Age", 32), h_cm, w_kg, pr.get("activity", "Vận động nhẹ (tập 1-3 ngày/tuần)"), st.session_state["goal"])
        st.session_state["targets"] = t
    else:
        st.session_state["targets"] = None

def day_totals(items):
    keys = ["kcal", "protein", "fat", "carb", "fiber", "chol"]
    if not items:
        return {k: 0.0 for k in keys}
    return {k: round(sum(it.get(k, 0.0) for it in items), 1) for k in keys}

def manual_item(row, grams):
    f = grams / 100.0
    return {
        "food": row["food_name"],
        "grams": grams,
        "kcal": round(row["calories"] * f, 1),
        "protein": round(row["protein"] * f, 1),
        "fat": round(row["fat"] * f, 1),
        "carb": round(row.get("carbohydrates", row.get("carb", 0)) * f, 1),
        "fiber": round(row["fiber"] * f, 1),
        "chol": round(row["cholesterol"] * f, 1),
    }

def add_items(day_iso, items):
    day = st.session_state["schedule"].setdefault(day_iso, [])
    for it in items:
        day.append({k: it[k] for k in ["food", "grams", "kcal", "protein", "fat", "carb", "fiber", "chol"]})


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
            st.bar_chart(risk_chart_data(ml["proba"]))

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
    st.info("💡 Vui lòng điền thông tin khảo sát trực tiếp hoặc tải lên file JSON phiên làm việc cũ để bắt đầu.")

    tab_input, tab_upload = st.tabs(["📝 Điền thông tin khảo sát trực tiếp", "📤 Tải lên thông tin cá nhân (JSON)"])

    with tab_input:
        p = DEFAULT_PROFILE
        with st.form("initial_survey_form"):
            c1, c2 = st.columns(2)
            with c1:
                st.subheader("1. Thông tin nhân trắc")
                age = st.slider("Tuổi", C.AGE_MIN, C.AGE_MAX, p["Age"])
                gender = st.selectbox("Giới tính", ["Nam", "Nữ"], index=0 if p["Gender"] == "Nam" else 1)
                height = st.number_input("Chiều cao (cm)", 120.0, 220.0, float(p["Height_cm"]), 0.5)
                weight = st.number_input("Cân nặng (kg)", 30.0, 200.0, float(p["Weight"]), 0.5)
                waist = st.number_input("Vòng eo (cm)", 50.0, 150.0, float(p["waist"]), 0.5)
                hip = st.number_input("Vòng mông (cm)", 60.0, 160.0, float(p["hip"]), 0.5)
                activity = st.selectbox("Mức độ vận động", list(C.ACTIVITY_LEVELS.keys()), index=1)
            with c2:
                st.subheader("2. Thói quen sinh hoạt")
                fcvc_lbl = st.radio("Tần suất ăn rau xanh", list(FCVC_OPTS.keys()), index=1, horizontal=True)
                ncp = st.select_slider("Số bữa chính mỗi ngày", options=[1, 2, 3, 4], value=int(p["NCP"]))
                ch2o_lbl = st.radio("Lượng nước uống mỗi ngày", list(CH2O_OPTS.keys()), index=1, horizontal=True)
                faf_lbl = st.selectbox("Tần suất vận động thể chất", list(FAF_OPTS.keys()), index=1)
                tue_lbl = st.selectbox("Thời gian dùng thiết bị điện tử", list(TUE_OPTS.keys()), index=1)
                favc = st.radio("Thường ăn đồ nhiều calo?", ["Không", "Có"], index=0, horizontal=True)
                caec_lbl = st.selectbox("Tần suất ăn vặt", list(CAEC_OPTS.keys()), index=1)
                calc_lbl = st.selectbox("Tần suất uống rượu bia", list(CAEC_OPTS.keys()), index=1)
                smoke = st.radio("Hút thuốc lá?", ["Không", "Có"], index=0, horizontal=True)
                scc = st.radio("Chủ động theo dõi calo?", ["Không", "Có"], index=0, horizontal=True)
                mtrans_lbl = st.selectbox("Phương tiện di chuyển chính", list(MTRANS_OPTS.keys()), index=0)
                family = st.radio("Tiền sử gia đình béo phì?", ["Không", "Có"], index=1, horizontal=True)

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
        st.write("Nếu bạn đã có file phiên làm việc cũ (JSON), hãy tải lên bên dưới:")
        uploaded_file = st.file_uploader("📤 Tải lên file JSON thông tin cá nhân", type=["json"], key="initial_json_uploader")
        if uploaded_file is not None:
            try:
                imported = json.load(uploaded_file)
                if isinstance(imported, dict) and "profile" in imported and imported["profile"] is not None:
                    st.session_state["profile"] = imported["profile"]
                    process_profile_submission(imported["profile"])
                if "goal" in imported: st.session_state["goal"] = imported["goal"]
                if "targets" in imported: st.session_state["targets"] = imported["targets"]
                if "schedule" in imported: st.session_state["schedule"] = imported["schedule"]
                if "approved_plan" in imported: st.session_state["approved_plan"] = imported["approved_plan"]
                if "custom_dishes" in imported: st.session_state["custom_dishes"] = imported["custom_dishes"]
                if "favorite_dishes" in imported: st.session_state["favorite_dishes"] = imported["favorite_dishes"]
                if imported.get("target_weight") is not None:
                    st.session_state["target_weight"] = float(imported["target_weight"])
                    st.session_state["target_weight_input"] = float(imported["target_weight"])
                if "excluded_material_names" in imported:
                    st.session_state["excluded_material_names"] = imported["excluded_material_names"]
                if "excluded_dish_names" in imported:
                    st.session_state["excluded_dish_names"] = imported["excluded_dish_names"]
                st.success("🎉 Khôi phục dữ liệu cá nhân thành công!")
                st.rerun()
            except Exception as e:
                st.error(f"Lỗi khi đọc file JSON: {e}")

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
    with st.sidebar.expander("💾 Lưu & Khôi phục dữ liệu"):
        export_data = {
            "profile": st.session_state["profile"],
            "goal": st.session_state["goal"],
            "targets": st.session_state["targets"],
            "schedule": st.session_state["schedule"],
            "approved_plan": st.session_state["approved_plan"],
            "custom_dishes": st.session_state["custom_dishes"],
            "favorite_dishes": st.session_state["favorite_dishes"],
            "target_weight": st.session_state["target_weight"],
            "excluded_material_names": st.session_state["excluded_material_names"],
            "excluded_dish_names": st.session_state["excluded_dish_names"],
        }
        json_str = json.dumps(export_data, ensure_ascii=False, indent=2)
        st.download_button(
            label="📥 Xuất dữ liệu (JSON)",
            data=json_str,
            file_name=f"dss_session_{date.today().isoformat()}.json",
            mime="application/json",
            use_container_width=True
        )

        up_file = st.file_uploader("📤 Tải lên file JSON", type=["json"], key="sb_json_uploader")
        if up_file is not None:
            try:
                imp = json.load(up_file)
                if isinstance(imp, dict) and "profile" in imp and imp["profile"] is not None:
                    st.session_state["profile"] = imp["profile"]
                    process_profile_submission(imp["profile"])
                if "goal" in imp: st.session_state["goal"] = imp["goal"]
                if "targets" in imp: st.session_state["targets"] = imp["targets"]
                if "schedule" in imp: st.session_state["schedule"] = imp["schedule"]
                if "approved_plan" in imp: st.session_state["approved_plan"] = imp["approved_plan"]
                if "custom_dishes" in imp: st.session_state["custom_dishes"] = imp["custom_dishes"]
                if imp.get("target_weight") is not None:
                    st.session_state["target_weight"] = float(imp["target_weight"])
                    st.session_state["target_weight_input"] = float(imp["target_weight"])
                if "excluded_material_names" in imp:
                    st.session_state["excluded_material_names"] = imp["excluded_material_names"]
                if "excluded_dish_names" in imp:
                    st.session_state["excluded_dish_names"] = imp["excluded_dish_names"]
                st.success("🎉 Khôi phục dữ liệu thành công!")
                st.rerun()
            except Exception as e:
                st.error(f"Lỗi đọc file JSON: {e}")

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Thành viên Nhóm 9**")
    for name, mssv in MEMBERS:
        st.sidebar.markdown(f"- {name} – {mssv}")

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
        c_w, c_g = st.columns(2)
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
        if st.button("✅ Xác nhận mục tiêu", type="primary"):
            st.session_state["target_weight"] = float(weight_goal)
            st.session_state["goal"] = suggested_goal
            st.session_state["menu_result"] = None
            st.session_state["approved_plan"] = None
            st.success(f"Đã xác nhận: **{suggested_goal}** với cân nặng mục tiêu **{weight_goal:.1f} kg**.")
            st.rerun()

        goal = st.session_state["goal"]
        t = build_targets(
            pr.get("Gender", "Nam"),
            pr.get("Age", 32),
            pr.get("Height_cm", 168.0),
            float(st.session_state["target_weight"] or weight_goal),
            pr.get("activity", "Vận động nhẹ (tập 1-3 ngày/tuần)"),
            goal,
        )
        st.session_state["targets"] = t

        st.markdown("##### Năng lượng & Vi/Đa lượng mục tiêu hằng ngày")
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

        tab_opt, tab_cat = st.tabs(["🧩 Đề xuất thực đơn", "🥗 Tra cứu Danh mục Món ăn & Nguyên liệu"])
        
        # Lấy danh sách nhóm thực phẩm từ food_materials.csv
        mat_groups = sorted(raw_materials["source_group"].unique().tolist()) if not raw_materials.empty and "source_group" in raw_materials.columns else []
        
        # Lấy danh sách tên món ăn từ MonAn.csv và món ăn cá nhân hóa
        monan_names = sorted(df_mon["ten_mon_an"].tolist()) if not df_mon.empty and "ten_mon_an" in df_mon.columns else []
        custom_dishes_dict = st.session_state.get("custom_dishes", {})
        all_dish_options = sorted(list(set(monan_names + list(custom_dishes_dict.keys()))))
        favorite_dishes = st.session_state.get("favorite_dishes", {})
        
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
                avoid_fried = st.checkbox("Loại bỏ món chiên/rán", value=True)
                use_favorites = st.checkbox("Sử dụng danh sách Món yêu thích")
            with right:
                preset = st.selectbox("Tiêu chí ưu tiên", list(PRESETS.keys()), index=0)
                n_alt = st.slider("Số phương án so sánh", 1, 3, 3)
                min_items = st.slider("Số món tối thiểu", 3, 4, 3)
                min_groups = st.slider("Số nhóm tối thiểu", 2, 5, C.MIN_GROUPS if C else 3)

            if st.button("🚀 Tối ưu thực đơn", type="primary", use_container_width=True):
                if use_favorites and not favorite_dishes:
                    st.session_state["menu_result"] = None
                    st.error("Danh sách Món yêu thích đang trống. Hãy chọn món trong tab Tra cứu danh mục.")
                else:
                    dish_names = set(favorite_dishes) if use_favorites else set(monan_names)
                    menu_catalog = catalog[catalog["food_name"].isin(dish_names)].reset_index(drop=True)
                    res = solve_menus(menu_catalog, t, excluded_foods=excluded_foods, excluded_groups=excluded_groups,
                                      preset=preset, n_alternatives=n_alt, min_items=min_items, min_groups=min_groups,
                                      max_items=4, allow_fiber_shortfall=True, avoid_fried=avoid_fried)
                    st.session_state["menu_result"] = res

            res = st.session_state.get("menu_result")
            if res:
                if not res.get("feasible", False):
                    st.error("❌ Không tìm được thực đơn thỏa mãn đồng thời tất cả ràng buộc.")
                    if res.get("diagnosis"):
                        st.info(f"💡 Gợi ý: Hãy thử điều chỉnh các ràng buộc về {', '.join(res['diagnosis'].get('culprits', []))}")
                else:
                    for warning in res.get("warnings", []):
                        st.warning(f"⚠️ {warning} Mục tiêu: {t['fiber_min']} g; hãy xem lượng chất xơ thực tế trong từng phương án.")
                    alts = res["alternatives"]
                    st.subheader(f"📊 Đề xuất {len(alts)} phương án thực đơn")
                    for k, a in enumerate(alts, 1):
                        with st.expander(f"Phương án {k}: {a['preset']} (Tổng: {a['totals']['kcal']} kcal)", expanded=(k==1)):
                            st.caption("Thành phần dinh dưỡng theo từng món")
                            items_df = pd.DataFrame(a["items"])
                            display_cols = ["food", "grams", "kcal", "protein", "fat", "carb", "fiber", "chol"]
                            display_names = {
                                "food": "Món ăn", "grams": "Khối lượng (g)", "kcal": "Calories (kcal)",
                                "protein": "Protein (g)", "fat": "Chất béo (g)", "carb": "Carbohydrate (g)",
                                "fiber": "Chất xơ (g)", "chol": "Cholesterol (mg)",
                            }
                            st.dataframe(items_df[display_cols].rename(columns=display_names), hide_index=True, use_container_width=True)
                            st.caption(
                                f"Tổng: {a['totals']['kcal']} kcal · Protein {a['totals']['protein']} g · "
                                f"Chất béo {a['totals']['fat']} g · Carb {a['totals']['carb']} g · "
                                f"Chất xơ {a['totals']['fiber']} g"
                            )
                            add_col, approve_col = st.columns(2)
                            with add_col:
                                plan_day = st.date_input(
                                    "Ngày bổ sung vào lịch trình",
                                    value=date.today(),
                                    key=f"optimized_plan_date_{k}",
                                )
                                if st.button("📅 Thêm thực đơn vào lịch trình", key=f"add_plan_{k}"):
                                    add_items(plan_day.isoformat(), a["items"])
                                    st.success(f"Đã thêm thực đơn vào ngày {plan_day.strftime('%d/%m/%Y')}.")
                            with approve_col:
                                st.write("")
                                st.write("")
                                if st.button(f"📌 Chọn phương án {k}", key=f"apply_plan_{k}"):
                                    st.session_state["approved_plan"] = a
                                    st.success(f"✅ Đã lưu Phương án {k} làm thực đơn chuẩn!")
                            if any(item["food"] in all_recipes_dict for item in a["items"]):
                                st.markdown("**Nguyên liệu theo công thức**")
                                for item in a["items"]:
                                    recipe = all_recipes_dict.get(item["food"])
                                    if recipe and recipe.get("ingredients"):
                                        st.markdown(f"**{item['food']}**")
                                        ingredients_df = pd.DataFrame(recipe["ingredients"])
                                        st.dataframe(ingredients_df, hide_index=True, use_container_width=True)

        with tab_cat:
            st.subheader("📖 Tra cứu & Quản lý Danh mục Dinh dưỡng")
            subtab_mat, subtab_dish = st.tabs(["🥦 Nguyên liệu (food_materials)", "🍲 Món Ăn (MonAn & Cá nhân hóa)"])
            
            # BẢNG 1: NGUYÊN LIỆU (food_materials)
            with subtab_mat:
                st.markdown("##### 🥦 Danh mục Nguyên liệu Thực phẩm (`food_materials.csv`)")
                c_grp, c_src = st.columns([1, 2])
                with c_grp:
                    sel_mat_grp = st.selectbox("Lọc theo loại thực phẩm:", ["Tất cả"] + mat_groups)
                
                filtered_mats = raw_materials if sel_mat_grp == "Tất cả" else raw_materials[raw_materials["source_group"] == sel_mat_grp]
                display_mat_cols = ["food_name", "source_group", "category", "calories", "protein", "fat", "carbohydrates", "fiber", "cholesterol"]
                avail_mat_cols = [c for c in display_mat_cols if c in filtered_mats.columns]
                st.dataframe(filtered_mats[avail_mat_cols], hide_index=True, use_container_width=True)

            # BẢNG 2: MÓN ĂN (MonAn & Cá nhân hóa)
            with subtab_dish:
                st.markdown("##### 🍲 Danh mục Món Ăn & Công Thức Chế Biến (`MonAn.csv` + Cá nhân hóa)")
                title_col, search_col = st.columns([1, 1])
                with title_col:
                    st.markdown("###### ⭐ Danh sách món yêu thích")
                with search_col:
                    favorite_search = st.text_input(
                        "Tìm món ăn trong MonAn",
                        placeholder="Nhập tên món ăn...",
                        key="favorite_dish_search",
                        label_visibility="collapsed",
                    )

                monan_ids = {}
                if not df_mon.empty:
                    monan_ids = dict(zip(df_mon["ten_mon_an"], df_mon["ma_mon_an"]))
                matching_dishes = []
                if favorite_search.strip():
                    if not df_mon.empty:
                        matching_dishes = sorted(
                            df_mon.loc[
                                df_mon["ten_mon_an"].astype(str).str.contains(
                                    favorite_search.strip(), case=False, regex=False, na=False
                                ),
                                "ten_mon_an",
                            ].dropna().unique().tolist()
                        )
                    if matching_dishes:
                        selected_match = st.selectbox(
                            "Món ăn tìm thấy",
                            matching_dishes,
                            key="favorite_dish_search_match",
                        )
                        if st.button("⭐ Thêm vào Món yêu thích", key="add_favorite_dish"):
                            dish_row = catalog[catalog["food_name"] == selected_match]
                            portion = (
                                float(dish_row.iloc[0].get("khoi_luong_1_phan", 100.0))
                                if not dish_row.empty else 100.0
                            )
                            st.session_state["favorite_dishes"][selected_match] = {
                                "ma_mon_an": str(monan_ids.get(selected_match, "")),
                                "ten_mon_an": selected_match,
                                "khoi_luong_1_phan": portion,
                            }
                            st.rerun()
                    else:
                        st.info("Món ăn chưa tồn tại, vui lòng thêm công thức thủ công")

                favorite_rows = []
                for dish_name, favorite in favorite_dishes.items():
                    dish_info = catalog[catalog["food_name"] == dish_name]
                    if dish_info.empty:
                        continue
                    dish = dish_info.iloc[0]
                    portion = float(favorite.get("khoi_luong_1_phan", dish.get("khoi_luong_1_phan", 100.0)))
                    favorite_rows.append({
                        "Tên món ăn": dish_name,
                        "Khối lượng 1 phần (g)": portion,
                        "Calories (kcal)": round(float(dish["calories"]) * portion / 100.0, 1),
                    })

                favorites_col, recipe_col = st.columns([1, 1])
                selected_rows = []
                selected_favorite = None
                with favorites_col:
                    if favorite_rows:
                        favorite_table = pd.DataFrame(favorite_rows)
                        favorite_selection = st.dataframe(
                            favorite_table,
                            hide_index=True,
                            use_container_width=True,
                            on_select="rerun",
                            selection_mode="single-row",
                            key="favorite_dish_table",
                        )
                        selected_rows = favorite_selection.selection.rows
                        if selected_rows:
                            selected_favorite = favorite_rows[selected_rows[0]]["Tên món ăn"]
                            if st.button("Xóa món khỏi danh sách yêu thích", key="remove_favorite_dish"):
                                st.session_state["favorite_dishes"].pop(selected_favorite, None)
                                st.rerun()
                    else:
                        st.info("Chưa có món ăn trong danh sách yêu thích.")

                with recipe_col:
                    st.markdown("###### 📜 Công thức món ăn")
                    if favorite_rows and selected_rows:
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
                st.markdown("---")
                
                # SECTION 1: Chọn món & xem công thức
                st.markdown("###### 🔍 1. Xem chi tiết thông tin & công thức món ăn")
                if all_dish_options:
                    selected_dish_name = st.selectbox("Chọn món ăn xem chi tiết:", all_dish_options)
                    
                    if selected_dish_name:
                        dish_row = catalog[catalog["food_name"] == selected_dish_name]
                        if not dish_row.empty:
                            d_info = dish_row.iloc[0]
                            kl_phan = float(d_info.get("khoi_luong_1_phan", 100.0))
                            ratio_phan = kl_phan / 100.0
                            
                            c1, c2, c3, c4, c5 = st.columns(5)
                            c1.metric("Khối lượng 1 phần", f"{kl_phan:.0f} g")
                            c2.metric("Calo / phần", f"{d_info['calories'] * ratio_phan:.1f} kcal")
                            c3.metric("Đạm (Protein)", f"{d_info['protein'] * ratio_phan:.1f} g")
                            c4.metric("Chất béo (Fat)", f"{d_info['fat'] * ratio_phan:.1f} g")
                            c5.metric("Carbohydrates", f"{d_info.get('carbohydrates', d_info.get('carb', 0)) * ratio_phan:.1f} g")
                        
                        if selected_dish_name in all_recipes_dict:
                            recipe_info = all_recipes_dict[selected_dish_name]
                            st.caption(f"📜 **Chi tiết công thức thành phần nguyên liệu cho 1 phần ({recipe_info.get('khoi_luong_1_phan', 100.0)}g):**")
                            df_rec = pd.DataFrame(recipe_info.get("ingredients", []))
                            if not df_rec.empty:
                                rec_cols = ["ten_nguyen_lieu", "khoi_luong_g", "calories", "protein", "fat", "carb"]
                                avail_rec_cols = [c for c in df_rec.columns if c in rec_cols]
                                st.dataframe(df_rec[avail_rec_cols], hide_index=True, use_container_width=True)
                        else:
                            st.info("Món ăn này chưa có chi tiết công thức từng nguyên liệu.")
                else:
                    st.write("Chưa có món ăn nào trong danh mục.")

                st.markdown("---")
                
                # SECTION 2: Thêm công thức món ăn mới (Cá nhân hóa)
                st.markdown("###### ➕ 2. Thêm công thức món ăn mới (Dữ liệu cá nhân hóa)")
                with st.expander("📝 Nhấp vào đây để thêm công thức món ăn mới", expanded=False):
                    with st.form("add_new_custom_dish_form"):
                        new_dish_name = st.text_input("Tên món ăn mới:", placeholder="Ví dụ: Salad ức gà chanh dây")
                        new_portion_g = st.number_input("Khối lượng 1 phần ăn (gam):", 50.0, 1000.0, 300.0, 10.0)
                        
                        mat_name_options = sorted(raw_materials["food_name"].unique().tolist()) if not raw_materials.empty else []
                        sel_ingredients = st.multiselect("Chọn các nguyên liệu thành phần trong công thức:", mat_name_options)
                        
                        st.caption("💡 Nhập khối lượng (gam) cho từng nguyên liệu đã chọn bên dưới:")
                        ing_amounts = {}
                        if sel_ingredients:
                            cols = st.columns(min(len(sel_ingredients), 3))
                            for idx, ing in enumerate(sel_ingredients):
                                with cols[idx % 3]:
                                    ing_amounts[ing] = st.number_input(f"{ing} (g):", 0.0, 1000.0, 50.0, 5.0, key=f"ing_input_{idx}")

                        save_submitted = st.form_submit_button("🧮 Tính toán dinh dưỡng & 💾 Lưu món ăn mới", type="primary")

                    if save_submitted:
                        if not new_dish_name.strip():
                            st.error("❌ Vui lòng nhập tên món ăn mới!")
                        elif not sel_ingredients:
                            st.error("❌ Vui lòng chọn ít nhất 1 nguyên liệu thành phần!")
                        else:
                            mat_dict = raw_materials.set_index("food_name").to_dict("index")
                            tot_cal, tot_prot, tot_fat, tot_carb, tot_fib, tot_chol = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
                            ing_breakdown = []
                            main_ing_g = -1.0
                            main_source_group = "Khác"
                            main_category = "Khác"

                            for ing in sel_ingredients:
                                ing_g = float(ing_amounts.get(ing, 0.0))
                                if ing in mat_dict and ing_g > 0:
                                    minfo = mat_dict[ing]
                                    ratio = ing_g / 100.0
                                    c_val = minfo.get("calories", 0.0) * ratio
                                    p_val = minfo.get("protein", 0.0) * ratio
                                    f_val = minfo.get("fat", 0.0) * ratio
                                    cb_val = minfo.get("carbohydrates", 0.0) * ratio
                                    fb_val = minfo.get("fiber", 0.0) * ratio
                                    cl_val = minfo.get("cholesterol", 0.0) * ratio

                                    tot_cal += c_val
                                    tot_prot += p_val
                                    tot_fat += f_val
                                    tot_carb += cb_val
                                    tot_fib += fb_val
                                    tot_chol += cl_val

                                    if ing_g > main_ing_g:
                                        main_ing_g = ing_g
                                        main_source_group = minfo.get("source_group", "Khác")
                                        main_category = minfo.get("category", main_source_group)

                                    ing_breakdown.append({
                                        "ten_nguyen_lieu": ing,
                                        "khoi_luong_g": ing_g,
                                        "calories": round(c_val, 1),
                                        "protein": round(p_val, 1),
                                        "fat": round(f_val, 1),
                                        "carb": round(cb_val, 1),
                                    })

                            scale_100g = 100.0 / float(new_portion_g) if new_portion_g > 0 else 1.0
                            new_dish_info = {
                                "food_name": new_dish_name.strip(),
                                "source_group": main_source_group,
                                "category": main_category,
                                "khoi_luong_1_phan": float(new_portion_g),
                                "calories": round(tot_cal * scale_100g, 1),
                                "protein": round(tot_prot * scale_100g, 1),
                                "fat": round(tot_fat * scale_100g, 1),
                                "carbohydrates": round(tot_carb * scale_100g, 1),
                                "fiber": round(tot_fib * scale_100g, 1),
                                "cholesterol": round(tot_chol * scale_100g, 1),
                                "ingredients": ing_breakdown,
                            }

                            st.session_state["custom_dishes"][new_dish_name.strip()] = new_dish_info
                            st.success(f"🎉 Đã tạo và lưu thành công món ăn mới: **{new_dish_name.strip()}**!")
                            st.rerun()

                st.markdown("---")
                
                # SECTION 3: Xuất/Nhập dữ liệu cá nhân hóa
                st.markdown("###### 💾 3. Xuất & Tải lên dữ liệu món ăn cá nhân")
                c_ex, c_im = st.columns(2)
                with c_ex:
                    custom_dishes_data = st.session_state.get("custom_dishes", {})
                    custom_json = json.dumps(custom_dishes_data, ensure_ascii=False, indent=2)
                    st.download_button(
                        label="📥 Xuất danh sách món ăn cá nhân (JSON)",
                        data=custom_json,
                        file_name=f"custom_dishes_{date.today().isoformat()}.json",
                        mime="application/json",
                        use_container_width=True
                    )
                with c_im:
                    up_custom_file = st.file_uploader("📤 Tải lên file món ăn cá nhân (JSON)", type=["json"], key="custom_dish_uploader")
                    if up_custom_file is not None:
                        try:
                            imp_custom = json.load(up_custom_file)
                            if isinstance(imp_custom, dict):
                                st.session_state["custom_dishes"].update(imp_custom)
                                st.success("🎉 Nạp thành công dữ liệu món ăn cá nhân hóa!")
                                st.rerun()
                        except Exception as e:
                            st.error(f"Lỗi đọc file JSON món ăn: {e}")

    # CHỨC NĂNG 3
    elif page.startswith("3."):
        t = st.session_state.get("targets") or build_targets(pr.get("Gender", "Nam"), pr.get("Age", 32), pr.get("Height_cm", 168.0), pr.get("Weight", 76.5), pr.get("activity", "Vận động nhẹ (tập 1-3 ngày/tuần)"), st.session_state["goal"])
        st.markdown("## 📅 Lịch Trình Dinh Dưỡng Theo Tuần")
        st.info("Theo dõi nhật ký nạp calo và vi/đa lượng so với mục tiêu ban đầu.")

        selected_day = st.date_input("Chọn ngày:", value=date.today(), key="schedule_selected_date")
        schedule_key = selected_day.isoformat()
        day_title = selected_day.strftime("%d/%m/%Y")
        day_schedule = st.session_state["schedule"].get(schedule_key, [])

        col_add, col_plan = st.columns(2)
        with col_add:
            st.subheader(f"➕ Thêm món vào {day_title}")
            food_list = sorted(catalog["food_name"].tolist()) if not catalog.empty else []
            sel_food = st.selectbox("Chọn món ăn/nguyên liệu", food_list)
            sel_grams = st.number_input("Khối lượng (gam)", 10.0, 1000.0, 100.0, 10.0)

            if st.button("➕ Thêm vào thực đơn ngày"):
                if not catalog.empty and sel_food:
                    row = catalog[catalog["food_name"] == sel_food].iloc[0]
                    item_data = manual_item(row, sel_grams)
                    add_items(schedule_key, [item_data])
                    st.success(f"Đã thêm {sel_food} ({sel_grams}g) vào {day_title}")
                    st.rerun()

        with col_plan:
            st.subheader("📋 Nạp thực đơn đã tối ưu")
            plan = st.session_state.get("approved_plan")
            if plan:
                st.write(f"Thực đơn hiện tại: **{plan['preset']}** ({plan['totals']['kcal']} kcal)")
                if st.button(f"📥 Áp dụng toàn bộ thực đơn vào {day_title}"):
                    plan_items = [
                        {
                            "food": it["food"],
                            "grams": it["grams"],
                            "kcal": it["kcal"],
                            "protein": it["protein"],
                            "fat": it["fat"],
                            "carb": it["carb"],
                            "fiber": it["fiber"],
                            "chol": it["chol"]
                        } for it in plan["items"]
                    ]
                    add_items(schedule_key, plan_items)
                    st.success(f"Đã áp dụng thực đơn vào {day_title}")
                    st.rerun()
            else:
                st.caption("Chưa có thực đơn được duyệt từ Chức năng 2.")

        st.markdown("---")
        st.subheader(f"📊 Chi tiết thực đơn {day_title}")
        totals = day_totals(day_schedule)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Tổng Calo", f"{totals['kcal']} / {t['kcal']} kcal")
        m2.metric("Đạm (Protein)", f"{totals['protein']} g")
        m3.metric("Chất béo", f"{totals['fat']} g")
        m4.metric("Carb", f"{totals['carb']} g")
        m5.metric("Chất xơ", f"{totals['fiber']} g")

        if day_schedule:
            st.dataframe(pd.DataFrame(day_schedule), hide_index=True, use_container_width=True)
            if st.button(f"🗑️ Xóa thực đơn {day_title}"):
                st.session_state["schedule"][schedule_key] = []
                st.rerun()
        else:
            st.write(f"Chưa có món ăn nào trong lịch trình ngày {day_title}.")
