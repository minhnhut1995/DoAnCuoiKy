# -*- coding: utf-8 -*-
"""Dự đoán mức độ béo phì bằng mô hình ML và phân tích yếu tố nguy cơ từ thói quen sinh hoạt."""
import json
import logging
import os
import numpy as np
import pandas as pd
import joblib
import sklearn

try:
    from . import config as C
except (ImportError, ValueError):
    import config as C


LABELS = [
    "Insufficient_Weight",
    "Normal_Weight",
    "Overweight_Level_I",
    "Overweight_Level_II",
    "Obesity_Type_I",
    "Obesity_Type_II",
    "Obesity_Type_III"
]

LABELS_VI = {
    "Insufficient_Weight": "Thiếu cân",
    "Normal_Weight": "Bình thường",
    "Overweight_Level_I": "Thừa cân mức I",
    "Overweight_Level_II": "Thừa cân mức II",
    "Obesity_Type_I": "Béo phì loại I",
    "Obesity_Type_II": "Béo phì loại II",
    "Obesity_Type_III": "Béo phì loại III",
}

NUM_FEATURES = ["Age", "Height", "Weight", "FCVC", "NCP", "CH2O", "FAF", "TUE"]
CAT_FEATURES = ["Gender", "family_history_with_overweight", "FAVC", "CAEC", "SMOKE", "SCC", "CALC", "MTRANS"]
HW_FEATURES = ["Height", "Weight"]


def build_row(u: dict) -> pd.DataFrame:
    row = {
        "Age": float(u.get("Age", 30)),
        "Height": float(u.get("Height", 1.70)),
        "Weight": float(u.get("Weight", 70.0)),
        "FCVC": float(u.get("FCVC", 2)),
        "NCP": float(u.get("NCP", 3)),
        "CH2O": float(u.get("CH2O", 2)),
        "FAF": float(u.get("FAF", 1)),
        "TUE": float(u.get("TUE", 1)),
        "Gender": u.get("Gender", "Male"),
        "family_history_with_overweight": u.get("family_history_with_overweight", "no"),
        "FAVC": u.get("FAVC", "no"),
        "CAEC": u.get("CAEC", "Sometimes"),
        "SMOKE": u.get("SMOKE", "no"),
        "SCC": u.get("SCC", "no"),
        "CALC": u.get("CALC", "Sometimes"),
        "MTRANS": u.get("MTRANS", "Public_Transportation"),
    }
    return pd.DataFrame([row])


def load_bundle(models_dir: str = None):
    target_dir = models_dir or (C.MODELS_DIR if C else "models")
    full_p = os.path.join(target_dir, "model_full.joblib")
    nohw_p = os.path.join(target_dir, "model_no_hw.joblib")
    meta_p = os.path.join(target_dir, "meta.json")

    if not (os.path.exists(full_p) and os.path.exists(nohw_p) and os.path.exists(meta_p)):
        return None

    meta_data = None
    with open(meta_p, "r", encoding="utf-8") as f:
        meta_data = json.load(f)

    model_version = meta_data.get("sklearn_version")
    if model_version and model_version != sklearn.__version__:
        logging.warning(
            "Skipping incompatible obesity model: it was saved with scikit-learn %s, "
            "but the current version is %s.",
            model_version,
            sklearn.__version__,
        )
        return None

    try:
        return {
            "full": joblib.load(full_p),
            "no_hw": joblib.load(nohw_p),
            "meta": meta_data,
        }
    except Exception:
        logging.exception(
            "Could not load obesity model artifacts; continuing without ML predictions."
        )
        return None


def _normalize_label(label):
    if isinstance(label, (int, np.integer)) and 0 <= int(label) < len(LABELS):
        return LABELS[int(label)]
    return label


def probabilities_in_label_order(probabilities):
    """Return display probabilities in the classifier's canonical seven-label order."""
    return {
        display_label: float(probabilities.get(display_label, 0.0))
        for display_label in LABELS_VI.values()
    }


def predict(bundle, u: dict):
    """Thực hiện dự đoán phân loại béo phì bằng mô hình ML với mapping nhãn chuẩn xác."""
    if bundle is None:
        return None

    X = build_row(u)
    
    # 1. Dự đoán mô hình đầy đủ
    full_model = bundle["full"]
    proba_full = full_model.predict_proba(X)[0]
    classes_full = list(getattr(full_model, "classes_", LABELS))
    
    # Áp dụng map xác suất theo tên lớp chuẩn xác của scikit-learn
    full_proba_map = {
        _normalize_label(c): float(p) for c, p in zip(classes_full, proba_full)
    }
    best_class = max(full_proba_map, key=full_proba_map.get)
    best_conf = full_proba_map[best_class]
    
    # 2. Dự đoán mô hình chỉ dựa trên thói quen (không dùng chiều cao/cân nặng)
    nohw_model = bundle["no_hw"]
    X_nohw = X.drop(columns=HW_FEATURES)
    proba_nohw = nohw_model.predict_proba(X_nohw)[0]
    classes_nohw = list(getattr(nohw_model, "classes_", LABELS))
    
    nohw_proba_map = {
        _normalize_label(c): float(p) for c, p in zip(classes_nohw, proba_nohw)
    }
    best_nohw_class = max(nohw_proba_map, key=nohw_proba_map.get)
    best_nohw_conf = nohw_proba_map[best_nohw_class]

    # Map bảng xác suất hiển thị sang Tiếng Việt theo thứ tự LABELS tiêu chuẩn
    proba_display = {}
    for l in LABELS:
        vi_name = LABELS_VI.get(l, l)
        proba_display[vi_name] = full_proba_map.get(l, 0.0)

    return {
        "label": best_class,
        "label_vi": LABELS_VI.get(best_class, best_class),
        "confidence": float(best_conf),
        "proba": proba_display,
        "habits_only_label_vi": LABELS_VI.get(best_nohw_class, best_nohw_class),
        "habits_only_confidence": float(best_nohw_conf),
    }


def risk_factors(u: dict):
    out = []
    if u.get("family_history_with_overweight") == "yes":
        out.append("Có người thân thừa cân/béo phì")
    if u.get("FAVC") == "yes":
        out.append("Thường ăn thực phẩm nhiều calo")
    if float(u.get("FCVC", 2)) < 2:
        out.append("Ít ăn rau xanh")
    if float(u.get("NCP", 3)) >= 3 and u.get("CAEC") in ("Frequently", "Always"):
        out.append("Ăn vặt thường xuyên giữa các bữa")
    if float(u.get("FAF", 1)) < 1:
        out.append("Ít hoạt động thể chất")
    if float(u.get("CH2O", 2)) < 2:
        out.append("Uống ít nước")
    if float(u.get("TUE", 1)) >= 2:
        out.append("Thời gian dùng thiết bị điện tử nhiều")
    if u.get("SMOKE") == "yes":
        out.append("Hút thuốc lá")
    return out
