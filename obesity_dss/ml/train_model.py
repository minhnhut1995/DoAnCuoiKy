# -*- coding: utf-8 -*-
"""
Huấn luyện & so sánh mô hình phân loại mức độ béo phì.

Chuẩn bị: tải bộ dữ liệu UCI "Estimation of obesity levels based on eating habits
and physical condition" và đặt file CSV vào thư mục data/ với tên obesity.csv
(file gốc: ObesityDataSet_raw_and_data_sinthetic.csv).

Chạy (từ thư mục gốc dự án):
    python -m ml.train_model --data data/obesity.csv

Thí nghiệm:
  - 3 thuật toán: Logistic Regression, Random Forest, XGBoost (nếu đã cài xgboost)
  - 2 cấu hình: có / không có chiều cao, cân nặng
  - Đối chiếu với phân loại chỉ dựa trên BMI
  - Giải thích bằng Permutation Importance (không cần SHAP)
"""
import argparse
import json
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dss.classifier import LABELS, LABELS_VI, NUM_FEATURES, CAT_FEATURES, HW_FEATURES, bmi_baseline_label  # noqa: E402
from dss import config as C  # noqa: E402

warnings.filterwarnings("ignore")


def load_data(path):
    df = pd.read_csv(path)
    df = df.drop_duplicates().reset_index(drop=True)  # bộ UCI có một số bản ghi trùng
    df["Age"] = df["Age"].astype(float)
    # Chuẩn hóa các cột ordinal về số nguyên gần nhất (khảo sát gốc là giá trị rời rạc)
    for col in ["FCVC", "NCP", "CH2O", "FAF", "TUE"]:
        df[col] = df[col].astype(float)
    df["y"] = df["NObeyesdad"].map({l: i for i, l in enumerate(LABELS)})
    return df


def make_pipeline(model_name, features, cat_features):
    numeric = [f for f in features if f in NUM_FEATURES]
    categorical = [f for f in features if f in CAT_FEATURES]
    pre = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    if model_name == "Logistic Regression":
        clf = LogisticRegression(max_iter=3000, C=1.0)
    elif model_name == "Random Forest":
        clf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    elif model_name == "XGBoost":
        from xgboost import XGBClassifier
        clf = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9,
                            colsample_bytree=0.9, eval_metric="mlogloss", random_state=42)
    else:
        raise ValueError(model_name)
    return Pipeline([("pre", pre), ("clf", clf)])


def metrics(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision (macro)": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Recall (macro)": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "Macro-F1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "obesity.csv"))
    ap.add_argument("--models_dir", default=C.MODELS_DIR)
    ap.add_argument("--xgboost", action="store_true", help="bật XGBoost (cần cài xgboost)")
    args = ap.parse_args()
    os.makedirs(args.models_dir, exist_ok=True)

    df = load_data(args.data)
    print(f"Số bản ghi sau khi bỏ trùng: {len(df)}")
    print("Phân bố nhãn:\n", df["NObeyesdad"].value_counts(), "\n")

    train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["y"], random_state=42)
    y_train, y_test = train_df["y"].values, test_df["y"].values
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    models = ["Logistic Regression", "Random Forest"]
    if args.xgboost:
        models.append("XGBoost")

    rows, cms, fitted = [], {}, {}
    variants = {
        "Có chiều cao & cân nặng": NUM_FEATURES + CAT_FEATURES,
        "Không có chiều cao & cân nặng": [f for f in NUM_FEATURES + CAT_FEATURES if f not in HW_FEATURES],
    }
    for vname, feats in variants.items():
        for mname in models:
            pipe = make_pipeline(mname, feats, CAT_FEATURES)
            cv_f1 = cross_val_score(pipe, train_df[feats], y_train, cv=cv, scoring="f1_macro", n_jobs=1)
            pipe.fit(train_df[feats], y_train)
            y_pred = pipe.predict(test_df[feats])
            m = metrics(y_test, y_pred)
            rows.append({"Cấu hình": vname, "Thuật toán": mname, **m,
                         "CV Macro-F1 (5-fold, mean)": cv_f1.mean(), "CV Macro-F1 (std)": cv_f1.std()})
            cms[f"{mname} | {vname}"] = confusion_matrix(y_test, y_pred, labels=range(len(LABELS)))
            fitted[(vname, mname)] = pipe
            print(f"{vname:32s} {mname:20s} Macro-F1={m['Macro-F1']:.3f}")

    # Đối chiếu với phân loại chỉ dựa trên BMI
    bmi_pred = [LABELS.index(bmi_baseline_label(w / (h ** 2))) for w, h in
                zip(test_df["Weight"], test_df["Height"])]
    m = metrics(y_test, np.array(bmi_pred))
    rows.append({"Cấu hình": "Chỉ BMI (baseline)", "Thuật toán": "Ngưỡng BMI WHO", **m,
                 "CV Macro-F1 (5-fold, mean)": np.nan, "CV Macro-F1 (std)": np.nan})
    cms["BMI baseline"] = confusion_matrix(y_test, bmi_pred, labels=range(len(LABELS)))

    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(args.models_dir, "metrics_summary.csv"), index=False, encoding="utf-8-sig")
    for k, cm in cms.items():
        pd.DataFrame(cm, index=[LABELS_VI[l] for l in LABELS], columns=[LABELS_VI[l] for l in LABELS]) \
            .to_csv(os.path.join(args.models_dir, f"cm_{k.replace(' | ', '_').replace(' ', '_')}.csv"),
                    encoding="utf-8-sig")
    print("\n", summary.round(3).to_string(index=False))

    # Chọn mô hình tốt nhất cho từng cấu hình theo Macro-F1 trên tập kiểm tra
    best = {}
    for vname in variants:
        sub = summary[(summary["Cấu hình"] == vname)]
        best[vname] = sub.sort_values("Macro-F1", ascending=False).iloc[0]["Thuật toán"]
        print(f"Tốt nhất [{vname}]: {best[vname]}")

    full_name = "Có chiều cao & cân nặng"
    nohw_name = "Không có chiều cao & cân nặng"
    model_full = fitted[(full_name, best[full_name])]
    model_nohw = fitted[(nohw_name, best[nohw_name])]
    # Huấn luyện lại trên toàn bộ dữ liệu để dùng trong app
    model_full.fit(df[variants[full_name]], df["y"].values)
    model_nohw.fit(df[variants[nohw_name]], df["y"].values)
    joblib.dump(model_full, os.path.join(args.models_dir, "model_full.joblib"))
    joblib.dump(model_nohw, os.path.join(args.models_dir, "model_no_hw.joblib"))

    # Giải thích: Permutation Importance trên tập kiểm tra (dùng mô hình đã train trên train)
    for tag, vname, mdl in [("full", full_name, fitted[(full_name, best[full_name])]),
                            ("no_hw", nohw_name, fitted[(nohw_name, best[nohw_name])])]:
        feats = variants[vname]
        pi = permutation_importance(mdl, test_df[feats], y_test, scoring="f1_macro",
                                    n_repeats=5, random_state=42, n_jobs=1)
        imp = pd.DataFrame({"Đặc trưng": feats, "Mức giảm Macro-F1 khi xáo trộn": pi.importances_mean,
                            "Độ lệch chuẩn": pi.importances_std}).sort_values(
            "Mức giảm Macro-F1 khi xáo trộn", ascending=False)
        imp.to_csv(os.path.join(args.models_dir, f"feature_importance_{tag}.csv"), index=False, encoding="utf-8-sig")

    meta = {
        "labels": LABELS,
        "labels_vi": LABELS_VI,
        "best_full": best[full_name],
        "best_no_hw": best[nohw_name],
        "n_samples": int(len(df)),
        "sklearn_version": sklearn.__version__,
        "note": "Bộ dữ liệu có phần lớn bản ghi tổng hợp (synthetic); kết quả chỉ mang tính tham khảo.",
    }
    json.dump(meta, open(os.path.join(args.models_dir, "meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("\nĐã lưu mô hình và kết quả vào:", args.models_dir)


if __name__ == "__main__":
    main()
