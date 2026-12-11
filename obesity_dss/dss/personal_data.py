# -*- coding: utf-8 -*-
"""Đọc và ghi hồ sơ cùng mục tiêu dinh dưỡng đã xác nhận."""
import csv
import io
import os
import tempfile
from datetime import date


PROFILE_FIELDS = (
    "Age",
    "Gender",
    "Height_cm",
    "Weight",
    "waist",
    "hip",
    "activity",
    "FCVC",
    "NCP",
    "CH2O",
    "FAF",
    "TUE",
    "FAVC",
    "CAEC",
    "CALC",
    "SMOKE",
    "SCC",
    "MTRANS",
    "family_history_with_overweight",
)
INTEGER_PROFILE_FIELDS = {"Age", "FCVC", "NCP", "CH2O", "FAF", "TUE"}
FLOAT_PROFILE_FIELDS = {"Height_cm", "Weight", "waist", "hip"}
TARGET_FIELDS = (
    "bmr",
    "tdee",
    "kcal_raw",
    "kcal",
    "floored",
    "protein_min",
    "protein_max",
    "fat_min",
    "fat_max",
    "carb_min",
    "carb_max",
    "fiber_min",
    "chol_max",
)
PERSONAL_FIELDS = (
    *PROFILE_FIELDS,
    "target_weight",
    "goal",
    "target_start_date",
    "target_duration_weeks",
    *(f"target_{field}" for field in TARGET_FIELDS),
)


def load_personal(path):
    """Load the single shared profile record, or return None if it does not exist."""
    if not os.path.exists(path):
        return None

    try:
        with open(path, "rb") as source:
            contents = source.read()
    except OSError as exc:
        raise ValueError(f"Không thể đọc hồ sơ cá nhân từ {path}: {exc}") from exc
    return load_personal_csv(contents, str(path))


def load_personal_csv(contents, source_name="file tải lên"):
    """Parse one personal CSV row from UTF-8 bytes or text."""
    try:
        text = contents.decode("utf-8-sig") if isinstance(contents, bytes) else contents
        rows = list(csv.DictReader(io.StringIO(text)))
        if not rows:
            return None
        if len(rows) != 1:
            raise ValueError("CSV phải chứa đúng một hồ sơ cá nhân.")
        row = rows[0]
        required_fields = {
            *PROFILE_FIELDS,
            "target_weight",
            "goal",
            "target_start_date",
            "target_duration_weeks",
        }
        missing_fields = required_fields.difference(row)
        if missing_fields:
            missing = ", ".join(sorted(missing_fields))
            raise ValueError(f"Thiếu các cột bắt buộc: {missing}.")
        profile = {}
        for field in PROFILE_FIELDS:
            value = row.get(field, "")
            if value == "":
                continue
            if field in INTEGER_PROFILE_FIELDS:
                profile[field] = int(value)
            elif field in FLOAT_PROFILE_FIELDS:
                profile[field] = float(value)
            else:
                profile[field] = value
        targets = {}
        for field in TARGET_FIELDS:
            value = row.get(f"target_{field}", "")
            if value == "":
                continue
            if field == "floored":
                targets[field] = value.lower() == "true"
            elif field in {"bmr", "tdee", "kcal_raw", "kcal", "fiber_min", "chol_max"}:
                targets[field] = int(float(value))
            else:
                targets[field] = float(value)
        return {
            "profile": profile,
            "target_weight": float(row["target_weight"]),
            "goal": row["goal"],
            "target_start_date": date.fromisoformat(row["target_start_date"]),
            "target_duration_weeks": int(row["target_duration_weeks"]),
            "targets": targets,
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Hồ sơ cá nhân trong {source_name} không hợp lệ: {exc}") from exc
    except (csv.Error, UnicodeDecodeError) as exc:
        raise ValueError(f"Không thể đọc hồ sơ cá nhân từ {source_name}: {exc}") from exc


def save_personal(
    path,
    profile,
    target_weight,
    goal,
    target_start_date,
    target_duration_weeks,
    targets,
):
    """Atomically save the confirmed profile and computed nutrition targets."""
    row = {field: profile.get(field, "") for field in PROFILE_FIELDS}
    row.update(
        {
            "target_weight": float(target_weight),
            "goal": str(goal),
            "target_start_date": (
                target_start_date.isoformat()
                if isinstance(target_start_date, date)
                else date.fromisoformat(str(target_start_date)).isoformat()
            ),
            "target_duration_weeks": int(target_duration_weeks),
        }
    )
    row.update(
        {
            f"target_{field}": (targets or {}).get(field, "")
            for field in TARGET_FIELDS
        }
    )
    directory = os.path.dirname(os.path.abspath(path))
    temporary_path = None
    try:
        os.makedirs(directory, exist_ok=True)
        descriptor, temporary_path = tempfile.mkstemp(
            prefix=".personal-", suffix=".csv", dir=directory
        )
        with os.fdopen(descriptor, "w", newline="", encoding="utf-8-sig") as output:
            writer = csv.DictWriter(output, fieldnames=PERSONAL_FIELDS)
            writer.writeheader()
            writer.writerow(row)
        os.replace(temporary_path, path)
    except (OSError, TypeError, ValueError) as exc:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)
        raise OSError(f"Không thể lưu hồ sơ cá nhân vào {path}: {exc}") from exc
