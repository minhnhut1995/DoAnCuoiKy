# -*- coding: utf-8 -*-
"""Persistent planned and actual food entries for each calendar day."""
import csv
import os
import tempfile


SCHEDULE_FIELDS = (
    "date",
    "record_type",
    "food",
    "meal_role",
    "grams",
    "kcal",
    "protein",
    "fat",
    "carb",
    "fiber",
    "chol",
)
NUTRIENT_FIELDS = ("grams", "kcal", "protein", "fat", "carb", "fiber", "chol")


def load_schedule(path):
    """Return records grouped by date and record type."""
    if not os.path.exists(path):
        return {}
    schedule = {}
    try:
        with open(path, newline="", encoding="utf-8-sig") as source:
            for row in csv.DictReader(source):
                day = row.get("date", "")
                record_type = row.get("record_type", "")
                if not day or record_type not in {"planned", "actual"}:
                    raise ValueError(f"Dòng lịch trình không hợp lệ: {row}")
                day_data = schedule.setdefault(
                    day, {"planned": [], "actual": [], "has_actual": False}
                )
                if record_type == "actual":
                    day_data["has_actual"] = True
                if not row.get("food"):
                    continue
                item = {
                    "food": row["food"],
                    "meal_role": row.get("meal_role", ""),
                }
                for field in NUTRIENT_FIELDS:
                    item[field] = float(row.get(field) or 0)
                day_data[record_type].append(item)
    except (OSError, csv.Error, TypeError, ValueError) as exc:
        raise ValueError(f"Không thể đọc lịch trình từ {path}: {exc}") from exc
    return schedule


def _read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def _write_rows(path, rows):
    directory = os.path.dirname(os.path.abspath(path))
    temporary_path = None
    try:
        os.makedirs(directory, exist_ok=True)
        descriptor, temporary_path = tempfile.mkstemp(
            prefix=".schedule-", suffix=".csv", dir=directory
        )
        with os.fdopen(descriptor, "w", newline="", encoding="utf-8-sig") as output:
            writer = csv.DictWriter(output, fieldnames=SCHEDULE_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary_path, path)
    except OSError as exc:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)
        raise OSError(f"Không thể lưu lịch trình vào {path}: {exc}") from exc


def _rows_for_day(day, record_type, items):
    rows = []
    for item in items:
        rows.append(
            {
                "date": str(day),
                "record_type": record_type,
                **{
                    field: item.get(field, "")
                    for field in SCHEDULE_FIELDS[2:]
                },
            }
        )
    if record_type == "actual" and not rows:
        rows.append(
            {
                "date": str(day),
                "record_type": "actual",
                **{field: "" for field in SCHEDULE_FIELDS[2:]},
            }
        )
    return rows


def replace_planned_schedule(path, plans_by_day):
    """Replace all optimized plans while preserving actual food logs."""
    retained = [row for row in _read_rows(path) if row.get("record_type") == "actual"]
    new_plans = [
        row
        for day, items in plans_by_day.items()
        for row in _rows_for_day(day, "planned", items)
    ]
    _write_rows(path, retained + new_plans)


def set_planned_day(path, day, items):
    """Append manually planned dishes to one day."""
    rows = _read_rows(path)
    new_rows = _rows_for_day(day, "planned", items)
    _write_rows(path, rows + new_rows)


def update_day_item(path, day, record_type, item_index, item):
    """Replace one planned or actual item without changing the other records."""
    if record_type not in {"planned", "actual"}:
        raise ValueError(f"Loại bản ghi lịch trình không hợp lệ: {record_type}")
    rows = _read_rows(path)
    matches = [
        index
        for index, row in enumerate(rows)
        if row.get("date") == str(day)
        and row.get("record_type") == record_type
        and row.get("food")
    ]
    if not isinstance(item_index, int) or not 0 <= item_index < len(matches):
        raise ValueError("Món cần chỉnh sửa không còn trong lịch trình.")
    rows[matches[item_index]] = _rows_for_day(day, record_type, [item])[0]
    _write_rows(path, rows)


def delete_day_item(path, day, record_type, item_index):
    """Delete one planned or actual item, preserving an empty actual-day marker."""
    if record_type not in {"planned", "actual"}:
        raise ValueError(f"Loại bản ghi lịch trình không hợp lệ: {record_type}")
    rows = _read_rows(path)
    matches = [
        index
        for index, row in enumerate(rows)
        if row.get("date") == str(day)
        and row.get("record_type") == record_type
        and row.get("food")
    ]
    if not isinstance(item_index, int) or not 0 <= item_index < len(matches):
        raise ValueError("Món cần xóa không còn trong lịch trình.")
    del rows[matches[item_index]]
    if record_type == "actual" and not any(
        row.get("date") == str(day)
        and row.get("record_type") == "actual"
        for row in rows
    ):
        rows.extend(_rows_for_day(day, "actual", []))
    _write_rows(path, rows)


def clear_planned_day(path, day):
    """Remove optimized/manual planned entries for one day."""
    rows = [
        row
        for row in _read_rows(path)
        if not (row.get("date") == str(day) and row.get("record_type") == "planned")
    ]
    _write_rows(path, rows)


def save_actual_day(path, day, items):
    """Replace the actual log for a day, keeping its optimized plan intact."""
    rows = [
        row
        for row in _read_rows(path)
        if not (row.get("date") == str(day) and row.get("record_type") == "actual")
    ]
    rows.extend(_rows_for_day(day, "actual", items))
    _write_rows(path, rows)
