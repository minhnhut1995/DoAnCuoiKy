# -*- coding: utf-8 -*-
"""Create a multi-day meal plan while limiting weekly dish repetition."""
from datetime import timedelta

try:
    from .optimizer import solve_menus
except ImportError:
    from optimizer import solve_menus


def optimize_schedule(
    catalog,
    targets,
    plan_start,
    duration_weeks,
    excluded_foods=(),
    excluded_groups=(),
    preset="Cân bằng dinh dưỡng",
    min_groups=3,
    main_meals=3,
    min_main_dishes=1,
    max_repeats_per_week=2,
    avoid_same_menus=False,
    consecutive_days_without_repeat=0,
    allow_fiber_shortfall=True,
    time_limit=5,
):
    """Optimize a schedule with weekly and consecutive-day repetition limits."""
    plans = {}
    weekly_occurrences = {}
    recent_food_days = []
    used_menus = []
    summaries = []

    consecutive_days_without_repeat = max(0, int(consecutive_days_without_repeat))
    for day_offset in range(int(duration_weeks) * 7):
        plan_day = plan_start + timedelta(days=day_offset)
        week_start = plan_day - timedelta(days=plan_day.weekday())
        week_counts = weekly_occurrences.setdefault(week_start, {})
        capped_dishes = {
            food
            for food, count in week_counts.items()
            if count >= int(max_repeats_per_week)
        }
        recent_foods = {
            food
            for previous_day, foods in recent_food_days
            if 0 < (plan_day - previous_day).days <= consecutive_days_without_repeat
            for food in foods
        }
        result = solve_menus(
            catalog,
            targets,
            excluded_foods=(
                list(excluded_foods) + sorted(capped_dishes) + sorted(recent_foods)
            ),
            excluded_groups=excluded_groups,
            excluded_menus=used_menus if avoid_same_menus else (),
            preset=preset,
            n_alternatives=1,
            min_items=3,
            min_groups=min_groups,
            min_main_dishes=min_main_dishes,
            max_items=4,
            allow_fiber_shortfall=allow_fiber_shortfall,
            main_meals=main_meals,
            time_limit=time_limit,
        )
        if not result.get("feasible") or not result.get("alternatives"):
            return {
                "feasible": False,
                "failed_date": plan_day,
                "result": result,
                "plans": {},
                "summaries": [],
            }

        items = result["alternatives"][0]["items"]
        plans[plan_day.isoformat()] = items
        menu_signature = tuple(sorted({item["food"] for item in items}))
        used_menus.append(menu_signature)
        recent_food_days.append(
            (plan_day, {item["food"] for item in items})
        )
        for item in items:
            food = item["food"]
            week_counts[food] = week_counts.get(food, 0) + 1
        totals = result["alternatives"][0]["totals"]
        summaries.append(
            {
                "date": plan_day,
                "foods": ", ".join(item["food"] for item in items),
                **totals,
            }
        )

    return {
        "feasible": True,
        "failed_date": None,
        "result": None,
        "plans": plans,
        "summaries": summaries,
    }
