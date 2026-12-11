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
    allow_fiber_shortfall=True,
    time_limit=5,
):
    """Optimize each date in the plan, capping each dish per Monday-Sunday week."""
    plans = {}
    weekly_occurrences = {}
    summaries = []

    for day_offset in range(int(duration_weeks) * 7):
        plan_day = plan_start + timedelta(days=day_offset)
        week_start = plan_day - timedelta(days=plan_day.weekday())
        week_counts = weekly_occurrences.setdefault(week_start, {})
        capped_dishes = {
            food
            for food, count in week_counts.items()
            if count >= int(max_repeats_per_week)
        }
        result = solve_menus(
            catalog,
            targets,
            excluded_foods=list(excluded_foods) + sorted(capped_dishes),
            excluded_groups=excluded_groups,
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
