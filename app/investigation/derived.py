"""Auditable differences between matching rows in actual disjoint period results."""

from itertools import combinations
from math import isfinite


def period_differences(evidence):
    rows = []
    for (ra, a), (rb, b) in combinations(list(evidence.items()), 2):
        sa, sb = a.get("scope", {}), b.get("scope", {})
        if (
            not a.get("intent")
            or a.get("intent") != b.get("intent")
            or not all(k in sa and k in sb for k in ["start", "end"])
        ):
            continue
        if {k: v for k, v in sa.items() if k not in ["start", "end"]} != {
            k: v for k, v in sb.items() if k not in ["start", "end"]
        } or a.get("seller_id", "") != b.get("seller_id", ""):
            continue
        if sa["end"] < sb["start"]:
            old_ref, old, new_ref, new = ra, a, rb, b
        elif sb["end"] < sa["start"]:
            old_ref, old, new_ref, new = rb, b, ra, a
        else:
            continue
        for field, x in old.items():
            y = new.get(field)
            if type(x) not in [int, float] or type(y) not in [int, float] or not isfinite(x) or not isfinite(y):
                continue
            rows.append(
                {
                    "dimension": {},
                    "metric": field,
                    "reference": x,
                    "current": y,
                    "difference": round(y - x, 10),
                    "relative_change": round((y - x) / abs(x), 10) if x else None,
                    "reference_source": old_ref,
                    "reference_path": [field],
                    "current_source": new_ref,
                    "current_path": [field],
                    "reference_window": old["scope"],
                    "current_window": new["scope"],
                }
            )
        old_rows, new_rows = old.get("rows", []), new.get("rows", [])
        dimensions = [
            k
            for k in ["阶段", "group", "month", "state", "category", "seller_id", "customer_id"]
            if any(k in row for row in old_rows + new_rows)
        ]
        if not dimensions and (len(old_rows) != 1 or len(new_rows) != 1):
            continue
        for oi, o in enumerate(old_rows):
            matches = [(ni, n) for ni, n in enumerate(new_rows) if all(n.get(k) == o.get(k) for k in dimensions)]
            if len(matches) != 1:
                continue
            ni, n = matches[0]
            for field, x in o.items():
                y = n.get(field)
                if type(x) not in [int, float] or type(y) not in [int, float] or not isfinite(x) or not isfinite(y):
                    continue
                rows.append(
                    {
                        "dimension": {k: o[k] for k in dimensions},
                        "metric": field,
                        "reference": x,
                        "current": y,
                        "difference": round(y - x, 10),
                        "relative_change": round((y - x) / abs(x), 10) if x else None,
                        "reference_source": old_ref,
                        "reference_path": ["rows", oi, field],
                        "current_source": new_ref,
                        "current_path": ["rows", ni, field],
                        "reference_window": old["scope"],
                        "current_window": new["scope"],
                    }
                )
    return (
        {
            "kind": "derived_period_comparison",
            "method": "current-reference; relative_change=(current-reference)/abs(reference), null for zero reference",
            "rows": rows,
        }
        if rows
        else None
    )
