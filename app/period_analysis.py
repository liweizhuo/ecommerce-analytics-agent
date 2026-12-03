"""Read-only period quality checks and consistently scoped comparisons."""

import calendar
from datetime import date

import pandas as pd
from analysis_tools import clean
from analytics import select_orders
from data_tools import source, validate_scope


def _dates(start, end):
    try:
        a = date.fromisoformat(start)
        b = date.fromisoformat(end)
    except (TypeError, ValueError):
        raise ValueError("期间日期必须为YYYY-MM-DD。") from None
    if a > b:
        raise ValueError("期间开始日期不能晚于结束日期。")
    return a, b


def _complete(a, b, kind):
    if kind == "custom":
        return True
    if kind == "year":
        return a == date(a.year, 1, 1) and b == date(a.year, 12, 31)
    if kind == "month":
        return a.day == 1 and b == date(a.year, a.month, calendar.monthrange(a.year, a.month)[1])
    return (
        a.month in (1, 4, 7, 10)
        and a.day == 1
        and b == date(a.year, a.month + 2, calendar.monthrange(a.year, a.month + 2)[1])
    )


def _context(scope, current_start, current_end, reference_start, reference_end, seller_id, period_type):
    s = validate_scope(scope)
    if period_type not in ("quarter", "month", "year", "custom"):
        raise ValueError("period_type必须为quarter、month、year或custom。")
    ca, cb = _dates(current_start, current_end)
    ra, rb = _dates(reference_start, reference_end)
    full, items, _ = source()
    base = full
    if seller_id:
        if (
            not isinstance(seller_id, str)
            or len(seller_id) != 32
            or any(x not in "0123456789abcdef" for x in seller_id)
        ):
            raise ValueError("商家ID必须为32位小写十六进制。")
        base = base[base.seller_count.eq(1) & base.single_seller_id.eq(seller_id)]
        if base.empty:
            raise ValueError("未知商家或没有可归属的单商家订单。")
    frames = [select_orders(base, a, b, s["state"], s["category"]) for a, b in [(ca, cb), (ra, rb)]]
    minimum = full.purchased_at.min().date()
    maximum = full.purchased_at.max().date()
    issues = []

    def issue(code, severity, message, period=None):
        issues.append({"code": code, "severity": severity, "period": period, "message": message})

    if max(ca, ra) <= min(cb, rb):
        issue("overlapping_periods", "warning", "两期存在重叠，按指定范围描述比较；不视为独立样本。")
    if (cb - ca).days != (rb - ra).days:
        issue("different_day_counts", "warning", "两期日数不同；总量变化可能受到日历长度影响。")
    monthly = full.groupby(full.purchased_at.dt.to_period("M")).size()
    sparse = []
    for month, n in monthly.items():
        prior = [int(monthly.get(month - i, 0)) for i in (1, 2, 3)]
        if all(x >= 100 for x in prior) and n < 0.1 * float(pd.Series(prior).median()):
            sparse.append(month)
    reports = []
    for label, a, b, frame in zip(["current", "reference"], [ca, ra], [cb, rb], frames):
        if b < minimum or a > maximum:
            issue("outside_observed_dates", "block", "该期间完全没有对应的历史数据，不能把缺少数据当成零订单。", label)
        elif a < minimum or b > maximum:
            issue(
                "outside_observed_dates",
                "warning",
                "所选期间仅有部分日期的数据，按已有记录比较，不称完整年度同比。",
                label,
            )
        if not _complete(a, b, period_type):
            issue("incomplete_calendar_period", "warning", "按用户指定日期比较，不要求完整日历季度/月/年。", label)
        affected = [str(m) for m in sparse if m.start_time.date() <= b and m.end_time.date() >= a]
        if affected:
            issue(
                "possible_capture_collapse",
                "warning",
                "平台月订单量低于此前三个月中位数的10%，需核实捕获完整性；不能当作需求下降：" + ",".join(affected),
                label,
            )
        n = len(frame)
        rated = int(frame.valid_review.fillna(False).sum())
        eligible = int(frame.is_late.notna().sum())
        if n == 0:
            issue("empty_period", "warning", "当前过滤条件没有订单；比例分母为零时不计算比例。", label)
        elif n < 30:
            issue("sparse_orders", "warning", "订单不足30，仅作事实与探索性比较。", label)
        for metric, value in [("rated_orders", rated), ("late_eligible", eligible)]:
            if value < 30:
                issue("sparse_" + metric, "warning", metric + "不足30，比例不作稳健推断。", label)
        delivered = frame[frame.order_status.eq("delivered")]
        invalid = int(delivered.item_value.isna().sum())
        if invalid:
            issue("missing_delivered_amount", "warning", "已送达订单缺少商品金额，金额相关指标返回未知。", label)
        actual_a = max(a, minimum)
        actual_b = min(b, maximum)
        has_coverage = actual_a <= actual_b
        reports.append(
            {
                "period": label,
                "start": str(a),
                "end": str(b),
                "actual_start": str(actual_a) if has_coverage else None,
                "actual_end": str(actual_b) if has_coverage else None,
                "latest_matching_order": str(frame.purchased_at.max().date()) if n else None,
                "coverage_calendar_days": (actual_b - actual_a).days + 1 if has_coverage else 0,
                "calendar_days": (b - a).days + 1,
                "orders": n,
                "rated_orders": rated,
                "late_eligible": eligible,
                "delivered_orders": len(delivered),
                "missing_delivered_amount": invalid,
                "possible_capture_collapse_months": affected,
            }
        )
    issue(
        "unknown_extraction_cutoff",
        "warning",
        "源数据无已核实统一提取时点；最终历史状态不代表季度当时状态，不能保证无右删失。",
    )
    if period_type == "custom":
        issue("custom_calendar", "warning", "自定义期间：日历构成和观察成熟度需另外核对，不自动视为同进度。")
    report = {
        "kind": "period_check",
        "scope_filters": {"state": s["state"], "category": s["category"], "seller_id": seller_id},
        "period_type": period_type,
        "observed_dates": {"start": str(minimum), "end": str(maximum)},
        "rows": reports,
        "issues": issues,
        "comparison_allowed": not any(i["severity"] == "block" for i in issues),
        "assessment": "user_defined_descriptive",
        "comparison_policy": "user_defined_v1",
        "coverage_dates_version": 1,
        "rules": {"sparse_denominator": 30, "capture_collapse_ratio": 0.1, "capture_baseline_months": 3},
        "note": "门槛只作质量提示，不删除小商家订单；未验证季节性、因果或正常波动。",
    }
    return report, frames, items


def check_periods(
    scope, current_start, current_end, reference_start, reference_end, seller_id="", period_type="quarter"
):
    return clean(_context(scope, current_start, current_end, reference_start, reference_end, seller_id, period_type)[0])


def _metrics(o, items):
    d = o[o.order_status.eq("delivered")]
    i = items[items.order_id.isin(d.order_id)]
    amount = None if d.item_value.isna().any() else round(float(d.item_value.sum()), 2)
    rates = {}
    rated = int(o.valid_review.fillna(False).sum())
    eligible = int(o.is_late.notna().sum())
    low = int(o.low_score.fillna(False).sum())
    late = int(o.is_late.fillna(False).sum())
    canceled = int(o.order_status.eq("canceled").sum())
    unavailable = int(o.order_status.eq("unavailable").sum())
    for key, num, den in [
        ("low_rate", low, rated),
        ("late_rate", late, eligible),
        ("cancel_rate", canceled, len(o)),
        ("unavailable_rate", unavailable, len(o)),
        ("review_coverage", rated, len(o)),
    ]:
        rates[key] = {"numerator": num, "denominator": den}
    values = {
        "orders": len(o),
        "delivered_orders": len(d),
        "delivered_item_value": amount,
        "delivered_buyers": int(d.customer_unique_id.nunique()),
        "transacted_products": int(i.product_id.nunique()),
        "transacting_sellers": int(i.seller_id.nunique()),
        "sold_item_rows": len(i),
        "rated_orders": rated,
        "low_orders": low,
        "late_eligible": eligible,
        "late_orders": late,
        "canceled_orders": canceled,
        "unavailable_orders": unavailable,
    }
    values.update({k: (v["numerator"] / v["denominator"] if v["denominator"] else None) for k, v in rates.items()})
    values["average_order_value"] = amount / len(d) if amount is not None and len(d) else None
    times = d.delivery_days.dropna()
    values["median_delivery_days"] = float(times.median()) if len(times) else None
    values["p90_delivery_days"] = float(times.quantile(0.9)) if len(times) else None
    coverage = {
        "delivery_days_n": len(times),
        "delivered_amount_orders": int(d.item_value.notna().sum()),
        "delivered_items": len(i),
    }
    return values, rates, coverage


def compare_periods(
    scope, current_start, current_end, reference_start, reference_end, seller_id="", period_type="quarter"
):
    """按用户明确的两期定义比较，分别报告数据覆盖；变化是观察差异，不直接证明经营原因。"""
    check, frames, items = _context(
        scope, current_start, current_end, reference_start, reference_end, seller_id, period_type
    )
    current, cr, cc = _metrics(frames[0], items)
    reference, rr, rc = _metrics(frames[1], items)
    rows = []
    for values, rates, period in zip([current, reference], [cr, rr], check["rows"]):
        if period.get("actual_start") is None:
            for key in values:
                values[key] = None
            for key in rates:
                rates[key] = {"numerator": None, "denominator": None}
    for key, v in current.items():
        old = reference[key]
        valid = check["comparison_allowed"] and v is not None and old is not None
        delta = v - old if valid else None
        if key in ["delivered_item_value", "average_order_value"] and delta is not None:
            delta = round(delta, 2)
        direction = (
            "not_comparable" if not valid else ("increase" if delta > 0 else "decrease" if delta < 0 else "unchanged")
        )
        row = {
            "metric": key,
            "unit": "ratio"
            if key in cr
            else "BRL"
            if key in ["delivered_item_value", "average_order_value"]
            else "days"
            if key.endswith("delivery_days")
            else "count",
            "current": v,
            "reference": old,
            "delta": delta,
            "relative_change": delta / old if valid and old else None,
            "percentage_point_change": delta * 100 if valid and key in cr else None,
            "direction": direction,
        }
        if key in cr:
            row.update(
                current_numerator=cr[key]["numerator"],
                current_denominator=cr[key]["denominator"],
                reference_numerator=rr[key]["numerator"],
                reference_denominator=rr[key]["denominator"],
            )
        row["change_status"] = "not_comparable" if not valid else "zero_reference" if old == 0 else "available"
        rows.append(row)
    return clean(
        {
            "kind": "period_comparison",
            "metric_contract_version": 2,
            "scope_filters": check["scope_filters"],
            "period_check": check,
            "rows": rows,
            "coverage": {"current": cc, "reference": rc},
            "note": "仅描述期间指标变化，不解释原因或推断季节/因果。金额为已送达商品金额BRL，不含运费；客户仅已送达买家。",
            "comparison_allowed": check["comparison_allowed"],
            "comparison_policy": "user_defined_v1",
            "coverage_dates_version": 1,
        }
    )


def refresh_legacy_period_context(data):
    """Keep a user's previous dates while requesting fresh tool results under new policy."""
    import copy

    if not isinstance(data, dict) or data.get("kind") not in ["period_check", "period_comparison"]:
        return data
    check = data if data["kind"] == "period_check" else data.get("period_check", {})
    if (
        check.get("comparison_policy") == "user_defined_v1"
        and check.get("coverage_dates_version") == 1
        and (data.get("kind") == "period_check" or data.get("metric_contract_version") == 2)
    ):
        return data
    out = copy.deepcopy(data)
    out["refresh_required"] = True
    out["refresh_message"] = "旧版可比性限制已调整，请沿用这些日期重新调用compare_periods；不要重复拒绝用户范围。"
    return out
