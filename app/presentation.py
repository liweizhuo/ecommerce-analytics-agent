"""Consistent dashboard components: hierarchy, charts, readable evidence, scoped downloads."""

import numpy as np
import pandas as pd
import plotly.express as px
from deep_analytics import FIELDS

COLORS = ["#087f72", "#517ea4", "#d4a253", "#9e718b", "#777cb4", "#538d98"]
LABELS = {
    **FIELDS,
    "group": "分析对象",
    "month": "购买月份",
    "customers": "客户数",
    "item_value_orders": "有效金额订单",
    "text_orders": "有正文评价",
    "product_id": "商品ID",
    "seller_id": "商家ID",
    "customer_unique_id": "客户ID",
    "order_id": "订单ID",
    "review_id": "评价ID",
    "purchased_at": "下单时间",
    "customer_state": "客户州",
    "category_label": "品类",
    "single_seller_id": "商家ID",
    "status_label": "订单状态",
    "order_status": "状态代码",
    "review_score": "星级",
    "is_late": "是否延迟",
    "delivery_days": "送达耗时（天）",
    "delay_calendar_days": "延迟天数",
    "review_comment_title": "评价标题（葡语）",
    "review_comment_message": "评价正文（葡语）",
    "payment_type": "支付方式",
    "installments": "分期期数",
    "category": "品类",
}
LABELS.update(
    {
        "start": "用户指定开始日期",
        "end": "用户指定结束日期",
        "actual_start": "数据覆盖开始日期",
        "actual_end": "数据覆盖结束日期",
        "latest_matching_order": "筛选后最后订单日期",
        "coverage_calendar_days": "数据覆盖日数",
        "calendar_days": "用户指定日数",
        "period": "比较期间",
    }
)

LABELS.update(
    {
        "share": "占比",
        "buyers": "买家数",
        "mature_buyers": "观察期成熟买家数",
        "repeat_buyers_30": "30天复购买家",
        "repeat_rate_30": "30天复购率",
        "payment_value": "支付记录金额",
        "product_count": "商品数",
        "order_count": "订单数",
        "n": "数量",
    }
)


def pct(v):
    return "—" if pd.isna(v) else f"{v:.2%}"


def number(v):
    return "—" if pd.isna(v) else f"{v:,.0f}"


def money(v):
    if pd.isna(v):
        return "—"
    return f"R$ {v / 1_000_000:,.2f}M" if abs(v) >= 1_000_000 else f"R$ {v:,.2f}"


def ratio_column(name):
    return str(name).endswith("_rate") or any(s in str(name) for s in ["比例", "占比", "覆盖率", "环比", "95%"])


def display_frame(df):
    x = df.copy()
    for col in x:
        if ratio_column(col) and pd.api.types.is_numeric_dtype(x[col]):
            x[col] = x[col].map(pct)
        elif pd.api.types.is_float_dtype(x[col]):
            x[col] = x[col].round(2)
        elif col == "is_late":
            x[col] = x[col].map({True: "延迟", False: "准时"}).fillna("不可判断")
    return x.rename(columns=LABELS)


def build_section_figure(part):
    """根据专题数据生成 Plotly 图；不执行查询或页面渲染。"""
    df = part["table"]
    kind = part["kind"]
    x = part["x"]
    y = part["y"]
    color = part["color"]
    if df.empty:
        return None
    chart = df.copy()
    fig = None
    if kind == "bar":
        if color is None:
            chart = chart.sort_values(y, ascending=False).head(15)
            if chart[x].dtype == "object" or str(chart[x].dtype) == "string":
                fig = px.bar(chart, x=y, y=x, orientation="h", color_discrete_sequence=COLORS).update_yaxes(
                    categoryorder="total ascending"
                )
                if ratio_column(y):
                    fig.update_xaxes(tickformat=".0%")
            else:
                fig = px.bar(chart, x=x, y=y, color_discrete_sequence=COLORS)
        else:
            chart[color] = chart[color].astype(str)
            fig = px.bar(chart, x=x, y=y, color=color, color_discrete_sequence=COLORS, barmode="stack")
    elif kind == "line":
        if len(chart) > 500 and color is None:
            chart = chart.iloc[np.unique(np.linspace(0, len(chart) - 1, 500).astype(int))]
        fig = px.line(chart, x=x, y=y, color=color, markers=len(chart) < 60, color_discrete_sequence=COLORS)
    elif kind == "scatter":
        fig = px.scatter(chart, x=x, y=y, hover_name="分析对象", color_discrete_sequence=COLORS, opacity=0.75)
    elif kind == "heatmap":
        pivot = chart.pivot_table(index=y, columns=x, values=color, aggfunc="first", dropna=False)
        if len(pivot) and len(pivot.columns):
            fig = px.imshow(
                pivot, aspect="auto", color_continuous_scale="Teal", labels={"color": color}, text_auto=False
            )
            if ratio_column(color):
                fig.update_layout(coloraxis_colorbar={"tickformat": ".0%"})
    if fig is not None:
        # Horizontal bars already apply percentage formatting to their numeric x-axis.
        horizontal = kind == "bar" and color is None and (chart[x].dtype == "object" or str(chart[x].dtype) == "string")
        if isinstance(y, str) and ratio_column(y) and kind != "heatmap" and not horizontal:
            fig.update_yaxes(tickformat=".1%")
        if isinstance(x, str) and ratio_column(x) and kind != "heatmap":
            fig.update_xaxes(tickformat=".0%")
        return fig
