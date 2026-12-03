"""Official MCP stdio server: stdout reserved for protocol messages."""

from comment_evidence import retrieve
from data_tools import analyze, business_context, query_sql, source, validate_scope
from execution_limits import execution_scope
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("Olist Data Tools")


@mcp.tool()
def describe_data(scope: dict, execution_profile: str = "interactive") -> dict:
    """Business definitions and scoped SQL table columns."""
    with execution_scope(execution_profile):
        return business_context(scope)


@mcp.tool()
def analyze_data(
    scope: dict,
    kind: str = "summary",
    group: str = "category",
    metric: str = "orders",
    limit: int = 5,
    seller_id: str = "",
    start: str = "",
    end: str = "",
) -> dict:
    """Verified analysis. kind: summary/ranking/trend/status/delivery/ratings/repeat/payment. ranking group: category/seller/state/city/customer; metric: orders/low_orders/low_rate/late_orders/late_rate/delivered_item_value. seller_id optionally restricts one seller."""
    return analyze(scope, kind, group, metric, limit, seller_id, start, end)


@mcp.tool()
def readonly_sql(scope: dict, sql: str, seller_id: str = "", execution_profile: str = "interactive") -> dict:
    """Read-only DuckDB SELECT on scoped orders/items/payments. Query missing standard analyses; row/time limits follow the host execution profile. No files or external functions."""
    with execution_scope(execution_profile):
        return query_sql(scope, sql, seller_id)


@mcp.tool()
def comments(scope: dict, seller_id: str = "", max_score: int = 2) -> dict:
    """Retrieve at most4 low-rating review samples within current scope, optional seller. Keyword/semantic population counts unsupported."""
    return retrieve(source()[0], validate_scope(scope), seller=seller_id, max_score=max_score, sample_size=4)


@mcp.tool()
def change_context(
    scope: dict, category: str = "", state: str = "", start: str = "", end: str = "", seller_id: str = ""
) -> dict:
    """Change only entities/range explicitly requested by the user. seller_id must exist in the selected range. Empty seller_id clears seller focus when changing category."""
    s = dict(scope)
    for key, value in [("category", category), ("state", state), ("start", start), ("end", end)]:
        if value:
            s[key] = value
    s = validate_scope(s)
    if seller_id:
        from data_tools import frames

        if frames(s, seller_id)[1].empty:
            raise ValueError("该商家在所选范围没有订单。")
    return {"scope": s, "seller_id": seller_id}


@mcp.tool()
def check_periods(
    scope: dict,
    current_start: str,
    current_end: str,
    reference_start: str,
    reference_end: str,
    seller_id: str = "",
    period_type: str = "quarter",
) -> dict:
    """Check explicit current/reference dates, coverage, sparse samples and comparability before explaining changes. period_type: quarter/month/year/custom."""
    from period_analysis import check_periods as execute

    return execute(scope, current_start, current_end, reference_start, reference_end, seller_id, period_type)


@mcp.tool()
def compare_periods(
    scope: dict,
    current_start: str,
    current_end: str,
    reference_start: str,
    reference_end: str,
    seller_id: str = "",
    period_type: str = "quarter",
) -> dict:
    """Compare two explicit historical periods with the same category/state/seller filters. Returns quality checks, all metric changes and rate denominators; suppresses deltas for noncomparable periods."""
    from period_analysis import compare_periods as execute

    return execute(scope, current_start, current_end, reference_start, reference_end, seller_id, period_type)


@mcp.tool()
def change_contributions(
    scope: dict,
    current_start: str,
    current_end: str,
    reference_start: str,
    reference_end: str,
    dimension: str = "state",
    metric: str = "orders",
    limit: int = 5,
    seller_id: str = "",
    period_type: str = "custom",
) -> dict:
    """Locate period change contributions. dimension: product/seller/state/city/customer_type. metric: orders/delivered_item_value. Positive and negative leaders plus remaining groups reconcile to total. Includes buyer-frequency or amount accounting factors; not causal."""
    from change_analysis import change_contributions as execute

    return execute(
        scope,
        current_start,
        current_end,
        reference_start,
        reference_end,
        dimension,
        metric,
        limit,
        seller_id,
        period_type,
    )


@mcp.tool()
def seller_profile(scope: dict, seller_id: str) -> dict:
    """Single-seller order composition, observed buyers, products and monthly records; requires a real seller."""
    from seller_performance import seller_profile as execute

    return execute(scope, seller_id)


@mcp.tool()
def seller_peers(scope: dict, seller_id: str, comparison_seller_id: str = "") -> dict:
    """Descriptive comparison against same dominant-category sellers under identical period/state/category and order accounting."""
    from seller_performance import seller_peers as execute

    return execute(scope, seller_id, comparison_seller_id)


@mcp.tool()
def seller_group_profile(scope: dict, seller_ids: list[str], seller_id: str = "") -> dict:
    """Compare an explicit seller group: exact orders, buyers, repeat buyers, active months, sold SKUs/categories and descriptive peer medians. Batch query avoids join multiplication. Use for these sellers/previous ranked group; not a causal test."""
    from seller_performance import seller_group_profile as execute

    return execute(scope, seller_ids, seller_id)


if __name__ == "__main__":
    mcp.run(transport="stdio")
