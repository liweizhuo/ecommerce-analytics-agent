"""Check explicit entity/metric claims without constraining qualitative analysis."""

import re
from decimal import ROUND_HALF_UP, Decimal

ENTITY_KEYS = {"seller", "seller_id", "single_seller_id", "product_id", "customer_unique_id", "group", "entity_id"}
METRICS = {
    "订单数": "orders",
    "订单量": "orders",
    "orders": "orders",
    "观察买家数": "buyers",
    "买家数": "buyers",
    "商品数": "products",
}
NUMBER = r"\d[\d,]*(?:\.\d+)?"


def records(value):
    if isinstance(value, dict):
        if any(key in ENTITY_KEYS and isinstance(item, str) for key, item in value.items()):
            yield value
        for item in value.values():
            yield from records(item)
    elif isinstance(value, list):
        for item in value:
            yield from records(item)


def resolve_short_ids(text, identifiers):
    """Only an explicit ellipsis with one matching source ID is safe to expand."""

    def expand(match):
        found = [ident for ident in identifiers if ident.startswith(match.group(1))]
        if len(found) != 1:
            raise ValueError("对象ID缩写没有唯一来源。")
        return found[0]

    return re.sub(r"(?<![a-z0-9])([a-f0-9]{4,31})(?:\.\.\.|…+)", expand, text)


def matches(value, actual):
    if not isinstance(actual, (int, float)) or isinstance(actual, bool):
        return False
    number = Decimal(value.replace(",", ""))
    precision = max(0, -number.as_tuple().exponent)
    return number == Decimal(str(actual)).quantize(Decimal(1).scaleb(-precision), rounding=ROUND_HALF_UP)


def verify_bindings(answer, evidence):
    rows = list(records(list(evidence.values())))
    headers = None
    for line in answer.splitlines():
        refs = set(re.findall(r"\[(T\d+)\]", line))
        candidates = list(records([evidence[ref] for ref in refs if ref in evidence])) if refs else rows
        if line.lstrip().startswith("|"):
            cells = [cell.strip().strip("*") for cell in line.strip().strip("|").split("|")]
            if any(cell in METRICS for cell in cells):
                headers = cells
                continue
            if headers and len(cells) == len(headers):
                selected = [
                    row
                    for row in candidates
                    if any(str(row.get(key, "")) in cells for key in ENTITY_KEYS if row.get(key))
                ]
                for column, header in enumerate(headers):
                    key = METRICS.get(header)
                    if key and selected and re.fullmatch(NUMBER, cells[column]):
                        values = [row[key] for row in selected if key in row]
                        if values and not any(matches(cells[column], value) for value in values):
                            raise ValueError("表格中的对象与指标数值不一致。")
            continue
        headers = None
        # Check direct count statements; comparisons and hypotheses remain free prose.
        mentioned = [
            (row, label)
            for row in candidates
            for key in ENTITY_KEYS
            if isinstance((label := row.get(key)), str) and label and label in line
        ]
        labels = {label for _, label in mentioned}
        if len(labels) != 1:
            continue
        label = next(iter(labels))
        tail = line.split(label, 1)[1]
        counts = re.findall(r"(" + NUMBER + r")\s*单", tail)
        values = [row["orders"] for row, _ in mentioned if "orders" in row]
        for count in counts:
            if values and not any(matches(count, value) for value in values):
                raise ValueError("对象与订单指标数值不一致。")


def checked_bounds(answer, evidence):
    """Validate an explicit lower/upper bound instead of requiring its literal in data."""
    proven = set()
    for line in answer.splitlines():
        for match in re.finditer(r"订单(?:量|数)?(?:均|都)(?:在)?(" + NUMBER + r")单(以上|以下)", line):
            refs = set(re.findall(r"\[(T\d+)\]", line))
            sources = [evidence[ref] for ref in refs if ref in evidence] if refs else list(evidence.values())
            values = [row["orders"] for row in records(sources) if isinstance(row.get("orders"), (int, float))]
            bound = float(match.group(1).replace(",", ""))
            if not values or not all(
                value >= bound if match.group(2) == "以上" else value <= bound for value in values
            ):
                raise ValueError("订单指标的范围比较与实际证据不一致。")
            proven.add(match.group(1))
    return proven
