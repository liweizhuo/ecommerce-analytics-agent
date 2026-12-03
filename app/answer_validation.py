"""Shared answer provenance checks, independent of UI and coordinator imports."""

import re
from decimal import ROUND_HALF_UP, Decimal

from evidence_bindings import checked_bounds, resolve_short_ids, verify_bindings


def allowed_numbers(value):
    values = set()

    def visit(v):
        if isinstance(v, dict):
            for k, x in v.items():
                if k not in ["sql", "full_text", "text"]:
                    visit(x)
        elif isinstance(v, list):
            for x in v:
                visit(x)
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            for n in [v, v * 100, abs(v), abs(v) * 100]:
                for d in [0, 1, 2, 3, 4, 6]:
                    values.add(f"{n:.{d}f}")
                    values.add(f"{n:,.{d}f}")
                    rounded = Decimal(str(n)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)
                    values.add(f"{rounded:.{d}f}")
                    values.add(f"{rounded:,.{d}f}")
            values.add(str(v))
        elif isinstance(v, str):
            tokens = re.findall(r"\d+(?:\.\d+)?", v)
            values.update(tokens)
            values.update(str(int(x)) for x in tokens if x.isdigit())

    visit(value)
    return values


def prepare_validation(evidence, question=""):
    """同一回答的分段校验复用来源索引，避免对每个单元格重复遍历整份证据。"""
    ids = set()

    def collect(value):
        if isinstance(value, dict):
            for item in value.values():
                collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)
        elif isinstance(value, str) and re.fullmatch(r"[0-9a-f]{32}", value):
            ids.add(value)

    collect(evidence)
    numbers = allowed_numbers(list(evidence.values())) | allowed_numbers(question) | {str(i) for i in range(1, 7)}
    return ids, numbers


def verify_answer(answer, evidence, question="", *, prepared=None):
    for clause in re.split(r"[。；;\n]", answer):
        if "统计显著" in clause:
            disclaimer = re.search(
                r"(?:未|没有|未经|不能|无法|不宜|尚不|不代表|不等于|需要|尚需|需).{0,24}(?:统计显著|显著低于|显著高于)|(?:统计显著|显著低于|显著高于).{0,12}(?:未检验|未验证|未确认|无法判断|不能判断|尚不确定)",
                clause,
            )
            if not disclaimer:
                raise ValueError("答案使用了未经检验的显著性结论。")
    if any(d.get("intent") == "summary" for d in evidence.values()):
        for clause in re.split(r"[。；;，\n]", answer):
            if any(word in clause for word in ["商家集合", "满足最小订单", "满足最少订单"]) and not re.search(
                r"不按|不是|不以|不受|无需|未按|不能按", clause
            ):
                raise ValueError("总体统计不能按商家样本门槛解释。")
    refs = set(re.findall(r"\[(T\d+)\]", answer))
    if refs - set(evidence):
        raise ValueError("答案引用了不存在的结果。")
    ids, valid = prepared if prepared is not None else prepare_validation(evidence, question)
    answer = resolve_short_ids(answer, ids)
    verify_bindings(answer, evidence)
    text = re.sub(r"\[T\d+\]", "", answer)
    for identifier in re.findall(r"(?<![0-9a-z])[0-9a-f]{32}(?![0-9a-z])", text):
        if identifier not in ids:
            raise ValueError("答案包含没有结果来源的对象ID。")
    for identifier in ids:
        for length in range(32, 7, -1):
            text = text.replace(identifier[:length], "")
    if refs:
        valid = (
            allowed_numbers([evidence[ref] for ref in refs]) | allowed_numbers(question) | {str(i) for i in range(1, 7)}
        )
    valid = valid | checked_bounds(answer, evidence)
    for number in re.findall(r"(?<![A-Za-z0-9])\d[\d,]*(?:\.\d+)?", text):
        if number not in valid and number.replace(",", "") not in valid:
            raise ValueError("答案含没有结果来源的数字：" + number)
    return answer


def is_qualitative_analysis(answer):
    """Permit free qualitative discussion without presenting unqueried figures as facts."""
    if not isinstance(answer, str) or not answer.strip():
        return False
    prose = re.sub(r"(?m)^\s*(?:[-*]\s+|\d+[.)、]\s*)", "", answer)
    if re.search(r"\d", prose):
        return False
    # An asserted observed trend is a data claim even when no figure is written.
    if re.search(r"(?:销售|订单|营收|利润|销量|收入).{0,8}(?:增长|下降|上升|下滑|减少|增加)", prose) and not re.search(
        r"可能|假设|如果|是否|建议|可以|例如", prose
    ):
        return False
    try:
        verify_answer(answer, {}, "")
    except ValueError:
        return False
    return True
