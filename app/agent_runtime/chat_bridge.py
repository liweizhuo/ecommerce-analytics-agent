"""Structured coordinator delegation into the evidence-backed runtime."""

from llm_runtime import ROOT

from .definitions import AgentDefinition
from .runner import run_agent

FIELDS = ["current_start", "current_end", "reference_start", "reference_end"]


def delegation_tool():
    properties = {
        key: {"type": "string", "description": "YYYY-MM-DD，沿用用户指定期间或上轮已确认期间"} for key in FIELDS
    }
    properties.update(
        metric={"type": "string", "enum": ["orders", "delivered_item_value"]},
        dimensions={
            "type": "array",
            "items": {"type": "string", "enum": ["product", "seller", "state", "city", "customer_type"]},
            "minItems": 1,
            "maxItems": 5,
            "uniqueItems": True,
        },
    )
    return {
        "type": "function",
        "function": {
            "name": "delegate_business_agent",
            "description": "经营变化调查：连续查询指定维度，保存证据并核验贡献对账。用户未限定维度时选择与问题相关的地区、买家、商品或商家结构。",
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": FIELDS + ["metric", "dimensions"],
                "additionalProperties": False,
            },
        },
    }


async def execute(arguments, *, question, scope, seller_id, client, usage, job, task_store=None):
    if set(arguments) != set(FIELDS + ["metric", "dimensions"]):
        raise ValueError("经营任务需要明确两期日期、指标与维度。")
    if (
        arguments["current_start"] == arguments["reference_start"]
        and arguments["current_end"] == arguments["reference_end"]
    ):
        raise ValueError(
            "两个期间完全相同，无法调查增减来源。排名或规模查询应调用analyze_data或readonly_sql；需要分工时由delegate_investigation派给经营Agent，不要构造对比期。"
        )
    task = dict(arguments, question=question, scope=dict(scope), seller_id=seller_id)
    return await run_agent(
        AgentDefinition.load(ROOT / "configs/agents/business-decomposition.md"),
        task,
        client=client,
        usage=usage,
        job=job,
        **({"store": task_store} if task_store is not None else {}),
    )
