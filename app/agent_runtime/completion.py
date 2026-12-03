def validate_completion(task, artifacts, arguments):
    if set(arguments) != {"artifact_ids"} or not isinstance(arguments["artifact_ids"], list):
        raise ValueError("完成交付需要artifact_ids数组。")
    refs = arguments["artifact_ids"]
    if not refs or any(not isinstance(x, str) or x not in artifacts for x in refs):
        raise ValueError("完成交付引用不存在。")
    for ident in refs:
        artifact = artifacts[ident]
        if artifact.get("scope") != task["scope"]:
            raise ValueError("交付范围与任务不一致。")
        if artifact.get("arguments", {}).get("seller_id", "") != task.get("seller_id", ""):
            raise ValueError("交付商家与任务不一致。")
    if task.get("task_type") == "performance":
        kinds = {}
        for ident in refs:
            data = artifacts[ident]["result"]
            if (
                data.get("scope") != task["scope"]
                or data.get("seller_id") != task["seller_id"]
                or data.get("metric") != "orders"
            ):
                raise ValueError("表现证据对象、范围或指标不一致。")
            if data.get("available"):
                kinds[data["kind"]] = data
        profile = kinds.get("seller_profile")
        peers = kinds.get("seller_peers")
        if profile and any(
            not profile[key]["passed"] or profile[key]["sum"] != profile["summary"]["orders"]
            for key in ["categories", "products"]
        ):
            raise ValueError("商家构成未对账。")
        if peers and peers.get("comparison_seller_id", "") != task.get("comparison_seller_id", ""):
            raise ValueError("对照商家与任务不一致。")
        if profile and peers:
            if profile.get("accounting") != peers.get("accounting"):
                raise ValueError("画像与对照的订单口径不一致。")
            own = next((row for row in peers.get("rows", []) if row["seller_id"] == task["seller_id"]), None)
            if peers.get("peer_count") and not own:
                raise ValueError("对照结果缺少目标商家的可核对数值。")
            if own and own["orders"] != profile["summary"]["orders"]:
                raise ValueError("画像与对照的目标订单口径不一致。")
        unavailable = [
            name
            for name in ["seller_profile", "seller_peers"]
            if name not in kinds or name == "seller_peers" and not kinds[name].get("peer_count")
        ]
        return {
            "artifact_ids": refs,
            "task_type": "performance",
            "seller_id": task["seller_id"],
            "checks": ["identity", "scope", "available_numeric_accounting"],
            "unavailable_methods": unavailable,
        }
    covered = set()
    for ident in refs:
        data = artifacts[ident]["result"]
        if (
            data.get("kind") == "change_contributions"
            and data.get("available")
            and not data.get("reconciliation", {}).get("passed")
        ):
            raise ValueError("贡献数值尚未对账。")
        if (
            data.get("kind") == "change_contributions"
            and data.get("available")
            and data.get("reconciliation", {}).get("passed")
        ):
            if data.get("metric") != task["metric"]:
                raise ValueError("交付指标与任务不一致。")
            covered.add(data["dimension"])
    missing = set(task["dimensions"]) - covered
    return {"artifact_ids": refs, "covered_dimensions": sorted(covered), "uncovered_dimensions": sorted(missing)}
