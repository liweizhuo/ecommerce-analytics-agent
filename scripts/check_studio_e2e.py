"""真实数据/MCP/HTTP/浏览器验收；模型只使用离线决策替身，不消耗 Token。

覆盖十个模块四十专题、筛选应用、排名后的群体追问、对应回答的依据与会话恢复。
这证明链路与数据执行可用，不冒充真实模型的完整语义验收。
"""

import argparse
import asyncio
import json
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from conversation_store import ConversationStore
from llm_runtime import Settings, UsageStore, read_policy
from playwright.async_api import async_playwright
from studio_backend import StudioService
from studio_server import create_server
from unified_agent import run


class OfflineDecisions:
    """只替代模型选择，不替代数据、MCP、会话或 HTTP。每次验证工具确实已向模型开放。"""

    def __init__(self):
        self.calls = 0
        self.lock = threading.Lock()

    def call(self, messages, job, phase, tools=None, **kwargs):
        with self.lock:
            self.calls += 1
        context = json.loads(messages[1]["content"])
        available = {tool["function"]["name"] for tool in tools or []}
        if available == {"plan_analysis"}:
            name = "plan_analysis"
            arguments = {"kind": "performance", "target_ref": "all", "reason": "继承上轮真实商家集合并继续调查。"}
        elif context.get("observations"):
            data = next(iter(context["observations"].values()))
            if data.get("intent") == "ranking":
                answer = (
                    "订单最多的商家如下（单商家订单口径）：\n\n| 商家 | 订单数 |\n|---|---:|\n"
                    + "\n".join("| " + row["group"] + " | " + str(row["orders"]) + " |" for row in data["rows"])
                    + "\n[T1]"
                )
            else:
                first = data["rows"][0]
                answer = (
                    "继续分析上轮这些商家。第一家有 "
                    + str(first["orders"])
                    + " 单，观察买家 "
                    + str(first["buyers"])
                    + " 人。\n\n买家覆盖、购买频次、活跃月份与成交商品覆盖可以作为比较线索，不能直接证明营销因果。[T1]"
                )
            return {"choices": [{"message": {"content": answer}}]}
        elif (context.get("analysis_plan") or {}).get("target_seller_ids"):
            name = "seller_group_profile"
            arguments = {"seller_ids": context["analysis_plan"]["target_seller_ids"]}
        else:
            name = "analyze_data"
            arguments = {"kind": "ranking", "group": "seller", "metric": "orders", "limit": 5}
        assert name in available, (name, available)
        return {
            "choices": [{"message": {"tool_calls": [{"function": {"name": name, "arguments": json.dumps(arguments)}}]}}]
        }


async def check_browser(base, report_dir):
    errors = []
    visited = []
    topic_count = 0
    ratio_checked = False
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(channel="msedge", headless=True)
        page = await browser.new_page(viewport={"width": 1440, "height": 1000})
        page.on("pageerror", lambda error: errors.append(str(error)))
        ask_requests = []
        page.on(
            "request",
            lambda request: (
                ask_requests.append(request.url)
                if request.method == "POST" and request.url.endswith("/api/ask")
                else None
            ),
        )
        await page.goto(base)
        await page.wait_for_function("typeof meta !== 'undefined' && !!meta && !!activeScope")
        await page.get_by_role("heading", name="从一个经营问题开始").wait_for()
        await page.screenshot(path=str(report_dir / "welcome.png"), full_page=True)
        modules = await page.evaluate("meta.modules")
        await page.locator("#businessNav").click()
        for module in modules:
            await page.locator("#businessTopics button").filter(has_text=module).click()
            await page.locator("#moduleOverviewTab").wait_for(timeout=90000)
            await page.wait_for_function("document.querySelectorAll('.overviewMetrics .card').length===4")
            # Plotly loads on demand; metrics can be ready before the chart bundle arrives.
            await page.locator(".overviewCharts .js-plotly-plot").first.wait_for(timeout=30000)
            assert await page.locator(".overviewCharts .js-plotly-plot").count() > 0
            visited.append(module)
            for index in range(1, 5):
                await page.locator("#sectionTabs button").nth(index).click()
                await page.locator("#sectionContent h3").first.wait_for()
                topic_count += 1
                if not ratio_checked:
                    ratio_checked = await page.evaluate("""() => {
                        const part=sections.find(p=>p.title===window.selectedDashboardTopic);
                        return !!part && Object.keys(part.column_formats||{}).length>0 && document.querySelector('#sectionContent').textContent.includes('%');
                    }""")
            await page.locator("#moduleOverviewTab").click()
            assert await page.locator(".overviewMetrics .card").count() == 4
        assert topic_count == 40 and ratio_checked
        # Invalid dates do not mutate applied scope or trigger an analysis/data request.
        old_scope = await page.evaluate("({...activeScope})")
        date_fields = page.locator("#businessFilters .dateText")
        await date_fields.nth(0).fill("2017-04-01")
        await date_fields.nth(1).fill("2017-03-31")
        await page.get_by_role("button", name="应用筛选", exact=True).click()
        assert await page.evaluate("({...activeScope})") == old_scope
        await date_fields.nth(0).fill(old_scope["start"])
        await date_fields.nth(1).fill(old_scope["end"])
        await date_fields.nth(1).press("Tab")
        await page.locator("#businessFilters .studioSelect").first.click()
        await page.locator(".selectMenu input").fill("母婴")
        await page.get_by_role("option", name="母婴用品", exact=True).click()
        assert await page.evaluate("activeScope.category") == old_scope["category"]
        await page.get_by_role("button", name="应用筛选", exact=True).click()
        await page.wait_for_function("window.modulePayload?.scope.category==='baby'")
        assert await page.locator(".editableDate .editableDate").count() == 0
        await page.screenshot(path=str(report_dir / "business.png"), full_page=True)
        # Restore full scope for an independent known ranking, then exercise the real conversation protocol.
        await page.evaluate("activeScope={...meta.scope}; startAnalysis()")
        await page.locator("#question").fill("哪些商家的订单最多？")
        await page.locator(".send").click()
        await page.locator("#messages .assistant table").wait_for(timeout=90000)
        assert "1823" in (await page.locator("#messages").inner_text()).replace(",", "")
        first_thread = await page.evaluate("activeThread")
        await page.locator("#question").fill("分析一下这些商家为什么订单多")
        await page.locator(".send").click()
        await page.wait_for_function("chatState?.history.length===2 && !busy", timeout=90000)
        assert await page.evaluate("activeThread") == first_thread
        # Reload is a read-only restore, including a pending marker for a request
        # whose completed response was already saved. It must not send /api/ask.
        count_before_reload = len(ask_requests)
        await page.evaluate("""() => {
            const turn=chatState.history[chatState.history.length-1];
            saveSession('pending.main',{signature:'completed',payload:{thread_id:activeThread,request_id:turn.request_id,question:turn.question,scope:chatState.scope}});
        }""")
        await page.reload()
        await page.wait_for_function("chatState?.history.length===2 && !!activeThread")
        assert await page.evaluate("activeThread") == first_thread
        assert len(ask_requests) == count_before_reload
        assert await page.evaluate("readSession('pending.main')") is None
        last = await page.locator("#messages .assistant").last.inner_text()
        assert "观察买家" in last and "需要澄清" not in last and "用户说" not in last
        ids = await page.evaluate("chatState.history[1].evidence.T1.rows.map(row=>row.seller_id)")
        ranked = await page.evaluate("chatState.history[0].evidence.T1.rows.map(row=>row.group)")
        assert ids == ranked and len(ids) == 5
        await page.get_by_role("button", name="查看数据依据 ↗", exact=True).last.click()
        await page.locator("#evidence .evcard").first.wait_for()
        assert "商家群体经营对比" in await page.locator("#evidence").inner_text()
        await page.screenshot(path=str(report_dir / "group_evidence.png"), full_page=True)
        await page.locator("#messages .assistant").first.locator(".cite").first.click()
        await page.wait_for_function("document.querySelector('#evidence').textContent.includes('排名与样本量')")
        await page.locator("#assistantChildren .new").click()
        await page.get_by_role("heading", name="从一个经营问题开始").wait_for()
        await page.locator("#assistantChildren .history").first.click()
        await page.wait_for_function("chatState?.history.length===2")
        assert await page.evaluate("activeThread") == first_thread
        # The same saved floating thread must be recoverable in the full assistant.
        await page.locator("#businessNav").click()
        await page.locator("#moduleOverviewTab").wait_for(timeout=90000)
        await page.locator("#floatingLauncher").click()
        assert await page.locator("#floatingPanel").is_visible()
        await page.locator("#floatingQuestion").fill("哪些商家的订单最多？")
        await page.locator("#floatingSend").click()
        await page.wait_for_function("!!floatThread && !floatBusy", timeout=90000)
        floating_thread = await page.evaluate("floatThread")
        assert floating_thread != first_thread
        await page.locator("#floatingFull").click()
        await page.wait_for_function("currentMode==='assistant' && activeThread===floatThread")
        assert await page.evaluate("chatState.dashboard_context.module===activeModule")
        await page.locator("#businessNav").click()
        await page.locator("#moduleOverviewTab").wait_for(timeout=90000)
        await page.locator("#floatingMinimize").click()
        assert await page.locator("#floatingLauncher").is_visible()
        assert not errors, errors
        await browser.close()
    return {
        "passed": True,
        "modules": visited,
        "topics": topic_count,
        "same_thread_followup": True,
        "page_reload_restores_thread": True,
        "reload_does_not_submit_model_request": True,
        "floating_conversation_isolated": True,
        "floating_full_continuation": True,
        "group_ids_match": True,
        "evidence_matches_answer": True,
        "invalid_date_preserves_scope": True,
        "ratio_display_checked": ratio_checked,
        "javascript_errors": errors,
        "external_model_requests": 0,
        "real_http": True,
        "real_mcp": True,
        "real_data": True,
        "model": "offline scripted decisions",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=ROOT / "evaluation/checks/browser")
    args = parser.parse_args()
    report_dir = args.report_dir
    report_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="studio-e2e-", dir=ROOT / ".cache") as directory:
        folder = Path(directory)
        usage = UsageStore(folder / "usage.sqlite")
        model = OfflineDecisions()

        async def injected(question, state):
            return await run(
                question,
                state,
                settings=Settings("offline", "https://offline.invalid", "offline-decisions"),
                store=usage,
                client=model,
            )

        service = StudioService(
            store=ConversationStore(folder / "history.sqlite"),
            agent=injected,
            usage_reader=lambda: {"used": 0, "limit": read_policy()["daily_token_budget"], "reserved": 0},
        )
        server = create_server(port=0, service=service)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            report = asyncio.run(check_browser("http://127.0.0.1:" + str(server.server_port), report_dir))
            report["simulated_model_decisions"] = model.calls
            assert usage.snapshot()["requests"] == 0
            (report_dir / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps(report, ensure_ascii=False))
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=5)


if __name__ == "__main__":
    main()
