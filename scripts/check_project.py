"""项目默认离线质量入口：格式/静态检查、完整测试、源数据对账、隔离浏览器链路。

不会执行任何在线模型实验，不重建数据库，不修改日额或项目额度。
每步保留独立日志，任一步失败立即退出；不会把部分通过记录成整体通过。
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = Path(os.environ.get("OLIST_CHECK_REPORT_DIR", ROOT / "evaluation/checks"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="仅格式、静态与编译检查")
    parser.add_argument("--skip-browser", action="store_true", help="无浏览器环境时跳过浏览器验收，报告会明确标记")
    args = parser.parse_args()
    REPORT.mkdir(parents=True, exist_ok=True)
    node = shutil.which("node")
    if not node or not (ROOT / "node_modules/prettier/bin/prettier.cjs").exists():
        raise SystemExit("缺少前端检查工具；在项目根目录运行 npm ci。")
    commands = [
        ("python_lint", [sys.executable, "-m", "ruff", "check", "app", "scripts", "tests"]),
        ("python_format", [sys.executable, "-m", "ruff", "format", "--check", "app", "scripts", "tests"]),
        ("python_compile", [sys.executable, "-m", "compileall", "-q", "app", "scripts", "tests"]),
        (
            "frontend_format",
            [node, "node_modules/prettier/bin/prettier.cjs", "--check", "app/studio_web", "scripts/check_frontend.mjs"],
        ),
        ("frontend_structure", [node, "scripts/check_frontend.mjs"]),
        ("powershell_syntax", ["powershell", "-NoProfile", "-File", "scripts/check_powershell.ps1"]),
    ]
    report = {
        "passed": False,
        "mode": "quick" if args.quick else "full-offline",
        "browser_skipped": args.skip_browser or args.quick,
        "external_model_requests": 0,
        "checks": [],
    }
    with tempfile.TemporaryDirectory(prefix="quality-", dir=ROOT / ".cache") as temp:
        if not args.quick:
            commands += [
                (
                    "pytest",
                    [
                        sys.executable,
                        "-X",
                        "utf8",
                        "-m",
                        "pytest",
                        "-q",
                        "--basetemp=" + str(Path(temp) / "pytest"),
                        "--junitxml=" + str(REPORT / "final_tests.xml"),
                    ],
                ),
                ("raw_data_reconciliation", [sys.executable, "-X", "utf8", "tests/verify_pipeline.py"]),
            ]
            if not args.skip_browser:
                commands.append(
                    (
                        "browser_e2e",
                        [
                            sys.executable,
                            "-X",
                            "utf8",
                            "scripts/check_studio_e2e.py",
                            "--report-dir",
                            str(REPORT / "browser"),
                        ],
                    )
                )
        for name, command in commands:
            started = time.monotonic()
            log = REPORT / (name + ".log")
            print("Checking " + name + "...", flush=True)
            with log.open("w", encoding="utf-8") as output:
                result = subprocess.run(
                    command,
                    cwd=ROOT,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    encoding="utf-8",
                    check=False,
                    env=dict(os.environ, OLIST_PIPELINE_REPORT_PATH=str(REPORT / "raw_data_results.json")),
                )
            record = {
                "name": name,
                "returncode": result.returncode,
                "seconds": round(time.monotonic() - started, 2),
                "log": str(log.relative_to(ROOT)),
            }
            report["checks"].append(record)
            (REPORT / "final_checks.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            if result.returncode:
                print(log.read_text(encoding="utf-8"), flush=True)
                raise SystemExit("检查失败：" + name + "；详见 " + str(log))
        report["passed"] = True
        (REPORT / "final_checks.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
