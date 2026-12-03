# Release maintenance
- Python 3.10, four spaces, 120 columns; keep comments focused on business definitions and non-obvious behavior.
- Native Web is the only UI. Do not reintroduce Streamlit or historical adapters.
- Keep HTTP, Agent orchestration, MCP tools and data computation separate.
- Default checks are offline: no real model requests, no user state or Redis access.
- Never include keys, personal budgets, data, conversations, usage or generated reports in source control.
- Run scripts/check_project.py for release refactors; docs/ contains the current architecture and development guide.
