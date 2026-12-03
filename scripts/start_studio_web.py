"""原生 Studio 启动入口；业务和 HTTP 实现分别见 studio_backend/studio_server。"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from studio_server import main

if __name__ == "__main__":
    main()
