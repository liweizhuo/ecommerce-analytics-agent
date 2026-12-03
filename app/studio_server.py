"""本地 HTTP 传输层：静态资源、JSON 路由与输入错误映射。

业务计算和会话写入由 StudioService 负责。create_server() 支持临时端口与依赖注入，
浏览器验收可运行同一服务实现而不访问用户会话库或真实模型。
"""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse, urlsplit

from studio_backend import ResourceNotFound, StudioService, dashboard_data, metadata

ROOT = Path(__file__).resolve().parents[1]
STATIC_FILES = {"/": "index.html", "/assets/studio.js": "studio.js", "/assets/studio.css": "studio.css"}


class StudioHandler(BaseHTTPRequestHandler):
    def send_content(self, raw, content_type, status=200, cache="no-store"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        try:
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError):
            # Navigation may close a local browser request after a calculation has already finished.
            return

    def reply(self, value, status=200):
        raw = json.dumps(value, ensure_ascii=False, allow_nan=False, default=str).encode("utf-8")
        self.send_content(raw, "application/json; charset=utf-8", status)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if path in STATIC_FILES:
                file = self.server.static_dir / STATIC_FILES[path]
                content_type = {".html": "text/html", ".js": "text/javascript", ".css": "text/css"}[file.suffix]
                return self.send_content(file.read_bytes(), content_type + "; charset=utf-8")
            if path == "/assets/plotly.js":
                from plotly.offline import get_plotlyjs

                return self.send_content(
                    get_plotlyjs().encode("utf-8"), "text/javascript; charset=utf-8", cache="public, max-age=86400"
                )
            if path == "/favicon.ico":
                return self.send_content(b"", "image/x-icon", 204)
            if path == "/health":
                from unified_agent import VERSION

                return self.reply({"status": "ok", "service": "olist-studio", "runtime_version": VERSION})
            if path == "/api/meta":
                return self.reply(metadata())
            if path == "/api/usage":
                return self.reply(self.server.service.usage_reader())
            if path == "/api/threads":
                return self.reply(self.server.service.store.list())
            if path.startswith("/api/thread/"):
                return self.reply({"state": self.server.service.thread(path.rsplit("/", 1)[-1])})
            query = parse_qs(parsed.query)
            if path == "/api/evidence":
                return self.reply(self.server.service.evidence(query["thread"][0], int(query["index"][0])))
            if path == "/api/data":
                return self.reply(dashboard_data(json.loads(query["scope"][0]), query.get("module", ["经营总览"])[0]))
            return self.reply({"error": "Not found"}, 404)
        except ResourceNotFound as exc:
            self.reply({"error": str(exc)}, 404)
        except (ValueError, TypeError, KeyError) as exc:
            self.reply({"error": str(exc)}, 400)

    def do_POST(self):
        if self.path != "/api/ask":
            return self.reply({"error": "Not found"}, 404)
        origin = self.headers.get("Origin")
        if origin:
            try:
                parsed = urlsplit(origin)
                origin_port = parsed.port
            except ValueError:
                return self.reply({"error": "Origin denied"}, 403)
            if (
                parsed.scheme != "http"
                or parsed.hostname not in {"127.0.0.1", "localhost"}
                or origin_port != self.server.server_port
            ):
                return self.reply({"error": "Origin denied"}, 403)
        try:
            if "application/json" not in self.headers.get("Content-Type", ""):
                raise ValueError("需要JSON请求")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length < 16000:
                raise ValueError("请求过长或为空")
            payload = json.loads(self.rfile.read(length))
            self.reply(self.server.service.ask(payload))
        except ResourceNotFound as exc:
            self.reply({"error": str(exc)}, 404)
        except (ValueError, TypeError, KeyError) as exc:
            self.reply({"error": str(exc)}, 400)


def create_server(host="127.0.0.1", port=8501, *, service=None, static_dir=None):
    """只在显式创建时绑定端口；导入模块不会启动服务或读取用户会话。"""
    server = ThreadingHTTPServer((host, port), StudioHandler)
    server.service = service if service is not None else StudioService()
    server.static_dir = Path(static_dir) if static_dir is not None else ROOT / "app/studio_web"
    return server


def main():
    server = create_server()
    try:
        server.serve_forever()
    finally:
        server.server_close()
