"""An optional, temporary loopback UI. Only the CLI selects the workspace and Kit interpreter."""

from __future__ import annotations
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
import secrets
import threading
import time

from .workbench import catalog, child, execute, plan, source_entry, terminal_command
from .pages import asset, page_template


def _number(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("Expected a finite number")
    return value


def _latest(out, since):
    try:
        logs = out / "logs"
        if not logs.is_dir():
            return None
        last = max(
            (p for p in logs.glob("*/events.jsonl") if p.stat().st_mtime >= since),
            key=lambda p: p.stat().st_mtime,
            default=None,
        )
        if last is None:
            return None
        with last.open("rb") as f:
            f.seek(max(0, last.stat().st_size - 4096))
            lines = f.read().splitlines()
        e = json.loads(lines[-1])
        return {
            key: e[key]
            for key in (
                "stage",
                "elapsed",
                "completed",
                "total",
                "sample",
                "camera_ids",
            )
            if key in e
        }
    except (IndexError, OSError, ValueError):
        return None


def _retry_out(root, request):
    """Offer a new destination only when a failed run left a directory behind."""
    name = request.get("out")
    if name and request["operation"] in ("collect", "doctor"):
        try:
            from .runtime import preflight_only

            folder = child(root, name)
            if folder.exists() and not preflight_only(folder):
                for n in range(2, 100):
                    new = f"{name[:77]}-{n:02d}"
                    if not child(root, new).exists():
                        return new
        except (ValueError, OSError, RuntimeError):
            pass
    return None


class Workbench:
    def __init__(self, root, runtime=None):
        self.root = Path(root).resolve()
        self.root.mkdir(exist_ok=True, parents=True)
        self.runtime = runtime or {}
        self.lock = threading.Lock()
        self.job = dict(state="idle")
        self.thread = None
        self.closing = False
        self._reports = {}
        self._monitor = None

    def open_monitor(self):
        """Start one independent window. No recipe or browser input selects the program."""
        import subprocess
        import sys

        with self.lock:
            if self.closing:
                raise RuntimeError("工作台已关闭")
            if self._monitor is not None and self._monitor.poll() is None:
                return dict(started=False)
            # Resolve the module from the installation serving this page. Skip
            # the workspace, PYTHONPATH and site startup hooks. Tk uses stdlib.
            windows = sys.platform == "win32"
            self._monitor = process = subprocess.Popen(
                [sys.executable, "-E", "-S", "-B", "-m", "sim2hand.micrave"],
                cwd=Path(__file__).resolve().parents[1],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if windows else 0,
                start_new_session=not windows,
            )
        # Keep the job lock available while Tk checks for a desktop.
        try:
            code = process.wait(timeout=1.25)
        except subprocess.TimeoutExpired:
            return dict(started=True)
        if code:
            raise RuntimeError(
                "无法打开桌面窗口，请检查 Tk 或在终端运行 micrave --once。"
            )
        return dict(started=True)

    def _report_path(self, key):
        if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{32}", key):
            raise ValueError("Invalid report")
        path = self.root / ".s2h-reports" / (key + ".html")
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError("Invalid report path")
        return path

    def register_report(self, key):
        """Only serve reports produced in this session, with their original content."""
        path = self._report_path(key)
        digest = sha256()
        length = 0
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024**2), b""):
                digest.update(block)
                length += len(block)
        with self.lock:
            self._reports[key] = (length, digest.digest())
        return key

    def read_report(self, key):
        with self.lock:
            record = self._reports.get(key)
        if record is None:
            return None
        length, digest = record
        try:
            with self._report_path(key).open("rb") as stream:
                data = stream.read(length + 1)
            if len(data) == length and sha256(data).digest() == digest:
                return data
        except (OSError, RuntimeError, ValueError):
            pass
        return None

    def status(self):
        with self.lock:
            info = dict(self.job)
        if info["state"] == "running":
            info["elapsed"] = time.time() - info["started"]
            if info["out"]:
                info["worker"] = _latest(self.root / info["out"], info["started"])
        return info

    def start(self, request):
        data = plan(request, self.root, runtime=self.runtime)["recipe"]
        with self.lock:
            if self.closing or self.job["state"] == "running":
                raise RuntimeError("当前任务仍在运行，请等待写入完成")
            self.job = dict(
                state="running",
                stage="准备工作区",
                started=time.time(),
                out=data.get("out"),
                recipe=data,
            )
            self.thread = threading.Thread(
                target=self._run, args=(data,), name="s2h-local-job", daemon=False
            )
            self.thread.start()
        return self.status()

    def _run(self, request):
        def update(stage):
            with self.lock:
                self.job["stage"] = stage

        try:
            result = execute(request, self.root, runtime=self.runtime, progress=update)
            for field in ("report", "playback", "path_view"):
                if result.get(field):
                    self.register_report(result[field])
        except Exception as exc:
            from .report import invalid_report

            source = request.get("source", request.get("out", "job"))
            export_check = bool(request.get("export_check"))
            note = None
            token = None
            if request["operation"] == "inspect":
                reports = self.root / ".s2h-reports"
                try:
                    if not reports.is_symlink() and reports.resolve() == reports:
                        reports.mkdir(exist_ok=True)
                        key = secrets.token_hex(16)
                        note = invalid_report(
                            source_entry(self.root, source),
                            exc,
                            reports / (key + ".html"),
                            reports / (key + ".json"),
                            export_check=export_check,
                        )
                        token = self.register_report(key)
                except (ValueError, OSError, RuntimeError):
                    pass
            if note is None:
                note = invalid_report(
                    self.root / source, exc, export_check=export_check
                )
            retry_out = _retry_out(self.root, request)
            with self.lock:
                self.job.update(
                    state="failed",
                    reason=f"{type(exc).__name__} · {exc}",
                    advice=note["next"],
                    report=token,
                    retry_out=retry_out,
                )
        else:
            with self.lock:
                self.job.update(state="complete", result=result)


def serve(root, *, port=0, runtime=None):
    state = Workbench(root, runtime)
    token = secrets.token_urlsafe(32)
    page = page_template("studio")
    # Only the installed path viewer can export a comparison CSV. Its one
    # variable region is inert JSON, with every literal '<' escaped by path_page.
    before, marker, after = page_template("motion").encode().partition(b"__TRACE__")

    def path_viewer(content):
        end = len(content) - len(after)
        return (
            marker
            and end > len(before)
            and content.startswith(before)
            and content.endswith(after)
            and content.find(b"<", len(before), end) == -1
        )

    logic = asset("studio.js").replace(
        "/* TOOLBOX */", asset("toolbox.js") + "\n" + asset("tool-plan.js")
    )
    page = (
        page.replace("__STUDIO_LOGIC__", logic)
        .replace("__S2H_TOKEN__", token)
        .encode("utf-8")
    )

    class Handler(BaseHTTPRequestHandler):
        timeout = 15

        def log_message(self, *args):
            pass

        def _send(self, code, content, mime="application/json"):
            try:
                self._respond(code, content, mime)
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                # Navigating away cancels in-flight previews. The job keeps running.
                self.close_connection = True

        def _respond(self, code, content, mime):
            if mime == "application/json":
                content = json.dumps(
                    content, ensure_ascii=False, allow_nan=False
                ).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            policy = (
                "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                "img-src data:; base-uri 'none'; form-action 'none'; "
            )
            if self.path.startswith("/report/"):
                policy += "sandbox allow-scripts"
                if code == 200 and mime == "text/html" and path_viewer(content):
                    policy += " allow-downloads"
                policy += "; frame-ancestors 'self'; connect-src 'none'"
            else:
                policy += "connect-src 'self'; frame-src 'self'; frame-ancestors 'none'"
            self.send_header("Content-Security-Policy", policy)
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            if self.headers.get_all("Host") != [host]:
                return self._send(403, dict(error="Loopback only"))
            if self.path == "/":
                return self._send(200, page, "text/html")
            if self.path == "/favicon.ico":
                return self._send(204, b"", "image/x-icon")
            match = re.fullmatch("/report/([0-9a-f]{32})", self.path)
            if match:
                content = state.read_report(match[1])
                if content is not None:
                    return self._send(200, content, "text/html")
            return self._send(404, dict(error="Unknown local page"))

        def do_POST(self):
            if (
                self.headers.get_all("Host") != [host]
                or self.headers.get_all("Origin") != ["http://" + host]
                or not secrets.compare_digest(
                    self.headers.get("X-S2H-Key", "").encode(), token.encode()
                )
                or self.headers.get_content_type() != "application/json"
            ):
                return self._send(403, dict(error="请从本地 Sim2Hand 页面发起操作"))
            try:
                sizes = self.headers.get_all("Content-Length", [])
                if (
                    "Transfer-Encoding" in self.headers
                    or len(sizes) != 1
                    or not re.fullmatch("[0-9]+", sizes[0])
                ):
                    raise ValueError("Invalid request length")
                length = int(sizes[0])
                if length < 2 or length > 32768:
                    return self._send(
                        413, dict(error="配置大小应在 2 字节至 32 KiB 之间")
                    )
                body = self.rfile.read(length)
                if len(body) != length:
                    raise ValueError("Incomplete request")
                data = json.loads(
                    body.decode("utf-8"), parse_float=_number, parse_constant=_number
                )
                if not isinstance(data, dict):
                    raise ValueError("Expected a JSON object")
                if self.path == "/api/list":
                    result = dict(
                        root=str(state.root),
                        folder=state.root.name,
                        items=catalog(state.root, state.runtime),
                        budget=dict(
                            reserve_mib=state.runtime.get("reserve", 1200),
                            disk_mib=state.runtime.get("disk", 1024),
                        ),
                    )
                    from importlib.util import find_spec

                    result["mujoco"] = find_spec("mujoco") is not None
                    from .examples import catalog as examples
                    from .presets import setups

                    result["setups"] = setups()

                    result["task_views"] = {
                        task: info["cameras"] for task, info in examples().items()
                    }
                    for key in ("model", "stage"):
                        if state.runtime.get(key):
                            file = state.runtime[key]
                            result[key] = dict(
                                name=Path(file["path"]).name, sha256=file["sha256"]
                            )
                            if key == "model":
                                result[key]["inputs"] = file["inputs"]
                    if state.runtime.get("binding"):
                        binding = state.runtime["binding"]
                        result["binding"] = dict(
                            name=Path(binding["host"]).name,
                            sha256=binding["host_sha256"],
                        )
                elif self.path == "/api/diagnosis":
                    from .diagnosis import open_report

                    source = child(state.root, data["source"])
                    result = dict(report=state.register_report(open_report(source)))
                elif self.path == "/api/framing":
                    from .workbench import framing

                    result = framing(data, state.root, runtime=state.runtime)
                elif self.path == "/api/plan":
                    result = plan(data, state.root, runtime=state.runtime)
                    result.update(terminal_command(result, state.root, state.runtime))
                elif self.path == "/api/run":
                    result = state.start(data)
                elif self.path == "/api/status":
                    result = state.status()
                elif self.path == "/api/micrave":
                    if data:
                        raise ValueError("Micrave takes no Studio parameters")
                    result = state.open_monitor()
                elif self.path == "/api/close":
                    with state.lock:
                        if state.job["state"] == "running":
                            raise RuntimeError("采集或写盘仍在进行，完成后再退出")
                        state.closing = True
                    result = {"closed": True}
                    threading.Thread(target=self.server.shutdown, daemon=True).start()
                else:
                    return self._send(404, dict(error="Unknown operation"))
                self._send(200, result)
            except (
                ValueError,
                TypeError,
                KeyError,
                OSError,
                RuntimeError,
                AttributeError,
                OverflowError,
            ) as exc:
                self._send(400, dict(error=str(exc)))

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    host = "127.0.0.1:" + str(server.server_address[1])
    return server, "http://" + host + "/", state


def open_ui(root, *, port=0, auto_open=True, runtime=None):
    server, url, state = serve(root, port=port, runtime=runtime)
    print("Sim2Hand", url, "· 工作区", state.root, "· 退出可使用 Ctrl+C", flush=True)
    try:
        if auto_open:
            import webbrowser

            webbrowser.open(url)
        server.serve_forever()
    except KeyboardInterrupt:
        print("正在安全关闭本地界面，等待当前写入完成。", flush=True)
    finally:
        state.closing = True
        server.server_close()
        if state.thread:
            state.thread.join()
