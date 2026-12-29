"""Check the embedded UI using the installed package, with no browser or simulator."""

import base64
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET

import pytest

from sim2hand.pages import asset, brand_svg, favicon, page_template

DOCS = Path(__file__).resolve().parents[1] / "docs"


class Labels(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ignore = False
        self.keys = set()

    def handle_starttag(self, tag, attrs):
        self.ignore = tag in {"style", "script"}
        for key, value in attrs:
            if key in {"aria-label", "alt", "title", "placeholder"} and value:
                self.handle_data(value)

    def handle_endtag(self, tag):
        self.ignore = False

    def handle_data(self, text):
        if not self.ignore and re.search(r"[\u4e00-\u9fff]", text):
            self.keys.add(" ".join(text.split()))


@pytest.mark.parametrize(
    "name",
    [
        "studio",
        "showcase",
        "report",
        "diagnosis",
        "results",
        "failure",
        "snapshot",
        "motion",
        "contacts",
        "clips",
    ],
)
def test_local_page(name):
    html = page_template(name)
    assert html.count(brand_svg()) == html.count(favicon()) == 1
    assert not re.search(
        r"__(?:BRAND|FAVICON|PANDA_[A-Z]+|ICON_[a-z]+|STYLE|LOCALE|PLAYER)__", html
    )
    labels = Labels()
    labels.feed(html)
    messages = json.loads(asset(name + ".en.json"))
    assert not labels.keys - messages.keys()
    if name in {"studio", "report"}:
        # Dynamic labels such as camera provenance never appear in static HTML.
        if name == "studio":
            html += asset("studio.js")
            html += asset("toolbox.js") + asset("tool-plan.js")
            messages = json.loads(asset("failure.en.json")) | messages
        keys = {
            json.loads(key)
            for key in re.findall(r'\btr\(("(?:[^"\\]|\\.)*")\)', html)
            if re.search(r"[\u4e00-\u9fff]", key)
        }
        counts = re.findall(r'\bcountLabel\([^,\n]+, ("[^"]+")\)', html)
        assert counts
        keys.update(prefix + json.loads(key) for key in counts for prefix in ("", "1"))
        assert not keys - messages.keys()


def test_studio_has_localized_camera_recommendations():
    from sim2hand.diagnosis import ADVICE
    from sim2hand.pages import asset

    translations = json.loads(asset("studio.en.json"))
    assert set(ADVICE.values()) <= set(translations.values())


def test_public_artwork_matches_installed_pages():
    media = DOCS / "media"
    assert (media / "mark.svg").read_text(encoding="utf8") == asset("mark.svg")
    for name, ink in (("logo.svg", "#12151a"), ("logo-dark.svg", "#f6f7fa")):
        logo = (media / name).read_text(encoding="utf8")
        assert logo.strip() == brand_svg(ink)
        root = ET.fromstring(logo)
        assert root.attrib["aria-label"] == "Sim2Hand"
        assert all(el.tag.split("}")[-1] in {"svg", "g", "path"} for el in root.iter())
    data = favicon().split("base64,", 1)[1].split('"', 1)[0]
    assert (
        ET.fromstring(base64.b64decode(data, validate=True)).attrib["viewBox"]
        == "0 0 64 64"
    )
    gallery = (DOCS / "demo.html").read_text(encoding="utf8")
    assert brand_svg() in gallery and favicon() in gallery
    assert gallery.count("__EPISODE__") == 1


@pytest.mark.parametrize(
    "error, hint",
    [
        ("Insufficient preview frames for 'image'", "Kit 视口"),
        ("Missing viewport frame", "Kit 视口"),
        ("GPU busy. No worker launched.", "nvidia-smi"),
        ("GPU not observable", "nvidia-smi"),
        ("Budget stop before launch", "磁盘空间"),
        ("Pass --isaac-python", "S2H_ISAAC_PYTHON"),
        ("Native Kit crash at sample", "events.jsonl"),
        ("Missing file", "文件"),
    ],
)
def test_failure_page(tmp_path, error, hint):
    from sim2hand.report import invalid_report

    payload = "</script><img src=x onerror=alert(1)> &"
    html = tmp_path / "failure.html"
    json_file = tmp_path / "failure.json"
    result = invalid_report(
        "example.h5", RuntimeError(error + payload), html, json_file
    )
    page = html.read_text(encoding="utf8")
    assert result == json.loads(json_file.read_text(encoding="utf8"))
    assert hint in result["next"] and payload in result["errors"][0]
    assert payload not in page and "__SCRIPT_HASH__" not in page
    translated = json.loads(asset("failure.en.json"))[result["next"]]
    assert translated in page and translated in page_template("studio")


def test_failed_run_retry_preserves_existing_outputs(tmp_path, monkeypatch):
    from sim2hand import ui

    def interrupted(recipe, root, **kwargs):
        (root / recipe["out"]).mkdir()
        raise RuntimeError("GPU busy")

    monkeypatch.setattr(ui, "execute", interrupted)
    (tmp_path / "采集-02").mkdir()
    state = ui.Workbench(tmp_path)
    recipe = dict(schema="s2h.recipe.v1", operation="collect", out="采集")
    state.start(recipe)
    state.thread.join(timeout=5)
    status = state.status()
    assert status["state"] == "failed" and "nvidia-smi" in status["advice"]
    assert status["retry_out"] == "采集-03"
    assert (tmp_path / "采集").is_dir() and not (tmp_path / "采集-03").exists()
    assert ui._retry_out(tmp_path, dict(operation="render", out="采集")) is None
    assert ui._retry_out(tmp_path, dict(operation="doctor", out="missing")) is None


def test_studio_session_reports_and_request_validation(tmp_path, monkeypatch):
    from http.client import HTTPConnection
    from threading import Thread
    from sim2hand.ui import serve

    server, url, state = serve(tmp_path)
    thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
    thread.start()

    def request(path, body=None, **headers):
        conn = HTTPConnection(*server.server_address, timeout=5)
        try:
            conn.request("GET" if body is None else "POST", path, body, headers)
            response = conn.getresponse()
            return (
                response.status,
                response.read(),
                response.getheader("Content-Security-Policy"),
            )
        finally:
            conn.close()

    try:
        status, page, policy = request("/")
        assert status == 200 and "frame-ancestors 'none'" in policy
        key = re.search(rb'"X-S2H-Key":\s*"([^"]+)"', page)[1].decode()
        headers = {
            "Origin": url.rstrip("/"),
            "Content-Type": "application/json",
            "X-S2H-Key": key,
        }
        assert request("/api/status", "{}")[0] == 403
        assert request("/api/status", "{}", **headers)[0] == 200
        opened = []

        def monitor():
            opened.append(True)
            return {"started": True}

        monkeypatch.setattr(state, "open_monitor", monitor)
        assert request("/api/micrave", "{}")[0] == 403
        assert request("/api/micrave", '{"program":"other"}', **headers)[0] == 400
        assert not opened
        status, payload, _ = request("/api/micrave", "{}", **headers)
        assert status == 200 and json.loads(payload) == {"started": True}
        assert opened == [True]
        for body in ("null", "[]", '{"x":1e999}', '{"x":NaN}', "[" * 12000):
            assert request("/api/status", body, **headers)[0] == 400
        token = "a" * 32
        path = tmp_path / ".s2h-reports" / (token + ".html")
        path.parent.mkdir()
        path.write_bytes(b"original")
        route = "/report/" + token
        assert request(route)[0] == 404
        state.register_report(token)
        status, data, policy = request(route)
        assert status == 200 and data == b"original"
        assert "sandbox allow-scripts" in policy and "connect-src 'none'" in policy
        assert "allow-downloads" not in policy
        path.write_bytes(b"modified")
        assert request(route)[0] == 404
        path.unlink()
        assert request(route)[0] == 404
        from sim2hand.motion import path_page

        canonical = path_page({"segments": [], "name": "a < b"}).encode()
        for i, (body, allowed) in enumerate(
            [
                (canonical, True),
                (canonical.replace(b"Motion", b"Other"), False),
                (canonical.replace(b"\\u003c", b"<"), False),
                (canonical + b"extra", False),
            ]
        ):
            key = f"{i:032x}"
            (path.parent / (key + ".html")).write_bytes(body)
            state.register_report(key)
            code, _, policy = request("/report/" + key)
            assert code == 200
            assert ("allow-downloads" in policy) == allowed
            assert "allow-same-origin" not in policy and "connect-src 'none'" in policy
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
