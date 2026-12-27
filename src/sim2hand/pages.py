"""Embed shared presentation assets in local pages. All pages work without a CDN."""

from pathlib import Path
import base64
import hashlib
import json
import re

_WEB = Path(__file__).parent / "web"


def asset(filename):
    return (_WEB / filename).read_text(encoding="utf-8")


def brand_svg(ink="currentColor"):
    """Use the same outlined lettering in an offline page and in the README."""

    def artwork(name):
        return asset(name).split(">", 1)[1].rsplit("</svg>", 1)[0].strip()

    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 325 64" '
        f'width="325" height="64" fill="{ink}" role="img" aria-label="Sim2Hand">\n'
        f"  {artwork('mark.svg')}\n"
        f'  <g transform="translate(74 0)">{artwork("lettering.svg")}</g>\n'
        "</svg>"
    )


def favicon():
    """Keep the browser tab legible independently of the page theme."""
    svg = asset("mark.svg").replace(
        "</svg>",
        "<style>@media(prefers-color-scheme:dark){svg{fill:#f6f7fa}}</style></svg>",
    )
    encoded = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f'<link rel="icon" type="image/svg+xml" href="data:image/svg+xml;base64,{encoded}">'


def page_template(name):
    if name not in ("studio", "report", "showcase", "results", "diagnosis", "failure"):
        raise ValueError("Unknown local page")
    strings = asset(name + ".en.json")
    if name == "studio":
        strings = json.dumps(
            json.loads(asset("failure.en.json")) | json.loads(strings),
            ensure_ascii=False,
        )
    locale = asset("locale.js").replace("__STRINGS__", strings)
    if name in ("studio", "report"):
        locale += "\n" + asset("counts.js")
    page = (
        asset(name + ".html")
        .replace("__BRAND__", brand_svg())
        .replace("__FAVICON__", favicon())
    )
    if "__STYLE__" in page:
        page = page.replace(
            "__STYLE__", asset("base.css") + "\n" + asset(name + ".css")
        )
        icons = json.loads(asset("icons.json"))
        page = re.sub(
            r"__ICON_([a-z]+)__",
            lambda m: '<svg class="icon" aria-hidden="true" viewBox="0 0 24 24">'
            f'<path d="{icons[m[1]]}"/></svg>',
            page,
        )
    if name == "studio":
        for view in ("preview", "high", "left", "right"):
            jpeg = (_WEB / f"panda-{view}.jpg").read_bytes()
            page = page.replace(
                f"__PANDA_{view.upper()}__", base64.b64encode(jpeg).decode("ascii")
            )
    if name == "showcase":
        page = page.replace("__PLAYER__", asset("showcase.js"))
    if name in ("results", "diagnosis", "failure"):
        locale += "\n" + asset(name + ".js")
        checksum = base64.b64encode(
            hashlib.sha256(locale.encode("utf-8")).digest()
        ).decode("ascii")
        page = page.replace("__SCRIPT_HASH__", checksum)
    return page.replace("__LOCALE__", locale)
