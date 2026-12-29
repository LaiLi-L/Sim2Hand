"""Rebuild the offline gallery and GitHub motion preview from five genuine simulator streams."""

import argparse
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from performance_figure import chart, write_charts
from release import package_version

CLIPS = (
    ("Handover", "Dual Panda handover", "双臂交接", "Isaac Sim", 5.2),
    ("Stack", "Stacking", "积木堆叠", "MuJoCo", 3.45),
    ("TwoArmLift", "Bimanual lift", "双臂协同搬运", "MuJoCo", 3.75),
    ("PickPlaceCan", "Bin sorting", "易拉罐分拣", "MuJoCo", 4),
    ("Wrist", "Wrist camera", "腕部视角", "Isaac Sim", 5.2),
)

# Stem, caption, simulator or suite, still time and start of the animation.
PREVIEW = (
    ("tasks/tower-front", "Handover and stack", "Isaac Sim", 15.2, 10),
    ("tasks/flight-chase", "Flight through rings", "MuJoCo", 1.88, 0),
    ("tasks/slalom-chase", "Rover slalom", "MuJoCo", 2.36, 0),
    ("tasks/Swimmer-v5-track", "Swimming gait", "Gymnasium", 2.8, 0),
    ("TwoArmLift", "Cooperative lift", "robosuite", 3.1, 0),
)


def charts(zh):
    lang = "zh" if zh else "en"

    def responsive(src, trial, regions):
        # Render the same vector marks at mobile scale without duplicating the paths.
        key = f"{trial}-{lang}"
        view = src.replace("<g font-family", f'<g id="{key}" font-family', 1)
        detail = "".join(
            f'<svg viewBox="{region}" aria-hidden="true"><use href="#{key}"/></svg>'
            for region in regions
        )
        title = src.split("<title>", 1)[1].split("</title>", 1)[0]
        return (
            f'<div data-trial="{trial}" hidden><div class="large">{view}</div>'
            f'<div class="small" role="img" aria-label="{title}">{detail}</div></div>'
        )

    return (
        f'<div data-plot="{lang}">'
        + responsive(
            chart(zh), "preview", ("755 0 525 54", "0 68 630 325", "640 68 630 325")
        )
        + responsive(
            chart(zh, headless=True),
            "headless",
            ("755 0 525 54", "0 68 630 325", "640 68 630 325"),
        )
        + "</div>"
    )


def gallery(root):
    from sim2hand.pages import asset, brand_svg, favicon

    media = root / "docs/media"
    (media / "mark.svg").write_text(asset("mark.svg"), encoding="utf8", newline="\n")
    for name, ink in [("logo.svg", "#12151a"), ("logo-dark.svg", "#f6f7fa")]:
        (media / name).write_text(brand_svg(ink) + "\n", encoding="utf8", newline="\n")
    html = (root / "tools/readme_frame.html").read_text(encoding="utf8")
    tiles = []
    for stem, en, zh, sim, poster in CLIPS:
        if not (media / (stem + ".mp4")).is_file():
            raise ValueError(stem)
        tiles.append(
            f'<button class="tile"><video src="media/{stem}.mp4" muted loop playsinline preload="auto" data-poster="{poster}"></video><span class="caption"><span data-zh="{zh}">{en}</span><small>{sim}</small></span></button>'
        )
    html = (
        html.replace("__TILES__", "\n".join(tiles))
        .replace("__VERSION__", package_version())
        .replace("__CHARTS__", charts(False) + charts(True))
        .replace("__BRAND__", brand_svg())
        .replace("__FAVICON__", favicon())
    )
    write_charts(media)
    dest = root / "docs/demo.html"
    dest.write_text(html, encoding="utf8", newline="\n")
    return dest


def social_card(browser, out):
    """Render the project link preview with the same Panda pose as the website."""
    page = browser.new_page(viewport={"width": 1200, "height": 630}, offline=True)
    try:
        page.goto(
            (out.parent / "index.html").resolve().as_uri(),
            wait_until="domcontentloaded",
        )
        page.set_content("""<!doctype html><meta charset="utf-8">
        <style>
        body { margin:0; background:#eff2f6; font-family:"Segoe UI",Arial,sans-serif;
               color:#16181c; overflow:hidden }
        #robot { position:absolute; width:940px; right:-102px; top:-10px;
                 mask-image:linear-gradient(to right,transparent 9%,#000 32%) }
        main { position:relative; padding:72px 68px }
        #logo { width:265px }
        p { font-size:37px; font-weight:500; margin:105px 0 15px; letter-spacing:-1.4px }
        h1 { font-size:89px; line-height:1.03; letter-spacing:-.065em; margin:0 0 0 -4px; font-weight:650 }
        span { color:#1853d5 }
        </style>
        <img id="robot" src="media/hero-isaac.webp" alt="">
        <main><img id="logo" src="media/logo.svg" alt="Sim2Hand">
        <p>A robotics toolkit for</p><h1>MuJoCo <span>&amp;</span><br>Isaac Sim</h1></main>""")
        page.evaluate("Promise.all([...document.images].map(i=>i.decode()))")
        page.screenshot(path=out / "social.jpg", quality=95)
    finally:
        page.close()


def generate(root, browser, ffmpeg, preview_only=False):
    from playwright.sync_api import sync_playwright

    path = root / "docs/demo.html" if preview_only else gallery(root)
    out = path.parent / "media"
    with TemporaryDirectory() as td, sync_playwright() as p:
        b = p.chromium.launch(
            executable_path=browser, headless=True, args=["--disable-gpu"]
        )
        social_card(b, out)
        page = b.new_page(
            viewport={"width": 1280, "height": 800},
            locale="en",
            offline=True,
            reduced_motion="reduce",
        )
        page.goto(path.as_uri())
        page.evaluate(
            """clips => document.querySelectorAll(".tile").forEach((tile,i)=>{
                const [stem,title,sim,at,start] = clips[i];
                const video = tile.querySelector("video");
                video.dataset.poster = at;
                video.dataset.start = start;
                video.src = "media/" + stem + ".mp4";
                tile.querySelector(".caption span").textContent = title;
                tile.querySelector(".caption small").textContent = sim;
            })""",
            PREVIEW,
        )
        page.add_style_tag(
            content="header,footer,#study{display:none!important} main{width:100%!important} .tile{border-radius:0}"
        )
        page.wait_for_function(
            "() => [...document.querySelectorAll('.tile video')].every(v=>v.readyState>=2)"
        )
        for k in range(50):
            page.evaluate(
                """async t=>Promise.all([...document.querySelectorAll('video')].map(v=>new Promise((ok,fail)=>{
                v.pause();
                const when=(t+Number(v.dataset.start))%v.duration;
                if(Math.abs(when-v.currentTime)<.001&&!v.seeking){ok();return}
                v.onseeked=()=>{v.onseeked=null;ok()};
                v.onerror=fail;v.currentTime=when;
            })))""",
                k / 5,
            )
            page.screenshot(
                path=str(Path(td) / f"frame-{k:02d}.png"),
                clip=dict(x=0, y=0, width=1280, height=480),
            )
        page.evaluate(
            """()=>Promise.all([...document.querySelectorAll('video')].map(v=>new Promise(ok=>{v.onseeked=ok;v.currentTime=Number(v.dataset.poster)})))"""
        )
        page.screenshot(
            path=str(out / "preview.png"), clip=dict(x=0, y=0, width=1280, height=480)
        )
        b.close()
        subprocess.run(
            [
                ffmpeg,
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-framerate",
                "5",
                "-i",
                str(Path(td) / "frame-%02d.png"),
                "-filter_complex_threads",
                "1",
                "-filter_complex",
                "[0:v]split[x][y];[x]palettegen=stats_mode=full[p];[y][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
                "-loop",
                "0",
                str(out / "preview.gif"),
            ],
            check=True,
        )
        print("50 mosaic frames at 5 Hz", (out / "preview.gif").stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--browser", default=os.getenv("S2H_BROWSER"))
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument(
        "--preview-only", action="store_true", help="Use an existing demo page"
    )
    generate(Path(__file__).resolve().parents[1], **vars(parser.parse_args()))
