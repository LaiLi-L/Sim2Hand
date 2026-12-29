"""Check the extracted offline sample lab in Chromium, including every split preset."""

from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path

from playwright.sync_api import sync_playwright


def check(root):
    sums = (root / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    for line in sums:
        expected, name = line.split("  ", 1)
        path = (root / name).resolve(strict=True)
        assert (
            path.is_relative_to(root)
            and sha256(path.read_bytes()).hexdigest() == expected
        )
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            executable_path=os.getenv("S2H_BROWSER"),
            args=["--disable-gpu"],
        )
        page = browser.new_page(locale="en-US", offline=True, reduced_motion="reduce")
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on(
            "console",
            lambda m: errors.append(m.text[:240]) if m.type == "error" else None,
        )
        page.set_default_timeout(12000)
        page.goto((root / "index.html").as_uri())
        el = page.locator
        assert not errors, errors
        assert el("#wCount").inner_text() == "164"
        assert el("#wTrain").inner_text() == "123" and el("#wEval").inner_text() == "41"
        assert (
            el("#observations").inner_text() == "0 – 2"
            and el("#actions").inner_text() == "2 – 9"
        )
        assert el("#windowClip").get_attribute("href").endswith("#en/1")
        assert el("#hands").inner_text() == "Both"
        assert el("#ids").inner_text() == "18 · 68"
        for width in (1440, 1060, 900, 810, 530, 390, 320):
            page.set_viewport_size({"width": width, "height": 920})
            for lang in ("en", "zh-CN"):
                assert el("html").get_attribute("lang") == lang
                assert page.evaluate(
                    "document.documentElement.scrollWidth<=innerWidth+1"
                ), (width, lang)
                assert not page.evaluate("""()=>Array.from(document.querySelectorAll('dd,#split label,#split .row')).some(
                       el=>el.scrollWidth>el.clientWidth+2)"""), (width, lang)
                el("#language").click()
        assert el("#a").get_attribute("value") == "80"
        for key, last in (("a", 299), ("b", 49)):
            el("#" + key).press("End")
            assert el("#" + key).input_value() == str(last)
            el(f'[data-go="{key}"]').click()
        count = page.evaluate("""()=>{
            const el=id=>document.getElementById(id);
            let cases=0;
            for (const visual of [false,true]) for (const h of [1,3,5,10]) for(const n of [1,4,8,16]) for(const hold of [0,1,2,3]) {
              el("frameChoice").checked=visual; el("history").value=h; el("horizon").value=n; el("holdout").value=hold;
              el("history").dispatchEvent(new Event("input"));
              const size=52-h-n-Number(visual);
              if(el("buildWindow").textContent.includes("--image-history")!==visual ||
                 el("reachDownload").href.includes("/vision/")!==visual ||
                 el("armDownload").href.includes("/vision/")!==visual)throw Error("wrong recipe or file");
              if(+el("wCount").textContent!==4*size || +el("wTrain").textContent!==3*size ||
                   +el("wEval").textContent!==size)throw Error("split size");
              el("toEval").click();
              if(+el("wStep").value!==hold*size || !el("wLabel").textContent.includes("Evaluation")) throw Error("holdout");
              for(const index of [0,size-1,size,4*size-1]){
                el("wStep").value=index;el("wStep").dispatchEvent(new Event("input"));
                const start=50*Math.floor(index/size)+index%size+Number(visual),t=start+h-1;
                if(el("observations").textContent!==start+" – "+t ||
                   el("actions").textContent!==t+" – "+(t+n-1) ||
                   Math.floor(start/50)!==Math.floor((t+n-1)/50)) throw Error("episode boundary");
                if(t%50===0 ? !el("windowClip").hidden : !(el("windowClip").hash==="#en/"+(t-1))) throw Error("future frame");
                cases++;
              }
            }
            return cases;
        }""")
        assert count == 512
        assert not errors, errors
        browser.close()
    print(len(sums), "checksums, 14 layouts and", count, "window boundaries verified")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    check(parser.parse_args().source.resolve(strict=True))
