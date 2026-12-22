"""Build the console from ui_src/ into one file that works offline.

    python scripts/build_ui.py                 # humboldt/ui/index.html, served by the gateway
    python scripts/build_ui.py --hosted FILE   # a page to host anywhere: no sign-in, no key entry, recorded session

Inputs besides ui_src/: humboldt/ui/{showcase,examples,recorded}.json, made by humboldt.showcase,
humboldt.examples and scripts/record_demo.py.
"""
import base64
import json
import re
import sys
from pathlib import Path

from humboldt.catalog import catalog

ROOT = Path(__file__).resolve().parent.parent
SRC, UI = ROOT / "ui_src", ROOT / "humboldt/ui"
SCRIPTS = ("core", "recorded", "gate", "replay", "examples", "fleet", "connectors", "routing", "pilot", "market", "settings", "decisions", "main")
SEARCH = ("Interactive console for Humboldt, a router for AI inference across GPU sites. Pick a traffic type, fleet, demand pattern and load, "
          "and compare time to first token for typical routing, llm-d and Humboldt from simulated runs on public traces. "
          "Also plays back a recorded gateway session with fleet map, routing decisions and pilot verdict. Dark neon look.")


def build(hosted: bool = False) -> str:
    data = lambda name: (UI / f"{name}.json").read_text().replace("</", "<\\/")
    font = lambda name: base64.b64encode((SRC / f"fonts/{name}.woff2").read_bytes()).decode()
    consts = "".join(f"const {k} = {v};\n" for k, v in (
        ("HOSTED", json.dumps(hosted)), ("DEMO_CATALOG", json.dumps(catalog(), separators=(",", ":"))),
        ("SHOW", data("showcase")), ("EXAMPLES", data("examples")), ("RECORDED", data("recorded"))))
    css = (SRC / "styles.css").read_text().replace("__FONT_B64__", font("schibsted-grotesk-latin-wght-normal")).replace("__MONO_B64__", font("monoton-latin-400-normal"))
    page = (SRC / "index.html").read_text()
    if hosted:
        page = re.sub(r"<!--live-->.*?<!--/live-->", "", page, flags=re.S)
        page = page.replace("<title>Humboldt console</title>", f'<title>Humboldt console</title>\n<meta name="claude:search" content="{SEARCH}">')
    js = consts + "\n".join((SRC / f"js/{n}.js").read_text() for n in SCRIPTS)
    return page.replace("__STYLES__", css).replace("__SCRIPT__", '"use strict";\n' + js)


if __name__ == "__main__":
    out = Path(sys.argv[2]) if sys.argv[1:2] == ["--hosted"] else UI / "index.html"
    out.write_text(build(hosted=sys.argv[1:2] == ["--hosted"]))
    print(f"wrote {out} ({out.stat().st_size // 1024} KB)")
