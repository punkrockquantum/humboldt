"""Build humboldt/ui/index.html from ui_src/: embeds the font and the demo catalogue.

    python scripts/build_ui.py
"""
import base64
import json
from pathlib import Path

from humboldt.catalog import catalog

ROOT = Path(__file__).resolve().parent.parent


def build() -> str:
    tpl = (ROOT / "ui_src/index.template.html").read_text()
    font = base64.b64encode((ROOT / "ui_src/fonts/schibsted-grotesk-latin-wght-normal.woff2").read_bytes()).decode()
    mono = base64.b64encode((ROOT / "ui_src/fonts/monoton-latin-400-normal.woff2").read_bytes()).decode()
    show = (ROOT / "humboldt/ui/showcase.json").read_text()   # python -m humboldt.showcase regenerates it
    return (tpl.replace("__FONT_B64__", font).replace("__MONO_B64__", mono)
            .replace("__DEMO_CATALOG__", json.dumps(catalog(), separators=(",", ":")))
            .replace("__SHOWCASE__", show))


if __name__ == "__main__":
    out = ROOT / "humboldt/ui/index.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(build())
    print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size // 1024} KB)")
