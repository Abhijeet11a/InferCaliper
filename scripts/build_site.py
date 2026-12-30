"""Check internal links and stage only the reviewed public files for Pages."""

import re
import shutil
import tomllib
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
OUTPUT = ROOT / "build/site"
FILES = {"index.html", "report.html", "style.css", "mark.svg", "walkthrough.js"}


class Page(HTMLParser):
    def __init__(self, path: Path):
        super().__init__()
        self.ids: set[str] = set()
        self.links: list[str] = []
        self.feed(path.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for key, value in attrs:
            if key in {"id", "href", "src"} and not value:
                raise ValueError(f"Missing {key} value on {tag}")
            if value is None:
                continue
            if key == "id":
                if value in self.ids:
                    raise ValueError(f"Duplicate anchor {value}")
                self.ids.add(value)
            if key in {"href", "src"}:
                self.links.append(value)


pages = {name: Page(SITE / name) for name in FILES if name.endswith(".html")}
for name, page in pages.items():
    for link in page.links:
        url = urlsplit(link)
        target = url.path or name
        if url.scheme == "https" and url.netloc == "github.com" and target == "/Abhijeet11a/InferCaliper/releases/tag/v0.1.0rc1":
            continue
        if url.scheme or url.netloc or target not in FILES:
            raise ValueError(f"{name} has an unexpected or missing target {link}")
        if url.fragment and url.fragment not in pages[target].ids:
            raise ValueError(f"{name} has a broken anchor {link}")

version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
if f"infercaliper-{version}-py3-none-any.whl" not in (SITE / "index.html").read_text(
    encoding="utf-8"
):
    raise ValueError("Update the site install command for this release")
study = (ROOT / "research/stage6.md").read_text(encoding="utf-8")
report = (SITE / "report.html").read_text(encoding="utf-8")
home = (SITE / "index.html").read_text(encoding="utf-8")
for row in study.splitlines():
    if not row.startswith("| ") or " / " not in row:
        continue
    _, strategy, _, _, baseline, finalist, duration, _, _ = row.split("|")
    for pair in (baseline, finalist):
        values = re.findall(r"\d+\.\d+", pair)
        if values and (
            any(value not in report for value in values) or values[-1] not in home
        ):
            raise ValueError(f"Study medians changed for {strategy}")
    if duration.strip() not in report:
        raise ValueError(f"Study duration changed for {strategy}")

OUTPUT.mkdir(parents=True, exist_ok=True)
if {p.name for p in OUTPUT.iterdir()} - FILES - {".nojekyll"}:
    raise ValueError("Unexpected files in build/site. Use a clean output directory.")
for name in FILES:
    shutil.copyfile(SITE / name, OUTPUT / name)
(OUTPUT / ".nojekyll").touch()
print(
    f"Checked {sum(len(p.links) for p in pages.values())} links and assets. Open {OUTPUT / 'index.html'}"
)
