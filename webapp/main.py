"""The web app: a navigation bar built from PAGES. See README.md to add a page."""
import sys
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from types import ModuleType

from shiny import App, ui

WEBAPP_DIR = Path(__file__).resolve().parent
# Pages can import anything from these folders directly, e.g. `from squad_selection import get_best_11`.
for folder in (WEBAPP_DIR, WEBAPP_DIR.parent / "transfer", WEBAPP_DIR.parent / "midseason_draft"):
    if str(folder) not in sys.path:
        sys.path.append(str(folder))

from pages import data, live_draft, planner, prepare_board, transfers


@dataclass
class Page:
    id: str  # unique, letters and underscores only
    section: str  # pages in the same section must be next to each other in PAGES
    title: str
    module: ModuleType  # has page_ui(id) and page_server(id)


PAGES = [
    Page("live_draft", "Draft", "Live draft", live_draft),
    Page("prepare_board", "Draft", "Prepare", prepare_board),
    Page("transfers", "Transfers", "This week", transfers),
    Page("planner", "Transfers", "Planner", planner),
    Page("data", "Transfers", "Data", data),
]


def build_nav():
    items = []
    for section, pages in groupby(PAGES, key=lambda page: page.section):
        items.append(ui.nav_control(ui.span(section, class_="nav-section")))
        items += [ui.nav_panel(page.title, page.module.page_ui(page.id), value=page.id) for page in pages]
    return items


app_ui = ui.page_navbar(
    *build_nav(),
    title="FPL Draft",
    id="page",
    header=ui.head_content(ui.include_css(WEBAPP_DIR / "static" / "app.css"),
                           ui.include_js(WEBAPP_DIR / "static" / "app.js")),
)


def server(input, output, session):
    for page in PAGES:
        page.module.page_server(page.id)


app = App(app_ui, server)
