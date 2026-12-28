"""The web app: a navigation bar built from PAGES. See README.md to add a page."""
import os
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

from access import Gate, read_password
from pages import data, league, live_draft, planner, prepare_board, transfers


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


# Set on Fly.io, which has no scraper, little memory, and a disk that is wiped at every restart.
HOSTED = bool(os.environ.get("FPL_HOSTED"))
PC_ONLY = {"prepare_board", "data"}

PUBLIC_PAGES = [Page("league", "", "League", league)]


def build_app(pages, *extra):
    items = []
    for section, group in groupby(pages, key=lambda page: page.section):
        if section:
            items.append(ui.nav_control(ui.span(section, class_="nav-section")))
        items += [ui.nav_panel(page.title, page.module.page_ui(page.id), value=page.id) for page in group]
    app_ui = ui.page_navbar(
        *items, ui.nav_spacer(), *extra, title="FPL Draft", id="page",
        header=ui.head_content(ui.include_css(WEBAPP_DIR / "static" / "app.css"),
                               ui.include_js(WEBAPP_DIR / "static" / "app.js")))

    def server(input, output, session):
        for page in pages:
            page.module.page_server(page.id)

    return App(app_ui, server)


public_app = build_app(PUBLIC_PAGES, ui.nav_control(ui.a("Log in", href="/login", class_="nav-link")))
PRIVATE_PAGES = [page for page in PAGES if not (HOSTED and page.id in PC_ONLY)]
private_app = build_app(PUBLIC_PAGES + PRIVATE_PAGES, ui.nav_control(ui.a("Log out", href="/logout", class_="nav-link")))


def build_gate():
    return Gate(public_app, private_app, read_password())
