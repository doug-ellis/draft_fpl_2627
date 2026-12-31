"""The scrape and forecast button on the hosted site. The host has no scraper, so GitHub does the work:
see .github/workflows/update.yml. GITHUB_UPDATE_TOKEN lets this start it; without one there is only a link."""
import asyncio
import os
import threading
import time
from datetime import datetime

import requests
from shiny import module, reactive, render, ui

WORKFLOW = "doug-ellis/draft_fpl_2627/actions/workflows/update.yml"
WEB_URL = f"https://github.com/{WORKFLOW}"
API_URL = f"https://api.github.com/repos/{WORKFLOW}"
APPEARS_WITHIN = 90  # seconds for a new run to be listed after it is asked for


class UpdateError(Exception):
    """Shown to the user, so it must never contain the token."""


class Updater:
    """Shared by every browser, so that only one update is started."""

    def __init__(self, token=None):
        self.token = token
        self._lock = threading.Lock()
        self._asked = None  # (time, ID of the latest run before it), until the new run is listed

    def _call(self, method, path, **kwargs):
        try:
            response = requests.request(method, API_URL + path, timeout=15, headers={
                "Authorization": f"Bearer {self.token}", "Accept": "application/vnd.github+json"}, **kwargs)
        except requests.RequestException:
            raise UpdateError("GitHub could not be reached.") from None
        if response.status_code in (401, 403, 404):
            raise UpdateError("GitHub refused the access token. It may have expired.")
        if not response.ok:
            raise UpdateError(f"GitHub answered with error {response.status_code}.")
        return response

    def _status(self):
        runs = self._call("GET", "/runs", params={"per_page": 1}).json()["workflow_runs"]
        run = runs[0] if runs else None
        if self._asked:
            asked_at, before = self._asked
            if (run and run["id"]) == before and time.time() - asked_at < APPEARS_WITHIN:
                return {"running": True, "since": asked_at}
            self._asked = None
        if run is None:
            return {"running": False, "ended": None, "ok": True}
        moment = lambda key: datetime.fromisoformat(run[key]).timestamp()
        if run["status"] != "completed":
            return {"running": True, "since": moment("run_started_at")}
        return {"running": False, "ended": moment("updated_at"), "ok": run["conclusion"] == "success"}

    def status(self):
        """{running, since} or {running, ended, ok}, for the latest update, whatever started it."""
        with self._lock:
            return self._status()

    def start(self):
        """Returns False if an update is already running."""
        with self._lock:
            if self._status()["running"]:
                return False
            runs = self._call("GET", "/runs", params={"per_page": 1}).json()["workflow_runs"]
            self._call("POST", "/dispatches", json={"ref": "main"})
            self._asked = time.time(), runs[0]["id"] if runs else None
            return True


updater = Updater(os.environ.get("GITHUB_UPDATE_TOKEN"))


def status_view(status):
    link = ui.a("See it on GitHub", href=WEB_URL, target="_blank", rel="noopener")
    if isinstance(status, str):
        return ui.div(status, " ", ui.a("Start it on GitHub", href=WEB_URL, target="_blank", rel="noopener"), " instead.",
                      class_="flag")
    if status is None:
        return ui.div("Checking for updates...", class_="muted")
    if status["running"]:
        minutes = max(int((time.time() - status["since"]) // 60), 0)
        return ui.div(ui.strong(f"Updating... {minutes} min so far."), " The site restarts at the end, so copy your plan first. ",
                      link, ".")
    if status["ended"] is None:
        return None
    ended = datetime.fromtimestamp(status["ended"])
    text = f"{ended:%a} {ended.day} {ended:%b, %H:%M}"
    if status["ok"]:
        return ui.div(f"The last update finished {text}. ", link, ".", class_="muted")
    return ui.div(f"The last update failed, {text}. The site keeps its earlier data. ", link, ".", class_="flag")


@module.ui
def controls_ui():
    button = ui.input_action_button("start", "Scrape and forecast", class_="btn-primary") if updater.token else \
        ui.a("Scrape and forecast on GitHub", href=WEB_URL, target="_blank", rel="noopener", class_="btn btn-primary")
    return ui.div(
        ui.div(button, class_="buttons"),
        ui.div("Scrapes the last gameweek if it is final, makes the forecast and updates this site, in about 5 minutes."
               + ("" if updater.token else " On GitHub, press Run workflow twice."), class_="muted"),
        ui.output_ui("progress") if updater.token else None,
        class_="panel update-panel")


@module.server
def controls_server(input, output, session, page):
    """page: the id of the page the button is on."""
    if not updater.token:
        return
    status = reactive.value(None)  # from Updater.status(), or an error message
    on_page = reactive.calc(lambda: session.root_scope().input.page() == page)

    async def check():
        try:
            status.set(await asyncio.to_thread(updater.status))
        except UpdateError as e:
            status.set(str(e))

    @reactive.effect
    async def _():
        if not on_page():
            return
        await check()
        with reactive.isolate():
            now = status.get()
        reactive.invalidate_later(10 if isinstance(now, dict) and now["running"] else 60)

    @render.ui
    def progress():
        if isinstance(status.get(), dict) and status.get()["running"]:
            reactive.invalidate_later(20)  # keeps the minutes up to date
        return status_view(status.get())

    @reactive.effect
    @reactive.event(input.start)
    async def _():
        try:
            started = await asyncio.to_thread(updater.start)
        except UpdateError as e:
            status.set(str(e))
            return
        ui.notification_show("Update started." if started else "An update is already running.", duration=4)
        await check()
