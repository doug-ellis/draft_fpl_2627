"""The scrape and forecast buttons at the top of the Data page, on the PC. On the host, see github_update.py."""
import asyncio
import time
from pathlib import Path

from shiny import module, reactive, render, ui

import league_data as ld
from jobs import Step, job
from transfer_session import get_transfer_session

SCRAPER = ld.TRANSFER_DIR.parent.parent / "Fantasy-Premier-League" / "global_scraper.py"
SCRAPED_DIR = ld.TRANSFER_DIR / "outputs" / "scraped_data"
SEASON = "2026-27"


# --- Steps ---

def scrape_progress(started, players_dir=None):
    """Player files written since the scrape started. The scraper prints nothing while it does this."""
    players_dir = players_dir or SCRAPED_DIR / "data" / SEASON / "players"
    folders = [p for p in Path(players_dir).glob("*") if p.is_dir()]
    done = 0
    for folder in folders:
        try:
            done += (folder / "gw.csv").stat().st_mtime >= started
        except OSError:
            pass  # not written yet
    return (done, len(folders)) if folders else None


def scrape_step():
    # Run from here, the scraper writes to scraped_data/data/<season>/, as in run_weekly_update.py.
    SCRAPED_DIR.mkdir(parents=True, exist_ok=True)
    return Step("Scraping", [SCRAPER], cwd=SCRAPED_DIR, progress=scrape_progress)


def missing_results(gw):
    """Why a forecast for gw cannot be made yet, or None. Without this, transfer/ would look
    for a missing week on GitHub, or use a half-scraped one."""
    import prepare

    raw = ld.live.get()
    for week in range(1, gw):
        problems = prepare.check_gameweek(week, raw["fixtures"], prepare.SEASON_DIR / "gws")
        if problems:
            return f"GW{week} is not ready ({'; '.join(problems[:2])})."
    return None


def forecast_step(gw):
    """Also creates the weekly notebook, if there is none for this gameweek."""
    args = [ld.TRANSFER_DIR / "run_weekly_update.py", "--pred-gw", gw, "--pred-year", 27, "--skip-scrape"]
    return Step(f"Forecasting GW{gw}", args, cwd=ld.TRANSFER_DIR, check=lambda: missing_results(gw))


def data_status():
    """Which weeks are complete, and when to scrape. Slow the first time: it loads the model code."""
    import prepare

    raw = ld.live.get()
    current = raw["game"]["current_event"] or 0
    return {"current": current, "next": raw["game"]["next_event"], "windows": ld.scrape_windows(raw)[:2],
            "problems": {gw: prepare.check_gameweek(gw, raw["fixtures"], prepare.SEASON_DIR / "gws")
                         for gw in range(1, current + 1)}}


def local(moment):
    return f"{moment.astimezone():%a} {moment.astimezone().day} {moment.astimezone():%b, %H:%M}"


def current_window(info):
    return next((w for w in info["windows"] if w["gw"] == info["current"]), None)


def scrape_text(info):
    """(what to scrape and when, whether it needs doing now). The scraper only saves the gameweek that is live."""
    gw, window = info["current"], current_window(info)
    before = f" before {local(window['before'])}" if window and window["before"] else ""
    if window and window["unfinished"]:
        n = window["unfinished"]
        return (f"GW{gw} has {n} match{'' if n == 1 else 'es'} to finish. Scrape after {local(window['ready'])}"
                + (f" and{before}." if before else "."), False)
    problems = info["problems"].get(gw)
    if problems:
        why = "" if problems == ["not scraped"] else f" ({'; '.join(problems[:2])})"
        return f"GW{gw} needs scraping{before}{why}.", True
    following = next((w for w in info["windows"] if w["gw"] > gw), None)
    return ((f"GW{gw} is scraped." if gw else "There are no results yet.")
            + (f" Scrape GW{following['gw']} after {local(following['ready'])}." if following else ""), False)


@module.ui
def controls_ui():
    return ui.div(
        ui.div(ui.input_action_button("scrape", "Scrape results", class_="btn-primary"),
               ui.input_action_button("forecast", "Make forecast", class_="btn-primary"),
               ui.output_ui("stop_button"), class_="buttons"),
        ui.output_ui("scrape_info"),
        ui.output_ui("job_status"),
        class_="panel update-panel")


@module.server
def controls_server(input, output, session, page):
    """page: the id of the page the buttons are on."""
    shared = get_transfer_session(session)
    status = reactive.value(None)  # from data_status(), or an error message
    reload = reactive.value(0)
    was_running = reactive.value(False)
    on_page = reactive.calc(lambda: session.root_scope().input.page() == page)

    @reactive.effect
    async def _():
        reload.get()
        if not on_page():
            return
        try:
            status.set(await asyncio.to_thread(data_status))
        except (ld.DataError, OSError) as e:
            status.set(str(e))
        except (KeyError, TypeError, ValueError) as e:
            status.set(f"The scraped data could not be checked ({type(e).__name__}: {e}).")

    @reactive.effect
    async def _():
        """Watches the job, and rechecks the files and the players when it ends."""
        if not on_page():
            return
        reactive.invalidate_later(1)
        with reactive.isolate():
            running = job.running
            ended = was_running.get() and not running
            was_running.set(running)
            if ended:
                reload.set(reload.get() + 1)
                await shared.load(False)

    # --- Status ---

    @render.ui
    def scrape_info():
        info = status.get()
        if info is None:
            return ui.div("Checking the scraped data...", class_="muted")
        if isinstance(info, str):
            return ui.div(info, class_="flag")
        text, due = scrape_text(info)
        missed = [f"GW{gw}" for gw, problems in info["problems"].items() if problems and gw < info["current"]]
        return ui.div(
            ui.div(text, class_="flag" if due else "muted"),
            ui.div(f"{', '.join(missed)} was not fully scraped, and the scraper has moved on. See “If you missed a "
                   "gameweek's scrape” in midseason_draft/README.md.", class_="flag") if missed else None)

    @render.ui
    def job_status():
        if job.running:
            reactive.invalidate_later(1)
        was_running.get()
        if job.kind != "data":
            return ui.div(f"{job.label} is running on the Prepare page.", class_="notice") if job.running else None
        if job.running:
            minutes, seconds = divmod(int(time.time() - job.step_started), 60)
            progress = job.progress()
            return ui.div(
                ui.strong(f"{job.label}... {minutes}:{seconds:02d}"),
                ui.div(ui.tags.progress(value=progress[0], max=progress[1], **{"aria-label": "Players scraped"}),
                       ui.span(f"{progress[0]} of {progress[1]} players", class_="muted"), class_="progress-row")
                if progress else None)
        if job.stopped:
            return ui.strong("Stopped. The saved gameweeks are as they were unless the scraper was on its last step.",
                             class_="flag")
        if job.exit_code == 0:
            return ui.strong(f"{job.label}: finished.", class_="good")
        return ui.div(ui.strong(f"{job.label} did not finish. The end of its output:", class_="flag"),
                      ui.tags.pre("\n".join(job.lines[-12:]), class_="log"))

    # Drawn apart from the status, which is redrawn every second and could swallow a click.
    @render.ui
    def stop_button():
        if was_running.get() and job.kind == "data":
            return ui.input_action_button("stop", "Stop", class_="btn-outline-secondary")

    # --- Actions ---

    def start(step):
        if job.start("data", [step]):
            was_running.set(True)
        else:
            ui.notification_show(f"{job.label} is still running. Wait for it to finish.", type="warning")

    def checked_status():
        """The status, or None after saying why there is none."""
        info = status.get()
        if isinstance(info, dict):
            return info
        ui.notification_show(info or "Still checking the data. Try again in a moment.", type="warning")

    @reactive.effect
    @reactive.event(input.scrape)
    def _():
        info = checked_status()
        if info is None:
            return
        if not SCRAPER.exists():
            ui.notification_show(f"The scraper is not at {SCRAPER}.", type="error", duration=10)
            return
        window = current_window(info)
        if window and window["unfinished"]:
            ui.modal_show(ui.modal(
                f"GW{info['current']} still has {window['unfinished']} matches to finish. Scraping now saves incomplete "
                f"results, and you would need to scrape again after {local(window['ready'])}.",
                title="Scrape before the matches finish?", easy_close=True,
                footer=ui.TagList(ui.modal_button("Cancel", class_="btn-primary"),
                                  ui.input_action_button("scrape_ok", "Scrape anyway", class_="btn-outline-secondary"))))
            return
        start(scrape_step())

    @reactive.effect
    @reactive.event(input.scrape_ok)
    def _():
        ui.modal_remove()
        start(scrape_step())

    @reactive.effect
    @reactive.event(input.forecast)
    def _():
        info = checked_status()
        if info is None:
            return
        if info["next"] is None:
            ui.notification_show("There is no gameweek left to forecast.", type="warning")
            return
        start(forecast_step(info["next"]))

    @reactive.effect
    @reactive.event(input.stop)
    async def _():
        await asyncio.to_thread(job.stop)
