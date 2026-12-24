"""Scraping results and making the weekly forecast."""
import asyncio
import time
from pathlib import Path

from shiny import module, reactive, render, ui

import league_data as ld
from jobs import Step, job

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


def forecast_step(gw, with_notebook):
    if with_notebook:
        args = [ld.TRANSFER_DIR / "run_weekly_update.py", "--pred-gw", gw, "--pred-year", 27, "--skip-scrape"]
    else:
        args = [ld.TRANSFER_DIR / "predict_gw_scores.py", "--pred-gw", gw, "--pred-year", 27, "--skip-eval"]
    return Step(f"Forecasting GW{gw}", args, cwd=ld.TRANSFER_DIR, check=lambda: missing_results(gw))


def data_status():
    """Fixtures, scrape windows and which weeks are complete. Slow the first time: it loads the model code."""
    import prepare

    raw = ld.live.get()
    current, upcoming = raw["game"]["current_event"] or 0, raw["game"]["next_event"]
    status = {gw: prepare.check_gameweek(gw, raw["fixtures"], prepare.SEASON_DIR / "gws") for gw in range(1, current + 1)}
    try:
        forecast_gw, path = ld.find_forecast(upcoming) if upcoming else (None, None)
    except ld.DataError:
        forecast_gw, path = None, None
    return {"current": current, "next": upcoming, "status": status, "windows": ld.scrape_windows(raw)[:4],
            "forecast_gw": forecast_gw, "forecast_time": path.stat().st_mtime if path else None}


def local(moment):
    return f"{moment.astimezone():%a} {moment.astimezone().day} {moment.astimezone():%b, %H:%M}"


@module.ui
def page_ui():
    return ui.div(
        ui.h2("Data"),
        ui.output_ui("job_status"),
        ui.output_ui("stop_button"),
        ui.div(
            ui.div(
                ui.h3("1. Scrape results"),
                ui.output_ui("scrape_info"),
                ui.div(ui.input_action_button("scrape", "Scrape now (a few minutes)", class_="btn-primary"),
                       ui.input_action_button("both", "Scrape, then forecast", class_="btn-outline-primary"),
                       class_="buttons"),
                class_="panel"),
            ui.div(
                ui.h3("2. Forecast"),
                ui.output_ui("forecast_info"),
                ui.input_checkbox("notebook", "Also create the weekly notebook", True),
                ui.div(ui.input_action_button("forecast", "Make the forecast", class_="btn-primary"), class_="buttons"),
                class_="panel"),
            class_="two-columns"),
        ui.tags.details(ui.tags.summary("Full output of the last run"), ui.output_ui("job_output")),
        class_="page")


@module.server
def page_server(input, output, session):
    status = reactive.value(None)  # from data_status(), or an error message
    reload = reactive.value(0)
    was_running = reactive.value(False)
    on_page = reactive.calc(lambda: session.root_scope().input.page() == "data")

    @reactive.effect
    async def _():
        reload.get()
        if not on_page():
            return
        try:
            status.set(await asyncio.to_thread(data_status))
        except (ld.DataError, OSError, ValueError) as e:
            status.set(str(e))

    @reactive.effect
    def _():
        """Watches the job, and rechecks the files when it ends."""
        if not on_page():
            return
        reactive.invalidate_later(1)
        with reactive.isolate():
            running = job.running
            if was_running.get() and not running:
                reload.set(reload.get() + 1)
            was_running.set(running)

    # --- Status ---

    @render.ui
    def scrape_info():
        info = status.get()
        if info is None:
            return ui.p("Checking the scraped data...", class_="muted")
        if isinstance(info, str):
            return ui.p(info, class_="flag")
        complete = [gw for gw, problems in info["status"].items() if not problems]
        parts = [ui.p(f"{len(complete)} of {len(info['status'])} started gameweeks are complete.",
                      class_="good" if len(complete) == len(info["status"]) else None)]
        for gw, problems in info["status"].items():
            if problems:
                missed = gw < info["current"]
                parts.append(ui.p(f"GW{gw}: {'; '.join(problems[:3])}."
                                  + (" The scraper has moved on: see “If you missed a gameweek's scrape” in "
                                     "midseason_draft/README.md." if missed else ""), class_="flag"))
        rows = [ui.tags.tr(ui.tags.td(f"GW{w['gw']}"), ui.tags.td(local(w["ready"])),
                           ui.tags.td(local(w["before"]) if w["before"] else "any time"),
                           ui.tags.td("Done" if w["gw"] in complete else "Ready to scrape" if not w["unfinished"] else
                                      f"{w['unfinished']} matches to finish"))
                for w in info["windows"]]
        return ui.div(*parts, ui.p("The scraper only saves the gameweek that is live when it runs, so each one has a "
                                   "window:", class_="muted"),
                      ui.div(ui.tags.table(ui.tags.thead(ui.tags.tr(*map(ui.tags.th, ("", "Scrape after", "And before",
                                                                                      "Now")))),
                                           ui.tags.tbody(*rows), class_="players"), class_="scroll-x"))

    @render.ui
    def forecast_info():
        info = status.get()
        if not isinstance(info, dict):
            return None
        if info["next"] is None:
            return ui.p("The season has no more gameweeks to forecast.")
        if info["forecast_gw"] is None:
            return ui.p(f"There is no forecast for GW{info['next']} yet.", class_="notice")
        made = time.strftime("%a %d %b, %H:%M", time.localtime(info["forecast_time"]))
        if info["forecast_gw"] == info["next"]:
            return ui.p(f"The GW{info['next']} forecast is up to date (made {made}).", class_="good")
        return ui.p(f"The latest forecast is for GW{info['forecast_gw']} (made {made}). Make a new one for "
                    f"GW{info['next']}.", class_="notice")

    @render.ui
    def job_status():
        if job.running:
            reactive.invalidate_later(1)
        was_running.get()
        if job.kind != "data":
            return ui.div(f"{job.label} is running on the Prepare page.", class_="notice") if job.running else None
        minutes, seconds = divmod(int(time.time() - job.step_started), 60)
        bar = None
        if job.running:
            heading = ui.strong(f"{job.label}... {minutes}:{seconds:02d}")
            progress = job.progress()
            if progress:
                done, total = progress
                bar = ui.div(ui.tags.progress(value=done, max=total, **{"aria-label": "Players scraped"}),
                             ui.span(f"{done} of {total} players", class_="muted"), class_="progress-row")
        elif job.stopped:
            heading = ui.strong("Stopped. The saved gameweeks are as they were unless the scraper was on its last step.",
                                class_="flag")
        elif job.exit_code == 0:
            heading = ui.strong(f"{job.label}: finished.", class_="good")
        else:
            heading = ui.strong(f"{job.label} did not finish. The end of its output is below.", class_="flag")
        failed = not job.running and job.exit_code and not job.stopped
        return ui.div(heading, bar, ui.tags.pre("\n".join(job.lines[-12:]), class_="log") if failed else None,
                      class_="panel job")

    # Drawn apart from the status, which is redrawn every second and could swallow a click.
    @render.ui
    def stop_button():
        if was_running.get() and job.kind == "data":
            return ui.input_action_button("stop", "Stop", class_="btn-outline-secondary btn-sm job")

    @render.ui
    def job_output():
        if was_running.get():
            reactive.invalidate_later(2)
        return ui.tags.pre("\n".join(job.lines[-300:]) or "Nothing yet", class_="log")

    # --- Actions ---

    def start(steps):
        if job.start("data", steps):
            was_running.set(True)
        else:
            ui.notification_show(f"{job.label} is still running. Wait for it to finish.", type="warning")

    def steps_for(then_forecast):
        steps = [scrape_step()]
        if then_forecast:
            steps.append(forecast_step(status.get()["next"], input.notebook()))
        return steps

    def ask_to_scrape(then_forecast):
        info = status.get()
        if not isinstance(info, dict):
            ui.notification_show("Still checking the data. Try again in a moment.", type="warning")
            return
        if not SCRAPER.exists():
            ui.notification_show(f"The scraper is not at {SCRAPER}.", type="error", duration=10)
            return
        if then_forecast and info["next"] is None:
            ui.notification_show("There is no gameweek left to forecast.", type="warning")
            return
        window = next((w for w in info["windows"] if w["gw"] == info["current"]), None)
        if window and window["unfinished"]:
            pending.set(then_forecast)
            ui.modal_show(ui.modal(
                f"GW{info['current']} still has {window['unfinished']} matches to finish. Scraping now saves incomplete "
                f"results, and you would need to scrape again after {local(window['ready'])}.",
                title="Scrape before the matches finish?", easy_close=True,
                footer=ui.TagList(ui.modal_button("Cancel", class_="btn-primary"),
                                  ui.input_action_button("scrape_ok", "Scrape anyway", class_="btn-outline-secondary"))))
            return
        start(steps_for(then_forecast))

    pending = reactive.value(False)

    @reactive.effect
    @reactive.event(input.scrape)
    def _():
        ask_to_scrape(False)

    @reactive.effect
    @reactive.event(input.both)
    def _():
        ask_to_scrape(True)

    @reactive.effect
    @reactive.event(input.scrape_ok)
    def _():
        ui.modal_remove()
        start(steps_for(pending.get()))

    @reactive.effect
    @reactive.event(input.forecast)
    def _():
        info = status.get()
        if isinstance(info, dict) and info["next"]:
            start([forecast_step(info["next"], input.notebook())])

    @reactive.effect
    @reactive.event(input.stop)
    async def _():
        await asyncio.to_thread(job.stop)
