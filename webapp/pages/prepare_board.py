"""Rebuilding the board, injuries and the watchlist."""
import asyncio
import json
import os
import subprocess
import sys
import threading

import pandas as pd
from shiny import module, reactive, render, ui

import draft_logic as logic
import draft_session as ds
from state import store

OVERRIDES_PATH = ds.BASE_DIR / "overrides.csv"
OVERRIDE_COLS = ["player_id", "name", "games_missed", "ros_points", "note"]
TOP_FLAGGED = 100


# --- Running prepare.py ---

class PrepareJob:
    """One run of prepare.py at a time, whichever tab started it. A separate process, so
    a crash or a stop there cannot affect a draft."""

    def __init__(self):
        self.lines = []
        self.running = False
        self.exit_code = None

    def start(self, args):
        if self.running:
            return
        self.running, self.exit_code, self.lines = True, None, []
        threading.Thread(target=self._run, args=(args,), daemon=True).start()

    def _run(self, args):
        try:
            env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
            process = subprocess.Popen([sys.executable, str(ds.BASE_DIR / "prepare.py"), *args], env=env,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                       errors="replace")
            for line in process.stdout:
                self.lines.append(line.rstrip())
            self.exit_code = process.wait()
        except OSError as e:
            self.lines.append(f"Could not run prepare.py: {e}")
            self.exit_code = 1
        finally:
            self.running = False


job = PrepareJob()


def forecast_info():
    path = ds.OUTPUTS_DIR / "forecast" / "forecast_info.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def gameweek_status():
    """Which gameweeks have complete scraped data. Slow the first time: prepare.py loads the model code."""
    import prepare

    response = prepare.build_retry_session().get(prepare.FIXTURES_URL, timeout=20)
    response.raise_for_status()
    fixtures = response.json()
    return {gw: prepare.check_gameweek(gw, fixtures, prepare.SEASON_DIR / "gws") for gw in range(1, 20)}


# --- Overrides ---

def load_overrides(path):
    """player_id -> row, with every value as the text in the file."""
    if not path.exists():
        return {}
    return {row["player_id"]: row for row in pd.read_csv(path, dtype=str, keep_default_na=False).to_dict("records")}


def save_overrides(rows, board_df, path):
    """Writes the rows that have something filled in. Raises ValueError and writes nothing if any is invalid."""
    rows = [{col: str(row[col]).strip() for col in OVERRIDE_COLS} for row in rows]
    rows = [row for row in rows if row["games_missed"] or row["ros_points"] or row["note"]]
    df = pd.DataFrame(rows, columns=OVERRIDE_COLS)
    logic.apply_overrides(board_df, df.replace("", None))
    ds.write_text_safely(path, df.to_csv(index=False, lineterminator="\n"))
    return len(rows)


@module.ui
def page_ui():
    return ui.div(
        ui.h2("Prepare the board"),
        ui.div(
            ui.div(
                ui.h3("Rebuild"),
                ui.output_ui("forecast_status"),
                ui.p("Scrape the latest gameweek first, from the command line (see midseason_draft/README.md). "
                     "The scraper only saves the gameweek that is live when it runs.", class_="muted"),
                ui.div(ui.input_action_button("check", "Check scraped data", class_="btn-outline-secondary"), class_="buttons"),
                ui.output_ui("scraped"),
                ui.input_select("anchor", "Forecast from", {
                    "auto": "Automatic (GW20 if GW19 is scraped, otherwise GW19)", "20": "GW20", "19": "GW19",
                    "18": "GW18 (rehearsal)", "17": "GW17 (rehearsal)"}, width="100%"),
                ui.div(
                    ui.input_action_button("rebuild", "Full rebuild (1-2 minutes)", class_="btn-primary"),
                    ui.input_action_button("refresh", "Refresh news, injuries and order (10 seconds)",
                                           class_="btn-outline-primary"), class_="buttons"),
                ui.output_ui("job_status"),
                class_="panel"),
            ui.div(
                ui.h3("Watchlist"),
                ui.p("Enter this on the FPL site as the fallback if you time out.", class_="muted"),
                ui.tags.button("Copy", type="button", class_="btn btn-outline-secondary btn-sm",
                               **{"data-copy": module.resolve_id("watchlist")}),
                ui.output_text_verbatim("watchlist"),
                class_="panel"),
            class_="prepare-columns"),
        ui.div(
            ui.h3("Injuries and adjustments"),
            ui.p("Flagged players are ranked as if they miss nothing until you fill this in. Give the games they will "
                 "miss out of 19, or your own points total, which replaces the forecast."),
            ui.output_ui("override_rows"),
            ui.div(ui.input_text("find", "Adjust another player", placeholder="Name"), ui.output_ui("found"), class_="find"),
            ui.div(ui.input_action_button("save", "Save and refresh the board", class_="btn-primary"), class_="buttons"),
            class_="panel"),
        class_="page")


@module.server
def page_server(input, output, session):
    ns = session.ns
    finished_runs = reactive.value(0)  # changes when prepare.py finishes, to reload the files it writes
    polling = reactive.value(job.running)
    extra_ids = reactive.value([])  # players added to the table by search
    typed = {}  # player_id -> values typed but not saved, kept when the table is redrawn
    scraped_status = reactive.value(None)

    @reactive.calc
    def board_df():
        finished_runs.get()
        path = ds.OUTPUTS_DIR / "draft_board.csv"
        return pd.read_csv(path, keep_default_na=False) if path.exists() else None

    # --- Running prepare.py ---

    def run(args):
        if store.real_draft_in_progress():
            ui.notification_show("A real draft is in progress, so the board cannot be changed. Finish or restart it first.",
                                 type="error", duration=8)
            return
        if store.session is not None:
            ui.notification_show("The open mock draft keeps the old board. Start a new mock to use the new one.",
                                 type="warning", duration=8)
        if job.running:
            ui.notification_show("Already running.", type="warning")
            return
        job.start(args)
        polling.set(True)

    def refresh_args():
        """Reuses the saved forecast, whichever gameweek it was made from."""
        info = forecast_info()
        return ["--reuse-forecast", "--anchor-gw", str(info["anchor_gw"])] if info else None

    def run_refresh():
        args = refresh_args()
        if args:
            run(args)
        else:
            ui.notification_show("There is no forecast yet. Run a full rebuild.", type="warning")

    @reactive.effect
    @reactive.event(input.rebuild)
    def _():
        run([] if input.anchor() == "auto" else ["--anchor-gw", input.anchor()])

    @reactive.effect
    @reactive.event(input.refresh)
    def _():
        run_refresh()

    @render.ui
    def job_status():
        if polling.get() and job.running:
            reactive.invalidate_later(0.5)
        text = "\n".join(job.lines)
        if job.running:
            heading = ui.p("Running prepare.py...", class_="hint")
        elif job.exit_code is None:
            return None
        elif job.exit_code == 0:
            heading = ui.p("Finished. The board is up to date.", class_="good")
        else:
            heading = ui.p("It stopped. The reason is at the end of this output.", class_="flag")
        return ui.div(heading, ui.tags.details(ui.tags.summary("Output"), ui.tags.pre(text, class_="log"),
                                               open="" if job.running or job.exit_code else None))

    @reactive.effect
    def _():
        if not polling.get():
            return
        if job.running:
            reactive.invalidate_later(0.5)
            return
        polling.set(False)
        with reactive.isolate():
            finished_runs.set(finished_runs.get() + 1)
        store.changed()

    @render.ui
    def forecast_status():
        finished_runs.get()
        info = forecast_info()
        if not info:
            return ui.p("No forecast yet.")
        rehearsal = info["anchor_gw"] < 19
        return ui.p(f"Forecast from GW{info['anchor_gw']}, made {info['created']}."
                    + (" Rehearsal only: rebuild on draft day." if rehearsal else ""), class_="notice" if rehearsal else None)

    @reactive.effect
    @reactive.event(input.check)
    async def _():
        scraped_status.set("checking")
        try:
            scraped_status.set(await asyncio.to_thread(gameweek_status))
        except Exception as e:  # any network or file problem is only worth reporting here
            scraped_status.set(f"Could not check: {e}")

    @render.ui
    def scraped():
        status = scraped_status.get()
        if status is None:
            return None
        if isinstance(status, str):
            return ui.p("Checking..." if status == "checking" else status, class_="muted")
        complete = [gw for gw, problems in status.items() if not problems]
        return ui.div(ui.p(f"{len(complete)} of {len(status)} gameweeks are complete."),
                      ui.tags.ul(*[ui.tags.li(f"GW{gw}: {'; '.join(problems)}") for gw, problems in status.items() if problems]))

    # --- Overrides ---

    def shown_ids():
        df = board_df()
        if df is None:
            return []
        flagged = df.head(TOP_FLAGGED).query("status != 'a'")["player_id"].astype(str).tolist()
        return list(dict.fromkeys([*flagged, *load_overrides(OVERRIDES_PATH), *extra_ids.get()]))

    def remember_typed():
        """Reads the table's boxes, so redrawing it does not lose anything."""
        with reactive.isolate():
            for player_id in shown_ids():
                values = {}
                for field in ("games_missed", "ros_points", "note"):
                    box = input[f"{field}_{player_id}"]
                    if box.is_set():
                        values[field] = box()
                if values:
                    typed[player_id] = values

    @render.ui
    def override_rows():
        df = board_df()
        if df is None:
            return ui.p("Build the board first.", class_="muted")
        by_id = df.assign(player_id=df["player_id"].astype(str)).set_index("player_id").to_dict("index")
        saved = load_overrides(OVERRIDES_PATH)
        rows = []
        for player_id in shown_ids():
            player = by_id.get(player_id)
            values = {**saved.get(player_id, {}), **typed.get(player_id, {})}

            def box(field, label, width):
                return ui.tags.td(ui.input_text(f"{field}_{player_id}", ui.span(label, class_="visually-hidden"),
                                                value=values.get(field, ""), width=width))
            name = player["name"] if player else saved[player_id]["name"]
            rows.append(ui.tags.tr(
                ui.tags.td(ui.strong(name), " ", ui.span(f"{player['club']}, {player['position']}" if player
                                                         else "not in the game any more", class_="muted"),
                           ui.div(player["news"], class_="flag") if player and player["news"] else None),
                ui.tags.td(f"{player['ros_points']:.1f}" if player else "", class_="num"),
                box("games_missed", f"Games missed by {name}", "80px"), box("ros_points", f"Points for {name}", "80px"),
                box("note", f"Note for {name}", "100%")))
        if not rows:
            return ui.p("No flagged players in the top 100 and no adjustments.", class_="muted")
        return ui.div(ui.tags.table(
            ui.tags.thead(ui.tags.tr(ui.tags.th("Player"), ui.tags.th("Points now", class_="num"), ui.tags.th("Games missed"),
                                     ui.tags.th("Or set points"), ui.tags.th("Note"))),
            ui.tags.tbody(*rows), class_="players overrides"), class_="scroll-x")

    @render.ui
    def found():
        df = board_df()
        query = input.find().strip()
        if df is None or len(query) < 2:
            return None
        players = {p["player_id"]: p for p in df.to_dict("records")}
        matches = logic.find_players(query, players)[:8]
        if not matches:
            return ui.p("No match.", class_="muted")
        return ui.div(*[ui.tags.button(f"{p['name']} ({p['club']})", type="button", class_="btn btn-sm btn-outline-secondary",
                                       **{"data-event": ns("adjust"), "data-player": p["player_id"]}) for p in matches],
                      class_="buttons")

    @reactive.effect
    @reactive.event(input.adjust)
    def _():
        remember_typed()
        extra_ids.set([*extra_ids.get(), str(input.adjust()["player"])])
        ui.update_text("find", value="")

    @reactive.effect
    @reactive.event(input.save)
    def _():
        df = board_df()
        if df is None:
            return
        if job.running or store.real_draft_in_progress():
            run([])  # shows why nothing can change now
            return
        remember_typed()
        saved = load_overrides(OVERRIDES_PATH)
        names = dict(zip(df["player_id"].astype(str), df["name"]))
        rows = [{"games_missed": "", "ros_points": "", "note": "", **saved.get(player_id, {}), **typed.get(player_id, {}),
                 "player_id": player_id, "name": names.get(player_id) or saved[player_id]["name"]}
                for player_id in shown_ids()]
        try:
            n_saved = save_overrides(rows, df, OVERRIDES_PATH)
        except (ValueError, OSError) as e:
            ui.notification_show(f"Not saved. {e}", type="error", duration=10)
            return
        typed.clear()
        ui.notification_show(f"Saved {n_saved} adjustment{'s' if n_saved != 1 else ''}. Refreshing the board.", duration=5)
        run_refresh()

    @render.text
    def watchlist():
        finished_runs.get()
        path = ds.OUTPUTS_DIR / "watchlist.txt"
        return path.read_text(encoding="utf-8") if path.exists() else "Build the board first."
