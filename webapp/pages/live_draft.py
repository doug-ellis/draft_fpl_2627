"""The draft itself, real or mock."""
import asyncio
import os

from shiny import module, reactive, render, req, ui

import draft_logic as logic
import draft_session as ds
from jobs import job
from pages.prepare_board import forecast_info
from state import OWNERS, mock_order, store

ROWS_SHOWN = 50
VOR_HELP = ("Value over replacement: forecast points for GW20-38 minus those of a late-draft player in the same "
            "position. It shows who is hardest to replace later, so it can rank a forward above a midfielder "
            "with more points.")


@module.ui
def page_ui():
    return ui.output_ui("page")


# --- Pieces of the draft screen ---

def flag(player):
    if player["status"] == "a":
        return None
    return ui.span(f"⚠ {player['news'] or 'status ' + player['status']}", class_="flag")


def return_note(player):
    """How a long absence changed the points. Missing on players added by hand and on older boards."""
    note = player.get("return_note")
    return ui.span(note, class_="return-note") if note else None


def position_badge(position):
    return ui.span(position, class_=f"pos pos-{position}")


def pick_button(ns, player, label, class_="btn btn-sm btn-pick"):
    """app.js sends the click with the token and pick number it was drawn for."""
    return ui.tags.button(label, type="button", class_=class_, **{
        "data-event": ns("pick"), "data-player": player["player_id"], "data-token": store.token,
        "data-number": len(store.session.picks) + 1})


def player_table(ns, players, session):
    squad = session.squad(session.on_clock)
    open_positions = logic.open_positions(squad, session.players)
    taken_by = {player_id: session.slots[i] for i, player_id in enumerate(session.picks)}
    rows = []
    for p in players:
        if p["player_id"] in taken_by:
            action = ui.span(f"Taken: {taken_by[p['player_id']]}", class_="muted")
        elif p["position"] not in open_positions:
            action = ui.span(f"{p['position']} full", class_="muted")
        elif session.is_early_goalkeeper(p["position"]):
            action = pick_button(ns, p, "2nd GK", "btn btn-sm btn-outline-secondary")
        else:
            action = pick_button(ns, p, "Pick")
        rows.append(ui.tags.tr(
            ui.tags.td(ui.strong(p["name"]), ui.span(p["full_name"], class_="full-name"), flag(p), return_note(p)),
            ui.tags.td(position_badge(p["position"])),
            ui.tags.td(p["club"], class_="club"),
            ui.tags.td(f"{p['ros_points']:.1f}", class_="num"),
            ui.tags.td(f"{p['vor']:.1f}", class_="num"),
            ui.tags.td(action, class_="action"),
            class_="taken" if p["player_id"] in taken_by else None,
        ))
    return ui.tags.table(
        ui.tags.thead(ui.tags.tr(
            ui.tags.th("Player"), ui.tags.th("Pos"), ui.tags.th("Club", class_="club"), ui.tags.th("Points", class_="num"),
            ui.tags.th(ui.span("VOR", title=VOR_HELP, class_="help"), class_="num"), ui.tags.th(""))),
        ui.tags.tbody(*rows), class_="players")


def squad_list(session, owner):
    squad = [session.players[i] for i in session.squad(owner)]
    groups = []
    for pos in logic.POSITIONS:
        in_pos = [p for p in squad if p["position"] == pos]
        groups.append(ui.div(
            position_badge(pos), ui.span(f"{len(in_pos)}/{logic.POS_QUOTA[pos]}", class_="muted count"),
            ui.div(*[ui.div(p["name"], " ", ui.span(p["club"], class_="muted")) for p in in_pos]),
            class_="squad-row"))
    return ui.div(*groups)


def draft_grid(session):
    """Teams across, rounds down. Even rounds run right to left."""
    cells = {}
    for i, owner in enumerate(session.slots):
        cells[logic.round_of(i), owner] = i
    header = [ui.tags.th(owner, class_="mine" if owner == ds.ME else None) for owner in session.order]
    rows = []
    for round_num in range(1, logic.N_ROUNDS + 1):
        row = [ui.tags.th(f"{round_num} {'→' if round_num % 2 else '←'}")]
        for owner in session.order:
            i = cells[round_num, owner]
            classes = ["mine"] if owner == ds.ME else []
            if i < len(session.picks):
                p = session.players[session.picks[i]]
                content = [position_badge(p["position"]), " ", p["name"]]
            else:
                content = ["on the clock"] if i == len(session.picks) else [ui.span(str(i + 1), class_="muted")]
                classes += ["next"] if i == len(session.picks) else []
            row.append(ui.tags.td(*content, class_=" ".join(classes)))
        rows.append(ui.tags.tr(*row))
    return ui.div(ui.tags.table(ui.tags.thead(ui.tags.tr(ui.tags.th("Round"), *header)), ui.tags.tbody(*rows),
                                class_="draft-grid"), class_="scroll-x")


def final_squads(session):
    totals = {owner: sum(session.players[i]["ros_points"] for i in session.squad(owner)) for owner in session.order}
    cards = [ui.div(ui.h4(owner, ui.span(f"{totals[owner]:.0f} pts", class_="muted")), squad_list(session, owner),
                    class_="panel mine-panel" if owner == ds.ME else "panel")
             for owner in sorted(totals, key=totals.get, reverse=True)]
    return ui.div(
        ui.h3("Every squad"),
        ui.p("Totals are forecast points for all 15 players over GW20-38, bench included.", class_="muted"),
        ui.div(*cards, class_="squads"))


def order_list(order):
    return ui.tags.ol(*[ui.tags.li(ui.strong(f"{o} (you)") if o == ds.ME else o) for o in order], class_="order")


# --- Server ---

@module.server
def page_server(input, output, session):
    ns = session.ns
    # Which order the real draft is waiting to have confirmed: None, "new" or "resume".
    confirming = reactive.value(None)
    unconfirmed = reactive.value(None)  # the action to repeat if an early second goalkeeper is confirmed
    synced = reactive.value(None)  # (player IDs, token, pick number) waiting for confirmation

    def attempt(action, *args, **kwargs):
        """Runs a draft action and shows any refusal. Returns True if it worked."""
        try:
            action(*args, **kwargs)
        except ds.NeedsConfirmation as e:
            unconfirmed.set(lambda: action(*args, **kwargs, confirmed=True))
            ui.modal_show(ui.modal(
                str(e), title="Second goalkeeper already?", easy_close=True,
                footer=ui.TagList(ui.modal_button("Cancel", class_="btn-primary"),
                                  ui.input_action_button("gk_ok", "Record it anyway", class_="btn-outline-secondary"))))
            return False
        except (ds.DraftError, ValueError, OSError) as e:
            ui.notification_show(str(e), type="error", duration=8)
            return False
        if store.session is not None and store.session.save_error:
            ui.notification_show(store.session.save_error, type="warning", duration=8)
        return True

    @render.ui
    def page():
        # Must not depend on each pick: redrawing would lose the search box's focus and the filter.
        if store.watch_open():
            return draft_screen()
        store.watch()
        if confirming.get():
            return confirm_screen(confirming.get())
        return start_screen()

    # --- Start screen ---

    def start_screen():
        try:
            store.load_players()
            (real, real_problem), (mock, mock_problem) = store.saved(False), store.saved(True)
        except (ds.DraftError, OSError, ValueError) as e:
            return ui.div(ui.h2("Live draft"), ui.p(str(e)), class_="page")
        info = forecast_info()
        n_total = logic.N_ROUNDS * logic.N_TEAMS

        real_buttons = []
        if real:
            real_buttons.append(ui.input_action_button("real_resume", f"Resume ({len(real['picks'])} of {n_total} picks)",
                                                       class_="btn-primary"))
        real_buttons.append(ui.input_action_button("real_new", "Start again" if real or real_problem else "Start",
                                                   class_="btn-outline-primary" if real else "btn-primary"))
        mock_buttons = []
        if mock:
            mock_buttons.append(ui.input_action_button("mock_resume", f"Resume ({len(mock['picks'])} of {n_total} picks)",
                                                       class_="btn-mock"))
        mock_buttons.append(ui.input_action_button("mock_new", "Start new mock (replaces this one)" if mock or mock_problem
                                                   else "Start mock", class_="btn-outline-mock" if mock else "btn-mock"))
        table = store.table_order()
        slots = {"table": f"Current table ({ds.ME} picks {table.index(ds.ME) + 1})" if table else "Listed order"}
        slots |= {str(i): f"{ds.ME} picks {i}" for i in range(1, logic.N_TEAMS + 1)}
        return ui.div(
            ui.div("Picks saved here can be lost at any time. Use the app on your PC for the real draft.",
                   class_="notice") if os.environ.get("FPL_HOSTED") else None,
            ui.div("This is a rehearsal board, using data up to "
                   f"GW{info['anchor_gw'] - 1}. Rebuild it on the Prepare page before the real draft.",
                   class_="notice") if info and info["anchor_gw"] < 19 else None,
            ui.div(
                ui.div(
                    ui.h3("Mock draft"),
                    ui.p("Practise with the same screen and rules. It is saved separately and never touches the real draft."),
                    ui.input_radio_buttons("mock_opponents", "Opponents", {
                        "auto": "Picked for me: play stops only on my turns",
                        "typed": "I enter every pick, as on the night"}, width="100%"),
                    ui.input_select("mock_slot", "Draft position", slots),
                    ui.p("Simulated teams choose from your own rankings, so a mock does not predict who will be left "
                         "on the night.", class_="muted"),
                    ui.div(*mock_buttons, class_="buttons"),
                    ui.p(f"The saved mock cannot be resumed: {mock_problem}.", class_="flag") if mock_problem else None,
                    class_="panel mock-panel"),
                ui.div(
                    ui.h3("Real draft"),
                    ui.p("Sunday 3 January, 21:00. You make each pick on the FPL site and record it here."),
                    ui.p("Every pick is saved as you go. If this app stops, you can resume here or in the terminal "
                         "with draft.py.", class_="muted"),
                    ui.div(*real_buttons, class_="buttons"),
                    ui.p(f"The saved draft cannot be resumed: {real_problem}.", class_="flag") if real_problem else None,
                    class_="panel"),
                class_="start"),
            class_="page")

    def ready_to_open():
        if job.running and job.kind == "board":
            ui.notification_show("The board is being rebuilt. Wait for it to finish.", type="warning")
            return False
        return True

    @reactive.effect
    @reactive.event(input.mock_new)
    def _():
        if ready_to_open():
            slot = None if input.mock_slot() == "table" else int(input.mock_slot())
            attempt(lambda: store.start(True, mock_order(store.table_order(), slot), input.mock_opponents() == "auto"))

    @reactive.effect
    @reactive.event(input.mock_resume)
    def _():
        if ready_to_open():
            attempt(store.resume, True)

    @reactive.effect
    @reactive.event(input.real_new)
    def _():
        if ready_to_open():
            confirming.set("new")

    @reactive.effect
    @reactive.event(input.real_resume)
    def _():
        if ready_to_open():
            confirming.set("resume")

    # --- Confirming the order ---

    def confirm_screen(mode):
        state = store.saved(False)[0]
        order = state["order"] if mode == "resume" and state else store.table_order()
        warning = None
        if mode == "resume" and state and state["board_hash"] != store.load_players()[1]:
            warning = ui.div("The board has changed since this draft was saved, so recommendations may differ.",
                             class_="notice")
        elif mode == "new" and (state or store.saved(False)[1]):
            warning = ui.div("There is already a saved draft. Starting again keeps it as a backup file, but this app "
                             "will no longer resume it.", class_="notice")
        return ui.div(
            ui.h2("Check the round 1 order"),
            warning,
            ui.p("This must match the official draft room, which is always right. Edit it here if it differs."),
            ui.input_text("order_text", "First pick first, separated by commas", value=", ".join(order or []), width="100%"),
            ui.output_ui("order_preview"),
            ui.div(ui.input_action_button("order_ok", "It matches: open the draft", class_="btn-primary"),
                   ui.input_action_button("order_cancel", "Cancel", class_="btn-outline-secondary"), class_="buttons"),
            class_="page narrow")

    @render.ui
    def order_preview():
        try:
            return order_list(logic.parse_order(input.order_text(), OWNERS))
        except ValueError as e:
            return ui.p(str(e), class_="flag")

    @reactive.effect
    @reactive.event(input.order_ok)
    def _():
        def open_real():
            order = logic.parse_order(input.order_text(), OWNERS)
            if confirming.get() == "resume":
                store.resume(False, order)
            else:
                store.start(False, order)
        if ready_to_open() and attempt(open_real):
            confirming.set(None)

    @reactive.effect
    @reactive.event(input.order_cancel)
    def _():
        confirming.set(None)

    # --- Draft screen ---

    def draft_screen():
        with reactive.isolate():
            is_mock, auto = store.is_mock, store.auto_opponents
        return ui.div(
            ui.div("MOCK DRAFT: nothing here affects the real one", class_="mock-banner") if is_mock else None,
            ui.output_ui("status"),
            ui.div(
                ui.div(
                    ui.output_ui("recommendation"),
                    ui.div(
                        ui.div(ui.input_text("search", None, placeholder="Type a player's name", width="100%"), class_="search"),
                        ui.input_radio_buttons("position", None, ["All", *logic.POSITIONS], inline=True),
                        class_="toolbar"),
                    ui.output_ui("available"),
                    class_="panel main-panel"),
                ui.div(
                    ui.div(
                        ui.input_action_button("undo", "Undo to my last pick" if auto else "Undo last pick",
                                               class_="btn-outline-secondary btn-sm"),
                        ui.input_action_button("add", "Player not listed", class_="btn-outline-secondary btn-sm"),
                        None if is_mock else ui.input_action_button("sync", "Sync from site",
                                                                    class_="btn-outline-secondary btn-sm"),
                        ui.input_action_button("leave", "Leave draft", class_="btn-outline-secondary btn-sm"),
                        class_="buttons"),
                    ui.output_ui("my_squad"),
                    ui.output_ui("recent"),
                    class_="panel side-panel"),
                class_="draft-columns"),
            ui.output_ui("board"),
            class_="draft", **{"data-pick-event": ns("enter"), "data-search": ns("search")})

    @render.ui
    def status():
        store.watch()
        draft = req(store.session)
        if draft.is_complete:
            return ui.div(ui.strong("All 150 picks are in."), ui.span(f"Saved to {store.save_dir(store.is_mock)}\\draft_results.csv"),
                          class_="status complete")
        mine = draft.on_clock == ds.ME
        wait = draft.picks_until_mine()
        note = "" if mine else "You have no picks left" if wait is None else f"Your turn in {wait} pick{'s' if wait > 1 else ''}"
        i = len(draft.picks)
        return ui.div(
            ui.strong("Your pick" if mine else f"{draft.on_clock} is picking", class_="who"),
            ui.span(f"Round {logic.round_of(i)}, pick {i + 1} of {len(draft.slots)}"),
            ui.span(note),
            class_="status my-turn" if mine else "status",
            **{"data-token": store.token, "data-number": i + 1})

    @render.ui
    def recommendation():
        store.watch()
        draft = req(store.session)
        if draft.on_clock != ds.ME:
            return None
        best, eligible = logic.recommend(draft.order, draft.picks, draft.players)
        others = ", ".join(f"{p['name']} ({p['vor']:.1f})" for p in eligible[1:5])
        return ui.div(
            ui.div(
                ui.div("Recommended", class_="muted"),
                ui.div(best["name"], " ", position_badge(best["position"]), class_="best-name"),
                ui.div(f"{best['club']} · {best['ros_points']:.1f} points · VOR {best['vor']:.1f}"),
                flag(best),
                return_note(best),
                ui.div(f"Next best by VOR: {others}", class_="muted")),
            pick_button(ns, best, f"Pick {best['name']}", "btn btn-success btn-lg"),
            class_="recommendation")

    @render.ui
    def available():
        store.watch()
        draft = req(store.session)
        if draft.is_complete:
            return None
        position = input.position()
        query = input.search().strip()
        if query:
            players = logic.find_players(query, draft.players)
            if not players:
                return ui.p("No match. Check the spelling, or use “Player not listed”.", class_="muted")
        else:
            players = logic.rank_players(draft.players, draft.picks, logic.POSITIONS)
        if position != "All":
            players = [p for p in players if p["position"] == position]
        hint = None
        if query:
            hint = ui.p("Press Enter to record this player." if len(players) == 1 and position == "All" else
                        f"{len(players)} matches. Click Pick on the right one, or type more.", class_="muted hint")
        elif len(players) > ROWS_SHOWN:
            hint = ui.p(f"Best {ROWS_SHOWN} of {len(players)} available. Search to find anyone else.", class_="muted hint")
        return ui.div(hint, player_table(ns, players[:ROWS_SHOWN], draft))

    @render.ui
    def my_squad():
        store.watch()
        draft = req(store.session)
        reminder = None if store.is_mock else draft.goalkeeper_reminder()
        return ui.div(ui.h4("Your squad", ui.span(f"{len(draft.squad())}/{logic.N_ROUNDS}", class_="muted")),
                      squad_list(draft, ds.ME), ui.div(reminder, class_="notice") if reminder else None)

    @render.ui
    def recent():
        store.watch()
        draft = req(store.session)
        items = [ui.tags.li(ui.span(f"{i + 1}. {draft.slots[i]}: ", class_="muted"), draft.players[draft.picks[i]]["name"],
                            " ", position_badge(draft.players[draft.picks[i]]["position"]))
                 for i in range(len(draft.picks) - 1, max(-1, len(draft.picks) - 11), -1)]
        return ui.div(ui.h4("Last picks"), ui.tags.ul(*items, class_="recent") if items else ui.p("None yet", class_="muted"))

    @render.ui
    def board():
        store.watch()
        draft = req(store.session)
        return ui.div(final_squads(draft) if draft.is_complete else None, ui.h3("Draft board"), draft_grid(draft),
                      class_="panel")

    # --- Actions ---

    async def ready_for_next():
        await session.send_custom_message("draft-next", {"search": ns("search")})

    @reactive.effect
    @reactive.event(input.pick)
    async def _():
        click = input.pick()
        if attempt(store.pick, int(click["player"]), click["token"], int(click["number"])):
            await ready_for_next()

    @reactive.effect
    @reactive.event(input.enter)
    async def _():
        """Enter in the search box. Uses the text sent with it, not the possibly older list on screen."""
        press = input.enter()
        if store.session is None or not press["text"].strip():
            return
        matches = logic.find_players(press["text"], store.session.players)
        if len(matches) != 1:
            ui.notification_show(f"{len(matches) or 'No'} players match “{press['text']}”. Nothing was recorded.",
                                 type="warning", duration=4)
        elif attempt(store.pick, matches[0]["player_id"], press["token"], int(press["number"])):
            await ready_for_next()

    @reactive.effect
    @reactive.event(input.gk_ok)
    async def _():
        ui.modal_remove()
        if unconfirmed.get() and attempt(unconfirmed.get()):
            await ready_for_next()
        unconfirmed.set(None)

    @reactive.effect
    @reactive.event(input.undo)
    async def _():
        if store.session is None:
            return
        removed = []
        if attempt(lambda: removed.extend(store.undo(store.token, len(store.session.picks) + 1))):
            text = f"Undid {removed[-1]['name']}" + (f" and {len(removed) - 1} later picks" if len(removed) > 1 else "") \
                if removed else "Nothing to undo."
            ui.notification_show(text, duration=4)
            await ready_for_next()

    @reactive.effect
    @reactive.event(input.leave)
    def _():
        store.close()

    @reactive.effect
    @reactive.event(input.add)
    def _():
        if store.session is None or store.session.is_complete:
            return
        clubs = sorted({p["club"] for p in store.session.players.values()})
        ui.modal_show(ui.modal(
            ui.p(f"For a player who joined the game after the board was built. Recorded as {store.session.on_clock}'s "
                 "pick, with 0 points."),
            ui.input_text("add_name", "Name", width="100%"),
            ui.output_ui("add_similar"),
            ui.input_select("add_club", "Club", clubs),
            ui.input_select("add_position", "Position", logic.POSITIONS),
            title="Player not listed", easy_close=True,
            footer=ui.TagList(ui.modal_button("Cancel"),
                              ui.input_action_button("add_ok", "Record this pick", class_="btn-primary"))))

    @render.ui
    def add_similar():
        store.watch()
        name = input.add_name().strip()
        similar = logic.find_players(name, req(store.session).players)[:5] if name else []
        return ui.p("Already on the board: " + ", ".join(p["full_name"] for p in similar), class_="flag") if similar else None

    @reactive.effect
    @reactive.event(input.add_ok)
    async def _():
        if store.session is not None and attempt(store.add_player, input.add_name(), input.add_club(),
                                                 input.add_position(), store.token, len(store.session.picks) + 1):
            ui.modal_remove()
            await ready_for_next()

    @reactive.effect
    @reactive.event(input.sync)
    async def _():
        draft, token = store.session, store.token
        if draft is None:
            return
        number = len(draft.picks) + 1
        try:
            new_picks = await asyncio.to_thread(draft.fetch_new_site_picks)
        except ds.DraftError as e:
            ui.notification_show(str(e), type="error", duration=8)
            return
        if not new_picks:
            ui.notification_show("The site has no new picks.", duration=4)
            return
        synced.set((new_picks, token, number))
        ui.modal_show(ui.modal(
            ui.tags.ul(*[ui.tags.li(f"{i}. {draft.slots[i - 1]}: {draft.players[p]['name']} ({draft.players[p]['club']})")
                         for i, p in enumerate(new_picks, start=number)], class_="recent"),
            title=f"{len(new_picks)} new pick{'s' if len(new_picks) > 1 else ''} on the site",
            footer=ui.TagList(ui.modal_button("Cancel"),
                              ui.input_action_button("sync_ok", "Record these", class_="btn-primary"))))

    @reactive.effect
    @reactive.event(input.sync_ok)
    async def _():
        ui.modal_remove()
        if synced.get() and attempt(store.record_synced, *synced.get()):
            synced.set(None)
            await ready_for_next()
