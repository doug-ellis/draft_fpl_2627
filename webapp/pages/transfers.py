"""This week's transfers: who is worth picking up or dropping in each position, and the numbers behind it."""
import asyncio
from datetime import datetime, timezone

from shiny import module, reactive, render, req, ui

import draft_logic
import league_data as ld
import transfer_logic as tl

ME = ld.ME
ROWS_SHOWN = 40
PICK_UPS_SHOWN = 8
WEEKS_SHOWN = 6
RANKINGS = {"horizon": "Adjusted points until the redraft", "six": "Adjusted points, next 6 gameweeks",
            "next": "Adjusted points, next gameweek", "predicted": "Predicted points, next gameweek"}


def number(value, digits=1):
    return "–" if value is None else f"{value:.{digits}f}"



@module.ui
def page_ui():
    return ui.div(
        ui.output_ui("header"),
        ui.div(
            ui.input_select("rank_by", "Rank by", RANKINGS),
            ui.input_checkbox("fit_only", "Hide injured free agents", True),
            ui.input_action_button("refresh", "Refresh", class_="btn-outline-secondary btn-sm"),
            class_="controls"),
        ui.div(ui.output_ui("plan_view"), class_="panel plan-panel"),
        ui.output_ui("positions"),
        ui.navset_card_underline(
            ui.nav_panel("Line-up", ui.output_ui("my_team")),
            ui.nav_panel("All free agents",
                         ui.div(ui.input_text("find", None, placeholder="Search by name"),
                                ui.input_radio_buttons("position", None, ["All", *tl.POSITIONS], inline=True),
                                class_="toolbar"),
                         ui.output_ui("free_agents")),
            ui.nav_panel("Head to head", ui.output_ui("head_to_head")),
            ui.nav_panel("League", ui.output_ui("league")),
            id="tab"),
        class_="page wide")


# --- Pieces ---

def badge(position):
    return ui.span(position, class_=f"pos pos-{position}")


def points(value):
    return f"{value:.1f}"


def gain(value):
    return f"{value:+.1f}"


def when(moment):
    moment = moment.astimezone()
    return f"{moment:%a} {moment.day} {moment:%b, %H:%M}"


def countdown(moment, now):
    minutes = int((moment - now).total_seconds() // 60)
    if minutes < 60:
        return f"{minutes} min"
    hours = minutes // 60
    return f"{hours} hours" if hours < 48 else f"{hours // 24} days"


def news(player):
    text = player["news"] or ("" if player["status"] == "a" else f"status {player['status']}")
    return ui.div(f"⚠ {text}", class_="flag") if text else None


def fixture_strip(week, club, gws):
    cells = []
    for gw in gws:
        matches = week.fixtures.get((club, gw), [])
        difficulty = round(sum(m[2] for m in matches) / len(matches)) if matches else 0
        text = " + ".join(f"{opponent} ({venue})" for opponent, venue, _ in matches) or "no match"
        cells.append(ui.span(text, class_=f"fixture fdr-{difficulty}",
                             title=f"GW{gw}" + (f": FPL difficulty {difficulty} of 5" if matches else "")))
    return ui.span(*cells, class_="fixtures")


def transfers_text(week):
    """Whether the forecast counts this week's FPL transfers, and when to rerun it."""
    if week.forecast_gw != week.gw:
        return None  # a note already asks for a new forecast
    text = (f"The GW{week.gw} forecast counts FPL transfers up to {when(week.transfers_time)}." if week.transfers_time
            else f"The GW{week.gw} forecast does not count FPL transfers.")
    if week.waivers_open:
        text += (" Transfers build up until the deadline, so make the forecast again on the Data page shortly before "
                 "waivers close. It does not need a new scrape.")
    return text


def weeks_text(gws):
    return f"GW{gws[0]}" if len(gws) == 1 else f"GW{gws[0]}-{gws[-1]}"


def week_cell(week, player, gw):
    """The fixture, coloured by difficulty, over the forecast for that week."""
    matches = week.fixtures.get((player["club"], gw), [])
    difficulty = round(sum(m[2] for m in matches) / len(matches)) if matches else 0
    text = " + ".join(f"{opponent} ({venue})" for opponent, venue, _ in matches) or "no match"
    return ui.tags.td(ui.span(text, class_=f"fixture fdr-{difficulty}"), ui.div(points(player["points"][gw])),
                      class_="week-cell" if gw <= week.last_gw else "week-cell later")


def swap_line(week, player_out, player_in):
    out, new = week.players[player_out], week.players[player_in]
    return ui.div(badge(new["position"]), ui.span("Drop ", ui.strong(out["name"])),
                  ui.span("→", class_="muted"), ui.span("Add ", ui.strong(new["name"]), f" ({new['club']})"), class_="swap")


@module.server
def page_server(input, output, session):
    ns = session.ns
    loaded = reactive.value(None)  # a Week, or an error message
    plan = reactive.value(())  # ordered (player_out, player_in) pairs
    chosen = reactive.value({})  # half a move: {"in": player_id} or {"out": player_id}
    on_page = reactive.calc(lambda: session.root_scope().input.page() == "transfers")

    # --- Loading ---

    @reactive.poll(lambda: max((p.stat().st_mtime for p in ld.PREDICTIONS_DIR.glob("predicted_horizon_*.csv")), default=0), 5)
    def forecast_changed():
        return datetime.now()

    async def load(force):
        try:
            loaded.set(await asyncio.to_thread(lambda: ld.build_week(ld.live.get(force))))
        except (ld.DataError, OSError) as e:
            loaded.set(str(e))
        except (KeyError, TypeError, ValueError, StopIteration) as e:
            loaded.set(f"The FPL site's data was not in the expected form ({type(e).__name__}: {e}).")

    @reactive.effect
    async def _():
        forecast_changed()
        if on_page():
            reactive.invalidate_later(ld.CACHE_SECONDS)
            await load(False)

    @reactive.effect
    @reactive.event(input.refresh)
    async def _():
        await load(True)
        if ld.live.error is None:
            ui.notification_show("Up to date.", duration=2)

    @reactive.calc
    def week():
        return req(loaded.get() if isinstance(loaded.get(), ld.Week) else None)

    @reactive.calc
    def shown():
        """The gameweeks in the player tables."""
        return week().next_gws(WEEKS_SHOWN)

    @reactive.calc
    def gws():
        """Those that count for the current squad: they stop at the redraft."""
        return week().horizon(WEEKS_SHOWN)

    @reactive.calc
    def evaluated():
        """(steps, squad after the plan)."""
        return tl.evaluate_plan(week().squads[ME], plan.get(), week().players, gws())

    def is_fit(player_id):
        w = week()
        return w.players[player_id]["availability"][w.gw] >= tl.FIT_CHANCE

    @reactive.calc
    def scores():
        """player_id -> the number players are ranked by."""
        w, weeks = week(), gws()
        rank = {"horizon": lambda p: tl.horizon_points(p, weeks), "six": lambda p: tl.horizon_points(p, shown()),
                "next": lambda p: p["points"][w.gw],
                "predicted": lambda p: p["before_fixtures"].get(w.gw, 0.0)}[input.rank_by()]
        return {i: rank(p) for i, p in w.players.items()}

    def shown_free_agents():
        return [i for i in week().free_agents if not input.fit_only() or is_fit(i)]

    # --- Header ---

    @render.ui
    def header():
        state = loaded.get()
        if state is None:
            return ui.div(ui.h2("Transfers"), ui.p("Loading live league data..."))
        if isinstance(state, str):
            return ui.div(ui.h2("Transfers"), ui.div(state, class_="notice"))
        reactive.invalidate_later(60)
        now = datetime.now(timezone.utc)
        position = state.waiver_order.index(ME) + 1
        if state.waivers_open:
            phase = [ui.strong(f"Waivers close in {countdown(state.waivers_time, now)}"), ui.span(when(state.waivers_time))]
        elif now < state.deadline:
            phase = [ui.strong(f"Free agents until the deadline, in {countdown(state.deadline, now)}"),
                     ui.span(when(state.deadline))]
        else:
            phase = [ui.strong("Deadline passed"), ui.span("Press Refresh")]
        facts = [
            ui.div(*phase, class_="fact lead"),
            ui.div(ui.strong(f"{position} of {len(state.waiver_order)}"), ui.span("your waiver position"), class_="fact"),
            ui.div(ui.strong(state.opponent or "None"), ui.span(f"your GW{state.gw} opponent"), class_="fact"),
            ui.div(ui.strong(f"GW{state.forecast_gw}"), ui.span(f"forecast made {when(state.forecast_time)}"), class_="fact"),
        ]
        notes = [ui.div(note, class_="notice") for note in state.notes]
        if ld.live.error:
            age = int((now.timestamp() - ld.live.fetched_at) / 60)
            notes.insert(0, ui.div(f"The FPL site could not be reached. Showing data from {age} minutes ago.", class_="notice"))
        transfers = transfers_text(state)
        return ui.div(ui.h2(f"Gameweek {state.gw} transfers"), ui.div(*facts, class_="facts"),
                      ui.p(transfers, class_="muted") if transfers else None, *notes)

    # --- Players, by position ---

    def stats_head():
        w = week()
        return ui.tags.thead(ui.tags.tr(
            ui.tags.th("Player"),
            ui.tags.th("Predicted", ui.div(f"GW{w.gw}", class_="muted"), class_="num", title="Before the fixture or injuries"),
            *[ui.tags.th(f"GW{gw}", ui.div("adjusted" if gw <= w.last_gw else "after redraft", class_="muted"),
                         class_="week-cell" if gw <= w.last_gw else "week-cell later") for gw in shown()],
            ui.tags.th("FPL transfers in", class_="num", title="Managers in the main FPL game adding them this week"),
            ui.tags.th("")))

    def stats_row(player_id, side, note=None, show_position=False):
        """side: "in" for a player to pick up, "out" for one of mine."""
        w = week()
        p = w.players[player_id]
        planned = any(player_id in move for move in plan.get())
        picked = chosen.get().get(side) == player_id
        label = "Cancel" if picked else "Add" if side == "in" else "Drop"
        return ui.tags.tr(
            ui.tags.td(badge(p["position"]) if show_position else None,
                       ui.tags.button(p["name"], type="button", class_="player-link", title="Show the details",
                                      **{"data-event": ns("details"), "data-player": player_id}),
                       " ", ui.span(p["club"], class_="muted"), news(p),
                       ui.div("⚠ On waivers", class_="flag") if p["on_waivers"] and not w.waivers_open else None,
                       ui.div(note, class_="muted") if note else None, class_="player-cell"),
            ui.tags.td("–" if p["no_forecast"] else points(p["before_fixtures"].get(w.gw, 0.0)), class_="num"),
            *[week_cell(w, p, gw) for gw in shown()],
            ui.tags.td("–" if p["transfers_in"] is None else f"{p['transfers_in']:,}", class_="num"),
            ui.tags.td(ui.tags.button(label, type="button", class_="btn btn-sm " + ("btn-success" if picked else "btn-pick"),
                                      **{"data-event": ns("choose"), "data-side": side, "data-player": player_id}),
                       ui.div("In plan", class_="muted") if planned else None, class_="action"),
            class_="picked" if picked else None)

    @render.ui
    def positions():
        w, score = week(), scores()
        available = shown_free_agents()
        reset = f" The GW{w.redraft_gw} redraft resets every squad, so later weeks are only a guide." \
            if w.redraft_gw and w.redraft_gw > w.gw else ""
        cards = [ui.p(f"Predicted is the forecast before the fixture. Adjusted allows for the fixture and injuries.{reset} "
                      "Click a player for their matches and how the forecast is made up.", class_="muted")]
        width = len(shown()) + 4
        for position in tl.POSITIONS:
            mine = [i for i in w.squads[ME] if w.players[i]["position"] == position]
            pick_ups, drops, keeps = tl.compare_position(
                mine, [i for i in available if w.players[i]["position"] == position], score)

            def group(title, rows):
                return [ui.tags.tr(ui.tags.td(title, colspan=str(width)), class_="divider"), *rows]

            body = group("Pick up: the best free agents", [
                stats_row(i, "in", f"Ranks above {beats} of your {len(mine)}" if beats else "Ranks below all of yours")
                for i, beats in pick_ups[:PICK_UPS_SHOWN]] or [ui.tags.tr(ui.tags.td("None available.", colspan=str(width)))])
            if drops:
                body += group("Consider dropping: your weakest first", [
                    stats_row(i, "out", f"{better} free agent{'s rank' if better > 1 else ' ranks'} higher") for i, better in drops])
            if keeps:
                body += group("Keep: no free agent ranks higher", [stats_row(i, "out") for i, _ in keeps])
            cards.append(ui.div(ui.h3(badge(position), {"GK": "Goalkeepers", "DEF": "Defenders", "MID": "Midfielders",
                                                        "FWD": "Forwards"}[position]),
                                ui.div(ui.tags.table(stats_head(), ui.tags.tbody(*body), class_="players stats"),
                                       class_="scroll-x"), class_="panel position"))
        cards.append(ui.p("A player forecast 3 or more is typically 3-4 points out in any one week, so treat small "
                          "differences as level.", class_="muted"))
        return ui.div(*cards)

    @reactive.effect
    @reactive.event(input.choose)
    def _():
        """Half a move is kept until the other half is chosen in the same position."""
        w, side, player_id = week(), input.choose()["side"], int(input.choose()["player"])
        other = "out" if side == "in" else "in"
        ui.modal_remove()
        if chosen.get().get(side) == player_id:
            chosen.set({})
            return
        partner = chosen.get().get(other)
        name, position = w.players[player_id]["name"], w.players[player_id]["position"]
        if partner is None or w.players[partner]["position"] != position:
            chosen.set({side: player_id})
            ui.notification_show(f"Now choose a {position} to {'drop for' if side == 'in' else 'replace'} {name}.",
                                 duration=5, id="choose")
            return
        chosen.set({})
        pair = (partner, player_id) if side == "in" else (player_id, partner)
        if pair in plan.get():
            ui.notification_show("That move is already in your plan.", type="warning", duration=4, id="choose")
        else:
            plan.set((*plan.get(), pair))
            ui.notification_show(f"Added to your plan: drop {w.players[pair[0]]['name']}, add {w.players[pair[1]]['name']}.",
                                 duration=4, id="choose")

    # --- One player ---

    @reactive.effect
    @reactive.event(input.details)
    def _():
        w, weeks = week(), gws()
        p = w.players[int(input.details()["player"])]
        forecast = []
        for gw in shown():
            base, final, playing = p["before_fixtures"].get(gw, 0.0), p["points"][gw], p["availability"][gw]
            adjusted = final / playing if playing else None
            forecast.append(ui.tags.tr(
                ui.tags.td(f"GW{gw}"), ui.tags.td(fixture_strip(w, p["club"], [gw])), ui.tags.td(number(base), class_="num"),
                ui.tags.td(f"×{adjusted / base:.2f}" if adjusted is not None and base >= 0.1 else "–", class_="num"),
                ui.tags.td(f"{playing:.0%}", class_="num"), ui.tags.td(ui.strong(points(final)), class_="num")))
        log = [ui.tags.tr(
            ui.tags.td(f"GW{m['gw']}"), ui.tags.td(f"{m['opponent']} ({m['venue']})"),
            *[ui.tags.td(number(m[key], digits), class_="num") for key, digits in (
                ("minutes", 0), ("points", 0), ("goals", 0), ("assists", 0), ("xg", 2), ("xa", 2), ("clean_sheets", 0),
                ("xgc", 2), ("dc", 0), ("saves", 0), ("bonus", 0))]) for m in reversed(p["matches"][-8:])]
        rivals = []
        if p["owner"] is None:
            ahead = w.waiver_order[:w.waiver_order.index(ME)] if w.waivers_open else [o for o in w.waiver_order if o != ME]
            for owner in ahead:
                low = tl.weakest(w.squads[owner], w.players, p["position"], weeks)
                if low is not None:
                    rivals.append(f"{owner}: {w.players[low]['name']} {points(tl.horizon_points(w.players[low], weeks))}")

        def table(headings, rows):
            return ui.div(ui.tags.table(ui.tags.thead(ui.tags.tr(*[
                ui.tags.th(h, class_="num" if i > 1 else None) for i, h in enumerate(headings)])), ui.tags.tbody(*rows),
                class_="players"), class_="scroll-x")

        ui.modal_show(ui.modal(
            ui.p(badge(p["position"]), " ", p["club"], f" · {p['owner']}'s player" if p["owner"] else " · Free agent"), news(p),
            ui.h4("Forecast"),
            table(["", "Fixture", "Before fixture", "Fixture effect", "Chance of playing", "Points"], forecast),
            ui.h4("Latest matches"),
            table(["", "Opponent", "Mins", "Pts", "G", "A", "xG", "xA", "CS", "xGC", "DC", "Saves", "Bonus"], log)
            if log else ui.p("No matches this season.", class_="muted"),
            ui.TagList(ui.h4("Who else might want them"),
                       ui.p(("Teams ahead of you on waivers" if w.waivers_open else "Other teams")
                            + f", with their weakest {p['position']} by forecast for {weeks_text(weeks)} "
                            f"(this player: {points(tl.horizon_points(p, weeks))}). " + ", ".join(rivals) + "."))
            if rivals else None,
            title=p["name"], size="l", easy_close=True))

    # --- Plan ---

    @render.ui
    def plan_view():
        w, weeks = week(), gws()
        steps, _ = evaluated()
        half = chosen.get()
        waiting = None
        if half:
            side, player_id = next(iter(half.items()))
            p = w.players[player_id]
            waiting = ui.p(ui.strong(f"{'Adding' if side == 'in' else 'Dropping'} {p['name']}. "),
                           f"Now choose a {p['position']} to {'drop' if side == 'in' else 'add'}.", class_="waiting")
        if not steps:
            return ui.div(ui.h3("Your plan"), waiting or ui.p(
                "Press Add on a free agent and Drop on one of your players in the same position, in either order.", class_="muted"))
        rows = []
        for i, step in enumerate(steps):
            if step["problem"]:
                note = ui.div(f"⚠ {step['problem']}", class_="flag")
            else:
                out, new = (tl.horizon_points(w.players[step[side]], weeks) for side in ("out", "in"))
                note = ui.div(f"Backup, if move {step['backup_for']} fails. " if step["backup_for"] else None,
                              f"Forecast {points(new)} v {points(out)}, {weeks_text(weeks)} ({gain(new - out)})", class_="muted")
            buttons = [("up", "Move up", "↑", i > 0), ("down", "Move down", "↓", i < len(steps) - 1),
                       ("remove", "Remove", "✕", True)]
            rows.append(ui.tags.li(
                ui.div(swap_line(w, step["out"], step["in"]), note),
                ui.div(*[ui.tags.button(symbol, type="button", class_="btn btn-sm btn-outline-secondary",
                                        disabled=None if enabled else "", **{
                                            "aria-label": label, "data-event": ns("edit"), "data-action": action,
                                            "data-index": i, "data-size": len(steps)})
                         for action, label, symbol, enabled in buttons], class_="buttons")))
        text = "\n".join(f"{i}. Drop {w.players[s['out']]['name']}, add {w.players[s['in']]['name']}"
                         for i, s in enumerate(steps, start=1))
        return ui.div(
            ui.h3("Your plan"), waiting, ui.tags.ol(*rows, class_="plan"),
            ui.tags.pre(text, id=ns("plan_text"), hidden=""),
            ui.div(ui.tags.button("Copy list", type="button", class_="btn btn-sm btn-outline-secondary",
                                  **{"data-copy": ns("plan_text")}),
                   ui.input_action_button("clear", "Clear plan", class_="btn-outline-secondary btn-sm"), class_="buttons"),
            ui.p("Enter these on the FPL site in this order. Nothing is sent from here. For a backup, choose the same player "
                 "to drop again.", class_="muted"))

    @reactive.effect
    @reactive.event(input.edit)
    def _():
        click, items = input.edit(), list(plan.get())
        i = int(click["index"])
        if int(click["size"]) != len(items):
            return  # a second click on a list that has already changed
        if click["action"] == "remove":
            items.pop(i)
        else:
            j = i - 1 if click["action"] == "up" else i + 1
            if not 0 <= j < len(items):
                return
            items[i], items[j] = items[j], items[i]
        plan.set(tuple(items))

    @reactive.effect
    @reactive.event(input.clear)
    def _():
        plan.set(())

    # --- Line-up ---

    def player_rows(w, ids, weeks):
        rows = []
        for i in ids:
            p = w.players[i]
            rows.append(ui.tags.tr(
                ui.tags.td(badge(p["position"])), ui.tags.td(ui.strong(p["name"]), " ", ui.span(p["club"], class_="muted"), news(p)),
                ui.tags.td(points(p["points"][w.gw]), class_="num"),
                ui.tags.td(points(tl.horizon_points(p, weeks)), class_="num") if len(weeks) > 1 else None,
                ui.tags.td(fixture_strip(w, p["club"], weeks))))
        return rows

    def table_head(w, weeks):
        return ui.tags.thead(ui.tags.tr(
            ui.tags.th("Pos"), ui.tags.th("Player"), ui.tags.th(f"GW{w.gw}", class_="num"),
            ui.tags.th(weeks_text(weeks), class_="num") if len(weeks) > 1 else None, ui.tags.th("Fixtures")))

    @render.ui
    def my_team():
        w, weeks = week(), gws()
        squad = evaluated()[1]
        total, starters, (d, m, f) = tl.best_xi(squad, w.players, w.gw)
        bench = sorted((i for i in squad if i not in starters),
                       key=lambda i: (w.players[i]["position"] == "GK", -w.players[i]["points"][w.gw]))
        return ui.div(
            ui.p(ui.strong(f"{d}-{m}-{f}, {points(total)} points"), f" is your best XI for GW{w.gw}"
                 + (", after your plan." if plan.get() else ".")),
            ui.div(ui.tags.table(table_head(w, weeks), ui.tags.tbody(
                *player_rows(w, starters, weeks),
                ui.tags.tr(ui.tags.td(ui.strong("Bench, in order"), colspan="5"), class_="divider"),
                *player_rows(w, bench, weeks)), class_="players"), class_="scroll-x"),
            ui.p("Fixture colours run from green (easy) to red (hard), using FPL's own difficulty ratings.", class_="muted"))

    # --- Free agents ---

    @render.ui
    def free_agents():
        w, score = week(), scores()
        query = input.find().strip()
        if query:  # finds injured players too
            available = {i: {**w.players[i], "vor": 0} for i in w.free_agents}
            ids = [p["player_id"] for p in draft_logic.find_players(query, available)]
        else:
            ids = shown_free_agents()
        if input.position() != "All":
            ids = [i for i in ids if w.players[i]["position"] == input.position()]
        ids = sorted(ids, key=lambda i: -score[i])
        if not ids:
            return ui.p("No free agents match.", class_="muted")
        rows = [stats_row(i, "in", show_position=True) for i in ids[:ROWS_SHOWN]]
        return ui.div(ui.div(ui.tags.table(stats_head(), ui.tags.tbody(*rows), class_="players stats"), class_="scroll-x"),
                      ui.p(f"Showing {len(rows)} of {len(ids)}.", class_="muted"))

    # --- Head to head ---

    @render.ui
    def head_to_head():
        w = week()
        if not w.opponent:
            return ui.p("There is no opponent this week.")
        sides = {ME: evaluated()[1], w.opponent: w.squads[w.opponent]}
        totals = {owner: tl.best_xi(squad, w.players, w.gw)[0] for owner, squad in sides.items()}
        split = {owner: tl.position_points(squad, w.players, w.gw) for owner, squad in sides.items()}
        largest = max(max(s.values()) for s in split.values()) or 1
        lead = totals[ME] - totals[w.opponent]
        verdict = "level" if abs(lead) < 0.05 else f"{abs(lead):.1f} points {'ahead' if lead > 0 else 'behind'}"
        bars = [ui.div(
            ui.span(points(split[ME][pos]), class_="num"),
            ui.div(ui.div(style=f"width:{100 * split[ME][pos] / largest:.0f}%", class_="bar mine-bar"), class_="track left"),
            badge(pos),
            ui.div(ui.div(style=f"width:{100 * split[w.opponent][pos] / largest:.0f}%", class_="bar"), class_="track"),
            ui.span(points(split[w.opponent][pos])), class_="versus") for pos in tl.POSITIONS]
        columns = []
        for owner, squad in sides.items():
            starters = tl.best_xi(squad, w.players, w.gw)[1]
            columns.append(ui.div(ui.h4(owner, ui.span(f"{points(totals[owner])} pts", class_="muted")),
                                  ui.tags.table(ui.tags.tbody(*[ui.tags.tr(
                                      ui.tags.td(badge(w.players[i]["position"])),
                                      ui.tags.td(w.players[i]["name"], news(w.players[i])),
                                      ui.tags.td(points(w.players[i]["points"][w.gw]), class_="num")) for i in starters]),
                                      class_="players")))
        return ui.div(
            ui.p(ui.strong(f"You are forecast {verdict}"), f" of {w.opponent} in GW{w.gw}" if verdict != "level" else
                 f" with {w.opponent} in GW{w.gw}", ". Each side is its best XI from current squads."),
            ui.div(ui.div(ui.strong(ME), ui.strong(w.opponent), class_="versus-names"), *bars, class_="versus-chart"),
            ui.div(*columns, class_="two-columns"))

    # --- League ---

    @render.ui
    def league():
        w, weeks = week(), gws()
        squads = {**w.squads, ME: evaluated()[1]}
        split = {owner: tl.position_points(squad, w.players, w.gw) for owner, squad in squads.items()}
        totals = {owner: tl.xi_points(squad, w.players, weeks) for owner, squad in squads.items()}
        ranks = {pos: sorted((split[o][pos] for o in squads), reverse=True) for pos in tl.POSITIONS}
        rows = []
        for owner in sorted(squads, key=lambda o: -totals[o][w.gw]):
            cells = []
            for pos in tl.POSITIONS:
                rank = ranks[pos].index(split[owner][pos]) + 1
                shade = "strong-cell" if rank <= 3 else "weak-cell" if rank > len(squads) - 3 else None
                cells.append(ui.tags.td(points(split[owner][pos]), ui.span(f" #{rank}", class_="muted"), class_=f"num {shade or ''}"))
            rows.append(ui.tags.tr(
                ui.tags.td(ui.strong(owner)), ui.tags.td(points(totals[owner][w.gw]), class_="num"),
                ui.tags.td(points(sum(totals[owner].values())), class_="num") if len(weeks) > 1 else None, *cells,
                ui.tags.td(str(w.waiver_order.index(owner) + 1), class_="num"), class_="mine" if owner == ME else None))
        recent = [ui.tags.tr(ui.tags.td(f"GW{m['gw']}"), ui.tags.td(m["owner"]), ui.tags.td("Added ", ui.strong(m["in"])),
                             ui.tags.td(f"Dropped {m['out']}"), ui.tags.td(m["kind"], class_="muted")) for m in w.moves]
        return ui.div(
            ui.h4("Best XI by team"),
            ui.div(ui.tags.table(ui.tags.thead(ui.tags.tr(
                ui.tags.th("Team"), ui.tags.th(f"GW{w.gw}", class_="num"),
                ui.tags.th(weeks_text(weeks), class_="num") if len(weeks) > 1 else None,
                *[ui.tags.th(f"{pos}, GW{w.gw}", class_="num") for pos in tl.POSITIONS], ui.tags.th("Waiver order", class_="num"))),
                ui.tags.tbody(*rows), class_="players league"), class_="scroll-x"),
            ui.p("Green is among the best three teams in that position, red among the worst three. Totals depend on how many "
                 "of each position start.", class_="muted"),
            ui.h4("Latest moves"),
            ui.div(ui.tags.table(ui.tags.tbody(*recent), class_="players"), class_="scroll-x") if recent else
            ui.p("None to show.", class_="muted"))
