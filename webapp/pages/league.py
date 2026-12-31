"""The public League page: fun stats from FPL's own data. Visitors see this without logging in."""
import asyncio
import math
from dataclasses import dataclass

import requests
from shiny import module, reactive, render, req, ui

import league_data as ld
import league_history
import league_stats as stats
from gameweek_points import gameweek_points
from squad_selection import get_owner_dict

MOVES_SHOWN = 10
AWARDS = {"top_score": "Top score", "unluckiest_loss": "Unluckiest loss", "luckiest_win": "Luckiest win",
          "biggest_thrashing": "Biggest thrashing"}
SWAP_AWARDS = {"best_pickup": "Best pickup", "worst_drop": "Worst drop"}
NO_PLAYER_DATA = "FPL's player data could not be loaded just now. Try again in a few minutes."


@module.ui
def page_ui():
    return ui.div(
        ui.output_ui("header"),
        ui.div(ui.div(ui.h3("Weekly awards"), ui.input_select("gw", None, [], width="10rem"), class_="award-head"),
               ui.output_ui("awards"), class_="panel league-section"),
        ui.div(ui.h3("Expected league table"), ui.output_ui("luck"), class_="panel league-section"),
        ui.div(ui.h3("Transfer hall of fame and shame"),
               ui.p("Points scored after each move, on the bench or not.", class_="muted"),
               ui.navset_underline(ui.nav_panel(f"Per week ({stats.MIN_GWS_PER_WEEK}+ weeks)", ui.output_ui("moves_per_week")),
                                   ui.nav_panel(f"First {stats.EARLY_GWS} weeks", ui.output_ui("moves_early"))),
               class_="panel league-section"),
        ui.div(ui.h3("Draft report"),
               ui.navset_underline(ui.nav_panel("First draft", ui.output_ui("first_draft")),
                                   ui.nav_panel("Full draft report",
                                                ui.div(ui.input_select("drafter", "Team", sorted(get_owner_dict().values()),
                                                                       width="12rem"), class_="tab-note"),
                                                ui.output_ui("full_draft")),
                                   ui.nav_panel("Redraft", ui.p("Coming soon: the first report arrives after GW22.",
                                                                class_="muted tab-note"))),
               class_="panel league-section"),
        class_="page")


# --- Data ---

@dataclass
class League:
    results: list
    last_gw: int | None  # the latest finished gameweek
    players: dict  # draft player ID -> (name, club)
    pickups: list | None  # None: could not be loaded
    drops: list | None
    drafted: list | None
    swaps: list | None


def build_league(raw, points_source=gameweek_points, history_dir=league_history.HISTORY_DIR):
    owner_names = {int(entry): name for entry, name in get_owner_dict().items()}
    results = stats.finished_results(raw["details"], owner_names)
    last_gw = max((r["gw"] for r in results), default=None)
    clubs = {t["id"]: t["short_name"] for t in raw["bootstrap"]["teams"]}
    players = {e["id"]: (e["web_name"], clubs[e["team"]]) for e in raw["bootstrap"]["elements"]}
    league = League(results, last_gw, players, None, None, None, None)
    if last_gw is None or raw["classic"] is None:
        return league
    try:
        points = points_source.get(range(1, last_gw + 1), raw["bootstrap"]["elements"], raw["classic"]["elements"])
    except (requests.RequestException, ValueError, KeyError):
        return league
    draft_gws = sorted(d["event"] for d in raw["details"]["league"]["drafts"])
    if raw["transactions"] is not None and raw.get("trades") is not None:
        transactions = league_history.merged("transactions", raw["transactions"], history_dir)
        history = stats.squad_moves(transactions,
                                    league_history.merged("trades", raw["trades"], history_dir), owner_names)
        league.pickups, league.drops = stats.transfer_verdicts(history, points, draft_gws, last_gw)
        league.swaps = stats.weekly_swaps(transactions, history, points, owner_names, last_gw)
        first_draft_ends = min([last_gw, *(gw - 1 for gw in draft_gws if gw > 1)])
        league.drafted = stats.squad_report(league_history.read_original_squads(history_dir), points, owner_names,
                                            first_draft_ends, history)
    return league


# --- Pieces ---

def award_card(name, rows):
    details = {"top_score": lambda r: f"{r['points']} points",
               "unluckiest_loss": lambda r: f"scored {r['points']} and still lost to {r['rival']} ({r['rival_points']})",
               "luckiest_win": lambda r: f"only {r['points']}, but beat {r['rival']} ({r['rival_points']})",
               "biggest_thrashing": lambda r: f"beat {r['rival']} {r['points']}–{r['rival_points']}"}
    return ui.div(ui.div(AWARDS[name], class_="muted"),
                  *[ui.div(ui.strong(r["owner"]), ui.span(details[name](r)), class_="fact") for r in rows], class_="award")


def place_change(row):
    """An arrow and a number: how many places higher or lower the team would be in the expected table."""
    change = row["place"] - row["deserved_place"]
    if not change:
        return ui.span("–", class_="place-change")
    return ui.span(f"{'▲' if change > 0 else '▼'}{abs(change)}", class_=f"place-change {'up' if change > 0 else 'down'}")


def luck_chart(rows):
    """A row for each team, in the order given: a dot for actual points, a dot for deserved, and a line between them.
    Hovering over a row, or tapping it, shows the exact numbers."""
    values = [r[kind] for r in rows for kind in ("actual", "deserved")]
    step = next(s for s in (1, 2, 5, 10, 20, 50) if (max(values) - min(values)) / s <= 5)
    low = math.floor(min(values) / step) * step
    high = max(math.ceil(max(values) / step) * step, low + step)

    def place(value):
        return f"{(value - low) / (high - low) * 100:.2f}%"

    def lane(r):
        left, right = sorted((r["actual"], r["deserved"]))
        places = f"Place: {r['place']} actual, {r['deserved_place']} deserved"
        points = f"Points: {r['actual']} actual, {r['deserved']:.1f} deserved, {r['luck']:+.1f} luck"
        return ui.div(
            ui.span(place_change(r), ui.span(r["owner"]), class_="luck-name"),
            ui.div(ui.span(class_="stick", style=f"left: {place(left)}; right: calc(100% - {place(right)})"),
                   ui.span(class_="dot deserved", style=f"left: {place(r['deserved'])}"),
                   ui.span(class_="dot actual", style=f"left: {place(r['actual'])}"), class_="lane"),
            ui.div(ui.strong(r["owner"]), ui.div(points), ui.div(places), class_="tip"),
            class_="luck-row tip-row", tabindex="0", role="img", aria_label=f"{r['owner']}. {points}. {places}")
    ticks = [ui.span(tick, style=f"left: {place(tick)}") for tick in range(low, high + 1, step)]
    grid = [ui.span(class_="grid-line", style=f"left: {place(tick)}") for tick in range(low, high + 1, step)]
    return ui.div(
        ui.div(ui.span(ui.span(class_="dot actual"), "Actual"), ui.span(ui.span(class_="dot deserved"), "Deserved"),
               class_="luck-legend"),
        ui.div(ui.div(*grid, class_="luck-grid"), *[lane(r) for r in rows], class_="luck-rows tip-rows"),
        ui.div(ui.span(), ui.div(*ticks, class_="luck-ticks"), class_="luck-row"),
        ui.div("League points", class_="luck-axis-title"), class_="luck-chart")


def weeks(first, last):
    return f"GW{first}" if first == last else f"GW{first}–{last}"


def move_bar(name, detail, points, longest, digits):
    """One transfer: who, then a bar for the points. longest: the points that fill the whole width."""
    width = max(points, 0) / longest * 100 if longest > 0 else 0
    return ui.div(ui.div(ui.div(name), ui.div(detail, class_="muted")),
                  ui.div(ui.div(class_="move-fill", style=f"width: {width:.1f}%")),
                  ui.strong(f"{points:.{digits}f}", class_="move-points"), class_="move")


def swap_card(name, rows, player, longest):
    """The award, then a bar for each player in the swap. player: ID -> how to show him. longest: as in `move_bar`."""
    def swap(r):
        sides = [ui.div(move_bar(player(r["in"]), "Picked up", r["in_points"], longest, 0), class_="picked-up"),
                 ui.div(move_bar(player(r["out"]), "Dropped", r["out_points"], longest, 0), class_="dropped")]
        points = f"{abs(r['gain'])} point{'' if abs(r['gain']) == 1 else 's'}"
        return ui.div(ui.div(ui.strong(r["owner"]), ui.span(f"{'gained' if r['gain'] > 0 else 'lost'} {points}"), class_="fact"),
                      *(sides if name == "best_pickup" else sides[::-1]))
    return ui.div(ui.div(SWAP_AWARDS[name], class_="muted"), *[swap(r) for r in rows], class_=f"award {name}")


SPLIT_LEGEND = ui.div(ui.span(ui.span(class_="dot kept"), "While on the team"),
                      ui.span(ui.span(class_="dot after"), "After leaving"), class_="split-legend")


def change_note(changes):
    """For example "Dropped GW5, back GW9". Empty if the team never let him go."""
    text = ", ".join(f"{kind} GW{gw}" for gw, kind in changes)
    return text[:1].upper() + text[1:]


def split_bar(title, name, detail, row, longest):
    """A bar in two colours: points while the team had the player, then points after he left."""
    parts = [ui.div(class_=kind, style=f"width: {row[kind] / longest * 100:.1f}%") for kind in ("kept", "after")
             if row[kind] > 0 and longest > 0]
    split = f"{row['kept']} while on the team, {row['after']} after leaving"
    return ui.div(ui.div(ui.div(name), ui.div(detail, class_="muted")), ui.div(*parts, class_="split"),
                  ui.strong(row["points"], class_="move-points"),
                  ui.div(ui.strong(title), ui.div(split), class_="tip"),
                  class_="move tip-row", tabindex="0", role="img", aria_label=f"{title}: {row['points']} points. {split}")


def week_chart(week):
    """An upright bar for each team's score, best first: green for a win, red for a loss, grey for a draw."""
    outcomes = {3: ("won", "Beat", "W"), 1: ("drew", "Drew with", "D"), 0: ("lost", "Lost to", "L")}
    longest = max(r["points"] for r in week)

    def column(r):
        kind, verb, letter = outcomes[r["league_points"]]
        height = max(r["points"], 0) / longest * 100 if longest > 0 else 0
        result = f"{verb} {r['rival']} ({r['rival_points']})"
        return ui.div(
            ui.div(ui.strong(r["points"]), ui.div(class_="move-fill", style=f"height: {height:.1f}%"), class_="week-plot"),
            ui.div(ui.strong(r["owner"]), class_="week-name"),
            ui.div(result, class_="muted week-result"), ui.div(letter, class_="muted week-letter"),
            ui.div(ui.strong(f"{r['owner']}: {r['points']}"), ui.div(result), class_="tip"),
            class_=f"week-bar tip-row {kind}", tabindex="0", role="img", aria_label=f"{r['owner']}: {r['points']} points. {result}")
    return ui.div(*[column(r) for r in sorted(week, key=lambda r: -r["points"])], class_="week-chart tip-rows")


@module.server
def page_server(input, output, session):
    loaded = reactive.value(None)  # a League, or an error message

    @reactive.effect
    async def _():
        reactive.invalidate_later(ld.CACHE_SECONDS)
        try:
            loaded.set(await asyncio.to_thread(lambda: build_league(ld.live.get())))
        except Exception as e:  # visitors must never see an error trace
            print(f"League page: {type(e).__name__}: {e}")
            loaded.set("The league data could not be loaded just now. Try again in a few minutes.")

    @reactive.calc
    def league():
        return req(loaded.get() if isinstance(loaded.get(), League) else None)

    @reactive.calc
    def last_gw():
        return req(league().last_gw)

    @reactive.effect
    def _():
        gw = last_gw()  # changes only when another gameweek finishes, so a visitor's choice is kept
        ui.update_select("gw", choices={str(g): f"Gameweek {g}" for g in range(gw, 0, -1)}, selected=str(gw))

    def coming_soon():
        """A note while no gameweek has finished, else None."""
        return ui.p("Coming soon: after the first gameweek.", class_="muted") if league().last_gw is None else None

    @render.ui
    def header():
        state = loaded.get()
        if state is None:
            text = ui.p("Loading...")
        elif isinstance(state, str):
            text = ui.div(state, class_="notice")
        else:
            text = ui.p(f"Up to gameweek {state.last_gw}" if state.last_gw else "The season has not started.",
                        class_="muted")
        return ui.div(ui.h2("Cottenham Conference League"), text)

    def swap_awards(gw):
        if league().swaps is None:
            return ui.p(NO_PLAYER_DATA, class_="muted tab-note")
        found = stats.swap_awards(league().swaps, gw)
        rows = [r for name in SWAP_AWARDS for r in found[name]]
        if not rows:
            return ui.p("No transfer gained or lost points this week.", class_="muted tab-note")
        longest = max(max(r["in_points"], r["out_points"]) for r in rows)  # both awards share a scale
        return ui.div(ui.div(*[swap_card(name, found[name], player, longest) for name in SWAP_AWARDS if found[name]],
                             class_="awards swap-awards"),
                      ui.p("Best pickup and worst drop compare what the two players in a transfer scored that week, "
                           "on the bench or not.", class_="muted tab-note"))

    @render.ui
    def awards():
        if note := coming_soon():
            return note
        gw = int(req(input.gw()))
        found = stats.weekly_awards(league().results, gw)
        return ui.div(ui.div(*[award_card(name, found[name]) for name in AWARDS if found[name]], class_="awards"),
                      week_chart([r for r in league().results if r["gw"] == gw]),
                      swap_awards(gw))

    @render.ui
    def luck():
        if note := coming_soon():
            return note
        teams = stats.luck_table(league().results)
        return ui.div(ui.p("Deserved points: 3 for the week's best score, 0 for the worst, and evenly spaced in between. "
                           "Luck is actual minus deserved. The arrows show how many places higher or lower each team would be "
                           "if everyone had the points they deserved. Hover over or tap a team for the exact numbers.",
                           class_="muted"),
                      luck_chart(teams))

    def player(player_id):
        name, club = league().players.get(player_id, ("Unknown player", ""))
        return ui.span(ui.strong(name), " ", ui.span(club, class_="muted"))

    def moves(top, to_gw, points, digits):
        if note := coming_soon():
            return note
        if league().pickups is None:
            return ui.p(NO_PLAYER_DATA, class_="muted tab-note")
        pickups, drops = top(league().pickups, MOVES_SHOWN), top(league().drops, MOVES_SHOWN)
        longest = max((m[points] for m in pickups + drops), default=0)  # both lists share a scale

        def bars(title, kind, found):
            rows = [move_bar(player(m["player"]), f"{m['owner']} · {weeks(m['from_gw'], m[to_gw])}", m[points], longest, digits)
                    for m in found]
            return ui.div(ui.h4(title), *(rows or [ui.p("Coming soon.", class_="muted")]), class_=f"moves {kind}")
        return ui.div(bars("Best pickups", "fame", pickups), bars("Worst drops", "shame", drops), class_="two-columns tab-note")

    @render.ui
    def moves_per_week():
        return moves(stats.top_per_week, "to_gw", "per_week", 1)

    @render.ui
    def moves_early():
        return moves(stats.top_early, "early_to_gw", "early_points", 0)

    def drafted():
        """(the squad reports, None), or (None, a note) when there is nothing to show."""
        if note := coming_soon():
            return None, note
        if league().drafted is None:
            return None, ui.p(NO_PLAYER_DATA, class_="muted tab-note")
        return league().drafted, None

    @render.ui
    def first_draft():
        squads, note = drafted()
        if note:
            return note

        def picks(squad):
            best, worst = squad["players"][0], squad["players"][-1]
            return [ui.div(title, " ", league().players.get(p["player"], ("Unknown player",))[0], f" {p['points']}")
                    for title, p in (("Best:", best), ("Worst:", worst))]
        longest = max(s["points"] for s in squads)
        return ui.div(ui.p(f"Points from each team's 15 August picks, {weeks(1, squads[0]['to_gw'])}.", class_="muted tab-note"),
                      SPLIT_LEGEND,
                      ui.div(*[split_bar(s["owner"], ui.strong(s["owner"]), picks(s), s, longest) for s in squads],
                             class_="tip-rows"), class_="split-chart")

    @render.ui
    def full_draft():
        squads, note = drafted()
        if note:
            return note
        squad = req(next((s for s in squads if s["owner"] == input.drafter()), None))
        longest = max(p["points"] for s in squads for p in s["players"])  # the same scale for every team
        return ui.div(SPLIT_LEGEND,
                      ui.div(*[split_bar(league().players.get(p["player"], ("Unknown player",))[0], player(p["player"]),
                                         change_note(p["changes"]), p, longest) for p in squad["players"]], class_="tip-rows"),
                      ui.p(f"Total: {squad['points']} points, {squad['kept']} of them for {squad['owner']}.", class_="tab-note"),
                      class_="split-chart")
