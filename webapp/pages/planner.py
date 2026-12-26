"""Recommended transfers several weeks ahead. The rule is in webapp/planner.py."""
from datetime import datetime, timezone

from shiny import module, reactive, render, req, ui

import league_data as ld
import planner
from pages.transfers import (badge, countdown, fixture_strip, gain, header_view, points, waiver_fact, weeks_text)
from transfer_session import get_transfer_session


@module.ui
def page_ui():
    return ui.div(ui.output_ui("header"), ui.output_ui("body"), class_="page wide")


def chance_text(rank):
    chance = planner.rival_chance(rank)
    return f"{'under 1%' if chance is None else f'{chance:.0%}'} chance a rival takes him this week"


def player_text(p):
    return ui.span(ui.strong(p["name"]), " ", ui.span(p["club"], class_="muted"))


def move_view(week, gws, move, label, *extra, button=None):
    out, new = week.players[move.player_out], week.players[move.player_in]
    change = f"{gain(move.xi_change[gws[0]])} in GW{gws[0]}"
    if len(gws) > 1:
        change += f", {gain(sum(move.xi_change.values()))} over {weeks_text(gws)}"
    return ui.tags.li(
        ui.div(
            ui.div(badge(new["position"]), ui.span("Drop ", player_text(out)), ui.span("→", class_="muted"),
                   ui.span("Add ", player_text(new)), class_="swap"),
            *[ui.div(f"⚠ {p['name']}: {p['news'] or 'status ' + p['status']}", class_="flag")
              for p in (out, new) if p["news"] or p["status"] != "a"],
            ui.div(ui.strong(label), f" · {chance_text(move.rank)}"),
            ui.div(f"Best XI points: {change}"),
            *extra,
            fixture_strip(week, new["club"], gws),
            ui.div("Backups, if that fails: " + ", ".join(
                f"{week.players[b.player_in]['name']} ({week.players[b.player_in]['club']})" for b in move.backups),
                class_="muted") if move.backups else None),
        ui.div(button, class_="buttons") if button else None)


def summary_view(advice):
    gws = advice.gws
    total = lambda by_gw: sum(by_gw.values())
    row = lambda name, cells: ui.tags.tr(ui.tags.td(name), *[ui.tags.td(cell, class_="num") for cell in cells])
    change = {gw: advice.after[gw] - advice.before[gw] for gw in gws}
    many = len(gws) > 1
    return ui.div(
        ui.h3("Best XI points"),
        ui.p(ui.strong(f"GW{gws[0]}: {points(advice.before[gws[0]])} now, {points(advice.after[gws[0]])} after the moves"),
             ui.strong(f". {weeks_text(gws)}: {points(total(advice.before))} now, {points(total(advice.after))} after") if many else None,
             "."),
        ui.div(ui.tags.table(
            ui.tags.thead(ui.tags.tr(ui.tags.th(""), *[ui.tags.th(f"GW{gw}", class_="num") for gw in gws],
                                     ui.tags.th("Total", class_="num") if many else None)),
            ui.tags.tbody(*[row(name, [show(by_gw[gw]) for gw in gws] + ([show(total(by_gw))] if many else []))
                            for name, by_gw, show in (("Now", advice.before, points), ("After the moves", advice.after, points),
                                                      ("Change", change, gain))]),
            class_="players summary"), class_="scroll-x"),
        class_="panel position")


@module.server
def page_server(input, output, session):
    ns = session.ns
    shared = get_transfer_session(session)

    @reactive.calc
    def current():
        """(week, advice), once there is some."""
        req(isinstance(shared.loaded.get(), ld.Week))
        return req(shared.advice.get() if isinstance(shared.advice.get(), tuple) else None)

    @render.ui
    def header():
        def facts(week, now):
            return [waiver_fact(week), ui.div(
                ui.strong(f"{countdown(now, week.forecast_time)} old"),
                ui.span(f"the forecast, made for GW{week.forecast_gw}"), class_="fact")]
        return header_view(shared.loaded.get(), "Planner", facts)

    def add_button(week, move):
        if move.pair in shared.plan.get():
            return ui.span("In plan", class_="muted")
        name = week.players[move.player_in]["name"]
        return ui.tags.button("Add to plan", type="button", class_="btn btn-sm btn-pick", **{
            "aria-label": f"Add {name} to plan", "data-event": ns("add"), "data-out": move.player_out, "data-in": move.player_in})

    @render.ui
    def body():
        if isinstance(shared.loaded.get(), str):
            return None  # the header says why
        if isinstance(shared.advice.get(), str):
            return ui.div(shared.advice.get(), class_="notice")
        if shared.advice.get() is None:
            return ui.p("Working out the best moves...") if shared.loaded.get() else None
        week, advice = current()
        if advice.redraft_due:
            return None  # a note in the header says that every squad is about to be reset
        gws = advice.gws
        label = "Claim now" if week.waivers_open else "Add now"
        cards = [summary_view(advice)]

        # What to do now
        moves = [move_view(week, gws, m, label, ui.div(m.reason), button=add_button(week, m)) for m in advice.now]
        if not (advice.now or advice.later or advice.check):
            text = "No move is worth making this week."
        elif not advice.now:
            text = "No move needs making now."
        else:
            text = ("Each move's points change is measured after the moves above it. "
                    "The moves further down this page are measured after all of these.")
        everything_added = all(m.pair in shared.plan.get() for m in advice.now)
        cards.append(ui.div(
            ui.h3("Recommended moves"), ui.p(text, class_="muted"), ui.tags.ol(*moves, class_="plan moves") if moves else None,
            ui.div(
                (ui.span("All in your plan", class_="muted") if everything_added else
                 ui.input_action_button("add_all", "Add all to plan", class_="btn-success btn-sm")) if moves else None,
                ui.input_action_button("open_plan", "Open my plan", class_="btn-outline-secondary btn-sm"), class_="buttons"),
            class_="panel position"))

        if advice.later:
            cards.append(ui.div(
                ui.h3("Later"),
                ui.p("These can wait: they add nothing to your next line-up and rivals rarely take players like them.", class_="muted"),
                ui.tags.ul(*[move_view(week, gws, m, f"Adds to your best XI from GW{m.first_gw}" if m.first_gw
                                       else "Bench cover, no rush") for m in advice.later], class_="plan moves"),
                class_="panel position"))
        if advice.check:
            cards.append(ui.div(
                ui.h3("Check first"),
                ui.p("The forecast gives an injured player 0 points until his return date, and in every week if there is none. "
                     "These are not part of Add all to plan.", class_="muted"),
                ui.tags.ul(*[move_view(week, gws, m, "Check first", ui.div(
                    f"Better than {week.players[m.player_in]['name']} when fit. Check when he is due back."),
                    button=add_button(week, m)) for m in advice.check], class_="plan moves"),
                class_="panel position"))
        cards.append(ui.div(
            ui.h3("Gaps in your squad"),
            ui.tags.ul(*[ui.tags.li(planner.gap_text(g), ui.span(" · covered by the moves above", class_="good") if g.covered else None)
                         for g in advice.gaps]) if advice.gaps else ui.p("None.", class_="muted"),
            class_="panel position"))
        return ui.div(*cards)

    # --- The plan ---

    def add(moves):
        before = shared.plan.get()
        shared.plan.set(planner.add_to_plan(before, moves))
        added = len(shared.plan.get()) - len(before)
        ui.notification_show(f"Added {added} move{'' if added == 1 else 's'} to your plan, counting backups." if added
                             else "Already in your plan.", duration=4, id="planner_add")

    @reactive.effect
    @reactive.event(input.add)
    def _():
        _, advice = current()
        pair = int(input.add()["out"]), int(input.add()["in"])
        moves = [m for m in advice.now + advice.check if m.pair == pair]
        if moves:
            add(moves)
        else:
            ui.notification_show("The recommendations have changed since you clicked.", type="warning", duration=4, id="planner_add")

    @reactive.effect
    @reactive.event(input.add_all)
    def _():
        add(current()[1].now)

    @reactive.effect
    @reactive.event(input.open_plan)
    def _():
        ui.update_navset("page", selected="transfers", session=session.root_scope())
