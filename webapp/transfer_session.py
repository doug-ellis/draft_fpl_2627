"""The live data, the plan and the planner's advice, shared by the transfer pages of one browser session."""
import asyncio
from datetime import datetime

from shiny import reactive
from shiny.session import session_context

import league_data as ld
import planner

PAGES = ("transfers", "planner")  # the data is loaded while one of these is open
_sessions = {}  # browser session -> TransferSession


class TransferSession:
    def __init__(self, root):
        self.loaded = reactive.value(None)  # a Week, or an error message
        self.plan = reactive.value(())  # ordered (player_out, player_in) pairs
        self.advice = reactive.value(None)  # (the Week it is for, planner.Advice), or an error message
        is_open = reactive.value(False)

        @reactive.effect
        def _():
            # A value only passes on a change, so going from one page to the other does not load again.
            is_open.set(root.input.page() in PAGES)

        @reactive.poll(lambda: max((p.stat().st_mtime for p in ld.PREDICTIONS_DIR.glob("predicted_horizon_*.csv")), default=0), 5)
        def forecast_changed():
            return datetime.now()

        @reactive.effect
        async def _():
            forecast_changed()
            if is_open.get():
                reactive.invalidate_later(ld.CACHE_SECONDS)
                await self.load(False)

        # An extended task, so that the pages keep working in the meantime.
        @reactive.extended_task
        async def recommend(week):
            return week, await asyncio.to_thread(planner.recommend, week, week.squads[ld.ME])

        @reactive.effect
        def _():
            if isinstance(self.loaded.get(), ld.Week):
                recommend(self.loaded.get())

        @reactive.effect
        def _():
            if recommend.status() == "success":
                self.advice.set(recommend.result())
            elif recommend.status() == "error":
                error = recommend.error.get()
                self.advice.set(f"The moves could not be worked out ({type(error).__name__}: {error}).")

    async def load(self, force):
        try:
            self.loaded.set(await asyncio.to_thread(lambda: ld.build_week(ld.live.get(force))))
        except (ld.DataError, OSError) as e:
            self.loaded.set(str(e))
        except (KeyError, TypeError, ValueError, StopIteration) as e:
            self.loaded.set(f"The FPL site's data was not in the expected form ({type(e).__name__}: {e}).")


def get_transfer_session(session):
    """The same object for every page of one browser session, and a different one for each session."""
    root = session.root_scope()
    if root not in _sessions:
        with session_context(root):
            _sessions[root] = TransferSession(root)
        root.on_ended(lambda: _sessions.pop(root, None))
    return _sessions[root]
