# Web app

A web app for the league, the mid-season draft and the weekly transfers. It runs on your PC and on Fly.io. Anyone can see the
**League** page. The other pages need the password.

On the PC, set the password once, at least 12 characters, then open a new terminal. Never put it in a file here: the repo is public.

```powershell
setx FPL_APP_PASSWORD "..."
python -m pip install python-multipart
```

Then, from the repository root:

```powershell
python webapp/run.py
```

It opens http://127.0.0.1:8765, which only this computer can reach. Press Ctrl+C in the terminal to stop it. A login lasts 60 days on
each device. Changing the password logs every device out.

## League page

Awards, the expected league table, transfers and the draft report, for finished gameweeks. It uses only FPL's league data, and must never
show a forecast, because rivals can read it. The calculations are in `league_stats.py`.

**Best pickup** and **Worst drop** are the transfers that gained and cost a team the most points in the chosen gameweek: what
the player they added scored, minus what the player they dropped scored, on the bench or not. Trades do not count.

`league_history/` keeps the league's transactions and trades in case FPL clears them at the redraft. Save the latest
shortly before the redraft, and commit it:

```powershell
python webapp/league_history.py
```

FPL had already cleared the August draft's picks when this was made. `original_squads.json` was worked back from ownership,
transactions and trades, so it has each team's 15 players but not the pick order.

## Draft pages

- **Live draft:** start a mock or the real draft. In the search box, Enter records the player if exactly one matches;
  otherwise click Pick. An empty Enter never records anything.
- **Prepare:** rebuild the board, enter injuries and copy the watchlist. Scrape on the Data page first.
  `midseason_draft/README.md` has the draft-day timetable.

Every pick is saved to `midseason_draft/outputs/draft_save.json`. If the app stops, start it again and choose Resume,
or carry on in the terminal with `python midseason_draft/draft.py`. Use only one of them at a time.

Mock drafts are saved in `midseason_draft/outputs/mock/`. Starting a new mock replaces the last one.

## Transfer pages

**Data** starts with two buttons, which run one job at a time (about 90 seconds each when tested):

- **Scrape results:** press it each week once the matches finish. The scraper only saves the gameweek that is live, so
  keep to the times shown under the buttons.
- **Make forecast:** press it after scraping. It also creates the weekly notebook if there is none for that gameweek.

Together they do the same as `transfer/run_weekly_update.py`, and write to the same places. Closing the browser does not
stop a job, but closing the app may.

Below them, a tab for each position lists the best free agents to pick up and which of your players to consider dropping.
Your line-up, all free agents, the head to head and the league are at the bottom. You choose the moves, and enter them on
the FPL site yourself.

- The tables show predicted points for the next gameweek, before the fixture; adjusted points for each of the next 6,
  which allow for the fixture and injuries; and transfers in from the main FPL game.
- **Rank by** any of those. The default adds up the weeks before the redraft, because it resets every squad. Later weeks
  are shown faded. "Consider dropping" means at least one free agent ranks higher.
- The forecast for the next gameweek counts transfers in the main FPL game, because heavy selling is an early sign of
  injury or being dropped. The page shows when they were fetched. Make the forecast again shortly before waivers close to
  include more of them, with no new scrape. Players with a doubt use the forecast without transfers, so they are not
  marked down twice.
- **Click a player** for their latest matches, how the forecast is made up, and which teams might also want them.
- Injuries use the game's news: a return date counts as out until then, and no return date as out throughout.
- **Your plan:** press Add and Drop on two players in the same position, in either order. Dropping or adding the same
  player twice makes the later move a backup. The plan is not saved: copy it before you close the page.
- Ownership, waiver order and news are live, and refetched every 5 minutes or with Refresh. Forecasts come from
  `transfer/outputs/predictions`.

**Planner** recommends moves for the next 6 gameweeks, or up to the redraft. It suggests, and you decide: nothing is
sent to the FPL site.

- It looks for the swaps that add most to your best XI, plus a tenth of the points on your bench. Each week counts half
  as much as the one before, because forecasts get worse further ahead. A move has to add at least 0.25 on that scale.
  The points shown on the page are plain forecast points, without the weights.
- **Recommended moves** are in the order to claim them, biggest gain first. Backups drop the same player, and are only
  given while waivers are open. **Add to plan** puts a move and its backups in the plan on the Data page.
- The chance that a rival takes a player is how often other teams in this league took players of the same rank in
  GW2-16 of 2026-27.
- **Later** lists moves that add nothing to your next line-up, for players rivals rarely take. Waiting is a
  convenience: in testing it scored about the same as moving straight away.
- **Check first** lists moves that would drop an injured player who has the better forecast when fit. A player with no
  known return date is forecast 0 in every week, so look up when he is due back before you decide.
- **Gaps in your squad** are weeks in which a position has too few players likely to play, or a free agent would add a
  point or more to your best XI. They describe your squad before any moves.

The rule is in `planner.py`. Both pages share one plan and one set of live data, in `transfer_session.py`.

A double gameweek counts both matches. If the fixtures have changed since the forecast was made, both pages say so.

## The hosted site

Fly.io runs the app from the files sent by `fly deploy`, and it sleeps when nobody is using it. The Prepare page is left out, because
the host has no scraper. There, the Data page has one button, which starts the update below on GitHub
and shows its progress. Picks saved on the hosted Live draft page can be lost at any time, so run the real draft on the PC.

`.github/workflows/update.yml` runs `auto_update.py` on GitHub twice a day, often hours after the time it is set for. Once a gameweek is final it saves the results to `main`,
makes the next forecast and deploys. To run it at once, use the button on the site's Data page.

That button needs a GitHub fine-grained token for this repo only, with Actions: Read and write. Without one it is a link to GitHub.
When it expires, make another and save it with the command below. Never put it in a file here.

```powershell
flyctl secrets set GITHUB_UPDATE_TOKEN="..." -a cottenham-conference-league
```

If it fails, the site keeps its last good version.

- It adds commits, so `git pull` before working on the PC.
- If a page needs another data file, add it to `.dockerignore`, or it will be missing on the site.
- To deploy from the PC: `fly deploy --ha=false`, from the repository root. Without that option Fly may make two machines.

## Adding a page

1. Create `pages/<name>.py`, starting from the example below.
2. Import it in `main.py` and add a line to `PAGES`, whose pages need the password. `PUBLIC_PAGES` is for visitors:

   ```python
   Page("best_xi", "Transfers", "Best XI", best_xi),
   ```

3. Restart the app.

Anything in `transfer/` can be imported directly. This example
shows a best XI and a chart, as in the weekly notebook:

```python
from pathlib import Path

import matplotlib.pyplot as plt
from shiny import module, reactive, render, ui

from latest_gw_tools import load_gw_outputs
from squad_selection import get_best_11, get_owner_dict

TRANSFER_OUTPUTS = Path(__file__).resolve().parents[2] / "transfer" / "outputs"
OWNERS = {str(int(entry)): name for entry, name in get_owner_dict().items()}


@module.ui
def page_ui():
    return ui.div(
        ui.h2("Best XI"),
        ui.input_numeric("gw", "Gameweek", 17, min=2, max=38),
        ui.input_select("owner", "Owner", OWNERS, selected="14972"),
        ui.div(ui.h3("Best XI"), ui.output_data_frame("best_xi"), class_="panel"),
        ui.div(ui.h3("Top 10 free agents"), ui.output_plot("free_agents"), class_="panel"),
        class_="page",
    )


@module.server
def page_server(input, output, session):
    @reactive.calc
    def predictions():
        simple, _, _ = load_gw_outputs(input.gw(), TRANSFER_OUTPUTS / "predictions",
                                       TRANSFER_OUTPUTS / "fixture_difficulty")
        return simple

    @render.data_frame
    def best_xi():
        _, team = get_best_11(predictions().query(f"owner == {input.owner()}"))
        return team[["full_name", "position", "team", "predicted_points_adj"]].round(2)

    @render.plot
    def free_agents():
        top = predictions().query("owner.isna()").nlargest(10, "predicted_points_adj")
        fig, ax = plt.subplots()
        ax.barh(top["full_name"][::-1], top["predicted_points_adj"][::-1])
        ax.set_xlabel("Predicted points (adjusted)")
        return fig
```

For live league data, use `league_data.live.get()`, which every page shares.

## Tests

```powershell
python -m pytest webapp/tests
```
