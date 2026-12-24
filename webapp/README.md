# Web app

A local web page for the mid-season draft, with room for weekly transfer pages. From the repository root:

```powershell
python webapp/run.py
```

It opens http://127.0.0.1:8765, which only this computer can reach. Press Ctrl+C in the terminal to stop it.

## Draft pages

- **Live draft:** start a mock or the real draft. In the search box, Enter records the player if exactly one matches;
  otherwise click Pick. An empty Enter never records anything.
- **Prepare:** rebuild the board, enter injuries and copy the watchlist. Scraping is still done from the command line:
  see `midseason_draft/README.md`, which also has the draft-day timetable.

Every pick is saved to `midseason_draft/outputs/draft_save.json`. If the app stops, start it again and choose Resume,
or carry on in the terminal with `python midseason_draft/draft.py`. Use only one of them at a time.

Mock drafts are saved in `midseason_draft/outputs/mock/`. Starting a new mock replaces the last one.

## Adding a page

1. Copy `pages/transfers.py` to `pages/<name>.py`, or build on `transfers.py` itself.
2. For a new file, import it in `main.py` and add a line to `PAGES`:

   ```python
   Page("waivers", "Transfers", "Waivers", waivers),
   ```

3. Restart the app.

Anything in `transfer/` can be imported directly. This example replaces the contents of `pages/transfers.py` and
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
        ui.h2("Transfers"),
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

A page that calls a live API should do it once in a `@reactive.calc`, so changing a filter does not fetch it again.

## Tests

```powershell
python -m pytest webapp/tests
```
