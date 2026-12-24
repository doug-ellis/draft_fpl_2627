"""Weekly transfers. A starting point: README.md has a worked example to paste in here."""
from shiny import module, ui


@module.ui
def page_ui():
    return ui.div(
        ui.h2("Transfers"),
        ui.p("Nothing here yet. Build this page in ", ui.code("webapp/pages/transfers.py"),
             ". The README in ", ui.code("webapp/"), " has an example that shows a table and a plot."),
        class_="page",
    )


@module.server
def page_server(input, output, session):
    pass
