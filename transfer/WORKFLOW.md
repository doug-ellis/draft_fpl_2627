# Weekly GW Workflow

## 1) Run Predictions

From the repository root:

```powershell
python transfer/run_weekly_update.py --pred-gw 5 --pred-year 27
```

**By default this now forecasts every gameweek from `--pred-gw` through the end of the
season** (auto-detected from the live FPL Draft API), not just the one week. Narrow it
with `--end-gw`:

```powershell
python transfer/run_weekly_update.py --pred-gw 5 --pred-year 27 --end-gw 8
```

Optional flags:

- `--model elasticnet|ridge|lasso|linear|xgboost`
- `--end-gw <gw>` — last gameweek to forecast (inclusive). Omit for auto-detected end of season.
- `--skip-eval`

`transfer/predict_gw_scores.py` also takes `--form two-speed|single` (default `two-speed`):

- **`two-speed`** uses two memory lengths: a long one (alpha 0.1) for how good a player is, and
  a short one for whether he will play. The strength of both teams and the venue are inputs to
  the model, so there is no separate fixture adjustment. `predicted_points_adj` is the forecast
  for the real opponent and venue, `predicted_points` is the same forecast against an average
  opponent on neutral ground, and `fixture_diff_index` is the first divided by the second (1 if
  `predicted_points` is below 0.1). The features are in `two_speed.py`.
  Goalkeepers' red cards are ignored, because there are too few to learn from.
  Matches missed through suspension are left out of a player's form, so a ban does not make him
  look like a non-starter. They are worked out from his league cards, so bans from cup matches
  are not caught, and up to 3 missed matches after a red card count as the ban.
- **`single`** is the earlier model, with one memory length for everything. `--alpha` (0.6),
  `--rolling-gws` (4), `--avg-type` (`ewma`) and `--fixture-weight` (0.5) only work with it.
  `--fixture-weight` is how much of the fixture adjustment to apply. That adjustment is a
  multiplier from 0.5 to 1.5 based on the opponent's last 10 games, which is noisy, so half of
  it is used by default. `1` applies all of it and `0` none.
  `--skip-absences` (off by default, `ewma` only) leaves long absences out of each player's form. Only the mid-season
  draft board uses it.

The `fixture_difficulty` files keep the full multiplier, whichever is used. The mid-season draft
board always uses `--form single` with `--fixture-weight 1.0`.

`--transfers on|off` (default `on`): use this week's transfers in the classic FPL game for the
**first gameweek only**. Heavy selling is an early sign of injury or being dropped. That week
gets its own model, with two extra features: `sell` and `buy`, the net transfers as a share of
the player's owners, each from 0 to 0.5. Later weeks do not use them, because in testing they
made those slightly worse.

- The site only has transfers for the next deadline. For any other `--pred-gw`, or if the
  request fails, the forecast prints a warning and leaves them out.
- Transfers build up until the deadline, so rerun the forecast shortly before waivers close.
  It does not need a new scrape (`--skip-scrape` in `run_weekly_update.py`).
- The horizon file also gets `gw<N>_sell`, `gw<N>_buy`, `transfers_fetched_at`, and
  `gw<N>_predicted_points_no_transfers` and `gw<N>_predicted_points_adj_no_transfers`. The web
  app uses the last two for players with a doubt, who are already marked down by their chance
  of playing.
- The mid-season draft board always uses `off`.

**Methodology**: a player's "current form" feature snapshot (EWMA/rolling stats) is
built once, anchored to the last real played gameweek (`--pred-gw`), and held constant
across the whole horizon — there's no real match data yet for future weeks to
re-derive form from. Only the opponent/fixture-difficulty context varies week to week,
using the FPL fixture schedule (known in advance for the whole season).

This writes outputs to, **for every gameweek in the horizon**:

- `transfer/outputs/predictions/predicted_gw<gw>.csv`
- `transfer/outputs/predictions/predicted_gw<gw>_simple.csv`
- `transfer/outputs/fixture_difficulty/fixture_difficulty_gw<gw>.csv`

plus one combined summary covering the whole horizon:

- `transfer/outputs/predictions/predicted_horizon_gw<start>_to_<end>.csv` — one row per
  player: `full_name, position, team, owner, total_predicted_points_adj,
  avg_predicted_points_adj, n_gws_with_fixture, gw<N>_predicted_points_adj, ...` (one
  column per week) — useful both as a "best run-in" ranking and as a fixture-by-fixture
  view. A blank gameweek for a player shows up as `NaN` in that week's column and is
  excluded from the totals/average (via `n_gws_with_fixture`), not treated as a zero.
  `gw<N>_matches` is the number of matches counted for the player's club.

In a double gameweek each match is forecast separately, and every points column is the total of both.
Other columns in `predicted_gw<gw>.csv`, such as the opponent, describe the first match. `--form single`
still counts one match per club.

Note: `latest_gw_tools.load_latest_outputs()` picks the *last* week of the horizon as
"latest" (it takes `max(gws)` found among `predicted_gw*_simple.csv` files) — use
`load_gw_outputs(gw)` to pin an exact week instead.

## 2) Use One Notebook (No Copy/Paste)

Source modules (`latest_gw_tools.py`, `squad_selection.py`) live in `transfer/`; the
generated `looking_gw<gw>.ipynb` notebooks live in `transfer/outputs/picking_notebooks/`
and add `transfer/` to `sys.path` to import them. From `transfer/outputs/picking_notebooks`,
load the latest outputs with:

```python
from latest_gw_tools import load_latest_outputs

latest_gw, pred_simple, pred_full, fixture_diff = load_latest_outputs(
    predictions_dir='../predictions', fixture_dir='../fixture_difficulty')
print(latest_gw)
```

If you want a specific GW:

```python
from latest_gw_tools import load_gw_outputs

pred_simple, pred_full, fixture_diff = load_gw_outputs(
    35, predictions_dir='../predictions', fixture_dir='../fixture_difficulty')
```

## 3) Evaluating Model / Feature Changes

Use `evaluate_model.py` to check train/test RMSE, MAE, and R2 for a feature set or
model choice without running the full prediction pipeline (no `--pred-gw`, no live
fixture/ownership network calls, no CSV outputs written).

Baseline run (default features, default model, single 70/30 split):

```powershell
python transfer/evaluate_model.py
```

Drop a feature to see its effect:

```powershell
python transfer/evaluate_model.py --exclude-features ict_index influence
```

Add a feature that isn't in the default set: first add it to `player_value_cols` in
both `get_ewma_df()` and `get_rolling_df()` in `wrangle_data_funcs.py` (so it gets
EWMA'd/rolled into the training data), then reference it:

```powershell
python transfer/evaluate_model.py --extra-features defensive_contribution
```

Swap model type:

```powershell
python transfer/evaluate_model.py --model xgboost
```

Check whether a change is a real improvement or noise, by rerunning the split with
multiple random seeds and comparing mean +/- std (useful especially for GK, which has
the fewest samples and the noisiest single-split RMSE):

```powershell
python transfer/evaluate_model.py --repeats 10
python transfer/evaluate_model.py --repeats 10 --exclude-features ict_index influence
```

See which features matter most (permutation importance — model-agnostic, so it's
comparable across `--model` choices):

```powershell
python transfer/evaluate_model.py --show-importance
```

Try the team/opponent strength ratings (FPL's official `strength_overall/attack/defence_home/away`
per team, venue-matched to each fixture — `team_strength_*` / `opponent_strength_*`).
These aren't in the default feature list yet; add them with `--extra-features` to
evaluate before promoting them into `get_features()` in `predict_gw_scores.py`. Note
`_attack`/`_defence` values come back as `0` for a season before FPL has computed them
(e.g. pre-season) — `_overall` is populated earlier and is a reasonable fallback:

```powershell
python transfer/evaluate_model.py --extra-features team_strength_attack team_strength_defence team_strength_overall opponent_strength_attack opponent_strength_defence opponent_strength_overall --model xgboost --show-importance
```

Log a run to CSV for side-by-side comparison later:

```powershell
python transfer/evaluate_model.py --model ridge --repeats 10 --save-csv transfer/outputs/eval_runs.csv
```

Full override of the feature list (bypasses `get_features()` entirely):

```powershell
python transfer/evaluate_model.py --features ewma_total_points value minutes
```

Try the home-advantage flag (also not in the default feature list yet):

```powershell
python transfer/evaluate_model.py --extra-features was_home --show-importance
```

### Backtest

`evaluate_model.py` splits rows at random, which mixes weeks of the same season into training
and testing. `backtest.py` holds out each season in turn and forecasts GW9-38 of it using only
earlier matches. It takes about a minute and writes no files:

```powershell
python transfer/backtest.py
```

It uses every transfer up to the deadline, so a forecast made earlier in the week gains less.

The `single` model is still what `evaluate_model.py` and `tune_model.py` test.

## 4) Tuning Hyperparameters

Use `tune_model.py` to search each model family's hyperparameters against the same
train/test harness `evaluate_model.py` uses. Nothing is auto-promoted — review the
printed results and copy the winning config into `_DEFAULT_PARAMS` in
`modelling_funcs.py` yourself.

```powershell
python transfer/tune_model.py --model elasticnet
python transfer/tune_model.py --model all --repeats 3
```
