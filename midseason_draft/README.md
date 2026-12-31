# Mid-season draft assistant

Ranks players for GW20-38 and recommends picks for the redraft on **Sunday 3 January 2027, 21:00**.
It never logs in to the FPL site: you make every pick there yourself, and you have 90 seconds for each.

Run every command from the repository root, in PowerShell.

There is also a web version, with mock drafts: `python webapp/run.py` (see `webapp/README.md`). It can replace steps
2-6 below. The terminal version is the backup, and either can resume the other's draft. Its Data page can
also run the scraper for you.

## Before draft day: refresh the data

The scraper saves **only the gameweek that is live when it runs**, so GW17, 18 and 19 each need their own run:

| GW | Run after | Run before |
|---|---|---|
| 17 | Sun 27 Dec, 21:00 | Tue 29 Dec, 18:00 |
| 18 | Wed 30 Dec, 22:15 | Fri 1 Jan, 18:30 |
| 19 | Sun 3 Jan, 18:30 | the draft |

Use **Scrape results** on the web app's Data page, which shows progress and these times, or run:

```powershell
Push-Location transfer/outputs/scraped_data
python ../../../../Fantasy-Premier-League/global_scraper.py
Pop-Location
```

It took 80 seconds when tested, but allow more if the site is busy. Your weekly `python transfer/run_weekly_update.py --pred-gw N` runs the same scraper, so
that counts too if you run it inside the window. Times can move if matches do.

## Draft day, in order

1. **After the last match (about 18:30):** scrape GW19, on the Data page or with the commands above.
2. **Build the board** (about 1-2 minutes):

   ```powershell
   python midseason_draft/prepare.py
   ```

   It prints the anchor it used: 20 if GW19 is complete, otherwise 19. Read the name matching, fixture
   warnings and flagged players.
3. **Adjust players** in `midseason_draft/overrides.csv`. Injured players are ranked as if they miss nothing until
   you do this, apart from the automatic penalty for a [long absence](#players-back-from-a-long-absence). Player IDs are in `outputs/draft_board.csv`.

   ```
   player_id,name,games_missed,ros_points,note
   123,Smith,6,,back mid-February
   456,Jones,,40,my own estimate
   ```

   `ros_points` replaces the forecast. Otherwise `games_missed` (0-19) scales it down. Enter only the games the player
   will miss from GW20 on. Any row here replaces the automatic penalty, so `games_missed` of 0 removes it.
4. **Refresh news, overrides and pick order** (a few seconds; repeat whenever you like):

   ```powershell
   python midseason_draft/prepare.py --reuse-forecast
   ```
5. **Enter `outputs/watchlist.txt` on the site** as the fallback if you time out.
6. **Draft:**

   ```powershell
   python midseason_draft/draft.py
   ```

   Check the order against the draft room, which is always right. To replace it, answer `n`, or start with
   `--order "Name1,Name2,..."` (first pick first).

### If GW19 cannot be scraped in time

`prepare.py` falls back to anchor 19 by itself, which needs GW1-18 only. If a scrape finishes later, just rerun
step 2. To force the choice, add `--anchor-gw 19`, and use the same option with `--reuse-forecast`.

## Players back from a long absence

Matches missed through injury count as 0 points in a player's form, which drags down his forecast long after he is back.
`prepare.py` corrects for this. A long absence is 3 or more matches in a row with 0 minutes, by a player who averaged 60+
minutes over his last 5 matches before it. It uses this season's data only.

1. **Credit.** The forecast is made a second time with long absences left out. The player gets back part of the difference,
   by price: none at £4.5m or less, half at £5.5m, all at £6.5m or more. This never lowers a player.
2. **Penalty.** With no starts since his latest long absence began, he loses 3 games out of 19 if he has not played at
   all, or 1 if he has only been a substitute. This applies at every price.
3. **Overrides win.** A row in `overrides.csv` replaces the penalty but keeps the credit: `games_missed` scales the
   credited points.

The `return_note` column of the board shows what was done, for example
`missed 9, still out, £9.4m: 46.4 -> 108.2, less 3 games = 91.1`. The draft screens show it too. `prepare.py` also lists
everyone adjusted, and players without full credit who would be in the top 100 with the absence left out. Decide on those
yourself in `overrides.csv`. `short record` means fewer than 8 matches before the absence, so the points are less certain.

## During the draft

| Type | Effect |
|---|---|
| Enter | On your pick, accepts the recommendation. On other picks, does nothing. |
| part of a name | Records that player. Accents and case do not matter. Several matches give a numbered list. |
| `#123` | Records the player with that ID |
| `undo` | Removes the last pick. Repeat to go further back. |
| `squad` / `board` | Your squad / the best 30 available |
| `add` | Records a player who is missing from the board |
| `sync` | Reads new picks from the site and offers to record them |
| `quit` | Stops. Every pick is already saved, so run `draft.py` again to resume. |

Everything except `sync` works offline. You are never recommended a second
goalkeeper until your squad has a legal starting XI (at least 3 DEF, 2 MID and 1 FWD, 11 in
total), and are asked to confirm if you enter one yourself.

**`sync` is untested against a real draft**, because the site publishes nothing until the draft starts. It waits
5 seconds at most and records nothing if anything looks wrong. Typing is the main method.

Practise with a separate save folder, so the real draft starts clean:

```powershell
python midseason_draft/draft.py --save-dir midseason_draft/outputs/mock
```

## If you missed a gameweek's scrape

Any later scrape still downloads every player's full history, so the week can be rebuilt. For GW17, run the scraper
first, then:

```powershell
Push-Location transfer/outputs/scraped_data
$env:PYTHONPATH = "../../../../Fantasy-Premier-League"
python -c "from collector import collect_gw; collect_gw(17, 'data/2026-27/players/', 'data/2026-27/gws/', 'data/2026-27/')"
Remove-Item Env:PYTHONPATH
Pop-Location
```

FPL's expected points (`xP`) cannot be recovered and are saved as 0 for that week. The model uses `xP`, so forecasts
will be slightly off.

## Known limits

- The forecast counts one match per club per week. `prepare.py` warns about double, blank and unscheduled matches.
- Players without a forecast, such as new signings, score 0 until you override them.
- Clubs come from the live game, but a player who has just moved keeps a forecast based on their old club's fixtures.

## Tests

```powershell
python -m pytest midseason_draft/tests
```
