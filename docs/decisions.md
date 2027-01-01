# Decisions

One line per decision, newest last. "Proposed" means Claude chose a default that Zach has not confirmed.

| Date | Decision | Why | Status |
|---|---|---|---|
| 2026-12-25 | The repo is public, with raw data left out | It is a portfolio project, but the logs include comments and other people | Decided |
| 2026-12-25 | Build the Bayesian model in PyMC | Readable model code | Decided |
| 2026-12-25 | Ability changes week by week | Finer detail than monthly | Decided |
| 2026-12-25 | "What makes a send more likely" is a main question, starting with wall angle and rest days | Zach wants to know which factors matter | Decided |
| 2026-12-25 | Difficulty in the model is the community grade, not Zach's grade | Zach's grade can be influenced by how the climb went, which would leak the outcome into the predictor. Charts still use Zach's grade first | Decided |
| 2026-12-25 | Also test position in the session as a factor | Climbs were logged as they happened, so the order is usable | Decided |
| 2026-12-25 | 1A/V0 in the new app means "no grade" | All 136 rows with it are unsent climbs with no grade from Zach | Proposed |
| 2026-12-25 | Keep rows with no community grade, marked as missing | Most are failures, so dropping them would bias ability upward | Proposed |
| 2026-12-25 | Tries count up to the first send of the day | A second lap after a send says little about how hard the first was | Proposed |
| 2026-12-25 | One session is one calendar day | No session crosses midnight in the corrected log | Proposed |
| 2026-12-26 | Move Aurora's times forward by 8 hours all year | A dated video confirms it in summer. In winter, 10 hours would put ten sessions past an 11 pm closing time and 8 hours puts none | Decided |
| 2026-12-26 | Every milestone is tested alone and together with the earlier steps | Zach wants each step to keep working when combined | Decided |
| 2026-12-26 | The exploration compares V6 to V11 climbs only | Nearly every easier climb is sent, so they hide what the factors do | Proposed |
| 2026-12-26 | The holdout starts on September 16, 2026 | It is the last three months of the log | Decided |
| 2026-12-26 | The main model must beat a fixed rating on grade as well as Elo | The fixed rating gave the better three-month forecast | Proposed |
| 2026-12-26 | Take ascent counts from the old app's climb database, matched by name and angle | Zach moved to climbs with fewer ascents, whose grades are less settled. Neither export has the counts | Decided |
| 2026-12-26 | When climbs share a name, use the one with the most ascents | It is the likeliest one to have been climbed. It affects about 7% of matched climbs | Proposed |
| 2026-12-26 | Fill a missing community grade from the old app's average | The two apps agree on 98% of climbs, and most of the rows with no grade are failures | Proposed |
| 2026-12-26 | Give each group of ascent counts its own offset, not only the rare climbs | Popular climbs are easier than their grade, and I climbed more of them early on | Proposed |
| 2026-12-26 | Keep climbs with no grade in the model, with the grade unknown | Dropping them makes the 2026 fall larger, at 1.1 grades instead of 0.85 | Proposed |
| 2026-12-26 | Show ability as the grade with a 50% chance on each try | It reads on the same scale as the climbs | Proposed |
| 2026-12-27 | Rest days and session position enter in bins, partially pooled | No shape is assumed, and rare levels are pulled toward the average | Proposed |
| 2026-12-27 | Whole sessions can go better or worse than expected | All climbs in a session share the same rest, so treating them as separate would overstate what we know about it | Proposed |
| 2026-12-27 | With these factors, ability is for an average rest and session position | Fixing it at one level made simulated ability curves too low, because errors in that level moved the whole curve | Proposed |
| 2026-12-27 | Compare the factors on hidden sessions from before the holdout | The last three months stay unused until the evaluation | Proposed |
| 2026-12-30 | Leave board size out of the model and name it as a limit | The larger board explains bursts of high grades, but allowing for it doesn't change the 2026 fall, and its own effect is unclear | Proposed |
| 2026-12-30 | Predict a send that day from the chance per try and how often I go again after a failed try | The ability model works per try, but the baselines predict whole days. The rate comes from the climbs before each window | Proposed |
| 2026-12-30 | For the next climb, refit every three days and reweight the draws after each climb | Refitting after every climb would take days. Too few draws would count if the refits were further apart | Proposed |
| 2027-01-01 | The holdout ends on December 15, 2026, and later climbs are never scored | Its results are already known, so adding climbs to it would no longer be a fair test. Later climbs only extend the history | Proposed |
| 2027-01-01 | The history runs to the end of 2026 | Zach wants the write-up to end with the year. The last logged climb is from December 30 | Decided |
