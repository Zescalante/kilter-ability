# Analysis plan

## Questions

**1. How has my climbing ability changed over six years, once you account for which problems I chose to climb?**

In 2026 my volume jumped and my median send dropped from V8 to V7. Did I get weaker, or pick easier climbs? Raw stats can't separate those. A model that accounts for difficulty can.

**2. What makes a send more likely?**

At a given ability and grade, how do these change my chance of sending?

- **Wall angle:** am I better or worse at some angles than the grade suggests?
- **Rest days:** does time since my last session matter, and is there a best gap?
- **Position in the session:** do I fade as a session goes on?

**Supporting question: how do my grades compare with the community's?** Do I grade harder or softer, and has that changed? This also checks whether community grades are a sound measure of difficulty.

**Out of scope for now:** style analysis from hold positions.

## Data

| Source | Covers | Notes |
|---|---|---|
| Aurora export (JSON) | Sends from Sep 10, 2020 to Mar 13, 2026: 2,239. Failed attempts from Aug 18, 2022: 1,869 | Used for everything before Mar 14, 2026. Has my grade, but no community grade |
| BoardLib export (CSV) | Sep 2020 to Dec 30, 2026 | Used for everything from Mar 14, 2026, where the first send is Apr 24. Supplies the community grade for all years |
| Old app's climb database (SQLite) | Climbs set up to January 2026 | Ascent count and unrounded average grade for each climb and angle. It names setters, so it is never committed |

**One row** is one problem, at one angle, on one day. It has two outcomes: whether I sent it, and how many tries it took.

**Rules**

- Combine a failed attempt and a send of the same problem, angle and day into one row.
- Tries are stored as text ("Flash", "3 tries") until mid-August 2022, and as a number in `count` after that. In the text era `count` is always 1, so it must be ignored. Text that isn't a number of tries becomes missing.
- When a climb has failed tries before a send on the same day, tries are added up to the first send. Later logs of it that day are ignored.
- Match Aurora rows to the BoardLib file by climb name and angle, nearest in time, to get the community grade. Names are compared on letters and digits only, because the Aurora export turned emoji into "?". Climbs that look renamed are matched by angle and time.
- The new app shows 1A/V0 on climbs nobody has graded. That is treated as a missing grade, not as V0. None of these climbs were sent.
- Ascent counts come from the climb database, matched on name and angle. It covers all but 139 of the 4,905 rows in the model period. When climbs share a name, the one with the most ascents is used.
- A missing community grade is filled from the database's average, rounded, and marked as filled.
- Rows that still have no grade are kept and marked. In the model period that is 95 of 4,905 rows, and 93 of them are days I didn't send. Dropping them would make me look stronger than I am, so milestone 4 has to choose how the model handles them.
- **Aurora's clock is wrong and is corrected** by adding 8 hours. A video from September 29, 2025 matches a logged climb to within a minute at 8 hours. Winter has no such recording, but gyms closing around 11 pm rule out the 10 hours first tried: ten winter sessions would run past 11 pm, one of them to 12:19 am. At 8 hours none do.
- One session is one calendar day. No session crosses midnight after the correction, and the correction changes no dates, rest days or session positions.
- Flag likely friends' sends from their comments and leave them out of the fit. The rule finds three, all before the model period.
- **Which grade to use:** the model uses the community grade as difficulty. Descriptive charts use my grade where I gave one, otherwise the community grade.

**Gaps**

- January to June 2021 was mostly a break from climbing.
- July to December 2024 was regular climbing, but not on the Kilter Board.

## What the exploration found

First looks from milestone 2, on V6 to V11 climbs since August 2022. They adjust for grade, period, repeats and the other factors with a simple regression. The main model replaces them. See `notebooks/01_exploration.ipynb`.

- **Grades:** I graded harder than the community in 2020 by about 0.6 of a Font grade. Since 2023 the yearly average has been within about 0.1. The match may partly be anchoring, because the app shows the community grade.
- **Session position** has the clearest pattern: about 59% for the first three climbs, falling to 38% after the 20th.
- **Wall angle:** 40° is my best angle at about 53%. 55° and 60° are lower, at 43% and 44%. That gap may be understated, because about 5% of the climbs I tried there have no community grade and are left out, against 1% at 40°.
- **Ascents:** the median climb I tried for the first time had about 1,900 ascents in early 2022 and 16 in late 2025. At the same grade I send 37% of climbs with one to three ascents, 42% to 49% of those with 4 to 1,000, and 64% above that. Popular climbs may be popular because they are easy for their grade. My own sends are in the counts, so the drop for the least-climbed ones may be understated.
- **Rest days** show no clear pattern.
- **The app switch overlaps the 2026 question.** The adjusted send rate drops right when the new app starts, in April 2026, and partly recovers by the end of the year. I logged climbs the same way in both apps, but the new app's community grades felt lower to me. The data doesn't support a lower grade across the board:
  - The old app's average, rounded, equals the new app's grade on 98% of the climbs I logged in either app. The rest split about evenly between higher and lower.
  - Nearly every community grade here comes from the new app, so a uniform shift would affect all years alike and couldn't cause a drop at the switch.
  - The grades I gave in the old app in 2025 match today's community grades on 90% of sends, with no average difference.
  - On climbs new to me since the switch, I graded a little lower than the community (0.11 of a grade), not higher.
  - The drop also appears when I went back to climbs from the old app, at 42% before and 27% after.
  - Adjusting for ascents doesn't remove it either: 59% from July 2025 to the switch and 51% since.
- Climbs set after January 2026 can't be compared, but few of my rows are on them. My own grades may also lean on the grade shown. Difficulty stays the community grade.

## Models

Built in order, each finished before the next starts.

### 1. Descriptive
Volume, grades and flash rate over time. Failed attempts by grade, angle and days since last session.

### 2. Baseline: Elo
Each problem's rating is fixed from its community grade. My rating updates after every climb, by an amount tuned on the data before the holdout. It is easy to explain, and it sets the bar for the main model. Sends and flashes each get their own rating. A flash can only happen on a climb I had never logged before.

Results are in `notebooks/02_elo_baseline.ipynb`. Log loss is lower when predictions are better:

| | Sends, holdout | Sends, earlier windows | Flashes, holdout | Flashes, earlier windows |
|---|---|---|---|---|
| Past average for every climb | 0.690 | 0.698 | 0.697 | 0.695 |
| Grade only, fixed rating | **0.560** | 0.565 | **0.514** | 0.541 |
| Elo, no updates after the cutoff | 0.678 | 0.577 | 0.536 | 0.526 |
| Elo, updated after each climb | 0.567 | **0.547** | 0.517 | **0.517** |

- **The bar for a three-month forecast is grade only,** not Elo. Elo's rating was low when the holdout began, so its forecast was too pessimistic.
- **The bar for predicting the next climb is updated Elo,** which was better than grade only on average over the 11 three-month windows before the holdout.
- The main model has to be compared with both, each on the same terms.

### 3. Main model: ability over time
Fit in PyMC on data from August 18, 2022, when failed attempts begin. Each try succeeds with probability

```
p = logit⁻¹( θ[week] − difficulty + βx )

difficulty = a + b · community grade + problem effect
```

- **θ[week]** is ability, as a weekly random walk. 163 of the 229 weeks in this period have any logs, so the walk carries ability across empty weeks with wider uncertainty. The level of θ and the constant `a` can't both be free, so one is fixed.
- **b** is how much harder each grade step is for me. It is estimated, not assumed.
- **Level:** ability is measured on a reference climb, a new 7b at 40° with 101 to 1,000 ascents. That fixes `a` and every reference effect at zero.
- **Problem effect** is partially pooled. It is only informative for problems logged more than once. Its variance has a part that shrinks as ascents grow, because few ascents means a less certain grade.
- **Ascents:** each group of ascent counts gets its own average offset, estimated in either direction. Popular climbs need one as well as rare ones, because they are easier than their grade. Climbs with no count are a separate, less certain group.
- **Climbs with no grade** stay in. Their grade is unknown to the model and assumed to come from the same mix as the graded ones.
- **βx** starts with wall angle, partially pooled, and whether I had sent or only tried the climb before.
- **Tries** follow a geometric distribution. A day without a send is censored: it took more tries than were logged.
- **Late 2024** needs no special term. The random walk has no pull toward a lower level, so a gap only widens the uncertainty. The period is marked on charts.

Results are in `notebooks/03_ability_model.ipynb`. Ability is given as the grade I have a 50% chance of sending on each try.

- **Recovery test:** passed on six simulated climbers. The true ability is inside the 95% band in 99% of weeks, and 52 of 54 known effects are inside their intervals. Leaving out ascents creates a false decline of about 0.4 of a grade.
- **Ability** rose from about 7a+ (V7) in late 2022 to 7b+ (V8) in late 2025. In the second half of 2026 it was about 0.8 of a Font grade lower than a year before (95% interval 0.4 to 1.2). Changing one assumption at a time gives falls of 0.55 to 1.05.
- **The app switch can't explain all of the fall,** because much of it comes in January and February 2026, before the switch.
- **Reduced climbing fits the timing.** From January to May 2026, while I was writing my dissertation, I logged about one session a week, down from 2.4. It is a plausible part of the fall, not a proven cause: a similar quiet stretch in early 2025 came with no fall.

### 4. Send-likelihood factors
Adds these to βx in the main model, so each is estimated with ability and difficulty already accounted for.

| Factor | How it enters | Watch out for |
|---|---|---|
| Wall angle | A smooth or partially pooled effect across 20° to 60° | Community grades are already set per angle, so this measures my strength relative to other climbers, not how hard the angle is |
| Rest days | Days since the last logged session, in bins or a curve, with long gaps grouped | Only Kilter days are logged, so other climbing or training looks like rest |
| Session position | Order of the climb within the day | I warm up on easy climbs and may stop when tired, so order is tied to grade and fatigue |

Rest is well spread: gaps of one, two and three days are all common, and longer gaps occur too.

Report each effect as a change in send probability for a typical climb, with its uncertainty. These are associations. I choose when to rest and what to try, so they don't show what would happen if I changed my habits.

Each factor enters in bins and is partially pooled. Whole sessions can also go better or worse than expected, because every climb in a session shares the same rest. Ability is then for an average rest and session position.

Results are in `notebooks/04_send_factors.ipynb`, in percentage points on a try with a 50% chance.

- **Session position:** about 10 points better in the first three climbs than in the fourth to sixth, and 13 to 14 points worse from the 13th on. This holds on V6 and up, on first encounters and on long sessions.
- **Rest days:** no visible difference. Effects above about 6 points are unlikely.
- **Wall angle:** possibly a few points worse from 45° up than at 40°, but every interval includes zero.
- **Prediction:** on hidden sessions from before the holdout, only session position helps. Angle and rest don't.
- **Recovery test:** on 12 simulated climbers, ability is inside the 95% band in 97% of weeks, and 232 of 252 known effects are inside their intervals. Effects on rare levels are pulled toward zero.
- **The 2026 fall is smaller** in this version: about 0.45 of a Font grade (95% interval 0.0 to 0.9), instead of 0.8. This is the version to quote.
- **I was recovering by the end of 2026.** December 2026 is about 0.1 of a grade below December 2025 (95% interval 0.9 below to 0.7 above), which can't tell a full recovery from a partial one. Without the days on a larger board the gap is about 0.35.

### 5. Extensions
Model which grades I choose to try, so selection is handled directly. Then change points and seasonality.

## Checks

- **Recovery test:** simulate a climber with a known ability curve and known factor effects, fit the model, and confirm it recovers both. The simulated climber moves to climbs with fewer ascents over time, as I did, and the model must not mistake that for a change in ability. This comes before fitting real data.
- **Holdout:** leave out September 16 to December 15, 2026, and predict flashes and sends. Compare log loss and calibration with the baseline. One holdout is noisy, so also score the three-month windows before it. Climbs after December 15 were added once the results were known, so they extend the history but are never scored.
- **Do the factors help?** Compare holdout predictions with and without them. A factor that doesn't improve prediction is reported that way.
- **Posterior predictive checks:** does the model reproduce my flash rate at each grade, and my pyramid?

### Results of the evaluation

See `notebooks/05_evaluation.ipynb`. The ability model's predictions were made before the last export. Two community grades changed in it, which moved some gaps by about 0.001. Gaps are in log loss, with 95% intervals, and below zero is better.

| Test | Period | Sends | Flashes |
|---|---|---|---|
| Three months ahead, against grade only | Holdout | 0.002 (-0.020 to 0.021) | 0.005 (-0.012 to 0.024) |
| | 11 earlier windows | -0.044 (-0.061 to -0.028) | -0.037 (-0.055 to -0.019) |
| Next climb, against updated Elo | Holdout | -0.019 (-0.040 to 0.001) | -0.003 (-0.024 to 0.018) |
| | Three months before | -0.020 (-0.046 to 0.005) | -0.021 (-0.046 to 0.004) |

- **Three months ahead:** a tie with grade only on the holdout, so the bar isn't cleared there. It is better on the earlier windows, but ascent counts and grades from today give it a little information from after those windows.
- **Next climb:** a small edge over updated Elo for sends, with intervals that just include zero, and no clear difference for flashes.
- **Simulated logs** match my sends at each grade. The model expects more flashes than I get from 7c (V9) up, because it gives every try on a climb the same chance.

## Limits the write-up should name

- I chose which problems to try and log, so the data is concentrated near my level.
- Failed attempts only exist from August 2022.
- Tries were recorded in three different ways over the years. The new app's export adds failed tries before a same-day send to that send and drops any after it, which matches the rule used for Aurora.
- The community grade is probably today's consensus, not the grade when I climbed the problem.
- Some entries are probably friends' sends.
- I mostly climb on the 8 x 12 board and sometimes on a larger one, and the log doesn't say which. Climbs too wide for the 8 x 12 mark 17 days in the model period on the larger board, and those days have much higher grades. A trial fit with an effect for those days left the 2026 fall unchanged, at 0.54 of a grade, before the last climbs were added. Leaving those days out of the full log gives 0.49, against 0.47 with them, so board size isn't in the model. Days on the larger board with only climbs that fit both can't be seen.
- Climbs are identified by name and angle only, so different problems with the same name are treated as one.
- Aurora's times of day are corrected, not original. Winter times could still be off by about an hour, so time of day is only approximate before March 2026.
- Session position assumes climbs were logged as they happened. No session of five or more climbs looks entered in one go: the typical gap between entries is at least about two minutes in every one. A few may still have been logged afterwards.

## Milestones

Each one is a pull request.

1. A tidy dataset, with tests.
2. Exploration, including the grade comparison and a first look at angle and rest days.
3. The Elo baseline.
4. The main model, passing the recovery test.
5. The send-likelihood factors.
6. Evaluation against the baseline.
7. The write-up, and a page on my site.

## Repo layout

```
docs/               this plan and the decision log
data/raw/           exports, never edited, never committed
data/processed/     tidy tables, rebuilt from raw, never committed
data/sample/        small synthetic dataset for tests and demos
src/kilter/
  build.py          raw files to the tidy table
  io.py             load the exports and the climb database
  clean.py          combine sources, unify tries, flag friends' sends
  grades.py         Font, V and numeric grades
  explore.py        first-look comparisons for the exploration
  features.py       sessions, rest days, session position, repeats, off-Kilter periods
  models/elo.py     baseline
  models/ability.py PyMC model
  simulate.py       simulated climbers for the recovery test
  fit.py            fit the ability model and save the draws
  predict.py        forecasts from the ability model, next to the baselines
  evaluate.py       holdout, calibration, predictive checks
  plots.py          figures
notebooks/          exploration and presentation only
tests/
reports/            figures and the write-up
```
