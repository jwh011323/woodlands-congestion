# Forecasting the congestion score

```bash
brew install libomp                       # macOS only, needed by LightGBM
python src/forecast.py --period test      # about 20 seconds
python src/plot_forecast.py
```

The task: say how full each road will be 30 minutes, 2 hours or a day from now,
from the scores known so far and the calendar (weekday, public and school
holidays of Singapore and Johor). How the score is made is described in
[labeling.md](labeling.md).

## How the methods were compared

- The data is split by time: January to December 2025 for training, January to
  May 2026 for choosing settings, 1 June to 19 December 2026 for the test. The
  models were fitted again on everything before June and scored on the test
  period once, after all choices were made.
- No forecast uses later scores. This was checked by replacing all scores after
  one moment with random numbers: the forecasts made up to then did not change.
- The linear regression and LightGBM were fitted once and not updated during the
  test period; the simple methods always use the latest weeks.
- An ARMA model of the difference from the usual score was also tried. It was
  worse than the linear regression on the validation period and was dropped.
- All methods are fitted for the same error measure and judged on the same
  photos. Times without a usable photo are not judged.

## Result

Mean absolute error in points of the 0-100 score, averaged over the six roads
that queue (per road: [figures/forecast_error.csv](figures/forecast_error.csv)):

| method | 30 min | 2 h | 24 h |
|---|---|---|---|
| latest score | 14.5 | 23.7 | 22.4 |
| same time last week | 20.5 | 20.5 | 20.5 |
| usual score (median of 16 weeks) | 16.2 | 16.2 | 16.2 |
| linear regression | 13.3 | 15.8 | 16.0 |
| **LightGBM** | **12.3** | **15.0** | **15.5** |

![Errors of the methods](figures/forecast_error.png)
![An average week](figures/forecast_week.png)

- LightGBM had the smallest error on every road at every horizon. The order is
  the same with the root mean squared error.
- The gain shrinks with the horizon. Against the usual score it is 4.0 points at
  30 minutes, 1.3 at 2 hours and 0.7 a day ahead (95% interval 0.4 to 1.1,
  resampling whole weeks).
- A day ahead, the gain over the usual score is small on ordinary days (15.4
  against 15.8 points) and large on long weekends (17.5 against 22.3). The usual
  score knows nothing about holidays; the linear regression does and reaches
  19.2. The test period has only two whole long weekends and the end of a third
  (12 days with the days before and after), so these numbers are uncertain.
- Calling a jam (score of 70 or more) a day ahead is not better than with the
  usual score: LightGBM finds 54% of them and is right in 72% of its calls, the
  usual score 60% and 67%.

## Outlook for dates months ahead

```bash
python src/outlook.py --period year      # judged on 2026
python src/outlook.py --period future    # 20 December 2026 to 31 December 2027
```

The forecasts above need scores from the last hours or days. The outlook uses
only the calendar: weekday, time, public and school holidays of Singapore and
Johor. LightGBM gives an expected score, a range meant to hold 8 of 10 scores,
and the chance of a jam (70 or more).

The test repeats the real use, a year ahead: fitted on 2025, then not updated
until 19 December 2026. Mean absolute error over the six roads that queue:

| method | all days | ordinary days | in or next to a holiday |
|---|---|---|---|
| usual score, last 16 weeks | 17.4 | 16.9 | 19.6 |
| usual score, past year | 16.9 | 16.4 | 19.3 |
| **LightGBM, calendar only** | **16.3** | **16.3** | **16.5** |

- On ordinary days it is hardly better than the usual score. The gain is on
  holidays.
- The error was 16.1 points in January to June and 16.6 in July to December.
- 80% of the scores on these roads fell inside the range (75% to 86% per road,
  with the two exits).
- The stated chance of a jam was close to what happened: of the times given 80%
  or more, 86% were jams; of those given 20% or less, 6%.
- Settings were chosen on January to May 2026, which is part of this test.
  Fitted on everything before June 2026 and judged on June to December
  (`--period test`), the error was 16.1 points, against 16.5 for the usual score
  of the past year.
- After a first test run the upper bound of one road was stuck at 100. The fix
  was found on January to May 2026; the expected scores did not change.
- Expected score (a median), range and chance of a jam come from separate models
  and can disagree a little.
- The model has seen most holidays once or twice, so single holidays are
  uncertain.
- Johor's 2027 holidays are from the Prime Minister's Department list, with
  replacement days added by its rule for Sundays. Those marked tentative may
  still move. Its 2027 school holidays are from a website that is not the
  ministry's own.
- The RTS Link railway between Woodlands North and Johor Bahru is
  [expected to open in February 2027](https://www.asiaone.com/malaysia/jb-singapore-rts-link-clears-key-hurdles-ahead-expected-february-2027-opening-say-anwar).
  The model cannot know what that changes.

## Limits

- The score is itself 5 to 13 points off the ratings by eye, and a road can fill
  and empty within 30 minutes. Part of the error cannot be forecast away.
- The score stops at 100, so the models cannot tell how long a full road's queue
  is.
- The measurement of a score uses photos from the weeks around it (what an
  empty lane looks like, camera drift). Live use would have to do with the weeks
  before.
- The models know nothing about weather, accidents or how many checkpoint
  counters are open.
- A few Johor holidays were announced at short notice, but the models treat all
  holidays as known a day ahead.
