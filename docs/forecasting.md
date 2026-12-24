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
