# Woodlands Checkpoint Congestion

How full are the roads between Singapore and Johor Bahru, and when will they jam?
This project measures it from two years of public traffic-camera photos and
forecasts it.

**[Open the simulator](https://jwh011323.github.io/woodlands-congestion/)**: replay
any day of 2025 and 2026, or see what to expect on any day of 2027.

[![The simulator on Friday 7 August 2026 at 16:00, with a score on each road](docs/figures/replay.jpg)](https://jwh011323.github.io/woodlands-congestion/)

- **65,462 photos** from two cameras, every 30 minutes from January 2025 to
  December 2026, turned into a 0-100 score for eight roads.
- **Recall from 0.32 to 0.78** after fine-tuning a YOLO detector on 34 labelled
  photos of these cameras.
- **15% smaller error** than assuming nothing changes, when forecasting 30 minutes
  ahead (12.3 against 14.5 points).

## How it works

1. **Collect.** Photos of cameras 2701 (the Causeway) and 2702 (the checkpoint)
   come from the data.gov.sg Traffic Images API. Of 66,912 up-to-date
   photos, 1,450 were dropped because of fog, heavy rain, damaged or repeated files
   or wrong timestamps.
2. **Detect.** A YOLO26s model, fine-tuned on these cameras, finds cars, buses,
   lorries and motorcycles. Each photo is cut into tiles because the vehicles are
   small.
3. **Follow the camera.** One camera slowly turned by almost the width of a
   carriageway over the two years. The road outlines are moved with it, week by
   week, so that vehicles are counted in the right direction.
4. **Score.** 0 is an empty road, 100 is queued on all lanes. Packed motorcycles
   cannot be counted one by one, so three lanes are scored by how much of the lane is
   covered (beside the railway, by the car count if that is higher).
5. **Forecast.** Simple rules, a linear regression and LightGBM are compared 30
   minutes, 2 hours and a day ahead. A separate model gives the outlook for 2027
   from the calendar alone.

## When it jams

![Mean score by weekday and hour for six roads](docs/figures/week_pattern.png)

- **To Malaysia**, the road to the checkpoint is fullest on weekdays around 18:00
  (87 on average). On Saturdays it stays busy from morning to evening.
- **To Singapore**, the Causeway has two weekday peaks: around 07:00 (79) and
  16:00 (75).
- **Motorcycles** to Johor fill their flyover lane on weekdays from
  18:00 to 20:00 (84 to 90), while it is nearly empty in the morning.
- **Long weekends** move the queues. When Saturday to Monday is off, the car lanes
  to Johor are 66 points fuller than usual around noon on Sunday
  ([figure](docs/figures/long_weekends.png), six such weekends).

## How good the forecasts are

![Mean absolute error of five methods at three horizons](docs/figures/forecast_error.png)

The models were tested on 1 June to 19 December 2026, which was not used to train
them or to choose settings. LightGBM had the smallest error on every road.

- The gain is clear at 30 minutes and small a day ahead: 15.5 points against 16.2
  for the usual score at that weekday and time.
- A day ahead, it is not better than the usual score at calling jams.
- The 2027 outlook was tested by fitting on 2025 and judging on 2026. Its error
  was 16.3 points against 16.9 for the usual score, and 16.5 against 19.3 in or
  next to holidays. Its settings were chosen on January to May 2026, which is part
  of that test.

More in [docs/forecasting.md](docs/forecasting.md).

## How good the measurement is

The detector was tested on 40 photos (2,016 vehicles) from a week that was not used
for training:

| model | recall | precision | recall at night | count error per photo |
|---|---|---|---|---|
| YOLO26s as downloaded | 0.32 | 0.83 | 0.14 | 61% |
| fine-tuned | 0.78 | 0.71 | 0.75 | 13% |

The labels were pre-filled by a model, then checked and corrected by hand.

For seven of the eight roads the score was compared with the fullness of 24 photos,
rated by eye and not used to set the scale. The mean error was 4 to 13 points and the correlation
0.82 to 0.99. An AI assistant made these ratings, not a person. Details are in
[docs/labeling.md](docs/labeling.md).

## Limits

- The score stops at 100. It shows that the road in view is full, not how long the
  queue is beyond it or how many minutes the crossing takes.
- On the test photos the detector counts 14% too many vehicles by day and 2% too many
  at night.
- Night scores are 3 to 8 points too low on five roads.
- Photos in fog and heavy rain are dropped, so jams in bad weather are
  under-represented.
- The test photos for the detector come from a single week and do not cover the
  flyover.
- The forecasts know nothing about weather, accidents or open counters.
- The simulator does not run live. The measured data ends on 19 December 2026.

## Run it

The simulator needs only this repository, and the internet for the photos:

```bash
python3 -m http.server 8765    # then open http://localhost:8765/docs/
```

The photos, labels, model weights and tables are too large for git and are not
included, so the full pipeline starts from the download:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
brew install libomp                       # macOS only, needed by LightGBM

python src/download_images.py --start 2025-01-01 --end 2026-12-20    # about a day
python src/clean_metadata.py
python src/image_quality.py
python src/detect.py --model models/round2_s.pt \
    --out data/interim/detections_round2_aligned.csv                 # about 17 hours on an Apple M2
python src/count_vehicles.py
python src/lane_coverage.py
python src/congestion_index.py
python src/analyze_congestion.py
python src/forecast.py --period test
python src/plot_forecast.py
python src/outlook.py --period future
python src/export_web.py
```

`models/round2_s.pt` is the fine-tuned detector. How to label photos and train it
is in [docs/labeling.md](docs/labeling.md).

| folder | content |
|---|---|
| `src/` | the pipeline, one script per step |
| `config/` | road outlines, camera movement, holidays |
| `scripts/` | helpers for labelling in Label Studio |
| `docs/` | the simulator, its data, figures and notes |

## Data

Contains information from Traffic Images accessed in December 2026 from
[data.gov.sg](https://data.gov.sg), made available under the terms of the
[Singapore Open Data Licence version 1.0](https://data.gov.sg/open-data-licence).
This is a personal project and is not connected with any government agency.
