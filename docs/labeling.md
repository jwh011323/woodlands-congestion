# Labelling vehicles for fine-tuning

The pretrained YOLO model misses most motorcycles and most vehicles at night.
These steps produce hand-checked boxes to fine-tune it and to measure accuracy.

## 1. Build the image set

```bash
python src/clean_metadata.py
python src/make_label_set.py
```

`make_label_set.py` picks 160 images:

| split | dates | per camera | use |
|---|---|---|---|
| train | 2025-01-01 to 2025-01-27 | 60 | fine-tuning |
| test | 2025-12-01 to 2025-12-07 | 20 | accuracy check only, never trained on |

Images are spread evenly over eight 3-hour slots, so night and rush hours are
covered. Everything outside the direction zones in `config/zones.json` is
greyed out, so only vehicles on the counted roads need boxes. Each image comes
with the current model's boxes already drawn.

## 2. Start Label Studio

Label Studio runs from its own virtual environment, `.venv-label`, to keep its
dependencies away from the detection code. One-time setup:

```bash
python3 -m venv .venv-label
.venv-label/bin/python -m pip install label-studio "sentry-sdk<3"
```

Then, each time:

```bash
scripts/start_labeling.sh
```

This serves the images at http://localhost:8081 and opens Label Studio at
http://localhost:8080 with usage analytics turned off. Its database lives in
`data/label-studio/`. Stop both with Ctrl+C.

## 3. Create the project (once)

1. Sign up on the local page (the account exists only on this computer).
2. **Create Project**, name it `woodlands-vehicles`.
3. **Labeling Setup** → **Custom template** → paste `config/label_studio.xml` → **Save**.
4. **Import** → upload `data/labeling/tasks.json`.
5. **Settings** → **Annotation** → turn on **Use predictions to prelabel tasks**
   (the model's boxes then open as an editable draft).

### Refreshing the pre-filled boxes

To swap in boxes from a better setting without touching labelled images:

```bash
python src/prelabel.py                       # writes data/labeling/prelabels.json
cp data/label-studio/label_studio.sqlite3 data/label-studio/backup-$(date +%Y%m%d-%H%M).sqlite3
.venv-label/bin/python scripts/ls_replace_predictions.py
```

Only tasks with no submitted annotation and no draft are changed. Reload the
page afterwards. The settings comparison is in the `src/prelabel.py` docstring.

## 4. Labelling rules

Draw a box around **every vehicle on the visible road**, even when only its
lights are visible at night.

| key | class | includes |
|---|---|---|
| 1 | car | cars, vans, pickups, taxis |
| 2 | bus | buses, coaches |
| 3 | truck | lorries, trailers, tankers |
| 4 | motorcycle | motorcycles and scooters, with rider |

- Fix the drafts: delete wrong boxes, change wrong classes, tighten loose boxes.
- At night, a pair of headlights or taillights is one vehicle. A single light
  in the motorcycle lane is a motorcycle.
- In a dense queue where vehicles overlap, box what you can see of each one.
- Box partly hidden vehicles if at least about a third is visible.
- Skip vehicles cut by the grey edge if less than half is inside.
- Press **Submit** after each image. Do the `test` images with the same care:
  they are the yardstick.

Tasks have `split` and `camera` fields; use the filter bar to do one group at a time.

- **Check every pre-filled class.** The pretrained model often calls container
  lorries and box trucks `bus`. A bus has a row of side windows; anything with
  a cab and a cargo box or container is a `truck`.

## 5. Export and convert

Only **submitted** images are exported as labels. An image you edited but did
not submit stays a draft (the task list shows 0 annotations for it).

**Export** → **JSON** → save as `data/labeling/export.json`, then:

```bash
python src/labels_to_yolo.py
```

This writes `data/yolo/` with `images/`, `labels/` and `dataset.yaml`. The
last 5 dates of the train split become the validation set; the test split
stays separate. `--include-drafts` also converts unsubmitted images, for a
quick check only.

## 6. Fine-tune and evaluate

```bash
python src/labels_to_yolo.py --val-days 3      # few labelled dates: keep val small
python src/make_tiles.py                       # 640x640 tiles per split -> data/yolo_tiles/
python src/train.py --model models/yolo26s.pt --epochs 40 --name round1_s
python src/evaluate.py --model runs/round1_s/weights/best.pt --split val --conf 0.25
python src/evaluate.py --model runs/round1_s/weights/best.pt              # test, once per round
```

Training runs on the same tiles and zoom as detection (640 px tiles at
imgsz 1280). Pick the confidence threshold on val; run test once per round.
On a 16 GB M2 one epoch takes about 2.5 minutes, longer once memory swaps.

Then refresh the pre-filled boxes of the images not labelled yet with the new
model (see "Refreshing the pre-filled boxes"):

```bash
cp runs/round1_s/weights/best.pt models/round1_s.pt
python src/prelabel.py --model models/round1_s.pt --conf 0.2
```

### Results

Test split: 40 images (2025-12-01 to 07), 2,016 boxes. The boxes were
pre-filled by a model, then checked and corrected by hand. Tiled
detection, conf 0.25, a match needs IoU 0.5 and the right class.

| model | train images | recall | precision | motorcycle | night | count error per image |
|---|---|---|---|---|---|---|
| yolo26s, COCO only | 0 | 0.32 | 0.83 | 0.00 | 0.14 | 31.0 (61%) |
| yolo26m, COCO only | 0 | 0.39 | 0.86 | 0.00 | 0.18 | 27.4 (54%) |
| yolo26s, round 1 | 15 + 5 val | 0.71 | 0.73 | 0.49 | 0.59 | 6.7 (13%) |
| yolo26s, round 2 | 34 + 6 val | 0.78 | 0.71 | 0.65 | 0.75 | 6.7 (13%) |

Round 2 finds more vehicles but counts 5.5 too many per image on average
(round 1: 1.9 too few). Two causes seen on the test images: long trucks
split into two boxes, and night motorcycles that the test labels box tightly
around the headlight while the model boxes the whole bike (IoU under 0.5,
so they count as both a miss and a false box). At IoU 0.3, round 2 recall is
0.84 (night 0.84, day 0.89).

The table keeps conf 0.25 for both rounds so they compare like for like. For
round 2 the 6 val images favoured conf 0.2, where the test count error is 8.6
(17%). Round 2 was therefore scored on test at both thresholds.

## Note for detection

The fine-tuned model learns on masked images, so `src/detect.py` applies the
same kind of mask before detecting. The zones follow the camera, which slowly
turned over the two years; `src/camera_drift.py` measures this per week:

```bash
python src/camera_drift.py                     # writes config/camera_offsets.csv
python src/detect.py --model models/round2_s.pt --out data/interim/detections_round2_aligned.csv
```

Known limits:

- Packed motorcycles are mostly missed, by day and by night: 0 to 2 boxes in
  photos with more than a hundred. This affects the motorcycle lane of the 2702
  flyover (evenings) and the lane beside the railway on the causeway towards
  Singapore (mornings). At night some of them are boxed as cars.
  Do not use the counts of `flyover_motorcycles_to_my` and `flyover_to_my` as a
  measure of congestion, nor `n_motorcycle` of `causeway_fenced_to_sg`.
- For these three lanes, `src/lane_coverage.py` measures the share of the lane
  that is covered instead.
- Cars also use the lane beside the railway outside the morning peak. They are
  counted well but cover less of the lane than packed motorcycles, so its
  congestion score takes the larger of the coverage and the car count.
- One Causeway lane (`causeway_middle`) carries buses and lorries to Singapore
  at some times and to Malaysia at others. Its vehicles are counted but belong
  to neither direction.
- The test images cover neither the flyover nor the lanes later added at the
  edges of the 2702 roads, and all come from one week.
- On the test images the total count is 14% too high by day and 2% too high at
  night, so night looks slightly quieter than it is.
- Fog and heavy rain hide vehicles. `src/image_quality.py` scores how visible
  the railings and walls beside the roads are, compared with the usual at that
  time of day, and `src/count_vehicles.py` leaves out the bad photos: 1,450 of
  66,912 (2.2%), of which 1,358 for poor visibility and the rest for cut-off
  files, repeated files or wrong timestamps (`config/bad_periods.csv`).
- The dropped photos are not spread evenly: 18% of the 2702 photos in October
  2026 (haze) and 6-7% of those between 12:00 and 16:59, when it rains most.
  Jams caused by heavy rain are therefore under-represented.
- Photos just above the visibility cut (0.55-0.7) still give counts about 5-25%
  below the usual.
- Old photos sent under a new timestamp are only noticed when the file is
  identical or when the daylight does not fit the time.

## Congestion score

```bash
python src/count_vehicles.py
python src/lane_coverage.py                    # about 3 minutes
python src/congestion_index.py                 # writes data/processed/congestion.csv
python src/analyze_congestion.py               # writes docs/figures/
```

The score says how full a road is: 0 = empty, 100 = queued on all lanes. How it
is measured per road is described in `src/congestion_index.py`. The values that
stand for a full road were fitted to photos whose fullness was estimated by eye,
then tested on 24 other photos per camera, rated before seeing the scores. All
ratings were made by an AI assistant, not by a person.

| road | correlation | mean error (points) | day / night bias |
|---|---|---|---|
| `causeway_to_my` | 0.82 | 5 | +1 / -6 |
| `causeway_to_sg` | 0.97 | 7 | +2 / -5 |
| `causeway_fenced_to_sg` | 0.95 | 9 | -8 / -3 |
| `causeway_road_to_my` | 0.83 | 13 | +7 / -7 |
| `flyover_to_my` | 0.86 | 7 | -5 / 0 |
| `city_to_sg` | 0.88 | 7 | -2 / -8 |

`bke_to_sg` was only compared with 16 photos that were also used for fitting
(0.98, 2 points); `flyover_motorcycles_to_my` was tested earlier (0.99, 4
points on 24 photos).

- `causeway_road_to_my` is the least certain: 5 of 24 photos were off by more
  than 20 points, one hazy night photo by 58 (rated 78, scored 20).
- Night scores are 3 to 8 points too low on five of the six roads. This is not
  corrected, so evenings look slightly better than they are.
- The score stops at 100. `causeway_road_to_my` is at 100 in 17% of all photos
  and 45% of those on weekdays from 16:00 to 19:59 (`causeway_to_sg`: 9% and
  21%). It shows the road in view is full, not how far the queue goes beyond it,
  so "no worse than usual" at those hours can mean "full as usual".
- About 5% of the photos between two full ones suddenly score more than 35
  points lower. In 12 such photos of `causeway_road_to_my`, most showed a road
  that had really emptied; three taken in rain, haze or darkness showed more
  vehicles than were counted. Such dips are more common when visibility is poor
  (11% below 0.75).

### Holidays

`config/public_holidays.csv` lists the public holidays of Singapore
(data.gov.sg, Ministry of Manpower) and Johor (Singapore Consulate in Johor
Bahru; officeholidays.com for days added later). `config/school_holidays.csv`
has the school holidays (MOE press releases; ecentral.my for Johor). Not
confirmed by an official Johor notice: the replacement holidays on 3 and 24
March 2025.

- The long-weekend figure rests on 9 weekends: 6 from Saturday to Monday and 3
  from Friday to Sunday. They are shown apart because the same weekday plays a
  different part in them.
- School holidays are too few and too unlike each other to separate their
  effect from the time of year.
