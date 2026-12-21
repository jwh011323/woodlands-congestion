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

## Note for detection

The fine-tuned model learns on masked images, so detection must apply the
same mask (`apply_mask` in `src/make_label_set.py`).
