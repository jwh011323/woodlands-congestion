# Replay page

[index.html](index.html) plays back the scores of any day from 1 January 2025 to
19 December 2026, with the camera photos and, from June 2026, the forecasts.
It is a single static page without a build step.

```bash
python src/forecast.py --period test    # forecasts (needs LightGBM and libomp)
python src/export_web.py                # packs them with the scores into docs/data/
python -m http.server 8765              # then open http://localhost:8765/docs/
```

- The photos are not copied here. The page loads each from data.gov.sg, at the
  address it was downloaded from for this project.
- The road outlines move with the camera, which turned slowly over the two
  years.
- Forecasts are shown only for the test period. The models learned from the time
  before it.
- Missing and unclear photos have no score; they are not shown as 0.
