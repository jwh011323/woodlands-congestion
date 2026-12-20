# Woodlands Checkpoint Congestion

Measuring and forecasting vehicle congestion at Singapore's Woodlands Checkpoint
from public traffic-camera images (data.gov.sg, cameras 2701 and 2702).

Work in progress.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Download images

```bash
# One-week test, every 30 minutes (the default)
python src/download_images.py --start 2025-12-01 --end 2025-12-08
```

Images and `metadata.csv` go to `data/raw/` (not committed). Rerunning the same
command resumes and retries failed snapshots.
