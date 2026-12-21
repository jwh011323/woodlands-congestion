"""
Swap the pre-filled boxes in Label Studio for those in data/labeling/prelabels.json.

Only tasks with no submitted annotation and no draft are changed, so nothing
already labelled is touched. Run with Label Studio's own environment:

    cp data/label-studio/label_studio.sqlite3 data/label-studio/backup-$(date +%Y%m%d-%H%M).sqlite3
    .venv-label/bin/python scripts/ls_replace_predictions.py [--project woodlands-vehicles] [--dry-run]

Reload the Label Studio page afterwards.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import label_studio

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("LABEL_STUDIO_BASE_DATA_DIR", str(ROOT / "data/label-studio"))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "core.settings.label_studio")
sys.path.insert(0, str(Path(label_studio.__file__).parent))  # Label Studio imports its apps top-level
os.environ.setdefault("COLLECT_ANALYTICS", "false")

import django  # noqa: E402

django.setup()

from django.db import transaction  # noqa: E402
from projects.models import Project  # noqa: E402
from tasks.models import Prediction  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project", default="woodlands-vehicles")
    p.add_argument("--prelabels", default=str(ROOT / "data/labeling/prelabels.json"))
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    data = json.loads(Path(args.prelabels).read_text())
    results, version = data["results"], data["meta"]["model_version"]
    project = Project.objects.get(title=args.project)

    changed = skipped_labelled = missing = 0
    with transaction.atomic():
        for task in project.tasks.all():
            if task.annotations.exists() or task.drafts.exists():
                skipped_labelled += 1
                continue
            key = task.data["image"].split("/", 3)[-1]
            if key not in results:
                missing += 1
                continue
            if not args.dry_run:
                task.predictions.all().delete()
                r = results[key]
                score = sum(x["score"] for x in r) / len(r) if r else None
                Prediction.objects.create(task=task, project=project, result=r, score=score,
                                          model_version=version)
            changed += 1
        if not args.dry_run:
            project.model_version = version
            project.save(update_fields=["model_version"])

    verb = "would replace" if args.dry_run else "replaced"
    print(f"{verb} pre-labels on {changed} tasks; left {skipped_labelled} labelled tasks alone; "
          f"{missing} tasks had no new pre-labels")


if __name__ == "__main__":
    main()
