"""Table of the runs of train.py: their settings and best validation step, best AUC@3 first."""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.logging_utils import configure_logging, get_logger  # noqa: E402

logger = get_logger(__name__)


def summarize(out_dir: Path) -> list[dict]:
    rows = []
    for path in sorted(out_dir.glob("*/validation.csv")):
        config = json.loads((path.parent / "config.json").read_text())
        with open(path, newline="") as f:
            validation = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
        settings = {"name": config["name"], "rank": config["rank"], "alpha": config["alpha"], "lr": config["lr"]}
        best = max(validation, key=lambda row: row["auc_3"])
        rows.append({**settings, **best, "pretrained_auc_3": validation[0]["auc_3"]})
    return sorted(rows, key=lambda row: -row["auc_3"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    rows = summarize(args.out_dir)
    if not rows:
        parser.error(f"no runs in {args.out_dir}")
    lines = [list(rows[0])] + [[f"{v:.4g}" if isinstance(v, float) else str(v) for v in row.values()] for row in rows]
    widths = [max(map(len, column)) for column in zip(*lines)]
    table = "\n".join("  ".join(cell.ljust(width) for cell, width in zip(line, widths)) for line in lines)
    logger.info("Best validation step of each run:\n%s", table)


if __name__ == "__main__":
    configure_logging()
    main()
