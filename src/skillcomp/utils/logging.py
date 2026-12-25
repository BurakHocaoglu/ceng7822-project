"""CSV + TensorBoard logger. Every row carries global_env_steps."""
from __future__ import annotations

import csv
import json
from pathlib import Path

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # tensorboard optional
    SummaryWriter = None


class Logger:
    def __init__(self, run_dir: str | Path, config: dict):
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "config.json").write_text(json.dumps(config, indent=2, default=str))
        self._csv = open(self.dir / "progress.csv", "w", newline="")
        self._writer = None
        self._keys: list[str] | None = None
        self.tb = SummaryWriter(str(self.dir)) if SummaryWriter else None

    def log(self, step: int, row: dict):
        row = {"global_env_steps": step, **row}
        if self._keys is None:
            self._keys = list(row.keys())
            self._writer = csv.DictWriter(self._csv, fieldnames=self._keys)
            self._writer.writeheader()
        elif any(k not in self._keys for k in row):
            # A row with new columns (e.g. the first evaluation): rewrite the file
            # with the widened header so no column is silently dropped.
            self._keys += [k for k in row if k not in self._keys]
            self._csv.close()
            path = self.dir / "progress.csv"
            with open(path, newline="") as f:
                old = list(csv.DictReader(f))
            self._csv = open(path, "w", newline="")
            self._writer = csv.DictWriter(self._csv, fieldnames=self._keys)
            self._writer.writeheader()
            self._writer.writerows(old)
        self._writer.writerow(row)
        self._csv.flush()
        if self.tb:
            for k, v in row.items():
                if k != "global_env_steps" and isinstance(v, (int, float)):
                    self.tb.add_scalar(k, v, step)

    def close(self):
        self._csv.close()
        if self.tb:
            self.tb.close()
