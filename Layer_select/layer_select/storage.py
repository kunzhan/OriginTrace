from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class PredictionStore:
    """Append-only, sample-level checkpoint used for safe resume."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.records: dict[str, dict[str, Any]] = {}
        if self.path.is_file():
            with self.path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                        self.records[str(record["index"])] = record
                    except (json.JSONDecodeError, KeyError) as exc:
                        raise ValueError(
                            f"Invalid checkpoint {self.path}:{line_number}"
                        ) from exc

    def has(self, sample_index: str) -> bool:
        return sample_index in self.records

    def append(self, record: dict[str, Any]) -> None:
        index = str(record["index"])
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
        self.records[index] = record

