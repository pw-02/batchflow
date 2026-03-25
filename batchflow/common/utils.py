from pathlib import Path
import csv
from typing import Any

from pathlib import Path
import csv
from typing import Any



class CsvLogger:
    """
    Flexible CSV logger that allows evolving schemas.

    - New fields are automatically added to header
    - Missing fields are written as empty
    - File is rewritten only when schema expands
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        self._rows: list[dict[str, Any]] = []
        self._fieldnames: list[str] = []

    def log(self, row: dict[str, Any]) -> None:
        # detect new fields
        new_fields = [k for k in row.keys() if k not in self._fieldnames]

        if new_fields:
            self._fieldnames.extend(new_fields)

        self._rows.append(row)

    def flush(self) -> None:
        if not self._rows:
            return

        with self.path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=self._fieldnames,
                extrasaction="ignore",
            )
            writer.writeheader()

            for row in self._rows:
                writer.writerow(row)

    def close(self) -> None:
        self.flush()

class SmoothedMeter:
    def __init__(self, window_size: int = 20) -> None:
        self.window_size = window_size
        self.values: list[float] = []

    def update(self, value: float) -> None:
        self.values.append(float(value))
        if len(self.values) > self.window_size:
            self.values.pop(0)

    @property
    def avg(self) -> float:
        if not self.values:
            return 0.0
        return sum(self.values) / len(self.values)
