from pathlib import Path
import csv
from typing import Any


class CsvLogger:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w", newline="", encoding="utf-8")
        self._writer: csv.DictWriter[str] | None = None
        self._fieldnames: list[str] | None = None

    def log(self, row: dict[str, Any]) -> None:
        if self._writer is None:
            self._fieldnames = list(row.keys())
            self._writer = csv.DictWriter(self._file, fieldnames=self._fieldnames)
            self._writer.writeheader()

        assert self._fieldnames is not None
        missing = [name for name in self._fieldnames if name not in row]
        extra = [name for name in row if name not in self._fieldnames]
        if missing or extra:
            raise ValueError(
                f"CSV row schema mismatch. missing={missing}, extra={extra}, "
                f"expected={self._fieldnames}, got={list(row.keys())}"
            )

        self._writer.writerow(row)

    def flush(self) -> None:
        self._file.flush()

    def close(self) -> None:
        self._file.flush()
        self._file.close()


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
