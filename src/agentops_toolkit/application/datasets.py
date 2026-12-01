"""Dataset discovery and loading from configured directories."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError

from agentops_toolkit.domain.common import NotFoundError, ValidationFailedError, validate_id
from agentops_toolkit.domain.evaluation import Dataset


class DatasetCatalog:
    def __init__(self, directories: list[Path], *, max_cases: int) -> None:
        self.directories = directories
        self.max_cases = max_cases

    def _path(self, dataset_id: str) -> Path | None:
        validate_id(dataset_id, what="dataset_id")
        for d in self.directories:
            p = d / f"{dataset_id}.json"
            if p.is_file():
                return p
        return None

    def load(self, dataset_id: str) -> Dataset:
        path = self._path(dataset_id)
        if path is None:
            raise NotFoundError(f"Dataset {dataset_id!r} not found.", details={"available": self.list_ids()})
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            dataset = Dataset.model_validate(raw)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise ValidationFailedError(f"Dataset {dataset_id!r} is invalid: {exc}") from exc
        if dataset.dataset_id != dataset_id:
            raise ValidationFailedError(f"File {path.name} declares dataset_id {dataset.dataset_id!r}.")
        if len(dataset.cases) > self.max_cases:
            raise ValidationFailedError(f"Dataset has {len(dataset.cases)} cases; limit is {self.max_cases}.")
        return dataset

    def list_ids(self) -> list[str]:
        ids: set[str] = set()
        for d in self.directories:
            if d.is_dir():
                ids.update(p.stem for p in d.glob("*.json"))
        return sorted(ids)
