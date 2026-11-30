"""Write-once artifact storage.

``ArtifactRepository`` is the persistence boundary used by application services.
``FileArtifactStore`` is the local/demo implementation: one JSON document per
artifact under ``<data_dir>/<kind>/<id>.json``. Artifacts are immutable — a second
write to the same ID raises ``ConflictError`` (enforced atomically with ``os.link``).
A PostgreSQL implementation is planned behind the same protocol (see docs/DECISIONS.md).
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Literal, Protocol, TypeVar

from pydantic import BaseModel

from agentops_toolkit.domain.common import ConflictError, NotFoundError, validate_id

Kind = Literal["runs", "traces", "baselines", "regression_reports", "assessments"]
M = TypeVar("M", bound=BaseModel)


class ArtifactRepository(Protocol):
    def put(self, kind: Kind, artifact_id: str, model: BaseModel) -> None: ...
    def get(self, kind: Kind, artifact_id: str, model_cls: type[M]) -> M: ...
    def exists(self, kind: Kind, artifact_id: str) -> bool: ...
    def list_ids(self, kind: Kind) -> list[str]: ...
    def claim_key(self, namespace: str, key: str, value: str) -> str: ...
    def lookup_key(self, namespace: str, key: str) -> str | None: ...
    def release_key(self, namespace: str, key: str, value: str) -> bool: ...


class FileArtifactStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self._lock = threading.Lock()

    def _path(self, kind: Kind, artifact_id: str) -> Path:
        validate_id(artifact_id, what=f"{kind} id")
        return self.root / kind / f"{artifact_id}.json"

    def _write_once(self, path: Path, data: str) -> bool:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            try:
                os.link(tmp, path)  # atomic; fails if the target exists
            except FileExistsError:
                return False
            return True
        finally:
            os.unlink(tmp)

    def put(self, kind: Kind, artifact_id: str, model: BaseModel) -> None:
        path = self._path(kind, artifact_id)
        if not self._write_once(path, model.model_dump_json(indent=2)):
            raise ConflictError(f"{kind} artifact {artifact_id!r} already exists and is immutable.")

    def get(self, kind: Kind, artifact_id: str, model_cls: type[M]) -> M:
        path = self._path(kind, artifact_id)
        try:
            return model_cls.model_validate_json(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise NotFoundError(f"No {kind} artifact with id {artifact_id!r}.") from None

    def exists(self, kind: Kind, artifact_id: str) -> bool:
        return self._path(kind, artifact_id).exists()

    def list_ids(self, kind: Kind) -> list[str]:
        folder = self.root / kind
        if not folder.exists():
            return []
        return sorted(p.stem for p in folder.glob("*.json") if not p.name.startswith(".tmp-"))

    # ------------------------------------------------------------------ idempotency keys

    def claim_key(self, namespace: str, key: str, value: str) -> str:
        """Bind ``key`` to ``value`` once; return the value already bound if the key was claimed."""
        validate_id(namespace, what="namespace")
        path = self.root / "keys" / namespace / f"{_safe_key(key)}.json"
        with self._lock:
            if self._write_once(path, json.dumps({"key": key, "value": value})):
                return value
            return str(json.loads(path.read_text(encoding="utf-8"))["value"])

    def lookup_key(self, namespace: str, key: str) -> str | None:
        path = self.root / "keys" / validate_id(namespace, what="namespace") / f"{_safe_key(key)}.json"
        if not path.exists():
            return None
        return str(json.loads(path.read_text(encoding="utf-8"))["value"])

    def release_key(self, namespace: str, key: str, value: str) -> bool:
        """Unbind ``key`` if it is still bound to ``value`` (used when a claimed run fails).

        Keys are an index, not artifacts: releasing one never touches a stored artifact.
        """
        path = self.root / "keys" / validate_id(namespace, what="namespace") / f"{_safe_key(key)}.json"
        with self._lock:
            try:
                bound = str(json.loads(path.read_text(encoding="utf-8"))["value"])
            except FileNotFoundError:
                return False
            if bound != value:
                return False
            path.unlink()
            return True


def _safe_key(key: str) -> str:
    import hashlib

    return hashlib.sha256(key.encode()).hexdigest()[:32]
