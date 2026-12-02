"""Write-once artifact storage.

``ArtifactRepository`` is the persistence boundary used by application services.
``FileArtifactStore`` is the local/demo implementation: one JSON document per
artifact under ``<data_dir>/<kind>/<id>.json``. Artifacts are immutable — a second
write to the same ID raises ``ConflictError`` (enforced atomically with ``os.link``).
A PostgreSQL implementation is planned behind the same protocol (see docs/DECISIONS.md).
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Literal, NamedTuple, Protocol, TypeVar

from pydantic import BaseModel

from agentops_toolkit.domain.common import ConflictError, NotFoundError, validate_id

Kind = Literal["runs", "traces", "baselines", "regression_reports", "assessments"]
M = TypeVar("M", bound=BaseModel)


class KeyBinding(NamedTuple):
    """What an idempotency key is bound to, and the request it was claimed for."""

    value: str
    fingerprint: str | None
    claimed_at: float | None


class ArtifactRepository(Protocol):
    def put(self, kind: Kind, artifact_id: str, model: BaseModel) -> None: ...
    def get(self, kind: Kind, artifact_id: str, model_cls: type[M]) -> M: ...
    def exists(self, kind: Kind, artifact_id: str) -> bool: ...
    def list_ids(self, kind: Kind) -> list[str]: ...
    def claim_key(self, namespace: str, key: str, value: str, *, fingerprint: str | None = None) -> str: ...
    def lookup_key(self, namespace: str, key: str) -> str | None: ...
    def key_binding(self, namespace: str, key: str) -> KeyBinding | None: ...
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

    def _key_path(self, namespace: str, key: str) -> Path:
        return self.root / "keys" / validate_id(namespace, what="namespace") / f"{_safe_key(key)}.json"

    def claim_key(self, namespace: str, key: str, value: str, *, fingerprint: str | None = None) -> str:
        """Bind ``key`` to ``value`` once; return the value already bound if the key was claimed.

        ``fingerprint`` identifies the request the key was claimed for, so a later call can
        tell a genuine retry from a key reused for a different request.
        """
        path = self._key_path(namespace, key)
        record = {"key": key, "value": value, "fingerprint": fingerprint, "claimed_at": time.time()}
        with self._lock:
            if self._write_once(path, json.dumps(record)):
                return value
            return str(json.loads(path.read_text(encoding="utf-8"))["value"])

    def key_binding(self, namespace: str, key: str) -> KeyBinding | None:
        try:
            raw = json.loads(self._key_path(namespace, key).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        claimed_at = raw.get("claimed_at")
        return KeyBinding(
            value=str(raw["value"]),
            fingerprint=raw.get("fingerprint"),
            claimed_at=float(claimed_at) if claimed_at is not None else None,
        )

    def lookup_key(self, namespace: str, key: str) -> str | None:
        binding = self.key_binding(namespace, key)
        return binding.value if binding else None

    def release_key(self, namespace: str, key: str, value: str) -> bool:
        """Unbind ``key`` if it is still bound to ``value`` (used when a claimed run fails).

        Keys are an index, not artifacts: releasing one never touches a stored artifact.
        """
        path = self._key_path(namespace, key)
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
    return hashlib.sha256(key.encode()).hexdigest()[:32]
