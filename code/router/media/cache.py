"""Content-addressed cache for media extraction results.

Two reasons this exists. Cost and time: the 33 files are extracted once instead
of on every run. And reproducibility: routing is otherwise not deterministic,
and pinning the media layer means a re-run only varies in the routing call.

The key includes a hash of the file bytes, so replacing a media file
invalidates its entry automatically rather than silently serving a stale
result for different content.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


class MediaCache:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(media_id: str, path: Path) -> str:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        return f"{media_id}-{digest}"

    def _path_for(self, key: str) -> Path:
        return self.directory / f"{key}.json"

    def get(self, key: str) -> dict | None:
        path = self._path_for(key)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            # A truncated write from an interrupted run. Drop it and re-extract
            # rather than propagating corrupt data into routing.
            path.unlink(missing_ok=True)
            return None

    def put(self, key: str, payload: dict) -> None:
        # Write to a temp file and move, so an interrupt cannot leave a
        # half-written JSON file behind.
        target = self._path_for(key)
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        temporary.replace(target)

    def count(self) -> int:
        return len(list(self.directory.glob("*.json")))
