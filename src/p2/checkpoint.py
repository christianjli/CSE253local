"""Append-only JSONL checkpointing with per-item resume, plus run manifests."""
from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any, Iterable, Optional

from .config import Condition, P2Config


class ConfigMismatch(RuntimeError):
    pass


def atomic_write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class JsonlStore:
    """Append-only JSONL. Every record needs an "item_id". A torn last line (killed session) is dropped."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._done: set[str] = set()
        self._repair()
        self._load_ids()

    def _repair(self) -> None:
        if not self.path.exists():
            return
        data = self.path.read_bytes()
        if not data or data.endswith(b"\n"):
            return
        head, _, tail = data.rpartition(b"\n")
        try:
            json.loads(tail)
            with open(self.path, "ab") as f:  # complete record, just missing the newline
                f.write(b"\n")
        except json.JSONDecodeError:
            with open(self.path, "wb") as f:  # torn write: keep everything before it
                f.write(head + (b"\n" if head else b""))

    def _load_ids(self) -> None:
        if not self.path.exists():
            return
        with open(self.path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    self._done.add(json.loads(line)["item_id"])
                except (json.JSONDecodeError, KeyError):
                    continue

    def done_ids(self) -> set[str]:
        return set(self._done)

    def __contains__(self, item_id: str) -> bool:
        return item_id in self._done

    def __len__(self) -> int:
        return len(self._done)

    def append(self, records: Iterable[dict[str, Any]]) -> int:
        n = 0
        with open(self.path, "a") as f:
            for r in records:
                if r["item_id"] in self._done:
                    continue
                f.write(json.dumps(r) + "\n")
                self._done.add(r["item_id"])
                n += 1
            f.flush()
            os.fsync(f.fileno())
        return n

    def read_all(self) -> list[dict[str, Any]]:
        out = []
        if self.path.exists():
            with open(self.path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            out.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass
        return out


def condition_path(cfg: P2Config, cond: Condition) -> Path:
    return cfg.outputs_dir() / f"{cond.slug()}.jsonl"


def count_done(path: str | Path) -> int:
    p = Path(path)
    if not p.exists():
        return 0
    return len(JsonlStore(p))


def open_condition(cfg: P2Config, cond: Condition, force: bool = False) -> JsonlStore:
    """Open the store for a condition; refuse to resume if result-affecting config changed."""
    path = condition_path(cfg, cond)
    meta_path = path.with_suffix(".meta.json")
    fp = cfg.fingerprint()
    if meta_path.exists() and not force:
        old = json.loads(meta_path.read_text())
        if old.get("fingerprint") != fp:
            raise ConfigMismatch(
                f"{meta_path.name}: config fingerprint {old.get('fingerprint')} != current {fp}. "
                "Results were produced under a different config; pass --force to override."
            )
    atomic_write_json(
        meta_path,
        {
            "condition": cond.to_dict(),
            "key": cond.key(),
            "fingerprint": fp,
            "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
    )
    return JsonlStore(path)


def remaining(items: list, store: JsonlStore, id_fn=lambda x: x.item_id) -> list:
    done = store.done_ids()
    return [x for x in items if id_fn(x) not in done]


# ------------------------------------------------------------------ manifest
def get_llm_bias_commit(root: str | Path) -> Optional[str]:
    try:
        r = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10
        )
        return (r.stdout.strip() or None) if r.returncode == 0 else None
    except Exception:
        return None


def _versions() -> dict[str, Optional[str]]:
    out: dict[str, Optional[str]] = {"python": platform.python_version()}
    for m in ("torch", "transformers", "accelerate", "pandas", "datasets", "numpy"):
        try:
            out[m] = __import__(m).__version__
        except Exception:
            out[m] = None
    return out


def write_manifest(cfg: P2Config, extra: Optional[dict[str, Any]] = None) -> Path:
    """Append a run record (config hash, HF revision, versions, llm_bias commit) to outputs/p2/<model>/manifest.json."""
    path = cfg.outputs_dir() / "manifest.json"
    runs = []
    if path.exists():
        try:
            runs = json.loads(path.read_text()).get("runs", [])
        except json.JSONDecodeError:
            runs = []
    has_root = bool(cfg.llm_bias_root or os.environ.get("LLM_BIAS_ROOT"))
    rec: dict[str, Any] = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "fingerprint": cfg.fingerprint(),
        "config": cfg.to_dict(),
        "versions": _versions(),
        "llm_bias_commit": get_llm_bias_commit(cfg.resolved_root()) if has_root else None,
    }
    if extra:
        rec.update(extra)
    runs.append(rec)
    atomic_write_json(path, {"runs": runs})
    return path