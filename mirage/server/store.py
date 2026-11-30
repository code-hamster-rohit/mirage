"""Ephemeral stores for cartridges, jobs and generated outputs."""

from __future__ import annotations

import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from mirage.speaker.cartridge import CartridgeError, SpeakerCartridge
from mirage.utils.log import get_logger

log = get_logger("mirage.server")


class CartridgeStore:
    """In-memory cartridge registry with TTL; optional signed + encrypted persistence."""

    def __init__(self, secret: bytes, persist_dir: Path | None = None,
                 on_delete: Callable[[str], None] | None = None) -> None:
        self.secret = secret
        self.persist_dir = persist_dir
        self.on_delete = on_delete  # e.g. evict GPU copies of the prompts held by the engine
        self._items: dict[str, SpeakerCartridge] = {}
        self._lock = threading.Lock()
        if persist_dir:
            persist_dir.mkdir(parents=True, exist_ok=True)
            for f in persist_dir.glob("*.mirage"):
                try:
                    cart = SpeakerCartridge.from_bytes(f.read_bytes(), secret)
                    if cart.expired():
                        f.unlink(missing_ok=True)
                        continue
                    self._items[cart.id] = cart
                except Exception as exc:  # unreadable / foreign key -> ignore
                    log.warning("skipping cartridge %s: %s", f.name, exc)

    def add(self, cart: SpeakerCartridge) -> SpeakerCartridge:
        with self._lock:
            self._items[cart.id] = cart
        if self.persist_dir:
            (self.persist_dir / f"{cart.id}.mirage").write_bytes(cart.to_bytes(self.secret))
        return cart

    def get(self, cid: str) -> SpeakerCartridge | None:
        self.purge_expired()
        with self._lock:
            return self._items.get(cid)

    def list(self) -> list[SpeakerCartridge]:
        self.purge_expired()
        with self._lock:
            return sorted(self._items.values(), key=lambda c: -c.created_at)

    def delete(self, cid: str) -> bool:
        with self._lock:
            cart = self._items.pop(cid, None)
        if self.persist_dir:
            (self.persist_dir / f"{cid}.mirage").unlink(missing_ok=True)
        if self.on_delete:
            self.on_delete(cid)
        if cart is None:
            return False
        cart.purge()
        return True

    def import_bytes(self, data: bytes) -> SpeakerCartridge:
        cart = SpeakerCartridge.from_bytes(data, self.secret)
        if cart.expired():
            raise CartridgeError("Cartridge has expired")
        return self.add(cart)

    def purge_expired(self) -> None:
        now = time.time()
        with self._lock:
            expired = [cid for cid, c in self._items.items() if c.expired(now)]
        for cid in expired:
            self.delete(cid)


@dataclass
class Job:
    id: str
    kind: str
    status: str = "queued"  # queued | running | done | error
    stage: str = "Queued"
    progress: float = 0.0
    result: Any = None
    error: str | None = None
    created: float = field(default_factory=time.time)
    finished: float | None = None

    def public(self) -> dict:
        return {"id": self.id, "kind": self.kind, "status": self.status, "stage": self.stage,
                "progress": round(self.progress, 4), "error": self.error,
                "result": self.result if self.status == "done" else None}


class JobManager:
    """Runs model work on one worker thread (the GPU is a serial resource)."""

    def __init__(self, ttl_sec: float = 3600) -> None:
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mirage-gpu")
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self.ttl = ttl_sec

    def submit(self, kind: str, fn: Callable[[Callable[[str, float], None]], Any]) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], kind=kind)
        with self._lock:
            self._jobs[job.id] = job
            self._gc()

        def progress(stage: str, frac: float) -> None:
            job.stage, job.progress = stage, max(0.0, min(1.0, float(frac)))

        def run() -> None:
            job.status, job.stage = "running", "Starting"
            try:
                job.result = fn(progress)
                job.status, job.stage, job.progress = "done", "Done", 1.0
            except Exception as exc:
                log.warning("job %s failed: %s\n%s", job.id, exc, traceback.format_exc(limit=4))
                job.status, job.error = "error", str(exc) or exc.__class__.__name__
            finally:
                job.finished = time.time()

        self._pool.submit(run)
        return job

    def get(self, jid: str) -> Job | None:
        with self._lock:
            return self._jobs.get(jid)

    def _gc(self) -> None:
        now = time.time()
        for jid in [j for j, job in self._jobs.items() if job.finished and now - job.finished > self.ttl]:
            self._jobs.pop(jid, None)


class OutputStore:
    """Generated audio + manifests, kept in memory for a limited time."""

    def __init__(self, ttl_sec: float = 3600, max_items: int = 64) -> None:
        self._items: dict[str, tuple[float, bytes, dict]] = {}
        self._lock = threading.Lock()
        self.ttl, self.max_items = ttl_sec, max_items

    def put(self, oid: str, wav: bytes, manifest: dict) -> None:
        with self._lock:
            self._items[oid] = (time.time(), wav, manifest)
            now = time.time()
            for k in [k for k, (t, _, _) in self._items.items() if now - t > self.ttl]:
                self._items.pop(k, None)
            while len(self._items) > self.max_items:
                self._items.pop(next(iter(self._items)))

    def get(self, oid: str) -> tuple[bytes, dict] | None:
        with self._lock:
            item = self._items.get(oid)
        return (item[1], item[2]) if item else None
