"""Zero-copy local shared-memory raw RGB frame transport for same-machine inference."""

from __future__ import annotations

from multiprocessing import shared_memory
import threading
import uuid

import cv2
import numpy as np


class LocalShmFrameTransport:
    """Double-buffered SharedMemory ring transferring raw RGB uint8 frames to a local server."""

    def __init__(self, *, slots: int = 2, max_width: int = 1920, max_height: int = 1080):
        self._slots = max(2, int(slots))
        self._slot_bytes = int(max_width) * int(max_height) * 3
        total_bytes = self._slots * self._slot_bytes
        name = f"lumine2_shm_{uuid.uuid4().hex[:12]}"
        self._shm = shared_memory.SharedMemory(name=name, create=True, size=total_bytes)
        self._lock = threading.Lock()
        self._seq = 0
        self._closed = False

    @property
    def name(self) -> str:
        return self._shm.name

    def write_bgr_frame(self, frame_bgr: np.ndarray) -> str | None:
        """Convert BGR frame to RGB directly into the next SHM slot and return its shm:// URL."""
        if frame_bgr is None:
            return None
        if not isinstance(frame_bgr, np.ndarray) or frame_bgr.dtype != np.uint8:
            frame_bgr = np.asarray(np.clip(frame_bgr, 0, 255), dtype=np.uint8)
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            return None
        h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        nbytes = h * w * 3
        if nbytes <= 0 or nbytes > self._slot_bytes:
            return None

        with self._lock:
            if self._closed:
                return None
            self._seq += 1
            seq = self._seq
            slot_idx = (seq - 1) % self._slots
            offset = slot_idx * self._slot_bytes
            dst = np.ndarray((h, w, 3), dtype=np.uint8, buffer=self._shm.buf, offset=offset)
            cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB, dst=dst)
            return f"shm://{self._shm.name}?w={w}&h={h}&c=3&offset={offset}&seq={seq}"

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            shm = self._shm
        try:
            shm.close()
        except Exception:
            pass
        try:
            shm.unlink()
        except Exception:
            pass
