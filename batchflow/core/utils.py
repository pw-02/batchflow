import threading
import time
import logging
from contextlib import contextmanager

class DebugLock:
    """
    A tracing lock wrapper that logs if acquisition or hold time
    exceeds a threshold (helps detect hidden contention).
    """
    def __init__(self, name: str, logger: logging.Logger, threshold_ms: float = 5.0):
        self._lock = threading.RLock()
        self.name = name
        self.logger = logger
        self.threshold = threshold_ms / 1000.0  # convert to seconds

    @contextmanager
    def track(self):
        """Use as:  with self.my_lock.track():  ..."""
        t0 = time.perf_counter()
        acquired = self._lock.acquire(blocking=True)
        t1 = time.perf_counter()
        waited = t1 - t0
        if waited > self.threshold:
            self.logger.warning(
                f"[Lock-Wait] {self.name} took {waited*1000:.2f} ms to acquire"
            )

        try:
            yield
        finally:
            t2 = time.perf_counter()
            held = t2 - t1
            if held > self.threshold:
                self.logger.warning(
                    f"[Lock-Hold] {self.name} held for {held*1000:.2f} ms"
                )
            self._lock.release()

    # Convenience methods so you can still use it like a normal lock
    def acquire(self, *a, **kw):  return self._lock.acquire(*a, **kw)
    def release(self):             return self._lock.release()
    def __enter__(self):           self._lock.acquire(); return self
    def __exit__(self, *a):        self._lock.release()
