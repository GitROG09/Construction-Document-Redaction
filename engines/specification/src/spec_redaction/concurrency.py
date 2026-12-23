"""Shared persistence coordination for sequential and process-pool runs."""
import os
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

_state_lock = threading.RLock()
_api_retry_until = None


def configure_process_lock(lock, api_retry_until=None):
    global _state_lock, _api_retry_until
    _state_lock = lock
    _api_retry_until = api_retry_until


def shared_state_lock():
    return _state_lock


@contextmanager
def file_state_lock(path):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('a+b') as handle:
        if os.name == 'nt':
            import msvcrt

            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b'\0')
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == 'nt':
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def defer_api_calls(seconds):
    if _api_retry_until is not None:
        with shared_state_lock():
            _api_retry_until.value = max(
                _api_retry_until.value, time.monotonic() + seconds
            )


def wait_for_api_retry():
    if _api_retry_until is None:
        return
    while True:
        with shared_state_lock():
            remaining = _api_retry_until.value - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(remaining)


def atomic_write_text(path, text, *, newline=None):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f'.{destination.name}.', suffix='.tmp', dir=destination.parent
    )
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8', newline=newline) as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        for attempt in range(15):
            try:
                os.replace(temporary, destination)
                break
            except PermissionError:
                if attempt == 14:
                    raise
                time.sleep(0.2)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)