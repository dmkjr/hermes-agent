"""Async/sync bridging helpers.

``asyncio.run_coroutine_threadsafe`` can raise ``RuntimeError`` (loop closed during a
shutdown race); the coroutine is then never awaited or closed, which triggers a
"coroutine was never awaited" RuntimeWarning and leaks its frame. The helpers here
close the coroutine on scheduling failure. ``future.result()`` failures are deliberately
NOT handled: once the loop accepts the coroutine its lifecycle belongs to the loop.
"""
from __future__ import annotations

import asyncio
import logging
import threading
from concurrent.futures import Future
from contextlib import contextmanager
from typing import Any, Coroutine, Optional


_DEFAULT_LOGGER = logging.getLogger(__name__)


def safe_schedule_threadsafe(
    coro: Coroutine[Any, Any, Any], loop: Optional[asyncio.AbstractEventLoop], *,
    logger: Optional[logging.Logger] = None,
    log_message: str = "Failed to schedule coroutine on loop", log_level: int = logging.DEBUG,
) -> Optional[Future]:
    """Schedule ``coro`` on ``loop`` from a sync context, leak-safe.

    Returns the Future on success, or ``None`` if the loop is missing or scheduling
    raised; in every failure path the coroutine is closed. Callers keep full control
    over the returned future (``.result(timeout=...)``, callbacks, fire-and-forget).
    """
    log = logger if logger is not None else _DEFAULT_LOGGER
    try:
        if loop is None:
            raise RuntimeError("loop is None")
        return asyncio.run_coroutine_threadsafe(coro, loop)
    except Exception as exc:
        if asyncio.iscoroutine(coro):
            coro.close()
        log.log(log_level, "%s: %s", log_message, exc)
        return None


def consume_detached_task_result(task: asyncio.Future[Any]) -> None:
    """``add_done_callback`` for cancelled-and-detached tasks: observe the exception so the
    loop does not log "exception was never retrieved"; cancellation and terminal errors
    are swallowed because the task's owner already gave up on it."""
    try:
        task.exception()
    except (asyncio.CancelledError, Exception):
        pass


class CompletionEvent(threading.Event):
    """One-shot reader signal shared by blocking callers and event loops."""

    def __init__(self):
        super().__init__()
        self._lock = threading.Lock()
        self._groups: set[threading.Event] = set()
        self._listeners: set[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = set()

    @contextmanager
    def signal_group(self, group: threading.Event):
        """Wake a shared blocking waiter even if publication raced registration."""
        with self._lock:
            if self.is_set():
                group.set()
            else:
                self._groups.add(group)
        try:
            yield
        finally:
            with self._lock:
                self._groups.discard(group)

    async def wait_async(self) -> None:
        listener = asyncio.get_running_loop(), asyncio.Event()
        with self._lock:
            if self.is_set():
                return
            self._listeners.add(listener)
        try:
            await listener[1].wait()
        finally:
            with self._lock:
                self._listeners.discard(listener)

    def set(self) -> None:
        with self._lock:
            super().set()
            listeners, self._listeners = self._listeners, set()
            groups, self._groups = self._groups, set()
        for group in groups:
            group.set()
        for loop, ready in listeners:
            try:
                loop.call_soon_threadsafe(ready.set)
            except RuntimeError:
                _DEFAULT_LOGGER.debug("Completion listener loop closed during shutdown", exc_info=True)
