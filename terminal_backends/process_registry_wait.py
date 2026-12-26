"""Bounded waits on background processes.

``max_wait_timeout`` is how long ``process_manage action=wait`` may block for one call, shared by
:meth:`ProcessRegistry.wait`, which enforces the window, and by the tool's ``deadline_floor``
declaration, which lets the generic tool deadline clear that same window instead of cutting the
wait short (see ``ToolEntry.deadline_floor``). :class:`ProcessLingerMixin` is a one-shot run's wait
for its ``notify_on_complete`` processes.
"""

import asyncio
from contextlib import ExitStack, contextmanager, suppress
import logging
import os
import threading
import time
from typing import Callable, Optional

from tools.context import is_interrupted

logger = logging.getLogger("terminal_backends.process_registry")


def max_wait_timeout() -> int:
    """``TERMINAL_TIMEOUT``: the default wait, and the cap on a requested one."""
    try:
        return int(os.getenv("TERMINAL_TIMEOUT", "180"))
    except (ValueError, TypeError):
        return 180


def process_deadline_floor(args: dict) -> float | None:
    """Only ``wait`` blocks; it mirrors :meth:`ProcessRegistry.wait` — the requested window
    clamped by ``TERMINAL_TIMEOUT``, or that default when none was requested."""
    if args.get("action") != "wait":
        return None
    max_timeout = float(max_wait_timeout())
    requested = args.get("timeout")
    if requested is None:
        return max_timeout
    try:
        requested = float(requested)
    except (TypeError, ValueError):
        return max_timeout
    return min(requested, max_timeout) if requested > 0 else None


@contextmanager
def _first_exit(group):
    """Reconciliation still runs on a deadline, but every reader can wake the turn."""
    if len(group) == 1:
        yield group[0]._completion_event
        return
    ready = threading.Event()
    with ExitStack() as subscriptions:
        for session in group:
            subscriptions.enter_context(session._completion_event.signal_group(ready))
        yield ready


class ProcessLingerMixin:
    """``ProcessRegistry``'s bounded wait for pending ``notify_on_complete`` completions; the registry
    supplies the state and hooks declared here."""

    _lock: threading.Lock
    _running: dict
    _finished: dict

    def _reconcile_local_exit(self, session) -> None:
        raise NotImplementedError

    def _refresh_detached_session(self, session):
        raise NotImplementedError

    @staticmethod
    def _oneshot_completion_wait_seconds() -> float:
        raise NotImplementedError

    def _reconcile_group(self, group) -> bool:
        """Collect exits hidden by inherited pipes and detect a vanished detached process."""
        for session in group:
            with suppress(Exception):
                self._reconcile_local_exit(session)
                if self._refresh_detached_session(session) is None and len(group) == 1:
                    return True
        return False

    def wait_for_pending_completions(
        self, task_id: Optional[str] = None, *, timeout: float | None = None, poll_interval: float = 1.0,
        return_when: str = "all", already_ready: Optional[Callable[[], bool]] = None,
    ) -> dict:
        """Bounded linger for ``notify_on_complete`` background processes at one-shot exit.
        A one-shot CLI run (``hermes -q/-Q/-z``) exits when its turn ends; a background
        process it spawned still holds a stdout pipe owned by the dying parent and dies of
        SIGPIPE seconds later (Bot Mode handoff replies were the visible casualty). Only
        ``notify_on_complete`` processes carry a completion contract — servers/daemons/
        watchers aren't the parent's to wait for. ``task_id=None`` waits on every tracked
        process; ``timeout=None`` reads ``terminal.oneshot_completion_wait_seconds`` (``<= 0``
        disables). ``return_when="first"`` wakes as soon as any pending process completes
        (used mid-turn so one slow sibling never blocks delivery of a finished one).
        Each pass re-reconciles child state so an orphaned-pipe exit can't wedge
        the linger. Returns ``{"waited", "completed", "timed_out"}`` id lists.

        Bot Mode handoff REPLIES are the visible casualty (#90879): a recipient invoked as ``hermes -p <bot>
        chat -Q --query-file ...`` dispatches its reply via ``message_agent`` / ``bot_relay`` exactly this
        way, then exits, and the reply process is destroyed ~3s later. The sender waits forever for a reply
        that was already killed.
        See #17327.
        """
        if timeout is None:
            timeout = self._oneshot_completion_wait_seconds()
        result: dict = {"waited": [], "completed": [], "timed_out": []}
        with self._lock:
            # `_finished` too: `_move_to_finished` pops a session from `_running` and enqueues its completion
            # only after releasing handles and writing the checkpoint. A parent whose turn ends inside that
            # window would otherwise see nothing pending, drain nothing and exit without the follow-up turn.
            pending = [
                s for store in (self._running, self._finished) for s in store.values()
                if s.notify_on_complete and not s._completion_event.is_set()
                and (task_id is None or s.owner_task_id == task_id)
            ]
        if not pending or timeout <= 0:
            return result
        # Publication queues the result before setting the event. Check the queue AFTER
        # the snapshot so a racing exit is either queued or among the sessions we watch.
        if already_ready is not None and already_ready():
            return result
        result["waited"] = [s.id for s in pending]
        logger.info("One-shot exit lingering (bounded %ss) for %d notify_on_complete background process(es): %s",
                    timeout, len(pending), ", ".join(s.id for s in pending))
        deadline = time.monotonic() + max(float(timeout), 0.0)
        interval = max(float(poll_interval), 0.05)
        interrupted = False
        # "first" watches all pending sessions in one group (waking on ANY exit); "all" waits on each in turn.
        groups = [pending] if return_when == "first" and len(pending) > 1 else [[s] for s in pending]
        step = min(interval, 0.1) if return_when == "first" and len(pending) > 1 else interval
        for group in groups:
            try:
                with _first_exit(group) as wake:
                    while not any(s._completion_event.is_set() for s in group):
                        if interrupted or is_interrupted():
                            interrupted = True
                            break
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        gone = self._reconcile_group(group)
                        if gone or any(s._completion_event.is_set() for s in group):
                            break
                        wake.wait(min(remaining, step))
            except KeyboardInterrupt:
                interrupted = True
        result["completed"] = [s.id for s in pending if s._completion_event.is_set()]
        remaining_ids = [s.id for s in pending if not s._completion_event.is_set()]
        if return_when == "first" and result["completed"]:
            if remaining_ids:
                result["still_running"] = remaining_ids
        else:
            result["timed_out"] = remaining_ids
        if result["timed_out"]:
            logger.warning("One-shot exit linger timed out after %ss with %d background process(es) still running: %s — they may be killed when this process exits.",
                           timeout, len(result["timed_out"]), ", ".join(result["timed_out"]))
        return result


async def next_process_update(registry, session_id, interval, *, progress, retry_delay):
    """Wake at publication. Only progress and readerless recovery need a timer."""
    if retry_delay is not None:
        await asyncio.sleep(retry_delay)
    session = registry.get(session_id)
    event = getattr(session, "_completion_event", None)
    if event is None:
        if session is not None and not session.exited:
            await asyncio.sleep(interval)  # legacy registry without a publication signal
        return session
    if event.is_set():
        return session
    readerless = session.detached and not session.output_log
    with suppress(TimeoutError):
        async with asyncio.timeout(interval if progress or readerless else None):
            await event.wait_async()
    # Re-resolve under the watcher's scope after a handoff, eviction or PID change.
    return registry.get(session_id)
