"""Fire-and-forget background tasks that are neither garbage-collected nor silent.

The event loop keeps only a *weak* reference to tasks, so a bare
`asyncio.create_task(...)` whose result is dropped can be collected mid-flight,
and any exception it raises is reported only as "Task exception was never
retrieved" -- if at all. `spawn` holds a strong reference until the task finishes
and logs failures.
"""

import asyncio
import logging
from typing import Any, Coroutine, Set

logger = logging.getLogger("VisionForge.Tasks")

_background_tasks: Set[asyncio.Task] = set()


def _on_done(task: asyncio.Task) -> None:
    _background_tasks.discard(task)
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        logger.error("Background task %s failed", task.get_name(), exc_info=exc)


def spawn(coro: Coroutine[Any, Any, Any], name: str | None = None) -> asyncio.Task:
    task = asyncio.create_task(coro, name=name)
    _background_tasks.add(task)
    task.add_done_callback(_on_done)
    return task
