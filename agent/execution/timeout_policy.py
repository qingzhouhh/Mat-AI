"""Bounded waiting for synchronous MCP tool implementations."""
from __future__ import annotations

import contextvars
import queue
import threading
import time
from typing import Any, Callable


class ToolCallTimeout(TimeoutError):
    def __init__(self, tool: str, timeout_seconds: float) -> None:
        self.tool = tool
        self.timeout_seconds = float(timeout_seconds)
        super().__init__(
            f"tool {tool} exceeded timeout {self.timeout_seconds:g}s"
        )


def invoke_with_timeout(
    function: Callable[..., Any],
    kwargs: dict[str, Any],
    *,
    tool_name: str,
    timeout_seconds: float,
) -> Any:
    """Run one synchronous tool call and stop waiting at its policy timeout.

    Python cannot safely kill an in-process thread.  A timed-out call is
    therefore reported immediately and its daemon worker is allowed to finish;
    retries remain bounded by the tool's idempotency policy.
    """
    timeout = float(timeout_seconds)
    if timeout <= 0:
        return function(**kwargs)

    result_queue: queue.Queue[tuple[bool, Any]] = queue.Queue(maxsize=1)

    def runner() -> None:
        try:
            result_queue.put_nowait((True, function(**kwargs)))
        except BaseException as exc:  # re-raised in the caller thread
            result_queue.put_nowait((False, exc))

    context = contextvars.copy_context()
    thread = threading.Thread(
        target=context.run,
        args=(runner,),
        name=f"tool-{tool_name}",
        daemon=True,
    )
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        raise ToolCallTimeout(tool_name, timeout)
    try:
        succeeded, value = result_queue.get_nowait()
    except queue.Empty as exc:
        raise RuntimeError(
            f"tool {tool_name} returned without a result"
        ) from exc
    if succeeded:
        return value
    raise value
