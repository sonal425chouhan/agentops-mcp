"""Translate domain errors into MCP tool/resource errors without leaking internals."""

from __future__ import annotations

import functools
import inspect
import logging
from collections.abc import Callable
from typing import Any

from mcp.server.mcpserver.exceptions import ResourceError, ResourceNotFoundError, ToolError
from pydantic import ValidationError

from agentops_toolkit.domain.common import AgentOpsError, NotFoundError

log = logging.getLogger(__name__)


def _message(exc: AgentOpsError) -> str:
    detail = f" Details: {exc.details}" if exc.details else ""
    return f"[{exc.code}] {exc.message}{detail}"


def _validation_message(exc: ValidationError) -> str:
    errs = "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()[:10])
    return f"[validation_failed] {errs}"


def tool_errors[F: Callable[..., Any]](fn: F) -> F:
    """Convert anticipated errors into ``ToolError`` (returned to the model as ``is_error``)."""

    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                return await fn(*args, **kwargs)
            except AgentOpsError as exc:
                raise ToolError(_message(exc)) from exc
            except ValidationError as exc:
                raise ToolError(_validation_message(exc)) from exc

        return async_wrapper  # type: ignore[return-value]

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except AgentOpsError as exc:
            raise ToolError(_message(exc)) from exc
        except ValidationError as exc:
            raise ToolError(_validation_message(exc)) from exc

    return wrapper  # type: ignore[return-value]


def resource_errors[F: Callable[..., Any]](fn: F) -> F:
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except NotFoundError as exc:
            raise ResourceNotFoundError(exc.message) from exc
        except AgentOpsError as exc:
            raise ResourceError(_message(exc)) from exc

    return wrapper  # type: ignore[return-value]
