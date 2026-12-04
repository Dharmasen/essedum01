"""Optional Langfuse tracing for agent requests (Langfuse Python SDK 2.x).

The Essedum cluster runs Langfuse server 2.x, which has no OpenTelemetry endpoint,
so this uses the 2.x SDK (``trace`` / ``span`` / ``generation``).

Two ways to trace a request:
  * ``request_trace(...)``: context manager for simple handlers. While open, LLM
    generations made via ``start_generation`` nest under the request trace.
  * ``begin_request(...)``: manual open/close, for long streaming generators.

Keys: AGENT_LANGFUSE_PUBLIC_KEY / AGENT_LANGFUSE_SECRET_KEY take priority (they point
the agents at their own Langfuse project); otherwise LANGFUSE_PUBLIC_KEY /
LANGFUSE_SECRET_KEY are used. Everything is a no-op when neither pair is set, and
tracing errors never affect request handling.
"""
import logging
import os
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Optional

logger = logging.getLogger(__name__)

_client = None
_failed = False
_current: ContextVar = ContextVar("langfuse_current_trace", default=None)


def _keys():
    """(public, secret) from AGENT_LANGFUSE_* if both set, else LANGFUSE_*; else None."""
    for pk, sk in (("AGENT_LANGFUSE_PUBLIC_KEY", "AGENT_LANGFUSE_SECRET_KEY"),
                   ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")):
        if os.getenv(pk) and os.getenv(sk):
            return os.environ[pk], os.environ[sk]
    return None


def get_langfuse():
    """Lazily create the Langfuse client; None if not configured or unavailable."""
    global _client, _failed
    keys = _keys()
    if _client is None and not _failed and keys:
        try:
            from langfuse import Langfuse
            _client = Langfuse(
                public_key=keys[0], secret_key=keys[1],
                host=os.getenv("LANGFUSE_HOST", "https://essedum-lfn.infosys.com"),
            )
        except Exception as e:  # missing package, bad config
            _failed = True
            logger.warning("Langfuse disabled: %s", e)
    return _client


class RequestTrace:
    """Handle for one request trace; every method is safe to call and never raises."""

    def __init__(self, trace=None, lf=None):
        self._trace, self._lf, self._ended = trace, lf, False

    def step(self, name: str, input: Any = None, output: Any = None,
             level: Optional[str] = None, **metadata):
        if self._trace is None or self._ended:
            return
        try:
            span = self._trace.span(name=name, input=input, output=output,
                                    metadata=metadata or None, level=level)
            span.end()
        except Exception as e:
            logger.debug("trace step failed: %s", e)

    def make_current(self):
        """Make this trace the parent of LLM generations started in this context."""
        if self._trace is not None:
            _current.set(self._trace)

    def set_output(self, output: Any):
        if self._trace is None:
            return
        try:
            self._trace.update(output=output)
        except Exception as e:
            logger.debug("trace output failed: %s", e)

    def end(self, output: Any = None, error: Optional[str] = None):
        """Finish the trace and flush it to Langfuse."""
        if self._trace is None or self._ended:
            return
        self._ended = True
        try:
            if output is not None:
                self._trace.update(output=output)
            if error:
                self._trace.event(name="error", level="ERROR", status_message=error)
            self._lf.flush()
        except Exception as e:
            logger.debug("trace end failed: %s", e)


def begin_request(agent: str, task_id: str, context_id: str, input: Any = None,
                  agent_name: Optional[str] = None, mode: Optional[str] = None,
                  **metadata) -> RequestTrace:
    """Start a trace for one request (no-op RequestTrace if tracing is disabled)."""
    lf = get_langfuse()
    if lf is None:
        return RequestTrace()
    try:
        trace = lf.trace(
            name=f"{agent_name or agent}: {mode}" if mode else f"{agent}-request",
            session_id=context_id, input=input,
            tags=[t for t in (agent, mode) if t],
            metadata={"task_id": task_id, "pod": os.environ.get("HOSTNAME", ""),
                      **metadata})
        return RequestTrace(trace, lf)
    except Exception as e:
        logger.warning("Langfuse trace start failed: %s", e)
        return RequestTrace()


@contextmanager
def request_trace(agent: str, agent_name: str, mode: str, task_id: str,
                  context_id: str, input: Any = None):
    """Open a trace for one request. Yields a RequestTrace (no-op if disabled)."""
    rt = begin_request(agent, task_id, context_id, input=input,
                       agent_name=agent_name, mode=mode)
    token = _current.set(rt._trace) if rt._trace is not None else None
    try:
        yield rt
    except BaseException as exc:
        rt.end(error=str(exc))
        raise
    finally:
        if token is not None:
            _current.reset(token)
        rt.end()


class Generation:
    """Handle for one LLM generation; end() records the output or the error."""

    def __init__(self, gen=None, lf=None, standalone=False):
        self._gen, self._lf, self._standalone = gen, lf, standalone

    def end(self, output: Any = None, error: Optional[str] = None):
        if self._gen is None:
            return
        try:
            if error:
                self._gen.end(level="ERROR", status_message=error)
            else:
                self._gen.end(output=output)
            if self._standalone:  # no request trace will flush it later
                self._lf.flush()
        except Exception as e:
            logger.debug("generation end failed: %s", e)


def start_generation(name: str, model: str, input: Any = None) -> Generation:
    """Record an LLM call; nests under the active request trace when there is one."""
    lf = get_langfuse()
    if lf is None:
        return Generation()
    try:
        parent = _current.get()
        gen = (parent or lf).generation(name=name, model=model, input=input)
        return Generation(gen, lf, standalone=parent is None)
    except Exception as e:
        logger.debug("generation start failed: %s", e)
        return Generation()
