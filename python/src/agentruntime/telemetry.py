"""Tracing for the engine: OpenTelemetry API only, so spans are no-ops until the host installs
a provider, and when ``opentelemetry`` is not installed."""

from contextlib import nullcontext

try:
    from opentelemetry import trace
except ImportError:
    trace = None

_tracer = trace.get_tracer("agentruntime") if trace is not None else None


def span(name: str, **attributes):
    if _tracer is None:
        return nullcontext()
    return _tracer.start_as_current_span(name, attributes=attributes or None)
