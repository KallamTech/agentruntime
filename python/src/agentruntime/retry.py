"""Which model-call failures are worth trying again (SPEC §4)."""

# Statuses that say the service didn't do the work: timed out, busy, failing or overloaded.
RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504, 529})

# Error codes a service sends with a 429 when the account is out of credit, not busy.
OUT_OF_CREDIT = frozenset(
    {"insufficient_quota", "billing_hard_limit_reached", "billing_not_active"}
)


def retried_status(status: int, *named: object) -> bool:
    """Whether a call the service answered with ``status`` (and its error's code and type) is worth
    trying again."""
    return status in RETRY_STATUSES and not any(
        isinstance(n, str) and n in OUT_OF_CREDIT for n in named
    )


def is_openai_transport_error(exc: Exception) -> bool:
    """An OpenAI-client error raised in transit, not on the request's merits.

    Besides ``APIConnectionError`` that covers a failure a proxy reports *inside*
    an already-open stream (upstream stalled or dropped mid-response), which the
    client raises as a bare ``APIError``; and a status that says the service
    didn't do the work (``retried_status``: timed out, rate limited, failing,
    overloaded, but not out of credit). Other statuses (a bad request, a refused
    key) fail the same way again. A connection broken mid-stream that reaches the
    caller as httpx's own error counts as in transit too.
    """
    try:
        import httpx
        import openai
    except ImportError:
        return False

    if isinstance(exc, httpx.TransportError):
        return True
    if isinstance(exc, openai.APIStatusError):
        return retried_status(
            exc.status_code, getattr(exc, "code", None), getattr(exc, "type", None)
        )
    return isinstance(exc, openai.APIError)
